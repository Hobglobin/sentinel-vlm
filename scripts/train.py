"""Stage 1 (projector alignment) and Stage 2 (instruction tuning) on cached DOFA tokens.

Stage 1:  python scripts/train.py --stage 1 --out runs/main/s1
Stage 2:  python scripts/train.py --stage 2 --init runs/main/s1 --out runs/main/s2
Ablation: add --subset 0.2 (patch-level subset), --lora 64, --feats-suffix _s2only, ...
Pipeline trial: --subset 0.01 --max-steps 50 --eval-limit 64
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eo_vlm.data import ConvDataset, length_grouped_batches  # noqa: E402
from eo_vlm.evaluate import evaluate_dfc  # noqa: E402
from eo_vlm.model import EOVLM, SMOLVLM2, Formatter, load_text_lm  # noqa: E402


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--lm", default=SMOLVLM2)
    ap.add_argument("--init", help="dir of a previous stage (proj.pt [+ lm/])")
    ap.add_argument("--out", required=True)
    ap.add_argument("--proc", default="data/proc")
    ap.add_argument("--feats-suffix", default="", help="e.g. _s2only")
    ap.add_argument("--subset", type=float, default=1.0)
    ap.add_argument("--epochs", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None, help="effective batch size")
    ap.add_argument("--micro", type=int, default=None, help="micro-batch size")
    ap.add_argument("--lr-proj", type=float, default=None)
    ap.add_argument("--lr-lm", type=float, default=1e-5)
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--lora", type=int, default=0, help="LoRA rank (0 = full fine-tuning)")
    ap.add_argument("--eval-every", type=int, default=500, help="steps (stage 2)")
    ap.add_argument("--eval-limit", type=int, default=0, help="limit DFC val scenes (0 = all)")
    ap.add_argument("--patience", type=int, default=4, help="evals without improvement")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--liger", action="store_true")
    ap.add_argument("--attn", default="sdpa", help="sdpa | flash_attention_2")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = {1: dict(epochs=2, batch=128, micro=64, lr_proj=1e-3), 2: dict(epochs=3, batch=64, micro=16, lr_proj=2e-5)}
    for k, v in d[a.stage].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    return a


def build(a):
    if a.liger:
        from liger_kernel.transformers import apply_liger_kernel_to_llama
        apply_liger_kernel_to_llama(rope=True, rms_norm=True, swiglu=True, cross_entropy=False,
                                    fused_linear_cross_entropy=False)
    lm, tok = load_text_lm(a.lm, attn=a.attn)
    if a.init and (Path(a.init) / "lm").exists():
        from transformers import AutoModelForCausalLM
        lm = AutoModelForCausalLM.from_pretrained(Path(a.init) / "lm", dtype=torch.bfloat16,
                                                  attn_implementation=a.attn)
    model = EOVLM(lm)
    if a.init:
        model.proj.load_state_dict(torch.load(Path(a.init) / "proj.pt", map_location="cpu"))
    model.proj.float()
    if a.stage == 1:
        model.lm.requires_grad_(False)
    elif a.lora:
        from peft import LoraConfig, get_peft_model
        model.lm = get_peft_model(model.lm, LoraConfig(
            r=a.lora, lora_alpha=a.lora, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    else:
        model.lm.float()  # fp32 master weights; compute in bf16 autocast
        model.lm.requires_grad_(True)
    model.lm.config.use_cache = False
    return model.cuda(), tok


def save(model, out: Path, stage: int, lora: bool):
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.proj.state_dict(), out / "proj.pt")
    if stage == 2 and lora:
        model.lm.save_pretrained(out / "lora")  # adapter only; base = --lm
    elif stage == 2:
        sd = {k: v.detach().to(torch.bfloat16) for k, v in model.lm.state_dict().items()}
        model.lm.save_pretrained(out / "lm", state_dict=sd, safe_serialization=True)


def main():
    a = get_args()
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))

    model, tok = build(a)
    fmt = Formatter(tok)
    kinds = ("caption",) if a.stage == 1 else ("caption", "qa")
    ds = ConvDataset(Path(a.proc) / "text_train.jsonl", Path(a.proc) / f"dofa_sen12ms_train{a.feats_suffix}.npy",
                     fmt, kinds=kinds, subset_frac=a.subset, seed=a.seed)
    val_feats = np.load(Path(a.proc) / f"dofa_dfc_val{a.feats_suffix}.npy", mmap_mode="r")
    val_df = pd.read_parquet(Path(a.proc) / "dfc_val.parquet")
    if a.eval_limit:
        val_feats, val_df = val_feats[:a.eval_limit], val_df.iloc[:a.eval_limit]

    accum = a.batch // a.micro
    steps_per_epoch = math.ceil(len(ds) / a.batch)
    total = a.max_steps or int(steps_per_epoch * a.epochs)
    warm = max(1, int(total * a.warmup))
    groups = [{"params": [p for p in model.proj.parameters()], "lr": a.lr_proj}]
    lm_params = [p for p in model.lm.parameters() if p.requires_grad]
    if lm_params:
        groups.append({"params": lm_params, "lr": a.lr_lm})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    base = [g["lr"] for g in opt.param_groups]
    fwd = torch.compile(model) if a.compile else model
    n_train = sum(p.numel() for g in groups for p in g["params"])
    print(f"records {len(ds)}, steps {total} ({steps_per_epoch}/epoch), trainable {n_train / 1e6:.1f}M")

    log = open(out / "log.jsonl", "a")
    best, bad, step, t0 = -1.0, 0, 0, time.time()
    model.train()
    epoch = 0
    while step < total:
        batches = length_grouped_batches(ds, a.micro, seed=a.seed + epoch)
        for k in range(0, len(batches) - accum + 1, accum):
            for mb in batches[k:k + accum]:
                b = ds.collate([ds[i] for i in mb]).to("cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = fwd(b) / accum
                loss.backward()
            lr_mult = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g, lr in zip(opt.param_groups, base):
                g["lr"] = lr * lr_mult
            gn = torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                rec = {"step": step, "loss": loss.item() * accum, "gnorm": float(gn), "lr_mult": lr_mult,
                       "elapsed_min": (time.time() - t0) / 60}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
            last = step >= total
            if a.stage == 2 and (step % a.eval_every == 0 or last):
                m = evaluate_dfc(model, fmt, val_feats, val_df)
                rec = {"step": step, "val": m}
                print(json.dumps({k: v for k, v in m.items() if not isinstance(v, dict)} | {"step": step}), flush=True)
                log.write(json.dumps(rec) + "\n")
                if m["micro_f1"] > best:
                    best, bad = m["micro_f1"], 0
                    save(model, out / "best", 2, bool(a.lora))
                else:
                    bad += 1
                    if bad >= a.patience:
                        print(f"early stop at step {step}; best micro F1 {best:.4f}")
                        return
            if last:
                break
        epoch += 1
    if a.stage == 1:
        save(model, out, 1, False)
    print(f"done in {(time.time() - t0) / 60:.1f} min; best val micro F1 {best:.4f}")


if __name__ == "__main__":
    main()
