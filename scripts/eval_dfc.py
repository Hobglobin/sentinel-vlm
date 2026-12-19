"""Evaluate a trained checkpoint on DFC2020 (val for selection, test for final numbers).

  python scripts/eval_dfc.py --ckpt runs/main/s2/best --split val
  python scripts/eval_dfc.py --ckpt runs/main/s2/best --split test --captions 200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eo_vlm.common import DFC_CLASSES, EVAL_CLASSES  # noqa: E402
from eo_vlm.evaluate import evaluate_dfc  # noqa: E402
from eo_vlm.model import EOVLM, SMOLVLM2, Formatter, load_text_lm  # noqa: E402
from eo_vlm.templates import canonical_q  # noqa: E402


def load(ckpt: Path, base: str):
    lm, tok = load_text_lm(base)
    if (ckpt / "lm").exists():
        from transformers import AutoModelForCausalLM
        lm = AutoModelForCausalLM.from_pretrained(ckpt / "lm", dtype=torch.bfloat16, attn_implementation="sdpa")
    elif (ckpt / "lora").exists():
        from peft import PeftModel
        lm = PeftModel.from_pretrained(lm, ckpt / "lora").merge_and_unload()
    m = EOVLM(lm)
    m.proj.load_state_dict(torch.load(ckpt / "proj.pt", map_location="cpu"))
    return m.cuda().eval(), tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--lm", default=SMOLVLM2)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--proc", default="data/proc")
    ap.add_argument("--feats-suffix", default="")
    ap.add_argument("--captions", type=int, default=0, help="generate N captions for manual fact-checking")
    a = ap.parse_args()
    ckpt = Path(a.ckpt)
    model, tok = load(ckpt, a.lm)
    fmt = Formatter(tok)
    feats = np.load(Path(a.proc) / f"dofa_dfc_{a.split}{a.feats_suffix}.npy", mmap_mode="r")
    df = pd.read_parquet(Path(a.proc) / f"dfc_{a.split}.parquet")
    res = evaluate_dfc(model, fmt, feats, df, heldout_phrasing=True)
    print(json.dumps(res, indent=1))
    (ckpt / f"eval_{a.split}{a.feats_suffix}.json").write_text(json.dumps(res, indent=1))

    if a.captions:
        idx = np.random.default_rng(0).choice(len(df), a.captions, replace=False)
        rows = []
        for i in idx:
            items = [fmt.sample([[canonical_q("caption"), ""]], prompt_only=True)]
            b = fmt.collate(items, torch.from_numpy(np.asarray(feats[i:i + 1], dtype=np.float32))).to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                g = model.generate(b, max_new_tokens=120, eos_id=fmt.eou_id)
            gt = {DFC_CLASSES[c]: round(float(df.iloc[i][f"f_{c}"]), 3) for c in EVAL_CLASSES if df.iloc[i][f"f_{c}"] > 0.01}
            rows.append({"scene": int(df.iloc[i].patch), "caption": tok.decode(g[0], skip_special_tokens=True).strip(),
                         "gt_fractions": gt})
        with open(ckpt / f"captions_{a.split}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {len(rows)} captions for fact-checking -> {ckpt}/captions_{a.split}.jsonl")


if __name__ == "__main__":
    main()
