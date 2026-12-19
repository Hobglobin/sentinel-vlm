"""B1: frozen DOFA features + linear heads (specialist reference).

Mean-pooled 49x768 tokens -> LayerNorm -> Linear(768, 10) x2 heads:
  multi-label (BCE, presence >= 5%) and dominant class (CE). Same SEN12MS training
patches as the VLM; epoch chosen on DFC2020 val micro F1; same metrics function.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eo_vlm.common import PRESENCE_THRESHOLD  # noqa: E402
from eo_vlm.evaluate import metrics  # noqa: E402


def pooled(path):
    x = np.load(path, mmap_mode="r")
    return torch.from_numpy(np.concatenate([np.asarray(x[i:i + 4096], dtype=np.float32).mean(1)
                                            for i in range(0, len(x), 4096)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/proc")
    ap.add_argument("--feats-suffix", default="")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", default="runs/b1_linear")
    a = ap.parse_args()
    P = Path(a.proc)
    tr = pd.read_parquet(P / "sen12ms_train.parquet")
    F = tr[[f"f_{i}" for i in range(10)]].to_numpy()
    X = pooled(P / f"dofa_sen12ms_train{a.feats_suffix}.npy").cuda()
    Ym = torch.tensor(F >= PRESENCE_THRESHOLD, dtype=torch.float32).cuda()
    Yd = torch.tensor(F.argmax(1)).cuda()
    evals = {s: (pooled(P / f"dofa_dfc_{s}{a.feats_suffix}.npy").cuda(), pd.read_parquet(P / f"dfc_{s}.parquet"))
             for s in ("val", "test")}

    torch.manual_seed(0)
    net = nn.ModuleDict({"norm": nn.LayerNorm(768), "ml": nn.Linear(768, 10), "dom": nn.Linear(768, 10)}).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    def predict(x):
        with torch.no_grad():
            h = net["norm"](x)
            return torch.sigmoid(net["ml"](h)).cpu().numpy(), net["dom"](h).cpu().numpy()

    best, best_state = -1, None
    for ep in range(a.epochs):
        perm = torch.randperm(len(X), device="cuda")
        for i in range(0, len(X), 512):
            j = perm[i:i + 512]
            h = net["norm"](X[j])
            loss = nn.functional.binary_cross_entropy_with_logits(net["ml"](h), Ym[j]) + \
                nn.functional.cross_entropy(net["dom"](h), Yd[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        m = metrics(evals["val"][1], *predict(evals["val"][0]))
        print(f"ep {ep} loss {loss.item():.3f} val microF1 {m['micro_f1']:.4f} AA {m['dominant_aa']:.4f}")
        if m["micro_f1"] > best:
            best, best_state = m["micro_f1"], {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    res = {s: metrics(df, *predict(x)) for s, (x, df) in evals.items()}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"eval{a.feats_suffix}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({s: {k: v for k, v in r.items() if not isinstance(v, dict)} for s, r in res.items()}, indent=1))


if __name__ == "__main__":
    main()
