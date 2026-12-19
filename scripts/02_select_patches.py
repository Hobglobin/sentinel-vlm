"""Step 3: choose ~60k diverse training patches + a region-held-out internal val set.

- ~10% of regions (season x scene) held out entirely, stratified by season.
- Training sample is weighted toward rare classes: w = max_c(present) (1/freq_c)^alpha,
  with a per-region cap so no single scene dominates.
Writes data/meta/selection.parquet with column `split` in {train, ival}.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eo_vlm.common import DFC_CLASSES, PRESENCE_THRESHOLD  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/meta/sen12ms_index.parquet")
    ap.add_argument("--out", default="data/meta/selection.parquet")
    ap.add_argument("--n-train", type=int, default=60_000)
    ap.add_argument("--n-ival", type=int, default=3_000)
    ap.add_argument("--holdout-frac", type=float, default=0.10)
    ap.add_argument("--alpha", type=float, default=0.5, help="rarity exponent (0 = uniform)")
    ap.add_argument("--region-cap", type=float, default=2.0, help="max per region, x mean share")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-savanna", action="store_true",
                    help="DFC2020-baseline convention: savanna pixels are unlabeled; drop patches with "
                         "savanna share > --max-savanna and renormalise the other class fractions")
    ap.add_argument("--max-savanna", type=float, default=0.2)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    df = pd.read_parquet(a.index)
    F = df[[f"f_{i}" for i in range(10)]].to_numpy()
    df = df[F.sum(1) > 0.99].reset_index(drop=True)  # drop patches with no-data labels
    F = df[[f"f_{i}" for i in range(10)]].to_numpy()
    if a.no_savanna:
        df["savanna_share"] = F[:, 2]
        keep = F[:, 2] <= a.max_savanna
        df, F = df[keep].reset_index(drop=True), F[keep].copy()
        F[:, 2] = 0.0
        F = F / F.sum(1, keepdims=True)
        for i in range(10):
            df[f"f_{i}"] = F[:, i]
        df["dominant"] = F.argmax(1)
        print(f"no-savanna: kept {keep.sum()} / {len(keep)} patches (savanna share <= {a.max_savanna})")

    # Region holdout, stratified by season.
    held = []
    for _, g in df.groupby("season"):
        regs = g.region.unique()
        held += list(rng.choice(regs, max(1, round(len(regs) * a.holdout_frac)), replace=False))
    is_held = df.region.isin(held).to_numpy()

    present = F >= PRESENCE_THRESHOLD
    freq = present[~is_held].mean(0).clip(1e-4)
    w = (present * (1.0 / freq) ** a.alpha).max(1)

    def sample(mask, n):
        idx = np.flatnonzero(mask)
        n = min(n, len(idx))
        cap = int(np.ceil(a.region_cap * n / df.region[mask].nunique()))
        chosen, counts = [], {}
        order = rng.choice(idx, len(idx), replace=False, p=w[idx] / w[idx].sum())
        for i in order:
            r = df.region.iat[i]
            if counts.get(r, 0) < cap:
                chosen.append(i)
                counts[r] = counts.get(r, 0) + 1
                if len(chosen) == n:
                    break
        return np.array(chosen)

    tr, iv = sample(~is_held, a.n_train), sample(is_held, a.n_ival)
    out = pd.concat([df.iloc[tr].assign(split="train"), df.iloc[iv].assign(split="ival")])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.reset_index(drop=True).to_parquet(a.out, index=False)

    Fo = out[[f"f_{i}" for i in range(10)]].to_numpy()
    rep = pd.DataFrame({
        "pool_present": present.mean(0), "sel_present": (Fo[out.split == "train"] >= PRESENCE_THRESHOLD).mean(0),
        "sel_dominant": np.bincount(Fo[out.split == "train"].argmax(1), minlength=10) / len(tr),
    }, index=DFC_CLASSES)
    print(rep.round(3))
    print(f"train {len(tr)} from {out[out.split=='train'].region.nunique()} regions; "
          f"ival {len(iv)} from {len(held)} held-out regions")


if __name__ == "__main__":
    main()
