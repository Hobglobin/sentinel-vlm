"""Step 7: DFC2020 evaluation arrays + targets from the ORIGINAL full 256px scenes.

Source: the official DFC2020 release on IEEE DataPort
(https://ieee-dataport.org/competitions/2020-ieee-grss-data-fusion-contest), unpacked so that
--root contains the folders s1_validation, s2_validation, dfc_validation, s1_0, s2_0, dfc_0.
Targets come from the high-resolution `dfc` rasters (classes 1..10), NOT the 500 m MODIS `lc`
rasters shipped alongside them (some benchmark mirrors use `lc`).

  val  = ROIs0000_validation (986 scenes)  -> model selection
  test = ROIs0000_test       (5,128 scenes) -> final numbers only

Writes data/proc/dfc_{val,test}.f16 (N,15,256,256) in the same format as SEN12MS
arrays, and dfc_{split}.parquet with fractions, presence (>=5%) and dominant class.
"""
from __future__ import annotations

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eo_vlm.common import (DFC_CLASSES, PRESENCE_THRESHOLD, class_fractions, clip_s1,  # noqa: E402
                           scale_s2, spectral_facts)

H = W = 256
SPLITS = {"val": ("validation", "s1_validation", "s2_validation", "dfc_validation"),
          "test": ("test", "s1_0", "s2_0", "dfc_0")}


def chw(a, c):
    if a.ndim == 3 and a.shape[-1] == c and a.shape[0] != c:
        a = a.transpose(2, 0, 1)
    assert a.shape == (c, H, W), a.shape
    return a


def load_one(args):
    root, tag, d1, d2, dl, p, row, mm_path, n = args
    s1 = clip_s1(chw(tifffile.imread(f"{root}/{d1}/ROIs0000_{tag}_s1_0_p{p}.tif"), 2))
    s2 = scale_s2(chw(tifffile.imread(f"{root}/{d2}/ROIs0000_{tag}_s2_0_p{p}.tif"), 13))
    lab = tifffile.imread(f"{root}/{dl}/ROIs0000_{tag}_dfc_0_p{p}.tif")
    mm = np.memmap(mm_path, dtype=np.float16, mode="r+", shape=(n, 15, H, W))
    mm[row, :2], mm[row, 2:] = s1, s2
    fr = class_fractions(lab)
    return {"patch": p, **{f"f_{i}": float(v) for i, v in enumerate(fr)},
            "valid_px": float(((lab >= 1) & (lab <= 10)).mean()), **spectral_facts(s2, s1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/dfc2020")
    ap.add_argument("--out", default="data/proc")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for split, (tag, d1, d2, dl) in SPLITS.items():
        ps = sorted(int(re.search(r"_p(\d+)\.tif$", f.name).group(1)) for f in Path(a.root, dl).glob("*.tif"))
        n = len(ps)
        mm_path = str(Path(a.out) / f"dfc_{split}.f16")
        np.memmap(mm_path, dtype=np.float16, mode="w+", shape=(n, 15, H, W)).flush()
        jobs = [(a.root, tag, d1, d2, dl, p, i, mm_path, n) for i, p in enumerate(ps)]
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(load_one, jobs, chunksize=32))
        df = pd.DataFrame(rows)
        F = df[[f"f_{i}" for i in range(10)]].to_numpy()
        df["dominant"] = F.argmax(1)
        for i in range(10):
            df[f"present_{i}"] = F[:, i] >= PRESENCE_THRESHOLD
        df.to_parquet(Path(a.out) / f"dfc_{split}.parquet", index=False)
        print(f"{split}: {n} scenes; valid px {df.valid_px.mean():.3f}")
        print(pd.DataFrame({"dominant": np.bincount(F.argmax(1), minlength=10),
                            "present": (F >= PRESENCE_THRESHOLD).sum(0)}, index=DFC_CLASSES))


if __name__ == "__main__":
    main()
