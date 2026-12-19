"""Steps 4-5: extract selected patches, preprocess, compute per-patch facts.

Output (data/proc/):
  sen12ms_{split}.f16     memmap (N, 15, 256, 256) float16: [VV, VH, B1..B12]
                          S1 clipped to [-25, 0] dB, S2 = DN/1e4 clipped to [0, 1]
                          (per-band standardisation + 224px resize happen at load time,
                          using band_stats.json, so the raw-ish values stay inspectable)
  sen12ms_{split}.parquet row metadata + facts (aligned with the memmap rows)
  band_stats.json         per-band mean/std over the train split (after clipping)

A memmap is used instead of WebDataset shards: single node, local NVMe, and we
need random access both for the DOFA pass and for the optional Stage 3.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eo_vlm.common import BANDS, clip_s1, scale_s2, spectral_facts  # noqa: E402

H = W = 256
NAME_RE = re.compile(r"(ROIs\d{4}_[a-z]+)_(s1|s2)_(\d+)_p(\d+)\.tif$")


def to_chw(a: np.ndarray, c: int) -> np.ndarray:
    if a.ndim == 3 and a.shape[-1] == c and a.shape[0] != c:
        a = a.transpose(2, 0, 1)
    assert a.shape == (c, H, W), a.shape
    return a


def fill_from_tar(args):
    """One streaming pass over a tar; writes rows of every split it touches."""
    tar_path, mm_info, key_to_row = args  # mm_info: split -> (path, n); key -> (split, row)
    mms = {sp: np.memmap(p, dtype=np.float16, mode="r+", shape=(n, 15, H, W)) for sp, (p, n) in mm_info.items()}
    done = 0
    with tarfile.open(tar_path, "r|gz") as tf:
        for m in tf:
            mm_ = NAME_RE.search(m.name)
            if not m.isfile() or not mm_:
                continue
            hit = key_to_row.get((mm_.group(1), int(mm_.group(3)), int(mm_.group(4))))
            if hit is None:
                continue
            sp, row = hit
            a = tifffile.imread(io.BytesIO(tf.extractfile(m).read()))
            if mm_.group(2) == "s1":
                mms[sp][row, 0:2] = clip_s1(to_chw(a, 2))
            else:
                mms[sp][row, 2:15] = scale_s2(to_chw(a, 13))
            done += 1
    for mm in mms.values():
        mm.flush()
    print(f"{Path(tar_path).name}: wrote {done}/{len(key_to_row)}", flush=True)
    return tar_path, done, len(key_to_row)


def facts_chunk(args):
    mm_path, n_rows, lo, hi = args
    mm = np.memmap(mm_path, dtype=np.float16, mode="r", shape=(n_rows, 15, H, W))
    return [spectral_facts(mm[i, 2:].astype(np.float32), mm[i, :2].astype(np.float32)) for i in range(lo, hi)]


def main():
    """--stage init     create empty memmaps
       --stage fill     fill from --tars (archive stems, e.g. ROIs1158_spring_s1); writes .done markers
       --stage finalize check all 8 archives done, compute facts + band stats
       --stage all      everything (default)"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/sen12ms")
    ap.add_argument("--selection", default="data/meta/selection.parquet")
    ap.add_argument("--out", default="data/proc")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stage", default="all", choices=["init", "fill", "finalize", "all"])
    ap.add_argument("--tars", nargs="*", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sel = pd.read_parquet(a.selection)
    splits = {sp: df.reset_index(drop=True) for sp, df in sel.groupby("split")}
    mm_info = {sp: (str(out / f"sen12ms_{sp}.f16"), len(df)) for sp, df in splits.items()}
    all_tars = [f"{sd}_{m}" for sd in sorted(sel.season_dir.unique()) for m in ("s1", "s2")]

    if a.stage in ("init", "all"):
        for sp, (p, n) in mm_info.items():
            np.memmap(p, dtype=np.float16, mode="w+", shape=(n, 15, H, W)).flush()
        for t in all_tars:
            (out / f".done_{t}").unlink(missing_ok=True)

    if a.stage in ("fill", "all"):
        tars = a.tars if a.tars else all_tars
        jobs = []
        for t in tars:
            sd = t.rsplit("_", 1)[0]
            k2r = {(r.season_dir, r.scene, r.patch): (sp, i)
                   for sp, df in splits.items() for i, r in enumerate(df.itertuples()) if r.season_dir == sd}
            jobs.append((f"{a.raw}/{t}.tar.gz", mm_info, k2r))
        with ProcessPoolExecutor(min(a.workers, len(jobs))) as ex:
            for tp, done, want in ex.map(fill_from_tar, jobs):
                if done != want:
                    raise RuntimeError(f"{tp}: only {done}/{want} patches found")
                (out / f".done_{Path(tp).name.replace('.tar.gz', '')}").write_text(str(done))

    if a.stage in ("finalize", "all"):
        missing = [t for t in all_tars if not (out / f".done_{t}").exists()]
        if missing:
            raise RuntimeError(f"archives not processed yet: {missing}")
        for sp, df in splits.items():
            mm_path, n = mm_info[sp]
            chunks = [(mm_path, n, lo, min(lo + 500, n)) for lo in range(0, n, 500)]
            with ProcessPoolExecutor(24) as ex:
                facts = [f for part in ex.map(facts_chunk, chunks) for f in part]
            pd.concat([df, pd.DataFrame(facts)], axis=1).to_parquet(out / f"sen12ms_{sp}.parquet", index=False)
            print(f"{sp}: {n} rows -> {mm_path}")
            if sp == "train":
                mm = np.memmap(mm_path, dtype=np.float16, mode="r", shape=(n, 15, H, W))
                idx = np.sort(np.random.default_rng(0).choice(n, min(3000, n), replace=False))
                x = mm[idx, :, ::4, ::4].astype(np.float64)
                assert np.abs(x).sum((0, 2, 3)).min() > 0, "a band is all zeros: incomplete fill"
                stats = {"bands": BANDS, "mean": x.mean((0, 2, 3)).tolist(), "std": x.std((0, 2, 3)).tolist()}
                (out / "band_stats.json").write_text(json.dumps(stats, indent=1))
                print("band stats:", json.dumps(stats))


if __name__ == "__main__":
    main()
