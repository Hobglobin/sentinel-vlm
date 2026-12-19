"""Step 1-2: index every SEN12MS patch by its DFC2020 class composition.

Reads the *_lc.tar.gz archives directly (no extraction), maps IGBP -> DFC2020
with the official table, and writes data/meta/sen12ms_index.parquet with one
row per patch: season, scene, patch id, region key and 10 class fractions.
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eo_vlm.common import DFC_CLASSES, IGBP_TO_DFC, SEASONS, class_fractions  # noqa: E402

NAME_RE = re.compile(r"(ROIs\d{4}_[a-z]+)_lc_(\d+)_p(\d+)\.tif$")


def index_archive(path: str) -> list[dict]:
    rows = []
    with tarfile.open(path, "r|gz") as tf:
        for m in tf:
            mm = NAME_RE.search(m.name)
            if not m.isfile() or not mm:
                continue
            season_dir, scene, patch = mm.group(1), int(mm.group(2)), int(mm.group(3))
            lc = tifffile.imread(io.BytesIO(tf.extractfile(m).read()))  # (H,W,4), band 0 = IGBP
            igbp = lc[..., 0] if lc.ndim == 3 and lc.shape[-1] == 4 else lc[0]
            frac = class_fractions(IGBP_TO_DFC[np.clip(igbp, 0, 17).astype(np.int64)])
            rows.append({
                "season_dir": season_dir, "season": SEASONS[season_dir][0],
                "scene": scene, "patch": patch, "region": f"{season_dir}_{scene}",
                **{f"f_{i}": float(v) for i, v in enumerate(frac)},
            })
    print(f"{path}: {len(rows)} patches", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/sen12ms")
    ap.add_argument("--out", default="data/meta/sen12ms_index.parquet")
    a = ap.parse_args()
    tars = sorted(str(p) for p in Path(a.raw).glob("*_lc.tar.gz"))
    assert len(tars) == 4, tars
    with ProcessPoolExecutor(4) as ex:
        rows = [r for part in ex.map(index_archive, tars) for r in part]
    df = pd.DataFrame(rows)
    fr = df[[f"f_{i}" for i in range(10)]].to_numpy()
    df["dominant"] = fr.argmax(1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"{len(df)} patches, {df.region.nunique()} regions")
    print(pd.Series(fr.argmax(1)).map(dict(enumerate(DFC_CLASSES))).value_counts())


if __name__ == "__main__":
    main()
