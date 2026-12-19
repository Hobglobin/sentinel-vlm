"""Relabel every SEN12MS patch with ESA WorldCover 2021 v200 (10 m) instead of MODIS 500 m.

Why: with 500 m labels, Shrubland/Barren appear only as whole-patch blobs (median share
when present 85% / 100%), while on DFC2020 they are small fractions (10% / 15%); the model
learned "shrubland = entire patch". WorldCover resolves them at 10 m.

How: patch georeferencing (UTM, 10 m, 256x256) is read from the SEN12MS lc archives. Per
region (season x scene) one WorldCover window covering all its patches is read from the
public COGs on AWS (HTTP range requests, no full-tile download), mosaicked across tile
borders on WorldCover's global 1/12000-degree grid, and reprojected onto each patch grid
(nearest neighbour). Tiles absent from the bucket are open ocean -> water.

WorldCover -> DFC2020 (1..10):
  10 tree->1 Forest, 20 shrub->2 Shrubland, 30 grass->4 Grassland, 40 crop->6 Cropland,
  50 built->7 Built-up, 60 bare/sparse->9 Barren, 70 snow->8 Snow/Ice, 80 water->10 Water,
  90 herbaceous wetland->5 Wetland, 95 mangroves->5 Wetland, 100 moss/lichen->4 Grassland.
  (No savanna class exists in WorldCover; DFC2020 has none either.)

Caveat: WorldCover is 2021, SEN12MS imagery 2016-17; real land-cover change becomes label noise.

Output: data/meta/sen12ms_index_wc.parquet (same schema as sen12ms_index.parquet, plus
wc_valid share and the MODIS fractions as m_0..m_9 for comparison).
"""
from __future__ import annotations

import argparse
import io
import math
import os
import re
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eo_vlm.common import DFC_CLASSES, SEASONS, class_fractions  # noqa: E402

URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{t}_Map.tif"
RES = 1.0 / 12000.0  # WorldCover pixel size in degrees
WC_TO_DFC = np.zeros(256, dtype=np.uint8)
for wc, dfc in {10: 1, 20: 2, 30: 4, 40: 6, 50: 7, 60: 9, 70: 8, 80: 10, 90: 5, 95: 5, 100: 4}.items():
    WC_TO_DFC[wc] = dfc
NAME_RE = re.compile(r"(ROIs\d{4}_[a-z]+)_lc_(\d+)_p(\d+)\.tif$")
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2", GDAL_CACHEMAX="512",
                VSI_CACHE="TRUE", GDAL_HTTP_MULTIPLEX="YES")


def georef_from_tar(path: str) -> list[dict]:
    import rasterio
    from rasterio.io import MemoryFile
    rows = []
    with tarfile.open(path, "r|gz") as tf:
        for m in tf:
            mm = NAME_RE.search(m.name)
            if not m.isfile() or not mm:
                continue
            with MemoryFile(tf.extractfile(m).read()) as mf, mf.open() as ds:
                assert ds.width == 256 and ds.height == 256 and abs(ds.res[0] - 10) < 1e-6
                rows.append({"season_dir": mm.group(1), "scene": int(mm.group(2)), "patch": int(mm.group(3)),
                             "epsg": ds.crs.to_epsg(), "left": ds.bounds.left, "top": ds.bounds.top})
    print(f"{Path(path).name}: {len(rows)} georefs", flush=True)
    return rows


def tile_name(lat0: int, lon0: int) -> str:
    return f"{'N' if lat0 >= 0 else 'S'}{abs(lat0):02d}{'E' if lon0 >= 0 else 'W'}{abs(lon0):03d}"


def read_region(lon_min, lat_min, lon_max, lat_max):
    """Mosaic of WorldCover codes over a lon/lat box, on the global WorldCover grid."""
    import rasterio
    from rasterio.windows import Window
    c0, c1 = math.floor((lon_min + 180) / RES), math.ceil((lon_max + 180) / RES)
    r0, r1 = math.floor((90 - lat_max) / RES), math.ceil((90 - lat_min) / RES)
    out = np.full((r1 - r0, c1 - c0), 80, dtype=np.uint8)  # default: ocean water (missing tiles)
    missing = []
    for lat0 in range(math.floor(lat_min / 3) * 3, math.floor(lat_max / 3) * 3 + 1, 3):
        for lon0 in range(math.floor(lon_min / 3) * 3, math.floor(lon_max / 3) * 3 + 1, 3):
            tc0, tr0 = round((lon0 + 180) / RES), round((90 - (lat0 + 3)) / RES)  # tile UL in global px
            a0, a1 = max(c0, tc0), min(c1, tc0 + 36000)
            b0, b1 = max(r0, tr0), min(r1, tr0 + 36000)
            if a0 >= a1 or b0 >= b1:
                continue
            try:
                with rasterio.open(URL.format(t=tile_name(lat0, lon0))) as ds:
                    assert ds.width == 36000 and abs(ds.res[0] - RES) < 1e-12
                    out[b0 - r0:b1 - r0, a0 - c0:a1 - c0] = ds.read(1, window=Window(a0 - tc0, b0 - tr0, a1 - a0, b1 - b0))
            except rasterio.errors.RasterioIOError as e:
                if "404" in str(e) or "does not exist" in str(e) or "No such file" in str(e):
                    missing.append(tile_name(lat0, lon0))
                else:
                    raise
    from rasterio.transform import from_origin
    return out, from_origin(c0 * RES - 180, 90 - r0 * RES, RES, RES), missing


def label_region(args):
    region, df = args
    from pyproj import Transformer
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject
    epsgs = df.epsg.unique()
    corners = []
    for e in epsgs:
        tr = Transformer.from_crs(int(e), 4326, always_xy=True)
        sub = df[df.epsg == e]
        xs = np.concatenate([sub.left, sub.left + 2560, sub.left, sub.left + 2560])
        ys = np.concatenate([sub.top, sub.top, sub.top - 2560, sub.top - 2560])
        lon, lat = tr.transform(xs, ys)
        corners.append((np.min(lon), np.min(lat), np.max(lon), np.max(lat)))
    c = np.array(corners)
    pad = 0.01
    src, src_tf, missing = read_region(c[:, 0].min() - pad, c[:, 1].min() - pad, c[:, 2].max() + pad, c[:, 3].max() + pad)
    rows = []
    dst = np.zeros((256, 256), dtype=np.uint8)
    for r in df.itertuples():
        dst[:] = 0
        reproject(src, dst, src_transform=src_tf, src_crs="EPSG:4326",
                  dst_transform=from_origin(r.left, r.top, 10, 10), dst_crs=f"EPSG:{r.epsg}",
                  resampling=Resampling.nearest, src_nodata=None, dst_nodata=0)
        lab = WC_TO_DFC[dst]
        rows.append({"season_dir": r.season_dir, "scene": r.scene, "patch": r.patch,
                     "wc_valid": float((lab > 0).mean()),
                     **{f"f_{i}": float(v) for i, v in enumerate(class_fractions(lab))}})
    print(f"{region}: {len(df)} patches, src {src.shape}, missing tiles {missing}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/sen12ms")
    ap.add_argument("--modis-index", default="data/meta/sen12ms_index.parquet")
    ap.add_argument("--out", default="data/meta/sen12ms_index_wc.parquet")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit-regions", type=int, default=0, help="debug: only first N regions")
    a = ap.parse_args()
    for k, v in GDAL_ENV.items():
        os.environ.setdefault(k, v)

    geo_cache = Path(a.out).with_name("sen12ms_georef.parquet")
    if geo_cache.exists():
        geo = pd.read_parquet(geo_cache)
    else:
        tars = sorted(str(p) for p in Path(a.raw).glob("*_lc.tar.gz"))
        with ProcessPoolExecutor(4) as ex:
            geo = pd.DataFrame([r for part in ex.map(georef_from_tar, tars) for r in part])
        geo.to_parquet(geo_cache, index=False)
    geo["region"] = geo.season_dir + "_" + geo.scene.astype(str)
    groups = list(geo.groupby("region"))
    if a.limit_regions:
        groups = groups[: a.limit_regions]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for part in ex.map(label_region, groups) for r in part]
    wc = pd.DataFrame(rows)

    modis = pd.read_parquet(a.modis_index)
    mcols = {f"f_{i}": f"m_{i}" for i in range(10)}
    df = modis[["season_dir", "season", "scene", "patch", "region"] + list(mcols)].rename(columns=mcols)
    df = df.merge(wc, on=["season_dir", "scene", "patch"], how="inner")
    F = df[[f"f_{i}" for i in range(10)]].to_numpy()
    df["dominant"] = F.argmax(1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)

    M = df[[f"m_{i}" for i in range(10)]].to_numpy()
    print(f"\n{len(df)} patches relabelled; mean valid share {df.wc_valid.mean():.4f}; "
          f"patches <99% valid: {(df.wc_valid < 0.99).sum()}")
    rep = pd.DataFrame({
        "present_MODIS": (M >= .05).mean(0), "present_WC": (F >= .05).mean(0),
        "dominant_MODIS": np.bincount(M.argmax(1), minlength=10) / len(df),
        "dominant_WC": np.bincount(F.argmax(1), minlength=10) / len(df),
        "share_if_present_MODIS": [np.median(M[M[:, c] >= .05, c]) if (M[:, c] >= .05).any() else np.nan for c in range(10)],
        "share_if_present_WC": [np.median(F[F[:, c] >= .05, c]) if (F[:, c] >= .05).any() else np.nan for c in range(10)],
    }, index=DFC_CLASSES)
    print(rep.round(3).to_string())
    print("patch-level dominant agreement MODIS vs WC:", round(float((M.argmax(1) == F.argmax(1)).mean()), 3))


if __name__ == "__main__":
    main()
