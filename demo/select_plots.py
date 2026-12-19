"""Pick demo plots from public reference data (no model involved).

Candidates are 2.56 km windows on a regular grid inside two commodity regions. For each:
  - forest share in 2020 from ESA WorldCover 2020 (tree cover class 10), read at the 80 m overview
  - forest-loss share 2021-2024 from Hansen/UMD Global Forest Change v1.12 (lossyear 21..24, 30 m)
Plots are drawn from three groups: recent loss, stable forest, and non-forest (farmland/mosaic).
Writes demo/plots.json.
"""
from __future__ import annotations

import json
import sys
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

HERE = Path(__file__).resolve().parent
WC = "/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v100/2020/map/ESA_WorldCover_10m_2020_v100_{}_Map.tif"
HALF_M = 1280.0  # half window, metres

REGIONS = {
    "west_africa": {"name": "Cote d'Ivoire / Ghana cocoa belt", "box": (-7.5, 5.4, -2.2, 7.6),
                    "hansen": ["10N_010W"], "n": {"loss": 6, "forest": 5, "nonforest": 4, "regrowth": 6}},
    "sumatra": {"name": "Riau / Jambi, Sumatra", "box": (100.8, -1.8, 103.5, 1.8),
                "hansen": ["10N_100E", "00N_100E"], "n": {"loss": 6, "forest": 5, "nonforest": 4, "regrowth": 6}},
}


def wc_tile(lat, lon):
    la, lo = math.floor(lat / 3) * 3, math.floor(lon / 3) * 3
    return f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}"


def window_stats(lat, lon, hansen_paths):
    dlat = HALF_M / 111320.0
    dlon = HALF_M / (111320.0 * math.cos(math.radians(lat)))
    b = (lon - dlon, lat - dlat, lon + dlon, lat + dlat)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(WC.format(wc_tile(lat, lon))) as ds:
            w = from_bounds(*b, ds.transform)
            wc = ds.read(1, window=w, out_shape=(32, 32), resampling=Resampling.nearest)
    loss = None
    for p in hansen_paths:
        with rasterio.open(p) as ds:
            l, bt, r, t = ds.bounds
            if l <= b[0] and b[2] <= r and bt <= b[1] and b[3] <= t:
                loss = ds.read(1, window=from_bounds(*b, ds.transform))
    if loss is None or wc.size == 0:
        return None
    valid = wc > 0
    if valid.mean() < 0.98 or (wc == 80).mean() > 0.05:  # skip coasts and big water bodies
        return None
    return {"forest2020": float((wc == 10).mean()), "loss_21_24": float(((loss >= 21) & (loss <= 24)).mean()),
            "loss_any_before_2021": float(((loss >= 1) & (loss <= 20)).mean()),
            "loss_18_20": float(((loss >= 18) & (loss <= 20)).mean())}


def main():
    regrowth_only = "--add-regrowth" in sys.argv
    rng = np.random.default_rng(11 if regrowth_only else 7)
    plots = json.loads((HERE / "plots.json").read_text()) if regrowth_only else []
    for key, R in REGIONS.items():
        lo0, la0, lo1, la1 = R["box"]
        hp = [str(HERE / "ref" / f"lossyear_{t}.tif") for t in R["hansen"]]
        pts = [(float(la), float(lo)) for la in np.arange(la0, la1, 0.08) for lo in np.arange(lo0, lo1, 0.08)]
        def one(p):
            try:
                s = window_stats(p[0], p[1], hp)
            except Exception:
                return None
            return {"lat": round(p[0], 5), "lon": round(p[1], 5), **s} if s else None
        with ThreadPoolExecutor(24) as ex:
            cands = [c for c in ex.map(one, pts) if c]
        print(f"{key}: {len(cands)} candidates")
        groups = {
            # cleared just before the cut-off (2018-20), still open in 2020, not cleared again: regrowth candidates
            "regrowth": [c for c in cands if c["loss_18_20"] >= 0.15 and c["forest2020"] <= 0.6 and c["loss_21_24"] <= 0.02],
        } if regrowth_only else {
            "loss": [c for c in cands if c["loss_21_24"] >= 0.10 and c["forest2020"] >= 0.35],
            "forest": [c for c in cands if c["loss_21_24"] <= 0.01 and c["forest2020"] >= 0.75],
            "nonforest": [c for c in cands if c["forest2020"] <= 0.15 and c["loss_21_24"] <= 0.01],
        }
        for g, lst in groups.items():
            print(f"  {g}: {len(lst)} eligible")
            if g in ("loss", "regrowth"):
                lst = sorted(lst, key=lambda c: -c["loss_21_24" if g == "loss" else "loss_18_20"])[: R["n"][g] * 4]
            pick = rng.choice(len(lst), size=min(R["n"][g], len(lst)), replace=False)
            for i in pick:
                plots.append({"id": f"{key[:2]}-{g[:2]}-{len(plots):02d}", "region": key, "region_name": R["name"],
                              "group": g, **lst[i]})
    (HERE / "plots.json").write_text(json.dumps(plots, indent=1))
    print(f"wrote {len(plots)} plots")


if __name__ == "__main__":
    main()
