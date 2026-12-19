"""Fetch Sentinel-1/2 patches for the demo plots, in the same format as the SEN12MS training arrays.

For each plot and each period (before = around the EUDR cut-off of 31 Dec 2020, after = 2025):
  - Sentinel-2 Level-1C, all 13 bands: scenes found through the Earth Search STAC API and read from
    Google's public Sentinel-2 bucket. The 3 least cloudy scenes over the plot are cloud-masked and
    median-composited. Products from processing baseline 04.00 onwards carry a -1000 radiometric
    offset, which is removed so values match the 2016-17 SEN12MS imagery.
  - Sentinel-1 VV and VH: radiometrically terrain-corrected backscatter from Microsoft Planetary
    Computer, converted to dB and median-composited over up to 4 scenes.
  - Reference: ESA WorldCover 2020 class fractions and Hansen/UMD forest loss 2021-2024 on the same grid.
Output: demo/patches/<plot>_<period>.npy (15,256,256) float16 and demo/patches/<plot>.json.
"""
from __future__ import annotations

import json
import math
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.windows import from_bounds

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eo_vlm.common import class_fractions, clip_s1  # noqa: E402

OUT = HERE / "patches"
S2_BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"]
GCS = "https://storage.googleapis.com/gcp-public-data-sentinel-2"
ES = "https://earth-search.aws.element84.com/v1/search"
PC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
WC_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v100/2020/map/ESA_WorldCover_10m_2020_v100_{}_Map.tif"
WC_TO_DFC = {10: 1, 20: 2, 30: 4, 40: 6, 50: 7, 60: 9, 70: 8, 80: 10, 90: 5, 95: 5, 100: 4}
PERIODS = {
    "west_africa": {"before": ("2020-10-15", "2021-03-15"), "after": ("2024-10-15", "2025-03-15")},
    "sumatra": {"before": ("2020-05-01", "2020-10-31"), "after": ("2025-05-01", "2025-10-31")},
}
ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".jp2,.tif,.TIF,.tiff",
           GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2", VSI_CACHE="TRUE", AWS_NO_SIGN_REQUEST="YES")
N = 256
_pc_token = None


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=60))


def get_json(url):
    return json.load(urllib.request.urlopen(url, timeout=60))


def pc_token():
    global _pc_token
    if _pc_token is None:
        _pc_token = get_json("https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc")["token"]
    return _pc_token


def grid_for(lat, lon, crs):
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    x0, y1 = round((x - N * 5) / 10) * 10, round((y + N * 5) / 10) * 10
    return from_origin(x0, y1, 10, 10), (x0, y1 - N * 10, x0 + N * 10, y1)


def s2_granule_dir(item):
    code = item["properties"].get("grid:code", "").replace("MGRS-", "") or item["id"].split("_")[1]
    zone, band, sq = code[:-3], code[-3], code[-2:]
    pre = f"tiles/{int(zone)}/{band}/{sq}/{item['properties']['s2:product_uri']}/GRANULE/"
    q = urllib.parse.quote(pre, safe="")
    d = get_json(f"https://storage.googleapis.com/storage/v1/b/gcp-public-data-sentinel-2/o?prefix={q}&delimiter=/")
    if not d.get("prefixes"):
        return None
    g = d["prefixes"][0]
    q2 = urllib.parse.quote(g + "IMG_DATA/", safe="")
    files = get_json(f"https://storage.googleapis.com/storage/v1/b/gcp-public-data-sentinel-2/o?prefix={q2}")
    names = {n.split("_")[-1][:-4]: n for n in (o["name"] for o in files.get("items", [])) if n.endswith(".jp2")}
    return {b: f"/vsicurl/{GCS}/{names[b]}" for b in S2_BANDS if b in names}


def read_band(path, bounds, offset):
    with rasterio.open(path) as ds:
        a = ds.read(1, window=from_bounds(*bounds, ds.transform), out_shape=(N, N),
                    resampling=Resampling.bilinear, boundless=False).astype(np.float32)
    nod = a == 0
    a = (a - offset) / 10000.0
    a[nod] = np.nan
    return a


SCL_CLEAR = {4, 5, 6, 11}   # vegetation, bare, water, snow; excludes cloud, shadow, dark area, cirrus, unclassified


def grow(mask, r):
    """Binary dilation by r pixels (square), numpy only."""
    out = mask.copy()
    p = np.pad(mask, r)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out |= p[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
    return out


def search(collection, lat, lon, t0, t1):
    body = {"collections": [collection], "intersects": {"type": "Point", "coordinates": [lon, lat]},
            "datetime": f"{t0}T00:00:00Z/{t1}T23:59:59Z", "limit": 200}
    return post(ES, body)["features"]


def https(href):
    if href.startswith("s3://"):
        bucket, key = href[5:].split("/", 1)
        return f"/vsicurl/https://{bucket}.s3.us-west-2.amazonaws.com/{key}"
    return href


def read_window(href, bounds, resampling=Resampling.nearest):
    with rasterio.open(https(href)) as ds:
        return ds.read(1, window=from_bounds(*bounds, ds.transform), out_shape=(N, N), resampling=resampling)


def fetch_s2(lat, lon, t0, t1, tile=None):
    """Rank scenes with the matching Level-2A scene classification (clear share, then aerosol), then
    composite the Level-1C bands of the best ones with that mask."""
    l2a = [i for i in search("sentinel-2-l2a", lat, lon, t0, t1) if i["properties"].get("eo:cloud_cover", 100) < 90
           and i["assets"]["scl"]["href"].startswith("https://")]  # skip requester-pays entries
    l1c = {}
    for it in search("sentinel-2-l1c", lat, lon, t0, t1):
        key = (it["properties"].get("grid:code"), it["properties"]["datetime"][:10])
        if key not in l1c or it["properties"]["s2:product_uri"] > l1c[key]["properties"]["s2:product_uri"]:
            l1c[key] = it
    tiles = {}
    for it in l2a:
        tiles.setdefault(it["properties"]["grid:code"], []).append(it)
    order = sorted(tiles, key=lambda t: (t != tile, -len(tiles[t])))
    for code in order:
        with rasterio.open(https(tiles[code][0]["assets"]["scl"]["href"])) as ds:
            crs = ds.crs
            tr, bounds = grid_for(lat, lon, crs)
            l, b, r, t = ds.bounds
        if not (l <= bounds[0] and bounds[2] <= r and b <= bounds[1] and bounds[3] <= t):
            continue
        seen, cands = set(), []
        for it in sorted(tiles[code], key=lambda i: i["properties"]["eo:cloud_cover"]):
            day = it["properties"]["datetime"][:10]
            if day in seen or (code, day) not in l1c:
                continue
            seen.add(day)
            scl = read_window(it["assets"]["scl"]["href"], bounds)
            clear = ~grow(~np.isin(scl, list(SCL_CLEAR)), 4)  # grow cloud/shadow mask by ~40 m
            if clear.mean() < 0.3:
                continue
            aot = read_window(it["assets"]["aot"]["href"], bounds).astype(np.float32)
            haze = float(aot[clear].mean()) / 1000.0 if clear.any() else 9.0
            cands.append((float(clear.mean()), haze, day, clear))
            if len(cands) >= 12:
                break
        if cands:
            break
    else:
        raise RuntimeError("no usable Sentinel-2 scene covers this plot")
    # mostly clear, least hazy first
    cands.sort(key=lambda c: (c[0] < 0.9, c[1] - 0.5 * c[0]))
    use = cands[:6]
    stack = []
    for frac, haze, day, clear in use:
        it = l1c[(code, day)]
        files = s2_granule_dir(it)
        if not files or len(files) < 13:
            continue
        m = re.search(r"_N(\d{4})_", it["properties"]["s2:product_uri"])
        offset = 1000.0 if m and int(m.group(1)) >= 400 else 0.0
        raw = np.stack([read_band(files[bd], bounds, offset) for bd in S2_BANDS])
        bands = raw.copy()
        bands[:, ~clear] = np.nan
        stack.append((bands, it["properties"]["s2:product_uri"], day, frac, haze, raw))
    if not stack:
        raise RuntimeError("Level-1C bands missing for the chosen scenes")
    arr = np.stack([s[0] for s in stack])               # (k,13,N,N), NaN where not clear
    # per pixel, rank the clear observations by blue reflectance and keep the one a third of the way up:
    # below the median to suppress haze and thin cloud, above the minimum to avoid missed shadows
    blue = np.where(np.isnan(arr[:, 1]), np.inf, arr[:, 1])
    order = np.argsort(blue, 0)
    nvalid = np.isfinite(blue).sum(0)
    rank = np.clip((nvalid - 1) // 3, 0, None)
    pick = np.take_along_axis(order, rank[None], 0)[0]
    comp = np.take_along_axis(arr, pick[None, None], 0)[0]
    still = nvalid == 0
    if still.any():  # not clear in any scene: use the clearest scene's values
        best = int(np.argmax([s[3] for s in stack]))
        comp[:, still] = np.nan_to_num(stack[best][5][:, still], nan=0.0)
    comp = np.clip(np.nan_to_num(comp, nan=0.0), 0, 1)
    meta = {"tile": code, "scenes": [s[1] for s in stack], "dates": [s[2] for s in stack],
            "clear_fraction_each": [round(s[3], 3) for s in stack], "aot_each": [round(s[4], 3) for s in stack],
            "cloud_fraction_composite": round(float(still.mean()), 3)}
    return comp, crs, tr, bounds, meta


def fetch_s1(lat, lon, t0, t1, crs, tr):
    items = post(PC, {"collections": ["sentinel-1-rtc"], "intersects": {"type": "Point", "coordinates": [lon, lat]},
                      "datetime": f"{t0}T00:00:00Z/{t1}T23:59:59Z", "limit": 100})["features"]
    if not items:
        return None, {"scenes": []}
    states = [i["properties"].get("sat:orbit_state") for i in items]
    major = max(set(states), key=states.count)
    items = [i for i in items if i["properties"].get("sat:orbit_state") == major]
    items = items[:: max(1, len(items) // 4)][:4]
    tok = pc_token()
    out = []
    for it in items:
        pol = []
        for p in ("vv", "vh"):
            with rasterio.open(f"/vsicurl/{it['assets'][p]['href']}?{tok}") as src:
                with WarpedVRT(src, crs=crs, transform=tr, width=N, height=N, resampling=Resampling.bilinear) as v:
                    a = v.read(1).astype(np.float32)
            a[~np.isfinite(a) | (a <= 0)] = np.nan
            pol.append(10 * np.log10(a))
        out.append(np.stack(pol))
    # Planetary Computer gives terrain-flattened gamma0; SEN12MS used sigma0 (GEE). sigma0 ~ gamma0 * cos(theta);
    # at a typical IW incidence angle of ~38 degrees that is about -1.1 dB.
    s1 = np.nanmedian(np.stack(out), axis=0) - 1.1
    return s1, {"scenes": [i["id"] for i in items], "orbit_state": major,
                "dates": [i["properties"]["datetime"][:10] for i in items]}


def reference(lat, lon, crs, tr, region):
    wc = np.zeros((N, N), np.uint8)
    names = set()
    for dla in (-0.02, 0.02):
        for dlo in (-0.02, 0.02):
            la, lo = math.floor((lat + dla) / 3) * 3, math.floor((lon + dlo) / 3) * 3
            names.add(f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}")
    for tile in sorted(names):
        with rasterio.open("/vsicurl/" + WC_URL.format(tile)) as src:
            with WarpedVRT(src, crs=crs, transform=tr, width=N, height=N, resampling=Resampling.nearest) as v:
                a = v.read(1)
        wc = np.where(wc == 0, a, wc)
    lab = np.vectorize(lambda c: WC_TO_DFC.get(int(c), 0))(wc)
    hp = {"west_africa": ["10N_010W"], "sumatra": ["10N_100E", "00N_100E"]}[region]
    loss = np.zeros((N, N), np.uint8)
    for t in hp:
        with rasterio.open(HERE / "ref" / f"lossyear_{t}.tif") as src:
            with WarpedVRT(src, crs=crs, transform=tr, width=N, height=N, resampling=Resampling.nearest) as v:
                a = v.read(1)
        loss = np.maximum(loss, a)
    return lab.astype(np.uint8), loss


def one(plot):
    pid = plot["id"]
    if (OUT / f"{pid}.json").exists():
        return pid, "cached"
    with rasterio.Env(**ENV):
        rec = dict(plot)
        crs = tr = None
        for period, (t0, t1) in PERIODS[plot["region"]].items():
            s2, c, t, bounds, m2 = fetch_s2(plot["lat"], plot["lon"], t0, t1, tile=rec.get("tile"))
            rec["tile"] = m2["tile"]
            if crs is None:
                crs, tr = c, t
            elif c != crs or t != tr:  # keep both dates on one grid
                raise RuntimeError("periods landed on different tiles")
            s1, m1 = fetch_s1(plot["lat"], plot["lon"], t0, t1, crs, tr)
            if s1 is None:
                raise RuntimeError(f"no Sentinel-1 for {period}")
            x = np.concatenate([clip_s1(s1), s2]).astype(np.float16)
            np.save(OUT / f"{pid}_{period}.npy", x)
            rec[period] = {"s2": m2, "s1": m1, "window": [t0, t1]}
        lab, loss = reference(plot["lat"], plot["lon"], crs, tr, plot["region"])
        np.save(OUT / f"{pid}_ref.npy", np.stack([lab, loss]))
        rec["crs"], rec["bounds_utm"] = str(crs), list(bounds)
        rec["wc2020_fractions"] = [round(float(v), 4) for v in class_fractions(lab)]
        rec["hansen_loss_2021_2024"] = round(float(((loss >= 21) & (loss <= 24)).mean()), 4)
        (OUT / f"{pid}.json").write_text(json.dumps(rec, indent=1))
    return pid, "ok"


def main():
    OUT.mkdir(exist_ok=True)
    plots = json.loads((HERE / "plots.json").read_text())
    if len(sys.argv) > 1:
        plots = [p for p in plots if p["id"] in sys.argv[1:]]

    def safe(p):
        try:
            return one(p)
        except Exception as e:
            return p["id"], f"FAILED {type(e).__name__}: {str(e)[:200]}"
    with ThreadPoolExecutor(10) as ex:
        for pid, status in ex.map(safe, plots):
            print(pid, status, flush=True)


if __name__ == "__main__":
    main()
