"""Shared constants: classes, label mappings, band metadata, normalisation."""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- classes
# DFC2020 10-class scheme (1-based in the original rasters; 0-based here).
DFC_CLASSES = [
    "Forest", "Shrubland", "Savanna", "Grassland", "Wetland",
    "Cropland", "Built-up", "Snow and ice", "Barren land", "Water",
]
N_CLASSES = len(DFC_CLASSES)
# Phrases used inside running text (lower-case, natural).
DFC_PHRASES = [
    "forest", "shrubland", "savanna", "grassland", "wetland",
    "cropland", "built-up area", "snow and ice", "barren land", "water",
]
# Savanna (2) and Snow/Ice (7) do not occur in the DFC2020 val/test labels;
# evaluation follows common practice and scores the remaining 8 classes.
EVAL_CLASSES = [0, 1, 3, 4, 5, 6, 8, 9]

# Official simplified-IGBP mapping (SEN12MS / DFC2020 baseline repo),
# IGBP code (index, 1..17) -> DFC class (1..10); 0 = no data.
IGBP_TO_DFC = np.array([0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 6, 8, 9, 10], dtype=np.uint8)

# Patch-level targets: a class is "present" if it covers >= this share of valid pixels.
PRESENCE_THRESHOLD = 0.05

# ---------------------------------------------------------------- bands
S1_BANDS = ["VV", "VH"]
S2_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]
BANDS = S1_BANDS + S2_BANDS  # 15-channel stack order fed to DOFA
S2_IDX = {b: i for i, b in enumerate(S2_BANDS)}

# Central wavelengths in micrometres for DOFA's wavelength-conditioned patch embed.
S2_WAVELENGTHS_UM = [0.443, 0.490, 0.560, 0.665, 0.705, 0.740, 0.783, 0.842, 0.865, 0.945, 1.375, 1.610, 2.190]
# DOFA v1 weights use [3.75, 3.75] for S1 VV/VH as modality placeholders (not
# physical wavelengths); confirmed in torchgeo 0.10.1 models/dofa.py docstring.
S1_WAVELENGTHS_UM = [3.75, 3.75]
WAVELENGTHS_UM = S1_WAVELENGTHS_UM + S2_WAVELENGTHS_UM

S1_CLIP_DB = (-25.0, 0.0)
S2_SCALE = 10_000.0

SEASONS = {
    "ROIs1158_spring": ("spring", "March to May"),
    "ROIs1868_summer": ("summer", "June to August"),
    "ROIs1970_fall": ("autumn", "September to November"),
    "ROIs2017_winter": ("winter", "December to February"),
}


def clip_s1(s1_db: np.ndarray) -> np.ndarray:
    """(2,H,W) dB -> clipped dB (float32). Standardisation happens at load time."""
    return np.clip(np.nan_to_num(s1_db.astype(np.float32), nan=S1_CLIP_DB[0]), *S1_CLIP_DB)


def scale_s2(s2_dn: np.ndarray) -> np.ndarray:
    """(13,H,W) digital numbers -> reflectance clipped to [0, 1] (float32)."""
    return np.clip(s2_dn.astype(np.float32) / S2_SCALE, 0.0, 1.0)


def class_fractions(dfc_labels_1based: np.ndarray) -> np.ndarray:
    """Per-class pixel share (10,) from a 1..10 label raster; 0/255 ignored."""
    lab = dfc_labels_1based.astype(np.int64).ravel()
    lab = lab[(lab >= 1) & (lab <= N_CLASSES)]
    if lab.size == 0:
        return np.zeros(N_CLASSES, dtype=np.float32)
    counts = np.bincount(lab - 1, minlength=N_CLASSES).astype(np.float32)
    return counts / counts.sum()


def safe_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a - b) / np.clip(a + b, 1e-6, None)


def spectral_facts(s2_refl: np.ndarray, s1_db: np.ndarray) -> dict:
    """Scalar facts from preprocessed (unstandardised) bands."""
    g = lambda b: s2_refl[S2_IDX[b]]
    ndvi = safe_ratio(g("B8"), g("B4"))
    ndwi = safe_ratio(g("B3"), g("B8"))          # McFeeters NDWI
    ndbi = safe_ratio(g("B11"), g("B8"))
    vv, vh = s1_db[0], s1_db[1]
    q = lambda x: [float(v) for v in np.percentile(x, [10, 50, 90])]
    return {
        "ndvi_mean": float(ndvi.mean()), "ndvi_p10_50_90": q(ndvi),
        "ndwi_mean": float(ndwi.mean()), "water_px_share": float((ndwi > 0.2).mean()),
        "ndbi_mean": float(ndbi.mean()),
        "vv_db_mean": float(vv.mean()), "vh_db_mean": float(vh.mean()),
        "vv_vh_ratio_db": float((vv - vh).mean()),
        "cloud_proxy": float((g("B10") > 0.01).mean()),  # cirrus band; crude
    }
