"""Step 8: run frozen DOFA ViT-B once, save 2x2-merged patch tokens (N, 49, 768) fp16.

Input pipeline (shared with Stage 3 via eo_vlm.data.standardize_resize):
  memmap (15,256,256) -> per-band standardise (band_stats.json) -> bilinear 224 -> DOFA
  196 patch tokens (14x14) -> 2x2 average merge -> 49 x 768.

  python scripts/06_cache_dofa.py --check            # shapes, wavelength convention, sanity
  python scripts/06_cache_dofa.py --arrays sen12ms_train sen12ms_ival dfc_val dfc_test
"""
from __future__ import annotations

import argparse
import inspect
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eo_vlm.common import BANDS, WAVELENGTHS_UM  # noqa: E402
from eo_vlm.data import open_array, standardize_resize  # noqa: E402
from eo_vlm.dofa import dofa_tokens, load_dofa  # noqa: E402


def check(model):
    import torchgeo.models.dofa as m
    src = inspect.getsource(m)
    print("torchgeo DOFA source mentions of SAR / Sentinel-1 / wavelength scaling:")
    for ln in src.splitlines():
        if any(k in ln.lower() for k in ("sentinel-1", "sar", "* 1000", "wavelength")):
            print("   ", ln.strip()[:120])
    x = torch.randn(2, 15, 224, 224, device="cuda")
    t = dofa_tokens(model, x, WAVELENGTHS_UM)
    print("tokens:", tuple(t.shape), "bands:", BANDS, "wavelengths:", WAVELENGTHS_UM)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/proc")
    ap.add_argument("--arrays", nargs="*", default=["sen12ms_train", "sen12ms_ival", "dfc_val", "dfc_test"])
    ap.add_argument("--bands", default="all", choices=["all", "s2"], help="s2 = S2-only ablation")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    model = load_dofa().cuda().eval()
    if a.check:
        return check(model)
    keep = list(range(15)) if a.bands == "all" else list(range(2, 15))
    wl = [WAVELENGTHS_UM[i] for i in keep]
    for name in a.arrays:
        mm = open_array(Path(a.proc) / f"{name}.f16")
        n = mm.shape[0]
        suffix = "" if a.bands == "all" else "_s2only"
        out = np.lib.format.open_memmap(Path(a.proc) / f"dofa_{name}{suffix}.npy", mode="w+",
                                        dtype=np.float16, shape=(n, 49, 768))
        t0 = time.time()
        for lo in range(0, n, a.batch):
            x = torch.from_numpy(np.ascontiguousarray(mm[lo:lo + a.batch])).cuda(non_blocking=True)
            x = standardize_resize(x, a.proc)[:, keep]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tok = dofa_tokens(model, x, wl)                      # (B,196,768)
            B = tok.shape[0]
            g = tok.float().transpose(1, 2).reshape(B, 768, 14, 14)
            merged = F.avg_pool2d(g, 2).flatten(2).transpose(1, 2)   # (B,49,768)
            out[lo:lo + B] = merged.half().cpu().numpy()
        out.flush()
        print(f"{name}{suffix}: {n} in {time.time() - t0:.0f}s, "
              f"token std {float(np.asarray(out[:256]).astype(np.float32).std()):.3f}")


if __name__ == "__main__":
    main()
