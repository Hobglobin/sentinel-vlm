"""Array access, normalisation, and the conversation dataset."""
from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

H = W = 256


def open_array(path) -> np.memmap:
    path = Path(path)
    n = path.stat().st_size // (15 * H * W * 2)
    return np.memmap(path, dtype=np.float16, mode="r", shape=(n, 15, H, W))


@lru_cache(maxsize=4)
def _stats(proc: str, device: str):
    s = json.loads((Path(proc) / "band_stats.json").read_text())
    m = torch.tensor(s["mean"], device=device).view(1, -1, 1, 1)
    sd = torch.tensor(s["std"], device=device).view(1, -1, 1, 1).clamp_min(1e-4)
    return m, sd


def standardize_resize(x: torch.Tensor, proc: str, size: int = 224) -> torch.Tensor:
    """(B,15,256,256) clipped values -> standardised (B,15,size,size) float32."""
    m, sd = _stats(str(proc), str(x.device))
    x = (x.float() - m) / sd
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)


class ConvDataset(torch.utils.data.Dataset):
    """Conversations (JSONL) joined with cached DOFA tokens (N,49,768)."""

    def __init__(self, text_jsonl, feats_npy, fmt, kinds=("caption", "qa"), tsplit="train",
                 subset_frac=1.0, seed=0):
        self.feats = np.load(feats_npy, mmap_mode="r")
        recs = [json.loads(l) for l in open(text_jsonl)]
        recs = [r for r in recs if r["kind"] in kinds and r["tsplit"] == tsplit]
        if subset_frac < 1.0:  # subset by patch, not by record
            rows = sorted({r["row"] for r in recs})
            keep = set(random.Random(seed).sample(rows, int(len(rows) * subset_frac)))
            recs = [r for r in recs if r["row"] in keep]
        self.recs, self.fmt = recs, fmt
        self.lengths = [None] * len(recs)

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        ids, lab, img = self.fmt.sample(r["turns"])
        return ids, lab, img, torch.from_numpy(np.asarray(self.feats[r["row"]], dtype=np.float32))

    def collate(self, items):
        feats = torch.stack([it[3] for it in items])
        return self.fmt.collate([it[:3] for it in items], feats)


def length_grouped_batches(ds: ConvDataset, batch_size: int, seed: int, mega: int = 50):
    """Shuffle, then sort within mega-batches by approx length to minimise padding."""
    rng = random.Random(seed)
    idx = list(range(len(ds)))
    rng.shuffle(idx)
    approx = lambda i: sum(len(q) + len(a) for q, a in ds.recs[i]["turns"])
    out = []
    for s in range(0, len(idx), batch_size * mega):
        chunk = sorted(idx[s:s + batch_size * mega], key=approx)
        out += [chunk[k:k + batch_size] for k in range(0, len(chunk), batch_size)]
    rng.shuffle(out)
    return out
