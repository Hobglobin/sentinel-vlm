"""Step 6: fill templates with per-patch facts -> conversation JSONL.

Per patch: 2 caption conversations (single turn) + 1 packed QA conversation (6-8 turns).
  train split  -> only in-training template phrasings
  ival split   -> one QA conv with seen phrasings + one with held-out phrasings
Each line: {"row", "kind", "tsplit", "turns": [[q, a], ...], "tids": [...]}
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eo_vlm.common import SEASONS  # noqa: E402
from eo_vlm.templates import build_caption, build_qa, n_templates  # noqa: E402

FACT_KEYS = ["ndvi_mean", "water_px_share", "vv_db_mean"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", default="data/proc")
    ap.add_argument("--captions-per-patch", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-savanna", action="store_true", help="never ask about savanna")
    ap.add_argument("--n-pos", type=int, default=2)
    ap.add_argument("--n-neg", type=int, default=2)
    ap.add_argument("--hard-neg", action="store_true",
                    help="choose absent classes in proportion to their training presence frequency")
    a = ap.parse_args()
    tr = pd.read_parquet(Path(a.proc) / "sen12ms_train.parquet")
    freq = (tr[[f"f_{k}" for k in range(10)]].to_numpy() >= 0.05).mean(0)
    qa_kw = dict(n_pos=a.n_pos, n_neg=a.n_neg, no_ask=(2,) if a.no_savanna else (),
                 neg_weights=list(freq) if a.hard_neg else None,
                 n_turns=(6 + max(0, a.n_pos + a.n_neg - 4), 8 + max(0, a.n_pos + a.n_neg - 4)))
    print("qa settings:", qa_kw)
    print("templates:", n_templates())

    for split in ("train", "ival"):
        df = pd.read_parquet(Path(a.proc) / f"sen12ms_{split}.parquet")
        rng = random.Random(a.seed + (split == "ival"))
        out = open(Path(a.proc) / f"text_{split}.jsonl", "w")
        kinds = Counter()
        for i, r in enumerate(df.itertuples()):
            fr = [getattr(r, f"f_{k}") for k in range(10)]
            facts = {k: getattr(r, k) for k in FACT_KEYS}
            season = SEASONS[r.season_dir]
            recs = []
            for _ in range(a.captions_per_patch):
                t, tid = build_caption(rng, fr, facts, season, "train")
                recs.append(("caption", "train", t, tid))
            t, tid = build_qa(rng, fr, season, "train", **qa_kw)
            recs.append(("qa", "train", t, tid))
            if split == "ival":
                t, tid = build_qa(rng, fr, season, "heldout", **qa_kw)
                recs.append(("qa", "heldout", t, tid))
            for kind, ts, turns, tids in recs:
                out.write(json.dumps({"row": i, "kind": kind, "tsplit": ts, "turns": turns, "tids": tids}) + "\n")
                kinds[kind, ts] += 1
        out.close()
        print(split, dict(kinds))
        if split == "train":
            ex = [json.loads(l) for l, _ in zip(open(Path(a.proc) / "text_train.jsonl"), range(3))]
            print(json.dumps(ex, indent=1)[:3000])


if __name__ == "__main__":
    main()
