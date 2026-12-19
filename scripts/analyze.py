"""Post-hoc analysis of a checkpoint on DFC2020 val (+ SEN12MS internal val).

1. Saves raw P(yes) and dominant scores (analysis_val.npz) so threshold studies need no GPU.
2. Presence threshold: global sweep, plus an honest estimate via 2-fold cross-validation on
   val (threshold picked on one half, scored on the other) for global and per-class thresholds.
3. Weak-class diagnosis: dominant-class confusion rows, P(yes) distributions when present /
   absent, and the same metrics on SEN12MS internal val (coarse labels, same domain as
   training) to separate "not learnable from DOFA features" from "label/domain shift".

  python scripts/analyze.py --ckpt runs/nosav/s2/best --proc data/proc_nosav
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eo_vlm.common import DFC_CLASSES, EVAL_CLASSES, PRESENCE_THRESHOLD  # noqa: E402
from eo_vlm.evaluate import dominant_scores, metrics, presence_probs  # noqa: E402
from eo_vlm.templates import canonical_q  # noqa: E402

C = EVAL_CLASSES


def flat(m):
    return {k: round(v, 4) for k, v in m.items() if not isinstance(v, dict)}


def sweep(df, p, d, thrs):
    rows = []
    for t in thrs:
        m = metrics(df, p, d, thr=t)
        rows.append({"thr": t, "micro_f1": m["micro_f1"], "macro_f1": m["macro_f1"],
                     "exact": m["exact_match"], "halluc": m["hallucination_rate"]})
    return pd.DataFrame(rows)


def cv_threshold(df, p, d, thrs, per_class=False, seed=0, reps=20):
    """Repeated 2-fold CV on val: pick threshold(s) on one half, score micro/macro F1 on the other."""
    rng = np.random.default_rng(seed)
    y = df[[f"present_{c}" for c in C]].to_numpy().astype(bool)
    pp = p[:, C]
    out = []
    for _ in range(reps):
        idx = rng.permutation(len(df))
        halves = [idx[: len(idx) // 2], idx[len(idx) // 2:]]
        for a, b in (halves, halves[::-1]):
            if per_class:
                t = np.array([max(thrs, key=lambda th: _f1(y[a, j], pp[a, j] > th)) for j in range(len(C))])
            else:
                t = max(thrs, key=lambda th: _micro(y[a], pp[a] > th))
            yh = pp[b] > t
            out.append((_micro(y[b], yh), np.mean([_f1(y[b, j], yh[:, j]) for j in range(len(C))]),
                        (yh & ~y[b]).sum() / max((~y[b]).sum(), 1)))
    o = np.array(out)
    return {"micro_f1": float(o[:, 0].mean()), "macro_f1": float(o[:, 1].mean()), "halluc": float(o[:, 2].mean()),
            "micro_f1_sd": float(o[:, 0].std())}


def _f1(y, yh):
    tp, fp, fn = (y & yh).sum(), (~y & yh).sum(), (y & ~yh).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)


def _micro(y, yh):
    return _f1(y.ravel(), yh.ravel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--proc", required=True)
    a = ap.parse_args()
    ckpt, proc = Path(a.ckpt), Path(a.proc)

    sets = {"val": (pd.read_parquet(proc / "dfc_val.parquet"), proc / "dofa_dfc_val.npy")}
    iv = pd.read_parquet(proc / "sen12ms_ival.parquet")
    F = iv[[f"f_{i}" for i in range(10)]].to_numpy()
    iv["dominant"] = F.argmax(1)
    for i in range(10):
        iv[f"present_{i}"] = F[:, i] >= PRESENCE_THRESHOLD
    sets["ival"] = (iv, proc / "dofa_sen12ms_ival.npy")

    model = fmt = None
    scores = {}
    for name, (df, fpath) in sets.items():
        cache = ckpt / f"analysis_{name}.npz"
        if cache.exists():
            z = np.load(cache)
            scores[name] = (z["p"], z["d"])
            continue
        if model is None:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from eval_dfc import load  # noqa
            from eo_vlm.model import Formatter, SMOLVLM2
            model, tok = load(ckpt, SMOLVLM2)
            fmt = Formatter(tok)
        feats = np.load(fpath, mmap_mode="r")
        p = presence_probs(model, fmt, feats, canonical_q("presence", c="{c}"))
        d = dominant_scores(model, fmt, feats, canonical_q("dominant"))
        np.savez(cache, p=p, d=d)
        scores[name] = (p, d)

    rep = {}
    df, (p, d) = sets["val"][0], scores["val"]
    thrs = [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)]
    sw = sweep(df, p, d, thrs)
    print("== DFC val: global threshold sweep (in-sample)")
    print(sw.round(4).to_string(index=False))
    rep["sweep"] = sw.to_dict("records")
    rep["at_0.5"] = flat(metrics(df, p, d, 0.5))
    rep["cv_global"] = cv_threshold(df, p, d, thrs)
    rep["cv_per_class"] = cv_threshold(df, p, d, thrs, per_class=True)
    print("== honest (2-fold CV x20) estimates:")
    print(" thr 0.5        ", {k: rep["at_0.5"][k] for k in ("micro_f1", "macro_f1", "hallucination_rate")})
    print(" global thr  CV ", {k: round(v, 4) for k, v in rep["cv_global"].items()})
    print(" per-class   CV ", {k: round(v, 4) for k, v in rep["cv_per_class"].items()})

    print("\n== weak-class diagnosis")
    for name in ("val", "ival"):
        df, (p, d) = sets[name][0], scores[name]
        m = metrics(df, p, d, 0.5)
        gt = df["dominant"].to_numpy()
        pred = np.array(C)[d[:, C].argmax(1)]
        print(f"-- {name} ({'DFC2020 high-res labels' if name == 'val' else 'SEN12MS 500 m labels, held-out regions'})"
              f": microF1 {m['micro_f1']:.3f} AA {m['dominant_aa']:.3f}")
        print("   per-class F1:", {k: round(v, 2) for k, v in m["per_class_f1"].items()})
        rep[f"{name}_metrics"] = m
        for c in (1, 8, 4):  # Shrubland, Barren, Wetland
            y = df[f"present_{c}"].to_numpy()
            n_dom = int((gt == c).sum())
            conf = pd.Series(pred[gt == c]).map(dict(enumerate(DFC_CLASSES))).value_counts().head(4).to_dict()
            print(f"   {DFC_CLASSES[c]:12s} present in {int(y.sum()):4d}, dominant in {n_dom:4d}; "
                  f"P(yes) median present {np.median(p[y, c]) if y.any() else float('nan'):.2f} "
                  f"absent {np.median(p[~y, c]):.2f}; dominant predicted as {conf}")
    # Training-label composition for weak classes
    tr = pd.read_parquet(proc / "sen12ms_train.parquet")
    Ft = tr[[f"f_{i}" for i in range(10)]].to_numpy()
    dv = pd.read_parquet(proc / "dfc_val.parquet")
    Fv = dv[[f"f_{i}" for i in range(10)]].to_numpy()
    print("\n== class share when present (median), train SEN12MS vs DFC val")
    for c in (1, 8, 4):
        print(f"   {DFC_CLASSES[c]:12s} train {np.median(Ft[Ft[:, c] >= .05, c]):.2f} (n={int((Ft[:, c] >= .05).sum())})"
              f"   DFC val {np.median(Fv[Fv[:, c] >= .05, c]):.2f} (n={int((Fv[:, c] >= .05).sum())})")
    (ckpt / "analysis.json").write_text(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()
