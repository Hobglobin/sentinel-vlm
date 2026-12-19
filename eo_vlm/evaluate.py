"""Structured DFC2020 evaluation (no free-text parsing).

presence : one forward pass per (scene, class); P(yes) = softmax over {" Yes", " No"} at
           the first answer position; present if P(yes) > 0.5.
dominant : sum log-prob of each class display name as the answer prefix; argmax over
           EVAL_CLASSES.
Metrics  : micro/macro F1 + exact match (multi-label), per-class F1, hallucination rate
           (FP / absent), dominant OA + AA (mean per-class recall).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .common import DFC_CLASSES, DFC_PHRASES, EVAL_CLASSES
from .templates import Q, canonical_q, template_split


def _batched(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


@torch.no_grad()
def presence_probs(model, fmt, feats: np.ndarray, qtext: str, device="cuda", bs=256) -> np.ndarray:
    yes, no = fmt.answer_ids("Yes")[0], fmt.answer_ids("No")[0]
    jobs = [(i, c) for i in range(len(feats)) for c in EVAL_CLASSES]
    out = np.zeros((len(feats), len(DFC_CLASSES)), dtype=np.float32)
    for chunk in _batched(jobs, bs):
        items = [fmt.sample([[qtext.format(c=DFC_PHRASES[c]), ""]], prompt_only=True) for _, c in chunk]
        f = torch.from_numpy(np.stack([np.asarray(feats[i], dtype=np.float32) for i, _ in chunk]))
        b = fmt.collate(items, f).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model.logits(b).float()
        last = b.attention_mask.sum(1) - 1
        l2 = lg[torch.arange(len(chunk), device=device), last][:, [yes, no]]
        p = l2.softmax(-1)[:, 0].cpu().numpy()
        for (i, c), v in zip(chunk, p):
            out[i, c] = v
    return out


@torch.no_grad()
def dominant_scores(model, fmt, feats: np.ndarray, qtext: str, device="cuda", bs=256) -> np.ndarray:
    names = {c: fmt.answer_ids(DFC_CLASSES[c]) for c in EVAL_CLASSES}
    jobs = [(i, c) for i in range(len(feats)) for c in EVAL_CLASSES]
    out = np.full((len(feats), len(DFC_CLASSES)), -np.inf, dtype=np.float32)
    for chunk in _batched(jobs, bs):
        items = []
        for _, c in chunk:
            ids, lab, img = fmt.sample([[qtext, ""]], prompt_only=True)
            ans = names[c]
            items.append((ids + ans, [-100] * len(ids) + ans, img + [False] * len(ans)))
        f = torch.from_numpy(np.stack([np.asarray(feats[i], dtype=np.float32) for i, _ in chunk]))
        b = fmt.collate(items, f).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model.logits(b).float()
        lp = F.log_softmax(lg[:, :-1], -1)
        tgt = b.labels[:, 1:]
        tok_lp = lp.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1) * (tgt != -100)
        s = tok_lp.sum(1).cpu().numpy()
        for (i, c), v in zip(chunk, s):
            out[i, c] = v
    return out


def metrics(df: pd.DataFrame, p_yes: np.ndarray | None, dom_scores: np.ndarray | None, thr=0.5) -> dict:
    C = EVAL_CLASSES
    m = {}
    if p_yes is not None:
        y = df[[f"present_{c}" for c in C]].to_numpy().astype(bool)
        yh = p_yes[:, C] > thr
        tp, fp, fn = (y & yh).sum(0), (~y & yh).sum(0), (y & ~yh).sum(0)
        f1c = 2 * tp / np.clip(2 * tp + fp + fn, 1, None)
        m["micro_f1"] = float(2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1))
        m["macro_f1"] = float(f1c.mean())
        m["exact_match"] = float((y == yh).all(1).mean())
        m["hallucination_rate"] = float(fp.sum() / max((~y).sum(), 1))
        m["per_class_f1"] = {DFC_CLASSES[c]: float(v) for c, v in zip(C, f1c)}
    if dom_scores is not None:
        gt = df["dominant"].to_numpy()
        pred = np.array(C)[dom_scores[:, C].argmax(1)]
        m["dominant_oa"] = float((pred == gt).mean())
        rec = {DFC_CLASSES[c]: float((pred[gt == c] == c).mean()) for c in C if (gt == c).any()}
        m["dominant_aa"] = float(np.mean(list(rec.values())))
        m["dominant_recall"] = rec
    return m


def evaluate_dfc(model, fmt, feats, df, heldout_phrasing=False, device="cuda") -> dict:
    """Canonical (in-training) phrasings; optionally also a held-out phrasing."""
    model.eval()
    p = presence_probs(model, fmt, feats, canonical_q("presence", c="{c}"), device)
    d = dominant_scores(model, fmt, feats, canonical_q("dominant"), device)
    res = metrics(df, p, d)
    if heldout_phrasing:
        hp = next(i for i in range(len(Q["presence"])) if template_split("presence", i) == "heldout")
        hd = next(i for i in range(len(Q["dominant"])) if template_split("dominant", i) == "heldout")
        p2 = presence_probs(model, fmt, feats, Q["presence"][hp], device)
        d2 = dominant_scores(model, fmt, feats, Q["dominant"][hd], device)
        res["heldout_phrasing"] = {k: v for k, v in metrics(df, p2, d2).items() if not isinstance(v, dict)}
    model.train()
    return res
