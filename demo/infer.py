"""Run the released model (run 3) on the fetched demo patches and render images.

For each plot and period: DOFA features -> presence probabilities for 8 classes, dominant-class
probabilities, forest-share distribution over the six trained percentage answers, and a generated caption.
The loss flag compares the two single-date forest-share estimates (no change model is involved).
Writes demo/site/data.json and demo/site/img/*.png.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from eo_vlm.common import DFC_CLASSES, DFC_PHRASES, EVAL_CLASSES, WAVELENGTHS_UM  # noqa: E402
from eo_vlm.data import standardize_resize  # noqa: E402
from eo_vlm.dofa import dofa_tokens, load_dofa  # noqa: E402
from eo_vlm.evaluate import dominant_scores, presence_probs  # noqa: E402
from eo_vlm.model import SMOLVLM2, Formatter  # noqa: E402
from eo_vlm.templates import canonical_q  # noqa: E402
from eval_dfc import load  # noqa: E402

CKPT = ROOT / "runs/wc/s2/best"
PROC = ROOT / "data/proc_wc"
PATCHES = HERE / "patches"
SITE = HERE / "site"
PCT_ANSWERS = ["Almost none, under 5%.", "A small share, between 5% and 10%.", "Between 10% and 25%.",
               "Between 25% and 50%.", "Between 50% and 75%.", "More than 75%."]
PCT_LABELS = ["under 5%", "5-10%", "10-25%", "25-50%", "50-75%", "over 75%"]
PCT_MID = np.array([0.025, 0.075, 0.175, 0.375, 0.625, 0.875])
LOSS_FLAG_PP = 0.10   # flag when the expected forest share falls by at least 10 percentage points
WC_COLORS = {1: (0, 100, 0), 2: (255, 187, 34), 4: (255, 255, 76), 5: (0, 150, 160), 6: (240, 150, 255),
             7: (250, 0, 0), 8: (240, 240, 240), 9: (180, 180, 180), 10: (0, 100, 200)}


@torch.no_grad()
def features(dofa, x: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(x.astype(np.float32)).cuda()
    t = standardize_resize(t, str(PROC))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tok = dofa_tokens(dofa, t, WAVELENGTHS_UM)
    g = tok.float().transpose(1, 2).reshape(len(x), 768, 14, 14)
    return F.avg_pool2d(g, 2).flatten(2).transpose(1, 2).half().cpu().numpy()


@torch.no_grad()
def answer_logprobs(model, fmt, feats, question, answers):
    """Summed log-probability of each candidate answer, per sample: (N, len(answers))."""
    out = np.zeros((len(feats), len(answers)), np.float32)
    ids_ans = [fmt.answer_ids(a) for a in answers]
    for i in range(len(feats)):
        items = []
        for ans in ids_ans:
            ids, lab, img = fmt.sample([[question, ""]], prompt_only=True)
            items.append((ids + ans, [-100] * len(ids) + ans, img + [False] * len(ans)))
        f = torch.from_numpy(np.repeat(np.asarray(feats[i:i + 1], np.float32), len(answers), 0))
        b = fmt.collate(items, f).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model.logits(b).float()
        lp = F.log_softmax(lg[:, :-1], -1)
        tgt = b.labels[:, 1:]
        out[i] = (lp.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1) * (tgt != -100)).sum(1).cpu().numpy()
    return out


@torch.no_grad()
def caption(model, fmt, tok, feat):
    items = [fmt.sample([[canonical_q("caption"), ""]], prompt_only=True)]
    b = fmt.collate(items, torch.from_numpy(np.asarray(feat[None], np.float32))).to("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        g = model.generate(b, max_new_tokens=120, eos_id=fmt.eou_id)
    return tok.decode(g[0], skip_special_tokens=True).strip()


def stretch(rgb, lo, hi):
    return (np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1) ** (1 / 1.4) * 255).astype(np.uint8)


def render(pid, xb, xa, ref):
    img = SITE / "img"
    views = {"tc": [5, 4, 3], "fc": [9, 5, 4]}  # indices in the 15-band stack (VV, VH, B1..B12)
    for key, idx in views.items():
        both = np.concatenate([xb[idx], xa[idx]], axis=2).astype(np.float32)
        lo = np.percentile(both, 2, axis=(1, 2), keepdims=True)
        hi = np.percentile(both, 98, axis=(1, 2), keepdims=True)
        for per, x in (("before", xb), ("after", xa)):
            Image.fromarray(stretch(x[idx].astype(np.float32), lo, hi).transpose(1, 2, 0)).save(img / f"{pid}_{per}_{key}.png", optimize=True)
    for per, x in (("before", xb), ("after", xa)):  # radar: VV, VH, VV-VH, fixed dB ranges
        vv, vh = x[0].astype(np.float32), x[1].astype(np.float32)
        rgb = np.stack([np.clip((vv + 20) / 17, 0, 1), np.clip((vh + 26) / 16, 0, 1), np.clip((vv - vh) / 12, 0, 1)])
        Image.fromarray((rgb * 255).astype(np.uint8).transpose(1, 2, 0)).save(img / f"{pid}_{per}_sar.png", optimize=True)
    lab, loss = ref
    rgb = np.zeros((256, 256, 3), np.uint8)
    for c, col in WC_COLORS.items():
        rgb[lab == c] = col
    rgb[(loss >= 18) & (loss <= 20)] = (110, 70, 220)   # cleared 2018-20, before the cut-off
    rgb[(loss >= 21) & (loss <= 24)] = (230, 30, 60)    # cleared 2021-24, after the cut-off
    Image.fromarray(rgb).save(img / f"{pid}_ref.png", optimize=True)


def explanation(r):
    b, a = r["before"], r["after"]
    fb, fa = b["forest_pct_label"], a["forest_pct_label"]
    s = [f"Around the end of 2020 the model puts forest at {fb} of the plot; in 2025 at {fa}."]
    if r["flag"] == "possible_loss":
        s.append(f"That is a drop of about {round(100 * r['forest_drop'])} percentage points in its expected forest share, "
                 "so the plot is flagged for review.")
    elif r["flag"] == "possible_gain":
        s.append(f"That is a rise of about {round(-100 * r['forest_drop'])} percentage points, so the plot is marked as possible "
                 "forest gain. Regrowth is often a plantation or fallow land, not natural forest recovering.")
    elif r["flag"] == "no_forest_2020":
        s.append("The model sees little forest in 2020, so loss since the cut-off is unlikely to apply.")
    else:
        s.append("Its forest estimate does not change by enough to flag the plot.")
    gained = [DFC_CLASSES[c] for c in EVAL_CLASSES if c != 0 and a["presence"][DFC_CLASSES[c]] >= 0.5 > b["presence"][DFC_CLASSES[c]]]
    if gained:
        s.append(f"Newly detected in 2025: {', '.join(g.lower() for g in gained)}.")
    cb, ca = b["cloud"], a["cloud"]
    if max(cb, ca) > 0.02:
        s.append(f"Some pixels were cloudy in every optical scene ({round(100 * max(cb, ca))}%), so radar carries more weight there.")
    if max(b["aot"], a["aot"]) > 0.3:
        which = "both dates" if min(b["aot"], a["aot"]) > 0.3 else ("2025" if a["aot"] > b["aot"] else "the 2020 date")
        s.append(f"The optical images for {which} are hazy, which lowers confidence.")
    return " ".join(s)


def main():
    (SITE / "img").mkdir(parents=True, exist_ok=True)
    plots = [json.loads(p.read_text()) for p in sorted(PATCHES.glob("*.json"))]
    X = np.stack([np.load(PATCHES / f"{p['id']}_{per}.npy") for p in plots for per in ("before", "after")])
    dofa = load_dofa().cuda().eval()
    feats = features(dofa, X)
    del dofa
    model, tok = load(CKPT, SMOLVLM2)
    fmt = Formatter(tok)
    pres = presence_probs(model, fmt, feats, canonical_q("presence", c="{c}"), bs=32)
    dom = dominant_scores(model, fmt, feats, canonical_q("dominant"), bs=32)
    pct = answer_logprobs(model, fmt, feats, canonical_q("percent", c=DFC_PHRASES[0]), PCT_ANSWERS)
    out = []
    for k, p in enumerate(plots):
        rec = {key: p[key] for key in ("id", "region", "region_name", "group", "lat", "lon")}
        ly = np.load(PATCHES / f"{p['id']}_ref.npy")[1]
        rec["reference"] = {"wc2020_forest": p["wc2020_fractions"][0], "hansen_loss_2021_2024": p["hansen_loss_2021_2024"],
                            "hansen_loss_2018_2020": round(float(((ly >= 18) & (ly <= 20)).mean()), 4),
                            "wc2020_fractions": {DFC_CLASSES[c]: p["wc2020_fractions"][c] for c in EVAL_CLASSES}}
        for j, per in enumerate(("before", "after")):
            i = 2 * k + j
            d = dom[i][EVAL_CLASSES]
            d = np.exp(d - d.max()); d /= d.sum()
            q = np.exp(pct[i] - pct[i].max()); q /= q.sum()
            rec[per] = {
                "presence": {DFC_CLASSES[c]: round(float(pres[i, c]), 3) for c in EVAL_CLASSES},
                "dominant": {DFC_CLASSES[c]: round(float(v), 3) for c, v in zip(EVAL_CLASSES, d)},
                "forest_pct_dist": [round(float(v), 3) for v in q],
                "forest_pct_label": PCT_LABELS[int(q.argmax())],
                "forest_expected": round(float(q @ PCT_MID), 3),
                "caption": caption(model, fmt, tok, feats[i]),
                "s2_dates": p[per]["s2"]["dates"], "s1_dates": p[per]["s1"]["dates"],
                "cloud": p[per]["s2"]["cloud_fraction_composite"],
                "aot": round(float(np.median(p[per]["s2"].get("aot_each", [0]))), 3),
                "clear": round(float(np.mean(p[per]["s2"].get("clear_fraction_each", [1]))), 3),
            }
        drop = rec["before"]["forest_expected"] - rec["after"]["forest_expected"]
        rec["forest_drop"] = round(drop, 3)
        if drop >= LOSS_FLAG_PP:
            rec["flag"] = "possible_loss"
        elif -drop >= LOSS_FLAG_PP:
            rec["flag"] = "possible_gain"
        elif rec["before"]["forest_expected"] < 0.15 and rec["before"]["presence"]["Forest"] < 0.5:
            rec["flag"] = "no_forest_2020"
        else:
            rec["flag"] = "no_change"
        rec["explanation"] = explanation(rec)
        render(p["id"], X[2 * k], X[2 * k + 1], np.load(PATCHES / f"{p['id']}_ref.npy"))
        out.append(rec)
        print(rec["id"], rec["group"], rec["flag"], rec["before"]["forest_pct_label"], "->", rec["after"]["forest_pct_label"],
              "| Hansen loss", rec["reference"]["hansen_loss_2021_2024"], flush=True)
    (SITE / "data.json").write_text(json.dumps({"plots": out, "loss_flag_pp": LOSS_FLAG_PP}, indent=1))


if __name__ == "__main__":
    main()
