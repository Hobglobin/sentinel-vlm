"""B0: SmolVLM2-2.2B-Instruct zero-shot on a true-colour composite (B4,B3,B2).

Same structured scoring as the main model: presence via P(Yes) vs P(No) for the
next token; dominant class via answer-prefix log-likelihood over the 8 eval classes
(the options are listed in the prompt, since the base model has no notion of our label set).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eo_vlm.common import DFC_CLASSES, DFC_PHRASES, EVAL_CLASSES, S2_IDX  # noqa: E402
from eo_vlm.data import open_array  # noqa: E402
from eo_vlm.evaluate import metrics  # noqa: E402
from eo_vlm.model import SMOLVLM2  # noqa: E402


def rgb(x: np.ndarray) -> Image.Image:
    """(15,H,W) clipped reflectance stack -> percentile-stretched RGB PIL image."""
    a = np.stack([x[2 + S2_IDX[b]].astype(np.float32) for b in ("B4", "B3", "B2")], -1)
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    return Image.fromarray((np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) ** (1 / 1.2) * 255).astype(np.uint8))


@torch.no_grad()
def main():
    from transformers import AutoModelForImageTextToText, AutoProcessor
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--proc", default="data/proc")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--out", default="runs/b0_zeroshot")
    a = ap.parse_args()
    proc = AutoProcessor.from_pretrained(SMOLVLM2)
    proc.image_processor.do_image_splitting = False
    model = AutoModelForImageTextToText.from_pretrained(SMOLVLM2, dtype=torch.bfloat16).cuda().eval()
    tok = proc.tokenizer
    tok.padding_side = "left"
    arr = open_array(Path(a.proc) / f"dfc_{a.split}.f16")
    df = pd.read_parquet(Path(a.proc) / f"dfc_{a.split}.parquet")
    yes = [tok(s, add_special_tokens=False).input_ids[0] for s in (" Yes", "Yes")]
    no = [tok(s, add_special_tokens=False).input_ids[0] for s in (" No", "No")]
    opts = ", ".join(DFC_PHRASES[c] for c in EVAL_CLASSES)

    def prompt(text):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        return proc.apply_chat_template(msgs, add_generation_prompt=True)

    n = len(df)
    p_yes = np.zeros((n, 10), np.float32)
    dom = np.full((n, 10), -np.inf, np.float32)
    for lo in range(0, n, a.bs):
        imgs = [rgb(arr[i]) for i in range(lo, min(lo + a.bs, n))]
        for c in EVAL_CLASSES:
            q = prompt(f"This is a Sentinel-2 satellite image (true colour, 10 m pixels). "
                       f"Is there any {DFC_PHRASES[c]} in this image? Answer Yes or No.")
            enc = proc(text=[q] * len(imgs), images=[[im] for im in imgs], return_tensors="pt", padding=True).to("cuda")
            lg = model(**enc).logits[:, -1].float()
            s = torch.stack([torch.logsumexp(lg[:, yes], -1), torch.logsumexp(lg[:, no], -1)], -1).softmax(-1)[:, 0]
            p_yes[lo:lo + len(imgs), c] = s.cpu().numpy()
        q = prompt(f"This is a Sentinel-2 satellite image (true colour, 10 m pixels). Which land-cover class "
                   f"covers the largest area? Options: {opts}. Answer with one option.")
        for c in EVAL_CLASSES:
            ans = tok(" " + DFC_CLASSES[c], add_special_tokens=False).input_ids
            texts = [q + " " + DFC_CLASSES[c]] * len(imgs)
            enc = proc(text=texts, images=[[im] for im in imgs], return_tensors="pt", padding=True).to("cuda")
            lp = F.log_softmax(model(**enc).logits[:, -len(ans) - 1:-1].float(), -1)
            tgt = enc.input_ids[:, -len(ans):]
            dom[lo:lo + len(imgs), c] = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum(1).cpu().numpy()
        print(f"{min(lo + a.bs, n)}/{n}", flush=True)
    res = metrics(df, p_yes, dom)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"eval_{a.split}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
