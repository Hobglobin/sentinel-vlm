"""DOFA-token -> LLM wrapper.

Sequence layout per sample (pieces tokenised separately and concatenated so that
train and eval tokenisation are identical):

  <|im_start|>User:  [MS_START] [49 projected DOFA tokens] [MS_END]  {q1}<end_of_utterance>\n
  Assistant:  {a1}<end_of_utterance>\n  User: {q2}<end_of_utterance>\n  Assistant: ...

MS_START / MS_END are learned vectors owned by the projector (no vocab resize).
Only assistant answer tokens (incl. their <end_of_utterance>) carry loss.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

SMOLVLM2 = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
EOU = "<end_of_utterance>"


class MSProjector(nn.Module):
    def __init__(self, in_dim=768, out_dim=2048, hidden=2048):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        self.start = nn.Parameter(torch.randn(out_dim) * 0.02)
        self.end = nn.Parameter(torch.randn(out_dim) * 0.02)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:  # (B, T, in) -> (B, T+2, out)
        x = self.fc2(F.gelu(self.fc1(self.norm(feats))))
        B = x.shape[0]
        return torch.cat([self.start.expand(B, 1, -1), x, self.end.expand(B, 1, -1)], 1)

    def match_embedding_scale(self, emb_weight: torch.Tensor):
        """Initialise output scale ~ text embedding RMS so the LM sees familiar magnitudes."""
        rms = emb_weight.float().pow(2).mean().sqrt().item()
        with torch.no_grad():
            x = torch.randn(4096, self.fc1.in_features, device=self.fc1.weight.device, dtype=self.fc1.weight.dtype)
            out_rms = self.fc2(F.gelu(self.fc1(self.norm(x)))).float().pow(2).mean().sqrt().item()
            self.fc2.weight.mul_(rms / out_rms)
            self.fc2.bias.mul_(rms / out_rms)
            self.start.normal_(0, rms)
            self.end.normal_(0, rms)


def load_text_lm(name: str = SMOLVLM2, attn: str = "sdpa", dtype=torch.bfloat16):
    """Return (causal LM, tokenizer). For SmolVLM2, the text tower + lm_head are
    lifted out of the VLM into a plain LlamaForCausalLM (SigLIP is discarded)."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(name)
    tok = AutoTokenizer.from_pretrained(name)
    if getattr(cfg, "text_config", None) is None:  # already a text-only LM (e.g. Qwen)
        return AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation=attn), tok

    from transformers import AutoModelForImageTextToText

    vlm = AutoModelForImageTextToText.from_pretrained(name, dtype=dtype)
    tcfg = cfg.text_config
    tcfg._attn_implementation = attn
    lm = AutoModelForCausalLM.from_config(tcfg, dtype=dtype, attn_implementation=attn)
    inner = vlm.model if hasattr(vlm, "model") else vlm
    text = getattr(inner, "text_model", None) or getattr(inner, "language_model")
    missing, unexpected = lm.model.load_state_dict(text.state_dict(), strict=False)
    assert not unexpected and not [m for m in missing if "rotary" not in m], (missing, unexpected)
    lm.lm_head.load_state_dict(vlm.lm_head.state_dict())
    del vlm
    return lm, tok


@dataclass
class Batch:
    input_ids: torch.Tensor      # (B, L) with placeholder ids at image slots
    labels: torch.Tensor         # (B, L) -100 where no loss
    attention_mask: torch.Tensor  # (B, L)
    img_mask: torch.Tensor       # (B, L) bool, exactly n_img_tokens True per row
    feats: torch.Tensor          # (B, T, 768)

    def to(self, dev):
        return Batch(*(t.to(dev, non_blocking=True) for t in
                       (self.input_ids, self.labels, self.attention_mask, self.img_mask, self.feats)))


class EOVLM(nn.Module):
    def __init__(self, lm, feat_dim=768):
        super().__init__()
        self.lm = lm
        d = lm.config.hidden_size
        self.proj = MSProjector(feat_dim, d, d)
        self.proj.match_embedding_scale(lm.get_input_embeddings().weight)

    def embed(self, b: Batch) -> torch.Tensor:
        emb = self.lm.get_input_embeddings()(b.input_ids)
        vis = self.proj(b.feats.to(self.proj.fc1.weight.dtype)).to(emb.dtype)
        emb = emb.clone()
        emb[b.img_mask] = vis.reshape(-1, vis.shape[-1])
        return emb

    def forward(self, b: Batch):
        out = self.lm(inputs_embeds=self.embed(b), attention_mask=b.attention_mask, use_cache=False)
        logits = out.logits[:, :-1].float()
        tgt = b.labels[:, 1:]
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)

    @torch.no_grad()
    def logits(self, b: Batch) -> torch.Tensor:
        return self.lm(inputs_embeds=self.embed(b), attention_mask=b.attention_mask, use_cache=False).logits

    @torch.no_grad()
    def generate(self, b: Batch, max_new_tokens=128, eos_id=None):
        return self.lm.generate(inputs_embeds=self.embed(b), attention_mask=b.attention_mask,
                                max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=eos_id,
                                pad_token_id=eos_id)


class Formatter:
    """Builds token sequences; one place so train/eval can never diverge."""

    def __init__(self, tok, n_img_tokens=49):
        self.tok = tok
        self.n_img = n_img_tokens + 2  # + MS_START, MS_END
        enc = lambda s: tok(s, add_special_tokens=False).input_ids
        self.enc = enc
        self.ids_prefix = enc("<|im_start|>User:")
        self.ids_user = enc("User:")
        self.ids_asst = enc("Assistant:")
        self.ids_eou = enc(EOU + "\n")
        self.eou_id = tok.convert_tokens_to_ids(EOU)
        self.placeholder = tok.pad_token_id if tok.pad_token_id is not None else 0

    def sample(self, turns: list[list[str]], prompt_only=False):
        """turns: [[q, a], ...]. With prompt_only, the last answer is omitted (eval)."""
        ids, lab, img = list(self.ids_prefix), [-100] * len(self.ids_prefix), [False] * len(self.ids_prefix)
        ids += [self.placeholder] * self.n_img
        lab += [-100] * self.n_img
        img += [True] * self.n_img
        for k, (q, a) in enumerate(turns):
            u = (self.enc(q) if k == 0 else self.ids_user + self.enc(" " + q)) + self.ids_eou + self.ids_asst
            ids += u
            lab += [-100] * len(u)
            img += [False] * len(u)
            if prompt_only and k == len(turns) - 1:
                break
            aa = self.enc(" " + a) + self.ids_eou
            ids += aa
            lab += aa
            img += [False] * len(aa)
        return ids, lab, img

    def answer_ids(self, text: str) -> list[int]:
        return self.enc(" " + text)

    def collate(self, items: list[tuple[list, list, list]], feats: torch.Tensor, pad_left=False) -> Batch:
        L = max(len(i[0]) for i in items)
        B = len(items)
        ids = torch.full((B, L), self.placeholder, dtype=torch.long)
        lab = torch.full((B, L), -100, dtype=torch.long)
        att = torch.zeros((B, L), dtype=torch.long)
        img = torch.zeros((B, L), dtype=torch.bool)
        for r, (i, l, m) in enumerate(items):
            s = slice(L - len(i), L) if pad_left else slice(0, len(i))
            ids[r, s] = torch.tensor(i)
            lab[r, s] = torch.tensor(l)
            att[r, s] = 1
            img[r, s] = torch.tensor(m)
        return Batch(ids, lab, att, img, feats)
