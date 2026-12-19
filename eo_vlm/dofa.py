"""DOFA ViT-B/16 (torchgeo) with access to per-patch tokens."""
from __future__ import annotations

import torch


def load_dofa():
    from torchgeo.models import DOFABase16_Weights, dofa_base_patch16_224
    return dofa_base_patch16_224(weights=DOFABase16_Weights.DOFA_MAE)


def dofa_tokens(model, x: torch.Tensor, wavelengths_um: list[float]) -> torch.Tensor:
    """(B,C,224,224) standardised input -> (B,196,768) final-layer patch tokens.

    Mirrors torchgeo DOFA.forward_features but stops before pooling. Uses the
    final `norm` if present (MAE-style), else `fc_norm` per-token.
    """
    wl = torch.tensor(wavelengths_um, device=x.device, dtype=torch.float32)
    t, _ = model.patch_embed(x, wl)
    t = t + model.pos_embed[:, 1:, :]
    cls = (model.cls_token + model.pos_embed[:, :1, :]).expand(t.shape[0], -1, -1)
    t = torch.cat((cls, t), dim=1)
    for blk in model.blocks:
        t = blk(t)
    norm = getattr(model, "norm", None)
    if norm is None or isinstance(norm, torch.nn.Identity):
        norm = getattr(model, "fc_norm", torch.nn.Identity())
    return norm(t)[:, 1:, :]
