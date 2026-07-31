from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn.functional as F


def as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def features_to_2d(
    features: Optional[torch.Tensor],
    *,
    normalize: bool = False,
) -> Optional[torch.Tensor]:
    if features is None:
        return None
    x = features.detach().to(device="cpu", dtype=torch.float32)
    if x.dim() == 1:
        x = x.unsqueeze(0)
    if x.numel() == 0:
        return None
    if normalize:
        x = F.normalize(x, dim=-1, eps=1e-8)
    return x.contiguous()


def softmax_logits(
    logits: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    t = max(float(temperature), 1e-8)
    return F.softmax(logits.float() / t, dim=-1)
