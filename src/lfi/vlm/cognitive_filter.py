"""Cognitive Filtering: C_VLM = norm_1(ReLU(C_fore - C_back))."""

from __future__ import annotations

import torch


def cognitive_filter(
    c_fore: torch.Tensor,
    c_back: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Subtract background interaction from foreground interaction and L1-normalize.

    Args:
        c_fore: Foreground visual-token attention map (..., N).
        c_back: Background visual-token attention map (..., N).
    Returns:
        Normalized probability distribution C_VLM of shape (..., N).
    """
    filtered = torch.clamp(c_fore - c_back, min=0.0)
    denom = filtered.sum(dim=-1, keepdim=True).clamp_min(eps)
    return filtered / denom
