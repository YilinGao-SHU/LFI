"""Interaction Alignment Loss supporting exact paper KL(C_AGT || C_VLM) and engineering variants."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class InteractionKLLoss(nn.Module):
    """KL divergence aligning agent interaction C_AGT (p) with VLM target C_VLM (q).

    Directions:
      - paper_kl (alias: reverse): Exact paper Eq. D_KL(C_AGT || C_VLM) = sum p * log(p / q)
      - forward:                   Mode-covering D_KL(C_VLM || C_AGT) = sum q * log(q / p)
      - js:                        Symmetric Jensen-Shannon divergence (engineering variant)
    """

    def __init__(self, direction: str = "paper_kl", eps: float = 1e-6) -> None:
        super().__init__()
        if direction not in ("paper_kl", "reverse", "forward", "js"):
            raise ValueError(f"Unknown KL direction: {direction}")
        self.direction = direction
        self.eps = eps

    def forward(self, c_agt: torch.Tensor, c_vlm: torch.Tensor) -> torch.Tensor:
        p = c_agt.float().clamp_min(self.eps)
        q = c_vlm.float().clamp_min(self.eps)
        p = p / p.sum(dim=-1, keepdim=True)
        q = q / q.sum(dim=-1, keepdim=True)
        if self.direction in ("paper_kl", "reverse"):
            # Exact paper formula: D_KL(C_AGT || C_VLM)
            return F.kl_div(q.log(), p, reduction="batchmean")
        elif self.direction == "forward":
            # D_KL(C_VLM || C_AGT)
            return F.kl_div(p.log(), q, reduction="batchmean")
        else:
            m = 0.5 * (p + q)
            return 0.5 * F.kl_div(m.log(), p, reduction="batchmean") + 0.5 * F.kl_div(
                m.log(), q, reduction="batchmean"
            )
