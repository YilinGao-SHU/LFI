"""Gated Control Network (GCN): [g1, g2] = sigmoid(FFN([C_AGT; C_VFM]))."""

from __future__ import annotations

import torch
import torch.nn as nn


class GatedControlNetwork(nn.Module):
    """Adaptive cross-modal gate fusing C_AGT and C_VFM per attention query row.

    Initialized so g1 ~ 0.3, g2 ~ 0.7 at step 0, preserving pretrained ViT stability
    at initialization while smoothly admitting VLM-guided interaction attention.
    """

    def __init__(self, num_tokens: int, hidden_dim: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(num_tokens * 2, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, 2)
        nn.init.zeros_(self.fc2.weight)
        with torch.no_grad():
            self.fc2.bias.copy_(torch.tensor([-0.85, 0.85]))

    def forward(self, c_agt: torch.Tensor, c_vfm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Args:
            c_agt, c_vfm: (..., N) attention distributions.
        Returns:
            (c_fused, gates) where gates has shape (..., 2).
        """
        x = torch.cat([c_agt, c_vfm], dim=-1)
        gates = torch.sigmoid(self.fc2(self.act(self.fc1(x))))
        g1 = gates[..., 0:1]
        g2 = gates[..., 1:2]
        c_fused = g1 * c_agt + g2 * c_vfm
        return c_fused, gates
