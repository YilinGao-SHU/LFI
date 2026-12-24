"""Interaction Vision Transformer (I-ViT) wrapping any pretrained timm ViT.

Paper parameter budget verification:
  - ViT-S/16: 22M -> I-ViT-S/16: ~24M (+2M)
  - ViT-B/16: 86M -> I-ViT-B/16: ~93M (+7M)
  - ViT-L/16: 304M -> I-ViT-L/16: ~329M (+25M)
"""

from __future__ import annotations

import hashlib
import timm
import torch
import torch.nn as nn

from .gcn import GatedControlNetwork


class InteractionAttention(nn.Module):
    """Drop-in replacement for timm.models.vision_transformer.Attention implementing I-ViT.

    Modes:
      - full:         Frozen original qkv + trainable Interaction Query W_q_prime + GCN fusion
      - no_ic:        Same architecture as full, trained with KL weight = 0 (ablation)
      - no_gc:        Frozen original qkv + trainable Interaction Query W_q_prime + fixed 0.5/0.5 fusion
      - no_iq:        Physically split original qkv into trainable q_proj (0:dim) + strictly frozen
                      kv_proj (dim:3*dim, requires_grad=False, excluded from optimizer so AdamW weight
                      decay can NEVER drift K/V weights or biases)
      - baseline_vit: Standard frozen ViT attention
    """

    def __init__(
        self,
        orig_attn: nn.Module,
        num_tokens: int = 197,
        mode: str = "full",
        gcn_hidden: int = 32,
    ) -> None:
        super().__init__()
        self.num_heads: int = orig_attn.num_heads
        self.head_dim: int = orig_attn.head_dim
        self.scale: float = orig_attn.scale
        self.dim: int = self.num_heads * self.head_dim
        self.mode = mode

        self.q_norm = orig_attn.q_norm
        self.k_norm = orig_attn.k_norm
        self.attn_drop = orig_attn.attn_drop
        self.proj = orig_attn.proj
        self.proj_drop = orig_attn.proj_drop

        self.last_c_agt_cls: torch.Tensor | None = None
        self.last_c_vfm_cls: torch.Tensor | None = None

        has_bias = orig_attn.qkv.bias is not None
        if mode == "no_iq":
            # Physically split qkv into trainable q_proj and strictly frozen kv_proj
            # so AdamW decoupled weight decay NEVER touches K/V!
            self.qkv = None
            self.q_proj = nn.Linear(self.dim, self.dim, bias=has_bias)
            self.kv_proj = nn.Linear(self.dim, 2 * self.dim, bias=has_bias)
            with torch.no_grad():
                self.q_proj.weight.copy_(orig_attn.qkv.weight[: self.dim])
                self.kv_proj.weight.copy_(orig_attn.qkv.weight[self.dim :])
                if has_bias:
                    self.q_proj.bias.copy_(orig_attn.qkv.bias[: self.dim])
                    self.kv_proj.bias.copy_(orig_attn.qkv.bias[self.dim :])
            for p in self.kv_proj.parameters():
                p.requires_grad = False
        else:
            self.qkv = orig_attn.qkv
            self.q_proj = None
            self.kv_proj = None

        if mode in ("full", "no_gc", "no_ic"):
            self.iq_proj = nn.Linear(self.dim, self.dim, bias=has_bias)
            with torch.no_grad():
                self.iq_proj.weight.copy_(orig_attn.qkv.weight[: self.dim])
                if has_bias and self.iq_proj.bias is not None:
                    self.iq_proj.bias.copy_(orig_attn.qkv.bias[: self.dim])
        else:
            self.iq_proj = None

        if mode in ("full", "no_ic"):
            self.gcn = GatedControlNetwork(num_tokens=num_tokens, hidden_dim=gcn_hidden)
        else:
            self.gcn = None

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None, is_causal: bool = False) -> torch.Tensor:
        bsz, n_tok, dim = x.shape
        if self.mode == "no_iq":
            assert self.q_proj is not None and self.kv_proj is not None
            q = self.q_proj(x).reshape(bsz, n_tok, self.num_heads, self.head_dim).transpose(1, 2)
            kv = self.kv_proj(x).reshape(bsz, n_tok, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            k, v = kv.unbind(0)
        else:
            assert self.qkv is not None
            qkv = self.qkv(x).reshape(bsz, n_tok, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        c_vfm = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        self.last_c_vfm_cls = c_vfm[:, :, 0, 1:].mean(dim=1)

        if self.mode in ("baseline_vit", "no_iq"):
            c_f = c_vfm
            self.last_c_agt_cls = self.last_c_vfm_cls
        else:
            assert self.iq_proj is not None
            q_agt = self.iq_proj(x).reshape(bsz, n_tok, self.num_heads, self.head_dim).transpose(1, 2)
            q_agt = self.q_norm(q_agt)
            c_agt = ((q_agt @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
            self.last_c_agt_cls = c_agt[:, :, 0, 1:].mean(dim=1)

            if self.gcn is not None:
                c_f, _ = self.gcn(c_agt, c_vfm)
            else:
                c_f = 0.5 * c_agt + 0.5 * c_vfm

        c_f = self.attn_drop(c_f)
        out = (c_f @ v).transpose(1, 2).reshape(bsz, n_tok, dim)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class InteractionViT(nn.Module):
    """Interaction Vision Transformer (I-ViT) with strictly verifiable frozen ViT backbone."""

    def __init__(
        self,
        backbone_name: str = "vit_base_patch16_224.augreg_in21k_ft_in1k",
        num_classes: int = 200,
        mode: str = "full",
        pretrained: bool = True,
        freeze_backbone: bool = True,
        unfreeze_norms: bool = False,
        supervise_last_k: int = 999,
        drop_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.mode = mode
        self.freeze_backbone = freeze_backbone
        self.unfreeze_norms = unfreeze_norms

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
        )
        num_tokens = self.backbone.pos_embed.shape[1]
        self.num_blocks = len(self.backbone.blocks)
        self.supervise_last_k = min(supervise_last_k, self.num_blocks)

        self.interaction_attns: list[InteractionAttention] = []
        for blk in self.backbone.blocks:
            ia = InteractionAttention(blk.attn, num_tokens=num_tokens, mode=mode)
            blk.attn = ia
            self.interaction_attns.append(ia)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            # Always train classification head
            for p in self.backbone.head.parameters():
                p.requires_grad = True
            # Train added Interaction Query + GCN modules (or split q_proj in no_iq)
            for ia in self.interaction_attns:
                if ia.iq_proj is not None:
                    for p in ia.iq_proj.parameters():
                        p.requires_grad = True
                if ia.gcn is not None:
                    for p in ia.gcn.parameters():
                        p.requires_grad = True
                if mode == "no_iq":
                    assert ia.q_proj is not None and ia.kv_proj is not None
                    for p in ia.q_proj.parameters():
                        p.requires_grad = True
                    for p in ia.kv_proj.parameters():
                        p.requires_grad = False
            if unfreeze_norms:
                for n, p in self.backbone.named_parameters():
                    if "norm" in n:
                        p.requires_grad = True

    def frozen_backbone_checksum(self) -> str:
        """Compute SHA-256 over all strictly frozen original backbone parameters (including kv_proj in no_iq)."""
        h = hashlib.sha256()
        for name, p in sorted(self.named_parameters()):
            if not p.requires_grad:
                h.update(name.encode("utf-8"))
                h.update(p.detach().cpu().float().numpy().tobytes())
        return h.hexdigest()

    def assert_strict_frozen_backbone(self) -> None:
        """Assert no original backbone weight (or norm when unfreeze_norms=False) is trainable."""
        if not self.freeze_backbone:
            return
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            allowed = (
                ".head." in name
                or ".iq_proj." in name
                or ".gcn." in name
                or (self.mode == "no_iq" and ".q_proj." in name)
                or (self.unfreeze_norms and "norm" in name)
            )
            if not allowed:
                raise AssertionError(f"Unexpected trainable backbone parameter: {name}")
        if self.mode == "no_iq":
            for ia in self.interaction_attns:
                assert ia.kv_proj is not None
                for p in ia.kv_proj.parameters():
                    assert not p.requires_grad, "kv_proj MUST remain strictly frozen in no_iq mode!"

    def count_params(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        logits = self.backbone(x)
        k = self.supervise_last_k
        c_agt_list = [
            ia.last_c_agt_cls
            for ia in self.interaction_attns[-k:]
            if ia.last_c_agt_cls is not None
        ]
        c_vfm_list = [
            ia.last_c_vfm_cls
            for ia in self.interaction_attns[-k:]
            if ia.last_c_vfm_cls is not None
        ]
        return {"logits": logits, "c_agt_list": c_agt_list, "c_vfm_list": c_vfm_list}
