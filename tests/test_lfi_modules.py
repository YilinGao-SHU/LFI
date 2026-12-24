import pytest
import torch

from lfi.data.datasets import TinyImageNetDataset, sync_crop_and_flip_heatmap
from lfi.losses.interaction_kl import InteractionKLLoss
from lfi.models.interaction_vit import InteractionViT
from lfi.vlm.llava_extractor import parse_autonomous_fg_bg


def test_kl_asymmetry_and_paper_direction():
    p = torch.tensor([[0.8, 0.1, 0.1]], requires_grad=True)
    q = torch.tensor([[0.2, 0.5, 0.3]])
    loss_paper = InteractionKLLoss("paper_kl")(p, q)
    loss_fwd = InteractionKLLoss("forward")(p, q)
    expected_paper = (p * (p.log() - q.log())).sum()
    expected_fwd = (q * (q.log() - p.log())).sum()
    assert torch.allclose(loss_paper, expected_paper, atol=1e-5)
    assert torch.allclose(loss_fwd, expected_fwd, atol=1e-5)
    assert not torch.allclose(loss_paper, loss_fwd, atol=1e-3)
    loss_paper.backward()
    assert p.grad is not None and p.grad.abs().sum() > 0


def test_strict_frozen_backbone_and_checksum():
    m = InteractionViT(
        backbone_name="vit_tiny_patch16_224",
        num_classes=10,
        mode="full",
        pretrained=False,
        freeze_backbone=True,
        unfreeze_norms=False,
    )
    m.assert_strict_frozen_backbone()
    sha0 = m.frozen_backbone_checksum()
    for name, p in m.named_parameters():
        if "norm" in name:
            assert not p.requires_grad, f"Norm {name} must stay frozen in strict paper mode"
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.05)
    x = torch.randn(2, 3, 224, 224)
    out = m(x)
    out["logits"].sum().backward()
    opt.step()
    assert m.frozen_backbone_checksum() == sha0


def test_no_iq_adamw_weight_decay_zero_kv_drift_every_layer():
    """LFI-R1 regression test: official AdamW(weight_decay=0.05) for multiple steps must NEVER drift K/V."""
    torch.manual_seed(0)
    m = InteractionViT(
        backbone_name="vit_tiny_patch16_224",
        num_classes=10,
        mode="no_iq",
        pretrained=False,
        freeze_backbone=True,
        unfreeze_norms=False,
    )
    m.assert_strict_frozen_backbone()
    sha0 = m.frozen_backbone_checksum()

    kv_w_before = [ia.kv_proj.weight.detach().clone() for ia in m.interaction_attns]
    kv_b_before = [ia.kv_proj.bias.detach().clone() for ia in m.interaction_attns]
    q_w_before = [ia.q_proj.weight.detach().clone() for ia in m.interaction_attns]
    q_b_before = [ia.q_proj.bias.detach().clone() for ia in m.interaction_attns]

    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.05)
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        x = torch.randn(2, 3, 224, 224)
        m(x)["logits"].sum().backward()
        opt.step()

    assert m.frozen_backbone_checksum() == sha0, "Frozen backbone checksum drifted in no_iq!"
    for idx, ia in enumerate(m.interaction_attns):
        assert torch.equal(ia.kv_proj.weight, kv_w_before[idx]), f"Layer {idx} K/V weight drifted under AdamW!"
        assert torch.equal(ia.kv_proj.bias, kv_b_before[idx]), f"Layer {idx} K/V bias drifted under AdamW!"
        assert not torch.equal(ia.q_proj.weight, q_w_before[idx]), f"Layer {idx} Q weight failed to update!"
        assert not torch.equal(ia.q_proj.bias, q_b_before[idx]), f"Layer {idx} Q bias failed to update!"


def test_sync_crop_and_flip_coordinate_alignment():
    hm = torch.zeros(14, 14)
    hm[1, 1] = 1.0
    flipped = sync_crop_and_flip_heatmap(hm.flatten(), 140, 140, 0, 0, 140, 140, do_flip=True, grid_size=14).view(14, 14)
    assert flipped[1, 12] > 0.99 and flipped[1, 1] < 1e-4
    cropped = sync_crop_and_flip_heatmap(hm.flatten(), 140, 140, 0, 0, 70, 70, do_flip=False, grid_size=14).view(14, 14)
    max_pos = divmod(int(cropped.argmax().item()), 14)
    assert max_pos[0] in (2, 3) and max_pos[1] in (2, 3)


def test_missing_cvlm_raises_error():
    with pytest.raises(FileNotFoundError):
        TinyImageNetDataset(
            "/tmp/dummy_dir",
            split="train",
            cvlm_path="/nonexistent/definitely_missing_cvlm.pt",
            require_cvlm=True,
        )


def test_parse_autonomous_fg_bg():
    fg, bg = parse_autonomous_fg_bg("Foreground: golden retriever; Background: green grass.")
    assert fg == "golden retriever"
    assert bg == "green grass"


class _MockOffsetTokenizer:
    """Minimal whitespace+punctuation fast tokenizer with character offsets for offline F03 unit tests."""

    IMAGE_ID = 32000

    def __init__(self):
        self.vocab = {"<image>": self.IMAGE_ID}

    def _tok_id(self, tok: str) -> int:
        if tok not in self.vocab:
            self.vocab[tok] = 100 + len(self.vocab)
        return self.vocab[tok]

    def __call__(self, text: str, return_offsets_mapping: bool = True, add_special_tokens: bool = True):
        import re as _re
        ids = [1] if add_special_tokens else []
        offsets = [(0, 0)] if add_special_tokens else []
        for m in _re.finditer(r"<image>|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text):
            ids.append(self._tok_id(m.group(0)))
            offsets.append((m.start(), m.end()))
        return {"input_ids": ids, "offset_mapping": offsets}


def _build_expanded_case(tok: _MockOffsetTokenizer, prefix: str, answer: str, n_patches: int = 4, pad_right: int = 0, pad_left: int = 0):
    sep = "" if (not prefix or prefix[-1].isspace() or not answer or answer[0].isspace()) else " "
    full = f"{prefix}{sep}{answer}"
    enc = tok(full, return_offsets_mapping=True, add_special_tokens=True)
    expanded = []
    for tid in enc["input_ids"]:
        if tid == tok.IMAGE_ID:
            expanded.extend([tok.IMAGE_ID] * n_patches)
        else:
            expanded.append(tid)
    ids = [0] * pad_left + expanded + [0] * pad_right
    mask = [0] * pad_left + [1] * len(expanded) + [0] * pad_right
    return ids, mask


def test_f03_answer_span_never_leaks_into_question_template():
    """F03 regression: words appearing in both question and answer, newlines, multi-token, identical fg/bg, padding, malformed."""
    from lfi.vlm.llava_extractor import AUTONOMOUS_PROMPT, resolve_answer_fg_bg_token_indices

    tok = _MockOffsetTokenizer()
    cases = [
        # Adversarial: exact words "object" and "scene" appear in AUTONOMOUS_PROMPT!
        ("Foreground: object; Background: scene.", True, True, 0, 0),
        # Adversarial: "animal" / "background" + newlines + multi-token phrases
        ("Foreground:\n golden retriever animal;\nBackground: green grass background.", True, True, 3, 2),
        # Identical foreground and background word must resolve to distinct answer fields!
        ("Foreground: dog; Background: dog.", True, True, 1, 4),
        # Malformed answer without markers: must fall back ONLY inside answer tokens!
        ("a red sports car on asphalt", False, False, 0, 5),
    ]
    for ans, exp_fg_m, exp_bg_m, pad_l, pad_r in cases:
        ids, mask = _build_expanded_case(tok, AUTONOMOUS_PROMPT, ans, n_patches=4, pad_left=pad_l, pad_right=pad_r)
        info = resolve_answer_fg_bg_token_indices(
            tokenizer=tok,
            prompt_prefix=AUTONOMOUS_PROMPT,
            answer_text=ans,
            expanded_ids=ids,
            attention_mask=mask,
            image_token_id=tok.IMAGE_ID,
            num_image_patches=4,
        )
        assert info["valid"] is True
        assert info["fg_matched"] is exp_fg_m
        assert info["bg_matched"] is exp_bg_m
        assert len(info["fg_idx"]) > 0 and len(info["bg_idx"]) > 0
        # STRICT INVARIANT: every selected token lies inside [ans_tok_start, ans_tok_end), never in question!
        assert info["ans_tok_start"] > info["img_end"] + 10
        assert all(info["ans_tok_start"] <= i < info["ans_tok_end"] for i in info["fg_idx"])
        assert all(info["ans_tok_start"] <= i < info["ans_tok_end"] for i in info["bg_idx"])
        if ans == "Foreground: dog; Background: dog.":
            assert info["fg_idx"] != info["bg_idx"], "Identical fg/bg words must map to their respective fields!"


def test_f05_multinode_shard_merge_and_error_checks(tmp_path):
    """F05 regression: out-of-order merge restores exact order; missing shard, duplicate index, and config conflict raise."""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
    from merge_interactions import discover_shards_by_prefix, merge_shard_files

    prefix = tmp_path / "run_cvlm.pt"
    grid = 8  # non-14 grid to verify no hardcoded 196!
    dim = grid * grid
    full_gt = torch.randn(6, dim).abs()
    full_gt = (full_gt / full_gt.sum(dim=-1, keepdim=True)).half()

    s0 = tmp_path / "run_cvlm.pt.shard_000_of_002.pt"
    s1 = tmp_path / "run_cvlm.pt.shard_001_of_002.pt"
    common = {"n_total": 6, "extraction_mode": "autonomous", "layer_start": 16, "layer_end": 28, "target_grid": grid}
    torch.save({"indices": torch.tensor([0, 2, 4]), "cvlm": full_gt[[0, 2, 4]], "sample_texts": [(0, "a")], **common}, s0)
    torch.save({"indices": torch.tensor([5, 1, 3]), "cvlm": full_gt[[5, 1, 3]], "sample_texts": [(1, "b")], **common}, s1)

    found = discover_shards_by_prefix(prefix)
    assert len(found) == 2
    # Pass out-of-order [s1, s0] and verify exact restoration + metadata preservation
    out_pt = tmp_path / "merged.pt"
    payload = merge_shard_files([s1, s0], out_pt)
    assert torch.equal(payload["cvlm"], full_gt)
    assert payload["target_grid"] == grid and payload["extraction_mode"] == "autonomous"

    # Missing shard must raise ValueError
    with pytest.raises(ValueError, match="Missing shards"):
        merge_shard_files([s0], tmp_path / "bad_missing.pt")

    # Duplicate index across shards must raise ValueError
    s1_dup = tmp_path / "dup.shard_001_of_002.pt"
    torch.save({"indices": torch.tensor([0, 1, 3]), "cvlm": full_gt[[0, 1, 3]], **common}, s1_dup)
    with pytest.raises(ValueError, match="Duplicate"):
        merge_shard_files([s0, s1_dup], tmp_path / "bad_dup.pt")

    # Metadata conflict (layer_end mismatch) must raise ValueError
    s1_cfg = tmp_path / "cfg.shard_001_of_002.pt"
    bad_meta = dict(common, layer_end=24)
    torch.save({"indices": torch.tensor([5, 1, 3]), "cvlm": full_gt[[5, 1, 3]], **bad_meta}, s1_cfg)
    with pytest.raises(ValueError, match="Metadata conflict"):
        merge_shard_files([s0, s1_cfg], tmp_path / "bad_cfg.pt")
