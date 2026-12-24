"""LLaVA-1.5-7B Cross-Modal Interaction Extractor (LFI ICCV 2025, Section 3.1 & Appendix Prompt 1).

Supports two extraction modes:
  - autonomous (DEFAULT, exact paper protocol):
      Prompts LLaVA-1.5-7B WITHOUT ground-truth labels. The VLM autonomously generates the
      foreground object and background scene description, and cross-modal attention is extracted
      strictly over token indices inside the VLM-generated answer region (never the question template).
  - gt_conditioned (legacy/ablation):
      Conditions the assistant answer on dataset class name + "background".

Note on layer range: [layer_start, layer_end) uses Python half-open indexing
(e.g., layer_start=16, layer_end=28 selects layers 16..27 inclusive = 12 decoder layers).
"""

from __future__ import annotations

import re
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration


AUTONOMOUS_PROMPT = (
    "USER: <image>\n"
    "Identify the main foreground object and the background scene in two short words. "
    "Reply strictly in format: Foreground: <object>; Background: <scene>.\n"
    "ASSISTANT:"
)


def parse_autonomous_fg_bg_with_spans(
    text: str,
) -> tuple[str, tuple[int, int] | None, str, tuple[int, int] | None]:
    """Parse foreground/background phrases and their exact character spans inside `text`."""
    fg_match = re.search(r"foreground\s*[:\-]\s*([^;,\n\.]+)", text, flags=re.IGNORECASE)
    bg_match = re.search(r"background\s*[:\-]\s*([^;,\n\.]+)", text, flags=re.IGNORECASE)

    fg_span: tuple[int, int] | None = None
    fg = ""
    if fg_match:
        raw_fg = fg_match.group(1)
        stripped = raw_fg.strip().strip("\x27\"")
        if stripped:
            rel_start = raw_fg.find(stripped)
            fg_span = (fg_match.start(1) + rel_start, fg_match.start(1) + rel_start + len(stripped))
            fg = stripped

    bg_span: tuple[int, int] | None = None
    bg = ""
    if bg_match:
        raw_bg = bg_match.group(1)
        stripped = raw_bg.strip().strip("\x27\"")
        if stripped:
            rel_start = raw_bg.find(stripped)
            bg_span = (bg_match.start(1) + rel_start, bg_match.start(1) + rel_start + len(stripped))
            bg = stripped

    if not fg:
        words = [w.strip(".,;:!?\x27\"") for w in text.strip().split() if w.strip(".,;:!?\x27\"")]
        fg = " ".join(words[:2]) if words else "object"
    if not bg:
        words = [w.strip(".,;:!?\x27\"") for w in text.strip().split() if w.strip(".,;:!?\x27\"")]
        bg = " ".join(words[-2:]) if len(words) >= 2 else "scene"
    return fg, fg_span, bg, bg_span


def parse_autonomous_fg_bg(text: str) -> tuple[str, str]:
    """Parse VLM-generated foreground and background phrases from autonomous VQA output."""
    fg, _, bg, _ = parse_autonomous_fg_bg_with_spans(text)
    return fg, bg


def resolve_answer_fg_bg_token_indices(
    tokenizer: Any,
    prompt_prefix: str,
    answer_text: str,
    expanded_ids: Sequence[int],
    attention_mask: Sequence[int],
    image_token_id: int,
    num_image_patches: int,
    fg_phrase: str | None = None,
    bg_phrase: str | None = None,
) -> dict[str, Any]:
    """Resolve foreground & background token indices strictly within the answer token interval (F03).

    Uses single-pass character-offset tokenization (`return_offsets_mapping=True`) aligned to the
    expanded sequence (accounting for left/right padding and `<image>` -> `num_image_patches` expansion).
    Never falls back into the question template (`< ans_tok_start`).
    """
    valid_positions = [i for i, m in enumerate(attention_mask) if int(m) != 0]
    if not valid_positions:
        return {
            "img_start": -1,
            "img_end": -1,
            "ans_tok_start": -1,
            "ans_tok_end": -1,
            "fg_idx": [],
            "bg_idx": [],
            "fg_matched": False,
            "bg_matched": False,
            "valid": False,
        }
    seq_start = valid_positions[0]
    seq_end = valid_positions[-1] + 1
    valid_ids = list(expanded_ids[seq_start:seq_end])

    img_rel = [idx for idx, tid in enumerate(valid_ids) if int(tid) == int(image_token_id)]
    if len(img_rel) != num_image_patches:
        return {
            "img_start": -1,
            "img_end": -1,
            "ans_tok_start": -1,
            "ans_tok_end": -1,
            "fg_idx": [],
            "bg_idx": [],
            "fg_matched": False,
            "bg_matched": False,
            "valid": False,
        }
    img_rel_start = img_rel[0]
    img_rel_end = img_rel[-1] + 1
    img_start = seq_start + img_rel_start
    img_end = seq_start + img_rel_end

    # Join prefix and answer with single space if prefix does not end with whitespace
    sep = "" if (not prompt_prefix or prompt_prefix[-1].isspace() or not answer_text or answer_text[0].isspace()) else " "
    full_text = f"{prompt_prefix}{sep}{answer_text}"
    ans_char_start = len(prompt_prefix) + len(sep)

    # Parse field-level character spans strictly inside answer_text
    parsed_fg, fg_rel_span, parsed_bg, bg_rel_span = parse_autonomous_fg_bg_with_spans(answer_text)
    if fg_rel_span is None and fg_phrase:
        m = re.search(re.escape(fg_phrase), answer_text, flags=re.IGNORECASE)
        if m:
            fg_rel_span = (m.start(), m.end())
    if bg_rel_span is None and bg_phrase:
        search_from = fg_rel_span[1] if fg_rel_span is not None else 0
        m = re.search(re.escape(bg_phrase), answer_text[search_from:], flags=re.IGNORECASE)
        if m:
            bg_rel_span = (search_from + m.start(), search_from + m.end())
        else:
            m2 = re.search(re.escape(bg_phrase), answer_text, flags=re.IGNORECASE)
            if m2:
                bg_rel_span = (m2.start(), m2.end())

    # Single-pass tokenization with character offsets, then align with expanded image tokens
    enc = tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=True)
    raw_ids = list(enc["input_ids"])
    raw_offsets = list(enc["offset_mapping"])

    # Compute exact shift between raw token positions (1 <image> token) and expanded sequence (num_image_patches tokens)
    raw_img_positions = [i for i, tid in enumerate(raw_ids) if int(tid) == int(image_token_id)]
    if raw_img_positions:
        raw_img_pos = raw_img_positions[0]
        img_expansion_delta = num_image_patches - len(raw_img_positions)
    else:
        raw_img_pos = -1
        img_expansion_delta = len(valid_ids) - len(raw_ids)

    def raw_to_abs(raw_idx: int) -> int:
        rel = raw_idx + (img_expansion_delta if raw_img_pos >= 0 and raw_idx > raw_img_pos else 0)
        return seq_start + rel

    # Identify strictly all token indices belonging to answer_text (char end > ans_char_start)
    ans_tok_positions: list[tuple[int, int, int]] = []  # (abs_tok_idx, c0, c1)
    for r_idx, (c0, c1) in enumerate(raw_offsets):
        if c1 <= c0:
            continue
        if c1 > ans_char_start:
            abs_idx = raw_to_abs(r_idx)
            if img_end <= abs_idx < seq_end:
                ans_tok_positions.append((abs_idx, c0, c1))

    if not ans_tok_positions:
        return {
            "img_start": img_start,
            "img_end": img_end,
            "ans_tok_start": seq_end,
            "ans_tok_end": seq_end,
            "fg_idx": [],
            "bg_idx": [],
            "fg_matched": False,
            "bg_matched": False,
            "valid": False,
        }

    ans_tok_start = ans_tok_positions[0][0]
    ans_tok_end = ans_tok_positions[-1][0] + 1
    all_ans_indices = [p[0] for p in ans_tok_positions]

    def select_by_ans_char_span(rel_span: tuple[int, int] | None) -> list[int]:
        if rel_span is None:
            return []
        s0 = ans_char_start + rel_span[0]
        s1 = ans_char_start + rel_span[1]
        return [abs_i for (abs_i, c0, c1) in ans_tok_positions if c1 > s0 and c0 < s1]

    fg_idx = select_by_ans_char_span(fg_rel_span)
    bg_idx = select_by_ans_char_span(bg_rel_span)
    fg_matched = len(fg_idx) > 0
    bg_matched = len(bg_idx) > 0

    # Safe fallback strictly INSIDE answer token interval [ans_tok_start, ans_tok_end)
    if not fg_idx:
        mid = max(1, len(all_ans_indices) // 2)
        fg_idx = all_ans_indices[:mid]
    if not bg_idx:
        mid = len(all_ans_indices) // 2
        bg_idx = all_ans_indices[mid:] if all_ans_indices[mid:] else all_ans_indices[-1:]

    # Hard invariant: NEVER allow any index outside [ans_tok_start, ans_tok_end)
    assert all(ans_tok_start <= i < ans_tok_end for i in fg_idx), "fg_idx escaped answer span!"
    assert all(ans_tok_start <= i < ans_tok_end for i in bg_idx), "bg_idx escaped answer span!"

    return {
        "img_start": img_start,
        "img_end": img_end,
        "ans_tok_start": ans_tok_start,
        "ans_tok_end": ans_tok_end,
        "fg_idx": fg_idx,
        "bg_idx": bg_idx,
        "fg_matched": fg_matched,
        "bg_matched": bg_matched,
        "valid": True,
    }


class LLaVAInteractionExtractor:
    """Extracts 14x14 cognitive-filtered cross-modal interaction maps C_VLM from LLaVA-1.5-7B."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        layer_start: int = 16,
        layer_end: int = 28,
        target_grid: int = 14,
        extraction_mode: str = "autonomous",
        max_new_tokens: int = 20,
    ) -> None:
        if extraction_mode not in ("autonomous", "gt_conditioned"):
            raise ValueError(f"Unsupported extraction_mode: {extraction_mode}")
        self.device = torch.device(device)
        self.dtype = dtype
        self.layer_start = layer_start
        self.layer_end = layer_end
        self.target_grid = target_grid
        self.extraction_mode = extraction_mode
        self.max_new_tokens = max_new_tokens

        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = LlavaForConditionalGeneration.from_pretrained(
            model_path,
            dtype=dtype,
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.model.eval()

        self.image_token_id: int = self.model.config.image_token_index
        self.num_image_patches: int = (
            self.model.config.vision_config.image_size
            // self.model.config.vision_config.patch_size
        ) ** 2
        self.src_grid: int = int(self.num_image_patches ** 0.5)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "left"

        # Explicit F03 diagnostic counters for answer-span localization
        self.span_stats: dict[str, int] = {
            "total": 0,
            "valid_answer_span": 0,
            "fg_field_matched": 0,
            "bg_field_matched": 0,
            "fg_fallback_answer": 0,
            "bg_fallback_answer": 0,
            "uniform_fallback_invalid": 0,
        }

    @torch.inference_mode()
    def _extract_from_prefix_and_answers(
        self,
        images: Sequence[Image.Image],
        prompt_prefixes: list[str],
        answers: list[str],
        fg_phrases: list[str] | None = None,
        bg_phrases: list[str] | None = None,
    ) -> torch.Tensor:
        self.tokenizer.padding_side = "right"
        full_texts = []
        for pref, ans in zip(prompt_prefixes, answers):
            sep = "" if (not pref or pref[-1].isspace() or not ans or ans[0].isspace()) else " "
            full_texts.append(f"{pref}{sep}{ans}")

        inputs = self.processor(
            text=full_texts,
            images=list(images),
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)

        outputs = self.model(
            **inputs,
            output_attentions=True,
            use_cache=False,
            return_dict=True,
        )

        selected_attns = outputs.attentions[self.layer_start : self.layer_end]
        attn_mean = torch.stack([a.float().mean(dim=1) for a in selected_attns], dim=0).mean(dim=0)

        input_ids = inputs["input_ids"].cpu()
        attn_mask = inputs["attention_mask"].cpu()
        bsz = input_ids.shape[0]
        maps = torch.zeros((bsz, self.target_grid * self.target_grid), dtype=torch.float32)

        for b in range(bsz):
            self.span_stats["total"] += 1
            info = resolve_answer_fg_bg_token_indices(
                tokenizer=self.tokenizer,
                prompt_prefix=prompt_prefixes[b],
                answer_text=answers[b],
                expanded_ids=input_ids[b].tolist(),
                attention_mask=attn_mask[b].tolist(),
                image_token_id=self.image_token_id,
                num_image_patches=self.num_image_patches,
                fg_phrase=fg_phrases[b] if fg_phrases is not None else None,
                bg_phrase=bg_phrases[b] if bg_phrases is not None else None,
            )
            if not info["valid"]:
                self.span_stats["uniform_fallback_invalid"] += 1
                maps[b].fill_(1.0 / (self.target_grid * self.target_grid))
                continue

            self.span_stats["valid_answer_span"] += 1
            self.span_stats["fg_field_matched" if info["fg_matched"] else "fg_fallback_answer"] += 1
            self.span_stats["bg_field_matched" if info["bg_matched"] else "bg_fallback_answer"] += 1

            img_start, img_end = info["img_start"], info["img_end"]
            c_fore = attn_mean[b, info["fg_idx"], img_start:img_end].mean(dim=0)
            c_back = attn_mean[b, info["bg_idx"], img_start:img_end].mean(dim=0)

            # Cognitive Filtering: Norm(ReLU(C_fore - C_back))
            c_vlm = F.relu(c_fore - c_back)
            if c_vlm.sum() <= 1e-8:
                c_vlm = F.relu(c_fore)
            c_vlm = c_vlm / (c_vlm.sum() + 1e-8)

            c_2d = c_vlm.view(1, 1, self.src_grid, self.src_grid)
            c_14 = F.interpolate(
                c_2d,
                size=(self.target_grid, self.target_grid),
                mode="bilinear",
                align_corners=False,
            ).flatten()
            c_14 = c_14.clamp_min(0.0)
            maps[b] = (c_14 / (c_14.sum() + 1e-8)).cpu()

        return maps

    @torch.inference_mode()
    def extract_batch_autonomous(
        self,
        images: Sequence[Image.Image],
    ) -> tuple[torch.Tensor, list[str]]:
        """True paper protocol: VLM autonomously generates foreground & background, no GT labels."""
        self.tokenizer.padding_side = "left"
        base_prompts = [AUTONOMOUS_PROMPT for _ in images]
        gen_inputs = self.processor(
            text=base_prompts,
            images=list(images),
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        if "pixel_values" in gen_inputs:
            gen_inputs["pixel_values"] = gen_inputs["pixel_values"].to(self.dtype)

        prompt_len = gen_inputs["input_ids"].shape[1]
        gen_ids = self.model.generate(
            **gen_inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
        new_tokens = gen_ids[:, prompt_len:]
        gen_texts = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

        answers: list[str] = []
        fg_phrases: list[str] = []
        bg_phrases: list[str] = []
        for txt in gen_texts:
            clean = txt.strip()
            fg, bg = parse_autonomous_fg_bg(clean)
            answers.append(clean)
            fg_phrases.append(fg)
            bg_phrases.append(bg)

        maps = self._extract_from_prefix_and_answers(
            images, base_prompts, answers, fg_phrases, bg_phrases
        )
        return maps, gen_texts

    @torch.inference_mode()
    def extract_batch(
        self,
        images: Sequence[Image.Image],
        class_names: Sequence[str] | None = None,
    ) -> torch.Tensor:
        """Extract C_VLM using configured extraction_mode."""
        if self.extraction_mode == "autonomous":
            maps, _ = self.extract_batch_autonomous(images)
            return maps
        assert class_names is not None, "class_names required for gt_conditioned mode"
        prefix = "USER: <image>\nIdentify the foreground object and the background in this image.\nASSISTANT:"
        prefixes = [prefix for _ in class_names]
        answers = [f"Foreground: {name}; Background: background." for name in class_names]
        return self._extract_from_prefix_and_answers(
            images, prefixes, answers, list(class_names), ["background"] * len(images)
        )
