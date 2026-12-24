"""Merge multi-node sharded C_VLM fp16 files into one verified contiguous cache (F05).

Matches the exact naming written by `tools/extract_interactions.py`:
  `<prefix>.shard_<rank:03d>_of_<world:03d>.pt`

Validates:
  - exact shard count (`len(shards) == expected_world` when encoded in filenames)
  - consistent metadata (`n_total`, `target_grid`, `extraction_mode`, `layer_start`, `layer_end`)
  - dynamic grid dimension (`target_grid * target_grid`, NOT hardcoded 196)
  - zero duplicate indices, zero out-of-range indices, and 100% index coverage `[0, n_total)`
"""

from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path
from typing import Any, Sequence

import torch


SHARD_RE = re.compile(r"\.shard_(\d+)_of_(\d+)\.pt$")


def discover_shards_by_prefix(prefix: str | Path) -> list[Path]:
    """Find all `<prefix>.shard_*_of_*.pt` files belonging strictly to this run prefix."""
    matches = sorted(Path(p) for p in glob.glob(f"{prefix}.shard_*_of_*.pt"))
    if not matches:
        raise FileNotFoundError(f"No shards found matching {prefix}.shard_*_of_*.pt")
    return matches


def merge_shard_files(
    shard_paths: Sequence[str | Path],
    out_file: str | Path,
) -> dict[str, Any]:
    """Validate and merge shard .pt files into one contiguous C_VLM cache."""
    paths = [Path(p) for p in shard_paths]
    if not paths:
        raise ValueError("No shard paths provided for merging.")

    # Validate filename shard counts if using canonical `.shard_RRR_of_WWW.pt` naming
    expected_worlds = set()
    seen_ranks = set()
    for p in paths:
        m = SHARD_RE.search(p.name)
        if m:
            rank_i, world_i = int(m.group(1)), int(m.group(2))
            expected_worlds.add(world_i)
            if rank_i in seen_ranks:
                raise ValueError(f"Duplicate shard rank {rank_i} found in {p}")
            seen_ranks.add(rank_i)
    if len(expected_worlds) > 1:
        raise ValueError(f"Conflicting shard world sizes in filenames: {sorted(expected_worlds)}")
    if len(expected_worlds) == 1:
        exp_w = next(iter(expected_worlds))
        if len(paths) != exp_w:
            missing = sorted(set(range(exp_w)) - seen_ranks)
            raise ValueError(f"Missing shards! Expected {exp_w}, found {len(paths)} (missing ranks: {missing})")

    meta: dict[str, Any] | None = None
    merged: torch.Tensor | None = None
    seen_mask: torch.Tensor | None = None
    merged_samples: list[tuple[int, str]] = []

    for sp in paths:
        d = torch.load(sp, map_location="cpu", weights_only=False)
        for req_k in ("indices", "cvlm", "n_total", "extraction_mode", "layer_start", "layer_end", "target_grid"):
            if req_k not in d:
                raise ValueError(f"Shard {sp} is missing required metadata key `{req_k}`")

        cur_meta = {
            "n_total": int(d["n_total"]),
            "extraction_mode": str(d["extraction_mode"]),
            "layer_start": int(d["layer_start"]),
            "layer_end": int(d["layer_end"]),
            "target_grid": int(d["target_grid"]),
        }
        expected_dim = cur_meta["target_grid"] ** 2
        idx = d["indices"].to(torch.int64)
        cvlm = d["cvlm"]
        if cvlm.ndim != 2 or cvlm.shape[0] != idx.shape[0] or cvlm.shape[1] != expected_dim:
            raise ValueError(
                f"Shard {sp} shape mismatch: cvlm={tuple(cvlm.shape)}, indices={tuple(idx.shape)}, "
                f"expected width={expected_dim}"
            )

        if meta is None:
            meta = cur_meta
            merged = torch.zeros((meta["n_total"], expected_dim), dtype=cvlm.dtype)
            seen_mask = torch.zeros(meta["n_total"], dtype=torch.bool)
        elif cur_meta != meta:
            raise ValueError(f"Metadata conflict in shard {sp}: {cur_meta} != {meta}")

        assert merged is not None and seen_mask is not None
        if idx.numel() > 0:
            n_tot = meta["n_total"]
            if int(idx.min().item()) < 0 or int(idx.max().item()) >= n_tot:
                raise ValueError(f"Out-of-range sample index in shard {sp} for n_total={n_tot}")
            if torch.unique(idx).numel() != idx.numel():
                raise ValueError(f"Duplicate indices within shard {sp}")
            if seen_mask[idx].any():
                dup_count = int(seen_mask[idx].sum().item())
                raise ValueError(f"Duplicate sample indices across shards ({dup_count} collisions in {sp})")
            merged[idx] = cvlm
            seen_mask[idx] = True

        for item in d.get("sample_texts", []):
            if len(merged_samples) < 64:
                merged_samples.append(item)

    assert meta is not None and merged is not None and seen_mask is not None
    n_seen = int(seen_mask.sum().item())
    if n_seen != meta["n_total"]:
        n_tot = meta["n_total"]
        raise ValueError(f"Incomplete index coverage: {n_seen}/{n_tot} populated (missing {n_tot - n_seen})")

    row_sums = merged.float().sum(dim=-1)
    max_vals = merged.float().max(dim=-1).values
    emode, ls, le = meta["extraction_mode"], meta["layer_start"], meta["layer_end"]
    print(
        f"[merge] Merged {len(paths)} shards -> {tuple(merged.shape)} ({emode}, "
        f"layers=[{ls},{le})) | "
        f"row_sum=[{row_sums.min():.4f}, {row_sums.max():.4f}] | peak_mean={max_vals.mean():.4f}",
        flush=True,
    )

    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cvlm": merged,
        "extraction_mode": meta["extraction_mode"],
        "layer_start": meta["layer_start"],
        "layer_end": meta["layer_end"],
        "target_grid": meta["target_grid"],
        "sample_texts": merged_samples,
    }
    torch.save(payload, out)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge multi-node C_VLM shards from extract_interactions.py")
    parser.add_argument("--prefix", type=str, required=True, help="Same --output prefix passed to extract_interactions.py")
    parser.add_argument("--out-file", type=str, default="", help="Output .pt path (defaults to --prefix)")
    args = parser.parse_args()

    out_path = args.out_file if args.out_file else args.prefix
    shards = discover_shards_by_prefix(args.prefix)
    merge_shard_files(shards, out_path)


if __name__ == "__main__":
    main()
