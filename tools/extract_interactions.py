"""Multi-GPU / Multi-Node LLaVA-1.5-7B C_VLM extractor for TinyImageNet.

Supports both single-node torchrun and multi-node sharding via --node-rank / --num-nodes,
and tools/merge_interactions.py --prefix <output> to combine shard .pt files into one verified cache.
"""

from __future__ import annotations

import argparse
import glob
import io
import os
import time

import torch
import torch.distributed as dist
from PIL import Image

from lfi.data.datasets import _load_parquet_columns, load_tiny_imagenet_class_names
from lfi.vlm.llava_extractor import LLaVAInteractionExtractor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract LLaVA-1.5-7B C_VLM maps for TinyImageNet")
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--llava-dir", type=str, required=True)
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--split", type=str, default="train")
    p.add_argument("--extraction-mode", type=str, default="autonomous", choices=["autonomous", "gt_conditioned"])
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--layer-start", type=int, default=16)
    p.add_argument("--layer-end", type=int, default=28)
    p.add_argument("--target-grid", type=int, default=14)
    p.add_argument("--max-new-tokens", type=int, default=20)
    p.add_argument("--max-samples", type=int, default=0, help="0 = full split")
    p.add_argument("--node-rank", type=int, default=0)
    p.add_argument("--num-nodes", type=int, default=1)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        local_world = dist.get_world_size()
        torch.cuda.set_device(local_rank)
    else:
        local_rank = 0
        local_world = 1

    global_rank = args.node_rank * local_world + local_rank
    global_world = args.num_nodes * local_world

    pattern = os.path.join(args.data_dir, "data", f"{args.split}-*.parquet")
    img_bytes, labels = _load_parquet_columns(pattern)
    class_names = load_tiny_imagenet_class_names(args.data_dir)
    n_total = len(labels) if args.max_samples <= 0 else min(args.max_samples, len(labels))

    if local_rank == 0:
        print(
            f"[extract] node={args.node_rank}/{args.num_nodes} local_world={local_world} "
            f"mode={args.extraction_mode} n_total={n_total} layers=[{args.layer_start},{args.layer_end})",
            flush=True,
        )

    extractor = LLaVAInteractionExtractor(
        model_path=args.llava_dir,
        device=f"cuda:{local_rank}",
        dtype=torch.bfloat16,
        layer_start=args.layer_start,
        layer_end=args.layer_end,
        target_grid=args.target_grid,
        extraction_mode=args.extraction_mode,
        max_new_tokens=args.max_new_tokens,
    )

    my_indices = list(range(global_rank, n_total, global_world))
    local_maps = torch.zeros((len(my_indices), args.target_grid * args.target_grid), dtype=torch.float16)
    sample_texts: list[tuple[int, str]] = []

    t0 = time.time()
    for pos in range(0, len(my_indices), args.batch_size):
        batch_idx = my_indices[pos : pos + args.batch_size]
        imgs = [Image.open(io.BytesIO(img_bytes[i])).convert("RGB") for i in batch_idx]
        if args.extraction_mode == "autonomous":
            maps, texts = extractor.extract_batch_autonomous(imgs)
            if len(sample_texts) < 64:
                for idx_i, txt in zip(batch_idx, texts):
                    if len(sample_texts) < 64:
                        sample_texts.append((idx_i, txt.strip()))
        else:
            names = [class_names[labels[i]] for i in batch_idx]
            maps = extractor.extract_batch(imgs, names)
        local_maps[pos : pos + len(batch_idx)] = maps.half()

        if local_rank == 0 and ((pos // args.batch_size) % 25 == 0 or pos + args.batch_size >= len(my_indices)):
            done = pos + len(batch_idx)
            elapsed = time.time() - t0
            rate = done / max(elapsed, 1e-3)
            eta = (len(my_indices) - done) / max(rate, 1e-3)
            print(
                f"[extract node {args.node_rank} r0] {done}/{len(my_indices)} "
                f"({100.0 * done / len(my_indices):.1f}%) {rate:.1f} img/s/gpu | ETA {eta/60:.1f}m",
                flush=True,
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    if args.num_nodes > 1:
        # Save per-rank shard for lock-free multi-node aggregation
        shard_path = f"{args.output}.shard_{global_rank:03d}_of_{global_world:03d}.pt"
        torch.save(
            {
                "indices": torch.tensor(my_indices, dtype=torch.int64),
                "cvlm": local_maps,
                "sample_texts": sample_texts,
                "n_total": n_total,
                "extraction_mode": args.extraction_mode,
                "layer_start": args.layer_start,
                "layer_end": args.layer_end,
                "target_grid": args.target_grid,
            },
            shard_path,
        )
        if dist.is_initialized():
            dist.barrier()
        if local_rank == 0:
            print(f"[extract node {args.node_rank}] Saved {local_world} shards under {args.output}.shard_*", flush=True)
    else:
        full_maps = torch.zeros((n_total, args.target_grid * args.target_grid), dtype=torch.float16)
        full_maps[my_indices] = local_maps
        if dist.is_initialized():
            full_gpu = full_maps.float().cuda(local_rank)
            dist.all_reduce(full_gpu, op=dist.ReduceOp.SUM)
            full_maps = full_gpu.half().cpu()
        if local_rank == 0:
            torch.save(
                {
                    "cvlm": full_maps,
                    "extraction_mode": args.extraction_mode,
                    "layer_start": args.layer_start,
                    "layer_end": args.layer_end,
                    "target_grid": args.target_grid,
                    "sample_texts": sample_texts,
                },
                args.output,
            )
            print(f"[extract] Saved {full_maps.shape} ({args.extraction_mode}) -> {args.output}", flush=True)

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
