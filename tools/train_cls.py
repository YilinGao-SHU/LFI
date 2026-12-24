"""DDP training & evaluation script for I-ViT on TinyImageNet (LFI ICCV 2025).

Supports both:
  1. Strict Paper Protocol: --kl-direction paper_kl --supervise-last-k 999 --epochs 50 (strictly frozen backbone+norms)
  2. Superior Engineering Variant: --kl-direction js --unfreeze-norms --color-augment --mixup-alpha 0.4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

import timm
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from lfi.data.datasets import TinyImageNetDataset
from lfi.losses.interaction_kl import InteractionKLLoss
from lfi.models.interaction_vit import InteractionViT


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train I-ViT on TinyImageNet-200")
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--cvlm-path", type=str, default="")
    p.add_argument("--backbone", type=str, default="vit_base_patch16_224.augreg_in21k_ft_in1k")
    p.add_argument("--mode", type=str, default="full", choices=["full", "no_ic", "no_gc", "no_iq", "baseline_vit"])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=128, help="Per-GPU batch size")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--head-lr-mult", type=float, default=1.0)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--kl-weight", type=float, default=1.0)
    p.add_argument("--kl-direction", type=str, default="paper_kl", choices=["paper_kl", "reverse", "forward", "js"])
    p.add_argument("--supervise-last-k", type=int, default=999, help="999 = all layers (paper protocol)")
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--mixup-alpha", type=float, default=0.0)
    p.add_argument("--color-augment", action="store_true", help="Photometric-only aug (zero C_VLM spatial desync)")
    p.add_argument("--unfreeze-norms", action="store_true", help="Engineering variant: also unfreeze LayerNorms")
    p.add_argument("--drop-rate", type=float, default=0.0)
    p.add_argument("--data-ratio", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--max-steps-per-epoch", type=int, default=0, help="For smoke tests only; 0 = full epoch")
    return p.parse_args()


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parent.parent),
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


def sanitize_args(args: argparse.Namespace) -> dict:
    """Strip host-specific absolute directory paths from saved checkpoint metadata."""
    d = vars(args).copy()
    for k in ("data_dir", "cvlm_path", "output_dir"):
        if d.get(k):
            d[k] = os.path.basename(str(d[k]).rstrip("/"))
    d["git_commit"] = get_git_commit()
    return d


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    correct1 = torch.zeros(1, device=device)
    correct5 = torch.zeros(1, device=device)
    total = torch.zeros(1, device=device)
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(imgs)["logits"]
        top5 = logits.topk(5, dim=1).indices
        correct1 += (top5[:, 0] == labels).sum()
        correct5 += (top5 == labels.unsqueeze(1)).any(dim=1).sum()
        total += labels.numel()
    if dist.is_initialized():
        dist.all_reduce(correct1)
        dist.all_reduce(correct5)
        dist.all_reduce(total)
    return (100.0 * correct1 / total).item(), (100.0 * correct5 / total).item()


def main() -> None:
    args = parse_args()

    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        local_rank, rank, world_size = 0, 0, 1
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    set_seed(args.seed + rank)
    out_dir = Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    probe = timm.create_model(args.backbone, pretrained=False)
    data_cfg = timm.data.resolve_model_data_config(probe)
    mean = tuple(data_cfg["mean"])
    std = tuple(data_cfg["std"])
    del probe

    kl_weight = 0.0 if args.mode in ("baseline_vit", "no_ic") else args.kl_weight
    require_cvlm = kl_weight > 0.0

    train_ds = TinyImageNetDataset(
        args.data_dir,
        split="train",
        mean=mean,
        std=std,
        cvlm_path=args.cvlm_path if args.cvlm_path else None,
        require_cvlm=require_cvlm,
        color_augment=args.color_augment,
        data_ratio=args.data_ratio,
        seed=args.seed,
    )
    val_ds = TinyImageNetDataset(args.data_dir, split="valid", mean=mean, std=std)

    train_sampler = DistributedSampler(train_ds, shuffle=True, seed=args.seed) if world_size > 1 else None
    val_sampler = DistributedSampler(val_ds, shuffle=False) if world_size > 1 else None

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=(len(train_ds) >= args.batch_size * world_size),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = InteractionViT(
        backbone_name=args.backbone,
        num_classes=200,
        mode=args.mode,
        pretrained=not args.no_pretrained,
        freeze_backbone=True,
        unfreeze_norms=args.unfreeze_norms,
        supervise_last_k=args.supervise_last_k,
        drop_rate=args.drop_rate,
    ).to(device)
    model.assert_strict_frozen_backbone()
    frozen_sha_before = model.frozen_backbone_checksum()
    total_p, train_p = model.count_params()

    if rank == 0:
        print(
            f"[I-ViT] backbone={args.backbone} mode={args.mode} kl={args.kl_direction}({kl_weight}) "
            f"sup_layers={model.supervise_last_k}/{model.num_blocks} unfreeze_norms={args.unfreeze_norms} "
            f"ratio={args.data_ratio} params={train_p/1e6:.2f}M/{total_p/1e6:.2f}M "
            f"frozen_sha={frozen_sha_before[:12]}",
            flush=True,
        )

    ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else model

    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone.head" in n]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and "backbone.head" not in n]
    param_groups = []
    if other_params:
        param_groups.append({"params": other_params, "lr": args.lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": args.lr * args.head_lr_mult})

    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    ce_loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    kl_loss_fn = InteractionKLLoss(direction=args.kl_direction)

    steps_per_epoch = max(1, len(train_loader))
    if args.max_steps_per_epoch > 0:
        steps_per_epoch = min(steps_per_epoch, args.max_steps_per_epoch)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(args.warmup_epochs * steps_per_epoch, max(1, total_steps // 2))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cos_val = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        min_ratio = args.min_lr / max(args.lr, 1e-12)
        return min_ratio + (1.0 - min_ratio) * cos_val

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_top1 = 0.0
    best_top5 = 0.0
    history: list[dict[str, float]] = []
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        ddp_model.train()
        ce_sum, kl_sum, n_batches = 0.0, 0.0, 0

        for step_idx, batch in enumerate(train_loader):
            if args.max_steps_per_epoch > 0 and step_idx >= args.max_steps_per_epoch:
                break
            imgs = batch["image"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            cvlm = batch["cvlm"].to(device, non_blocking=True)

            use_mixup = args.mixup_alpha > 0.0 and torch.rand(1).item() < 0.5
            if use_mixup:
                lam = float(torch.distributions.Beta(args.mixup_alpha, args.mixup_alpha).sample().item())
                perm = torch.randperm(imgs.size(0), device=device)
                imgs = lam * imgs + (1.0 - lam) * imgs[perm]
                labels_b = labels[perm]
                cvlm_mix = lam * cvlm + (1.0 - lam) * cvlm[perm]
                cvlm_mix = cvlm_mix / cvlm_mix.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            else:
                lam = 1.0
                labels_b = labels
                cvlm_mix = cvlm

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = ddp_model(imgs)
                if use_mixup:
                    loss_ce = lam * ce_loss_fn(out["logits"], labels) + (1.0 - lam) * ce_loss_fn(out["logits"], labels_b)
                else:
                    loss_ce = ce_loss_fn(out["logits"], labels)
                if kl_weight > 0.0 and out["c_agt_list"]:
                    loss_kl = sum(kl_loss_fn(c, cvlm_mix) for c in out["c_agt_list"]) / len(out["c_agt_list"])
                else:
                    loss_kl = torch.zeros((), device=device)
                loss = loss_ce + kl_weight * loss_kl

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            ce_sum += loss_ce.item()
            kl_sum += loss_kl.item()
            n_batches += 1

        top1, top5 = evaluate(ddp_model, val_loader, device)
        dt = time.time() - t0
        if rank == 0:
            rec = {
                "epoch": epoch,
                "loss_ce": round(ce_sum / max(1, n_batches), 4),
                "loss_kl": round(kl_sum / max(1, n_batches), 4),
                "val_top1": round(top1, 2),
                "val_top5": round(top5, 2),
                "sec": round(dt, 1),
            }
            history.append(rec)
            print(
                f"[ep {epoch:02d}/{args.epochs}] ce={rec['loss_ce']:.4f} kl={rec['loss_kl']:.4f} "
                f"val@1={top1:.2f}% val@5={top5:.2f}% ({dt:.1f}s)",
                flush=True,
            )
            if top1 > best_top1:
                best_top1, best_top5 = top1, top5
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "args": sanitize_args(args),
                        "backbone": args.backbone,
                        "mode": args.mode,
                        "unfreeze_norms": args.unfreeze_norms,
                        "supervise_last_k": model.supervise_last_k,
                        "best_top1": best_top1,
                        "best_top5": best_top5,
                        "epoch": epoch,
                    },
                    out_dir / "best.pt",
                )

    frozen_sha_after = model.frozen_backbone_checksum()
    if frozen_sha_after != frozen_sha_before:
        raise RuntimeError(
            f"Frozen backbone weights drifted during training! {frozen_sha_before} != {frozen_sha_after}"
        )

    if rank == 0:
        summary = {
            "backbone": args.backbone,
            "mode": args.mode,
            "kl_direction": args.kl_direction,
            "kl_weight": kl_weight,
            "supervise_last_k": model.supervise_last_k,
            "num_blocks": model.num_blocks,
            "unfreeze_norms": args.unfreeze_norms,
            "color_augment": args.color_augment,
            "data_ratio": args.data_ratio,
            "epochs": args.epochs,
            "seed": args.seed,
            "lr": args.lr,
            "mixup_alpha": args.mixup_alpha,
            "total_params_m": round(total_p / 1e6, 2),
            "trainable_params_m": round(train_p / 1e6, 2),
            "frozen_backbone_verified": True,
            "frozen_backbone_sha256": frozen_sha_after[:16],
            "best_val_top1": round(best_top1, 2),
            "best_val_top5": round(best_top5, 2),
            "git_commit": get_git_commit(),
            "history": history,
        }
        with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(
            f"[DONE] best_val_top1={best_top1:.2f}% best_val_top5={best_top5:.2f}% "
            f"(frozen backbone verified: {frozen_sha_after[:12]}) -> {out_dir}",
            flush=True,
        )

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
