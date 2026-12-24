"""Audited OOD evaluation on PACS (Art, Cartoon, Photo, Sketch) for TinyImageNet-trained I-ViT.

Reports three strictly separated, non-overlapping protocols:
  1. pacs_zeroshot_7class_proxy: Frozen TinyIN-200 head mapped to PACS-7 via an explicit,
     manually audited, zero-overlap TinyImageNet class-index whitelist (all 7 classes non-empty).
  2. pacs_zeroshot_exact2class: Pure unapproximated zero-shot restricted to the 2 PACS classes
     that literally exist in TinyImageNet-200 (dog, elephant).
  3. pacs_lodo_proto: Leave-One-Domain-Out nearest-centroid prototype transfer over frozen features
     (supervised on 3 PACS source domains, tested on 1 unseen target domain — NOT zero-shot).
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from lfi.data.datasets import load_tiny_imagenet_class_names
from lfi.models.interaction_vit import InteractionViT


PACS_LABELS = ["dog", "elephant", "giraffe", "guitar", "horse", "house", "person"]
DOMAINS = ["art_painting", "cartoon", "photo", "sketch"]

# Explicitly audited, non-overlapping TinyImageNet-200 label indices for PACS-7.
# Note: TinyImageNet-200 contains literal dog & elephant classes, and semantic nearest-proxy
# classes for giraffe (gazelle, camel), guitar (oboe, organ — the only musical instruments),
# horse (ox, bison, bighorn), house (architectural structures), and person (human garments).
AUDITED_PACS_TO_TINY: dict[int, list[int]] = {
    0: [22, 23, 24, 25, 26, 187],  # dog: Yorkshire terrier, golden retriever, Labrador, German shepherd, poodle, Chihuahua
    1: [52],                        # elephant: African elephant
    2: [47, 48],                    # giraffe proxy: gazelle, Arabian camel
    3: [116, 117],                  # guitar proxy: oboe, organ (TinyIN musical instruments)
    4: [44, 45, 46],                # horse proxy: ox, bison, bighorn
    5: [60, 65, 70, 83, 151, 154],  # house proxy: barn, beacon, birdhouse, cliff dwelling, thatch, triumphal arch
    6: [55, 68, 104, 111, 112, 124, 139, 147, 158, 185],  # person proxy: human attire (zero animal overlap!)
}


def validate_pacs_mapping(tiny_names: list[str]) -> dict[str, list[str]]:
    seen: set[int] = set()
    readable: dict[str, list[str]] = {}
    for pid in range(len(PACS_LABELS)):
        idxs = AUDITED_PACS_TO_TINY[pid]
        assert len(idxs) > 0, f"Empty mapping for PACS class {PACS_LABELS[pid]}"
        for idx in idxs:
            assert idx not in seen, f"Overlapping TinyIN index {idx}"
            seen.add(idx)
        readable[PACS_LABELS[pid]] = [f"{i}:{tiny_names[i]}" for i in idxs]
    return readable


class PACSDataset(Dataset):
    def __init__(self, pacs_dir: str, tfm: transforms.Compose) -> None:
        files = sorted(glob.glob(os.path.join(pacs_dir, "data", "*.parquet")))
        if not files:
            raise FileNotFoundError(f"No PACS parquet files in {pacs_dir}/data")
        self.images: list[bytes] = []
        self.domains: list[str] = []
        self.labels: list[int] = []
        for fp in files:
            tbl = pq.read_table(fp)
            for img, dom, lbl in zip(
                tbl["image"].to_pylist(), tbl["domain"].to_pylist(), tbl["label"].to_pylist()
            ):
                self.images.append(img["bytes"] if isinstance(img, dict) else img)
                self.domains.append(str(dom))
                self.labels.append(int(lbl))
        self.tfm = tfm

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = Image.open(io.BytesIO(self.images[idx])).convert("RGB")
        return self.tfm(img), self.labels[idx], self.domains[idx]


@torch.no_grad()
def evaluate_checkpoint(
    ckpt_path: str,
    pacs_dir: str,
    tiny_dir: str,
    device: torch.device,
) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})
    backbone = ckpt.get("backbone", ckpt_args.get("backbone", "vit_base_patch16_224.augreg_in21k_ft_in1k"))
    mode = ckpt.get("mode", ckpt_args.get("mode", "full"))
    unfreeze_norms = ckpt.get("unfreeze_norms", ckpt_args.get("unfreeze_norms", False))

    model = InteractionViT(
        backbone_name=backbone,
        num_classes=200,
        mode=mode,
        pretrained=False,
        freeze_backbone=True,
        unfreeze_norms=unfreeze_norms,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    data_cfg = timm.data.resolve_model_data_config(model.backbone)
    tfm = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=data_cfg["mean"], std=data_cfg["std"]),
    ])

    tiny_names = load_tiny_imagenet_class_names(tiny_dir)
    readable_map = validate_pacs_mapping(tiny_names)

    ds = PACSDataset(pacs_dir, tfm)
    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=8, pin_memory=True)

    all_feats, all_logits, all_labels, all_domains = [], [], [], []
    for imgs, lbls, doms in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            feat = model.backbone.forward_features(imgs)
            feat = model.backbone.forward_head(feat, pre_logits=True)
            logits = model.backbone.head(feat)
        all_feats.append(F.normalize(feat.float(), dim=-1).cpu())
        all_logits.append(logits.float().cpu())
        all_labels.append(lbls)
        all_domains.extend(doms)

    feats = torch.cat(all_feats, dim=0)
    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)

    # 1. Audited 7-class Zero-Shot Proxy
    probs = logits.softmax(dim=-1)
    pacs_scores_7 = torch.stack([probs[:, AUDITED_PACS_TO_TINY[c]].max(dim=-1).values for c in range(7)], dim=-1)
    zs7_preds = pacs_scores_7.argmax(dim=-1)
    zs7_by_dom: dict[str, float] = {}
    for d in DOMAINS:
        m = torch.tensor([dom == d for dom in all_domains])
        zs7_by_dom[d] = round(100.0 * (zs7_preds[m] == labels[m]).float().mean().item(), 2)
    zs7_by_dom["avg"] = round(sum(zs7_by_dom[d] for d in DOMAINS) / len(DOMAINS), 2)

    # 2. Pure 2-class Exact Zero-Shot (dog vs elephant — literally present in TinyImageNet-200)
    pacs_scores_2 = torch.stack([probs[:, AUDITED_PACS_TO_TINY[c]].max(dim=-1).values for c in (0, 1)], dim=-1)
    zs2_preds = pacs_scores_2.argmax(dim=-1)
    zs2_by_dom: dict[str, float] = {}
    for d in DOMAINS:
        m = torch.tensor([dom == d and int(lbl) in (0, 1) for dom, lbl in zip(all_domains, labels)])
        zs2_by_dom[d] = round(100.0 * (zs2_preds[m] == labels[m]).float().mean().item(), 2)
    zs2_by_dom["avg"] = round(sum(zs2_by_dom[d] for d in DOMAINS) / len(DOMAINS), 2)

    # 3. Leave-One-Domain-Out Prototype Transfer (strictly separate from Zero-Shot)
    lodo_by_dom: dict[str, float] = {}
    for target_d in DOMAINS:
        src_m = torch.tensor([dom != target_d for dom in all_domains])
        tgt_m = ~src_m
        protos = []
        for c in range(7):
            cm = src_m & (labels == c)
            protos.append(F.normalize(feats[cm].mean(dim=0, keepdim=True), dim=-1))
        protos_t = torch.cat(protos, dim=0)
        sim = feats[tgt_m] @ protos_t.T
        pred = sim.argmax(dim=-1)
        lodo_by_dom[target_d] = round(100.0 * (pred == labels[tgt_m]).float().mean().item(), 2)
    lodo_by_dom["avg"] = round(sum(lodo_by_dom[d] for d in DOMAINS) / len(DOMAINS), 2)

    return {
        "ckpt": os.path.basename(os.path.dirname(ckpt_path)) + "/" + os.path.basename(ckpt_path),
        "backbone": backbone,
        "mode": mode,
        "audited_pacs_to_tiny_map": readable_map,
        "pacs_zeroshot_7class_proxy": zs7_by_dom,
        "pacs_zeroshot_exact2class": zs2_by_dom,
        "pacs_lodo_proto": lodo_by_dom,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Audited PACS OOD evaluation")
    p.add_argument("--ckpts", nargs="+", required=True)
    p.add_argument("--pacs-dir", type=str, required=True)
    p.add_argument("--tiny-dir", type=str, required=True)
    p.add_argument("--output", type=str, required=True)
    args = p.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    results = []
    for ck in args.ckpts:
        res = evaluate_checkpoint(ck, args.pacs_dir, args.tiny_dir, device)
        results.append(res)
        print(
            f"[OOD] {res['ckpt']} | ZS-7proxy={res['pacs_zeroshot_7class_proxy']['avg']}% "
            f"| ZS-2exact={res['pacs_zeroshot_exact2class']['avg']}% "
            f"| LODO-proto={res['pacs_lodo_proto']['avg']}%",
            flush=True,
        )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
