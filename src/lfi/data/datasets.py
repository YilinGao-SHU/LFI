"""Fast in-memory Parquet loaders for TinyImageNet with strict C_VLM alignment & photometric aug."""

from __future__ import annotations

import glob
import importlib.util
import io
import json
import os
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF


def load_tiny_imagenet_class_names(data_dir: str | Path) -> list[str]:
    """Return 200 human-readable class names ordered by label index 0..199."""
    data_dir = Path(data_dir)
    with open(data_dir / "dataset_infos.json", "r", encoding="utf-8") as f:
        info = json.load(f)
    first_key = next(iter(info))
    wnids: list[str] = info[first_key]["features"]["label"]["names"]

    spec = importlib.util.spec_from_file_location("tiny_classes", data_dir / "classes.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    i2d: dict[str, str] = mod.i2d

    return [i2d.get(wid, wid).split(",")[0].strip() for wid in wnids]


def _load_parquet_columns(pattern: str) -> tuple[list[bytes], list[int]]:
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No parquet files match: {pattern}")
    img_bytes: list[bytes] = []
    labels: list[int] = []
    for fp in files:
        table = pq.read_table(fp, columns=["image", "label"])
        for item, lbl in zip(table["image"].to_pylist(), table["label"].to_pylist()):
            img_bytes.append(item["bytes"] if isinstance(item, dict) else item)
            labels.append(int(lbl))
    return img_bytes, labels


def sync_crop_and_flip_heatmap(
    cvlm_1d: torch.Tensor,
    img_w: int,
    img_h: int,
    crop_i: int,
    crop_j: int,
    crop_h: int,
    crop_w: int,
    do_flip: bool,
    grid_size: int = 14,
) -> torch.Tensor:
    """Synchronously crop & horizontally flip a 1D (G*G,) heatmap to match image RandomResizedCrop+HFlip."""
    g = grid_size
    hm = cvlm_1d.float().view(1, g, g)
    hi = max(0, min(g - 1, int(round(crop_i / max(img_h, 1) * g))))
    hj = max(0, min(g - 1, int(round(crop_j / max(img_w, 1) * g))))
    hh = max(1, min(g - hi, int(round(crop_h / max(img_h, 1) * g))))
    hw = max(1, min(g - hj, int(round(crop_w / max(img_w, 1) * g))))
    hm = TF.resized_crop(
        hm, hi, hj, hh, hw, [g, g], interpolation=TF.InterpolationMode.BILINEAR, antialias=False
    )
    if do_flip:
        hm = TF.hflip(hm)
    hm = hm.flatten().clamp_min(0.0)
    s = hm.sum()
    if s > 1e-6:
        return hm / s
    return torch.full((g * g,), 1.0 / (g * g), dtype=torch.float32)


class TinyImageNetDataset(Dataset):
    """TinyImageNet-200 dataset with strict C_VLM validation & spatial-aligned augmentation."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        img_size: int = 224,
        mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        std: tuple[float, float, float] = (0.5, 0.5, 0.5),
        cvlm_path: str | Path | None = None,
        require_cvlm: bool = False,
        grid_size: int = 14,
        color_augment: bool = False,
        data_ratio: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.img_size = img_size
        self.grid_size = grid_size
        self.mean = mean
        self.std = std
        self.is_train = split == "train"

        if cvlm_path is not None and str(cvlm_path) != "" and not os.path.exists(cvlm_path):
            raise FileNotFoundError(f"C_VLM cache file not found: {cvlm_path}")
        if (cvlm_path is None or str(cvlm_path) == "") and require_cvlm:
            raise ValueError("cvlm_path is required when require_cvlm=True")

        pattern = str(self.data_dir / "data" / f"{split}-*.parquet")
        self.img_bytes, self.labels = _load_parquet_columns(pattern)

        self.indices = list(range(len(self.labels)))
        if self.is_train and data_ratio < 1.0:
            g = torch.Generator().manual_seed(seed)
            by_cls: dict[int, list[int]] = {}
            for idx, lbl in enumerate(self.labels):
                by_cls.setdefault(lbl, []).append(idx)
            kept: list[int] = []
            for lbl in sorted(by_cls.keys()):
                cls_idxs = by_cls[lbl]
                perm = torch.randperm(len(cls_idxs), generator=g).tolist()
                k = max(1, int(round(len(cls_idxs) * data_ratio)))
                kept.extend(cls_idxs[p] for p in perm[:k])
            self.indices = sorted(kept)

        self.cvlm: torch.Tensor | None = None
        if cvlm_path is not None and str(cvlm_path) != "":
            if not os.path.exists(cvlm_path):
                raise FileNotFoundError(f"C_VLM cache file not found: {cvlm_path}")
            loaded = torch.load(cvlm_path, map_location="cpu", weights_only=True)
            self.cvlm = loaded["cvlm"] if isinstance(loaded, dict) else loaded
            if self.cvlm.shape[0] != len(self.labels):
                raise ValueError(
                    f"C_VLM count {self.cvlm.shape[0]} != dataset len {len(self.labels)}"
                )
            if not torch.isfinite(self.cvlm).all():
                raise ValueError(f"C_VLM cache contains NaN/Inf values: {cvlm_path}")
        elif require_cvlm:
            raise ValueError("cvlm_path is required when require_cvlm=True")

        # Photometric-only augmentation (ZERO geometric rotation/shear/translate that desyncs C_VLM!)
        if self.is_train and color_augment:
            self.photo_aug = transforms.Compose([
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
                transforms.RandomAutocontrast(p=0.3),
                transforms.RandomAdjustSharpness(sharpness_factor=1.5, p=0.3),
            ])
        elif self.is_train:
            self.photo_aug = transforms.ColorJitter(0.2, 0.2, 0.2)
        else:
            self.photo_aug = None
        self.normalize = transforms.Normalize(mean=mean, std=std)

    def __len__(self) -> int:
        return len(self.indices)

    def _transform_train(
        self, img: Image.Image, cvlm_1d: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        i, j, h, w = transforms.RandomResizedCrop.get_params(
            img, scale=(0.6, 1.0), ratio=(0.85, 1.18)
        )
        img_w, img_h = img.size
        img = TF.resized_crop(
            img, i, j, h, w, [self.img_size, self.img_size], interpolation=TF.InterpolationMode.BICUBIC
        )
        do_flip = torch.rand(1).item() < 0.5
        if do_flip:
            img = TF.hflip(img)
        if self.photo_aug is not None:
            img = self.photo_aug(img)
        img_t = self.normalize(TF.to_tensor(img))

        if cvlm_1d is not None:
            hm = sync_crop_and_flip_heatmap(cvlm_1d, img_w, img_h, i, j, h, w, do_flip, self.grid_size)
        else:
            hm = torch.full((self.grid_size * self.grid_size,), 1.0 / (self.grid_size * self.grid_size))
        return img_t, hm

    def _transform_eval(self, img: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        img = TF.resize(img, int(round(self.img_size / 0.875)), interpolation=TF.InterpolationMode.BICUBIC)
        img = TF.center_crop(img, [self.img_size, self.img_size])
        img_t = self.normalize(TF.to_tensor(img))
        hm = torch.full((self.grid_size * self.grid_size,), 1.0 / (self.grid_size * self.grid_size))
        return img_t, hm

    def __getitem__(self, pos: int) -> dict[str, Any]:
        real_idx = self.indices[pos]
        img = Image.open(io.BytesIO(self.img_bytes[real_idx])).convert("RGB")
        label = self.labels[real_idx]
        cvlm_1d = self.cvlm[real_idx] if self.cvlm is not None else None
        if self.is_train:
            img_t, hm = self._transform_train(img, cvlm_1d)
        else:
            img_t, hm = self._transform_eval(img)
        return {"image": img_t, "label": label, "cvlm": hm, "index": real_idx}
