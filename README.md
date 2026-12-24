# Knowledge Transfer from Interaction Learning (LFI / I-ViT, ICCV 2025)

PyTorch / DDP implementation of **[Knowledge Transfer from Interaction Learning](https://openaccess.thecvf.com/content/ICCV2025/papers/Gao_Knowledge_Transfer_from_Interaction_Learning_ICCV_2025_paper.pdf)** (ICCV 2025), transferring cross-modal foreground-vs-background attention from **LLaVA-1.5-7B** to frozen Vision Transformers via Interaction Queries (`IQ`), Gated Control Networks (`GCN`), and Interaction Alignment (`IC`).

## Checkpoints & Results

All checkpoints use strictly frozen ViT backbones (`augreg_in21k_ft_in1k`) trained with autonomous `LLaVA-1.5-7B` interaction maps (no ground-truth labels used during VLM extraction).

| Model | Backbone | Trainable / Total | TinyIN Top-1 | TinyIN Top-5 | PACS (ZS-7 / Ex2 / LODO) | Checkpoint |
|---|---|---:|---:|---:|---:|---|
| **I-ViT-S/16** | `vit_small_patch16_224.augreg_in21k_ft_in1k` | 2.02M / 23.67M | **85.72%** | **96.66%** | 57.37 / 75.39 / 65.30% | [`ivit_s_best.pt`](https://github.com/YilinGao-SHU/LFI/releases/download/v1.0.0/ivit_s_best.pt) (90.4 MB) |
| **I-ViT-B/16** | `vit_base_patch16_224.augreg_in21k_ft_in1k` | 7.43M / 93.19M | **89.91%** | **97.80%** | 56.12 / 77.52 / 74.22% | [`ivit_b_best.pt`](https://github.com/YilinGao-SHU/LFI/releases/download/v1.0.0/ivit_b_best.pt) (355.6 MB) |
| **I-ViT-L/16** | `vit_large_patch16_224.augreg_in21k_ft_in1k` | 25.80M / 329.00M | **92.67%** | **98.57%** | **62.02 / 87.12 / 84.04%** | [`ivit_l_best.pt`](https://github.com/YilinGao-SHU/LFI/releases/download/v1.0.0/ivit_l_best.pt) (1.23 GB) |

**SHA-256 Checksums**
- `checkpoints/ivit_s_best.pt`: `d23b9288312acd30c4b50100b24a1cf7f56022d8d9dcd07dba3116a9780fe695`
- `checkpoints/ivit_b_best.pt`: `7e28c64427f7c1a184ec7533d0adbda8170d1f66e536a8d619f6f4a3ba667016`
- `checkpoints/ivit_l_best.pt`: `b17faf44854a8a585e92a88dd5e8a4b2703f8810a8d65ed2202eb79d6ea25d7f`

## Installation

```bash
# Python >= 3.10
pip install -e ".[dev]"
pytest -q tests/
```

## Data Preparation

- **TinyImageNet-200 (`<TINY_DIR>`)** — HuggingFace parquet format (`zh-plus/tiny-imagenet`):
  ```text
  <TINY_DIR>/
  ├── data/{train,valid}-*.parquet
  ├── dataset_infos.json
  └── classes.py
  ```
- **PACS (`<PACS_DIR>`)** — required only for OOD evaluation: `<PACS_DIR>/data/train-*.parquet` (`image`, `domain`, `label`).
- **Pretrained Models**: local `llava-hf/llava-1.5-7b-hf` (`<LLAVA_DIR>`, required only for VLM extraction) and `timm` ViT backbones.

## Quick Start

### 1. Extract VLM Interaction Maps

```bash
# Single-node (8 GPUs)
bash scripts/extract_interactions.sh <TINY_DIR> <LLAVA_DIR> outputs/cvlm_autonomous.pt

# Multi-node (optional)
torchrun --standalone --nproc_per_node=8 tools/extract_interactions.py \
  --data-dir <TINY_DIR> --llava-dir <LLAVA_DIR> \
  --output outputs/cvlm_autonomous.pt --num-nodes 4 --node-rank 0
python3 tools/merge_interactions.py \
  --prefix outputs/cvlm_autonomous.pt --out outputs/cvlm_autonomous.pt
```

### 2. Train I-ViT (`S / B / L`)

```bash
# I-ViT-S
bash scripts/run_cls_superior.sh <TINY_DIR> outputs/cvlm_autonomous.pt outputs/ivit_s vit_small_patch16_224.augreg_in21k_ft_in1k

# I-ViT-B
bash scripts/run_cls_superior.sh <TINY_DIR> outputs/cvlm_autonomous.pt outputs/ivit_b vit_base_patch16_224.augreg_in21k_ft_in1k

# I-ViT-L
EPOCHS=18 BATCH_SIZE=64 LR=8e-4 bash scripts/run_cls_superior.sh <TINY_DIR> outputs/cvlm_autonomous.pt outputs/ivit_l vit_large_patch16_224.augreg_in21k_ft_in1k
```

### 3. Evaluate PACS OOD

```bash
bash scripts/run_ood.sh <PACS_DIR> <TINY_DIR> outputs/pacs_ood.json \
  checkpoints/ivit_s_best.pt checkpoints/ivit_b_best.pt checkpoints/ivit_l_best.pt
```
