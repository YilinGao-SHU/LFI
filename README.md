# Knowledge Transfer from Interaction Learning

Official PyTorch implementation of **[Knowledge Transfer from Interaction Learning](https://openaccess.thecvf.com/content/ICCV2025/papers/Gao_Knowledge_Transfer_from_Interaction_Learning_ICCV_2025_paper.pdf)** (ICCV 2025).

**Authors:** Yilin Gao, Kangyi Chen, Zhongxing Peng, Hengjie Lu, Shugong Xu

## Overview

**Learning from Interactions (LFI / I-ViT)** transfers cross-modal interaction dynamics from pretrained Vision-Language Models (**LLaVA-1.5-7B**) into frozen Vision Transformers (`augreg_in21k_ft_in1k`). Rather than distilling only final task predictions, LFI explicitly models layer-wise visual interaction processes via:

- **Interaction Queries (`IQ`)** that maintain persistent visual relationships across transformer blocks,
- **Gated Control Networks (`GCN`)** that modulate frozen backbone representations with minimal trainable parameters, and
- **Interaction Alignment (`IC`)** supervised directly by cross-modal attention patterns extracted autonomously from a VLM.

## Installation

```bash
git clone https://github.com/YilinGao-SHU/LFI.git
cd LFI
pip install -e ".[dev]"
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
- **Pretrained Models** — local `llava-hf/llava-1.5-7b-hf` (`<LLAVA_DIR>`, required only for VLM interaction extraction) and `timm` ViT backbones.

## Pretrained Checkpoints

Download the released weights from [Release v1.0.0](https://github.com/YilinGao-SHU/LFI/releases/tag/v1.0.0) into `checkpoints/`:

| File | Size | Backbone | Description |
|---|---:|---|---|
| [`ivit_s_best.pt`](https://github.com/YilinGao-SHU/LFI/releases/download/v1.0.0/ivit_s_best.pt) | 90.4 MB | `vit_small_patch16_224.augreg_in21k_ft_in1k` | I-ViT-S/16 (frozen backbone + IQ/GCN) |
| [`ivit_b_best.pt`](https://github.com/YilinGao-SHU/LFI/releases/download/v1.0.0/ivit_b_best.pt) | 355.6 MB | `vit_base_patch16_224.augreg_in21k_ft_in1k` | I-ViT-B/16 (frozen backbone + IQ/GCN) |
| [`ivit_l_best.pt`](https://github.com/YilinGao-SHU/LFI/releases/download/v1.0.0/ivit_l_best.pt) | 1.23 GB | `vit_large_patch16_224.augreg_in21k_ft_in1k` | I-ViT-L/16 (frozen backbone + IQ/GCN) |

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
# I-ViT-S/16
bash scripts/run_cls_superior.sh <TINY_DIR> outputs/cvlm_autonomous.pt outputs/ivit_s vit_small_patch16_224.augreg_in21k_ft_in1k

# I-ViT-B/16
bash scripts/run_cls_superior.sh <TINY_DIR> outputs/cvlm_autonomous.pt outputs/ivit_b vit_base_patch16_224.augreg_in21k_ft_in1k

# I-ViT-L/16
EPOCHS=18 BATCH_SIZE=64 LR=8e-4 bash scripts/run_cls_superior.sh <TINY_DIR> outputs/cvlm_autonomous.pt outputs/ivit_l vit_large_patch16_224.augreg_in21k_ft_in1k
```

### 3. Evaluate PACS OOD

```bash
bash scripts/run_ood.sh <PACS_DIR> <TINY_DIR> outputs/pacs_ood.json \
  checkpoints/ivit_s_best.pt checkpoints/ivit_b_best.pt checkpoints/ivit_l_best.pt
```

### 4. Tests

```bash
PYTHONPATH=src python3 -m pytest -q tests/
```

## Citation

If you find this work useful for your research, please cite our paper:

```bibtex
@InProceedings{Gao_2025_ICCV,
  author    = {Gao, Yilin and Chen, Kangyi and Peng, Zhongxing and Lu, Hengjie and Xu, Shugong},
  title     = {Knowledge Transfer from Interaction Learning},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  month     = {October},
  year      = {2025},
  pages     = {3585-3595}
}
```

## License

This project is released under the [MIT License](LICENSE).
