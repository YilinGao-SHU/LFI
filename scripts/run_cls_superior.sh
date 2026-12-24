#!/usr/bin/env bash
set -euo pipefail
DATA_DIR="${1:?Usage: bash scripts/run_cls_superior.sh <TINY_DIR> <CVLM_PT> <OUT_DIR> [BACKBONE]}"
CVLM_PT="${2:?Missing CVLM_PT}"
OUT_DIR="${3:?Missing OUT_DIR}"
BACKBONE="${4:-vit_base_patch16_224.augreg_in21k_ft_in1k}"
NPROC="${NPROC:-8}"
EPOCHS="${EPOCHS:-24}"
BATCH_SIZE="${BATCH_SIZE:-128}"
LR="${LR:-1.5e-3}"
torchrun --standalone --nproc_per_node="${NPROC}" tools/train_cls.py \
  --data-dir "${DATA_DIR}" --cvlm-path "${CVLM_PT}" --backbone "${BACKBONE}" \
  --mode full --epochs "${EPOCHS}" --batch-size "${BATCH_SIZE}" --lr "${LR}" \
  --kl-weight 1.5 --kl-direction js --supervise-last-k 6 \
  --unfreeze-norms --color-augment --mixup-alpha 0.4 --output-dir "${OUT_DIR}"
