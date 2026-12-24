#!/usr/bin/env bash
set -euo pipefail
DATA_DIR="${1:?Usage: bash scripts/extract_interactions.sh <TINY_DIR> <LLAVA_DIR> <OUT_PT>}"
LLAVA_DIR="${2:?Missing LLAVA_DIR}"
OUT_PT="${3:?Missing OUT_PT}"
NPROC="${NPROC:-8}"
BATCH_SIZE="${BATCH_SIZE:-16}"
torchrun --standalone --nproc_per_node="${NPROC}" tools/extract_interactions.py \
  --data-dir "${DATA_DIR}" --llava-dir "${LLAVA_DIR}" --output "${OUT_PT}" \
  --extraction-mode autonomous --batch-size "${BATCH_SIZE}" --layer-start 16 --layer-end 28
