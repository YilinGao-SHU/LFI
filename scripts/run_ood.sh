#!/usr/bin/env bash
set -euo pipefail
PACS_DIR="${1:?Usage: bash scripts/run_ood.sh <PACS_DIR> <TINY_DIR> <OUT_JSON> <CKPT1> [CKPT2...]}"
TINY_DIR="${2:?Missing TINY_DIR}"
OUT_JSON="${3:?Missing OUT_JSON}"
shift 3
python3 tools/eval_ood.py --pacs-dir "${PACS_DIR}" --tiny-dir "${TINY_DIR}" --output "${OUT_JSON}" --ckpts "$@"
