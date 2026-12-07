#!/bin/bash
# Train several backbones one after another on one GPU (5-fold CV + full-data model each).
# Usage (from the repo root; data in data/):
#   CUDA_VISIBLE_DEVICES=0 nohup bash src/run_queue.sh arabert_large arbertv2 camelbert_msa > queue0.out 2>&1 &
# Set PY to choose the interpreter (default: python).
PY=${PY:-python}
HERE="$(cd "$(dirname "$0")" && pwd)"
for m in "$@"; do
  echo "$(date '+%F %T') START $m on GPU ${CUDA_VISIBLE_DEVICES:-default}"
  "$PY" "$HERE/train_kfold.py" --model "$m"; rc=$?
  echo "$(date '+%F %T') END $m exit=$rc"
done
