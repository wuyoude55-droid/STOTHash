#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${TS_DATA_ROOT:-$ROOT/../datasets}"
OUT_ROOT="${1:-$ROOT/outputs/cora_longest_prefix}"
PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH PYTHONUNBUFFERED=1
mkdir -p "$OUT_ROOT"
for model in moirai timesfm sundial; do
  for dataset in csi solar weather2k electricity; do
    python -u "$ROOT/experiments/cora_longest_prefix.py" \
      --model "$model" --dataset "$dataset" --data-root "$DATA_ROOT" \
      --output-root "$OUT_ROOT" --batch-size 1 --epochs 15 --patience 2 \
      2>&1 | tee "$OUT_ROOT/${model}_${dataset}.log"
  done
done
