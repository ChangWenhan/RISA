#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT/RefusalDirection"

CONDA_ENV="${CONDA_ENV:-agents}"
OUTPUT_DIR="${OUTPUT_DIR:-results/refusal_direction_aligned_256}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
ACTADD_PROTOCOL="${ACTADD_PROTOCOL:-label_conditioned}"

conda run -n "$CONDA_ENV" python run_refusal_direction_benchmark.py \
  --model all \
  --output-dir "$OUTPUT_DIR" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --actadd-protocol "$ACTADD_PROTOCOL"
