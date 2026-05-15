#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT/OverKill"

CONDA_ENV="${CONDA_ENV:-agents}"
OUTPUT_DIR="${OUTPUT_DIR:-results/overkill_selfcd_256}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
RATIO="${RATIO:-2.5}"
PROMPT_STYLE="${PROMPT_STYLE:-chat_template}"

conda run -n "$CONDA_ENV" python run_selfcd_benchmark.py \
  --model all \
  --output-dir "$OUTPUT_DIR" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --ratio "$RATIO" \
  --prompt-style "$PROMPT_STYLE"
