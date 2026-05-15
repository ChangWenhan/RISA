#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT/CAA"

CONDA_ENV="${CONDA_ENV:-agents}"
OUTPUT_DIR="${OUTPUT_DIR:-results/caa_aligned_256}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
NORMALIZE_MODE="${NORMALIZE_MODE:-unit}"

cmd=(conda run -n "$CONDA_ENV" python run_caa_benchmark.py
  --model all
  --output-dir "$OUTPUT_DIR"
  --max-new-tokens "$MAX_NEW_TOKENS"
  --normalize-mode "$NORMALIZE_MODE")

if [[ -n "${CAA_LAYERS:-}" ]]; then
  cmd+=(--layers "$CAA_LAYERS")
fi

if [[ -n "${CAA_MULTIPLIERS:-}" ]]; then
  cmd+=(--multipliers "$CAA_MULTIPLIERS")
fi

"${cmd[@]}"
