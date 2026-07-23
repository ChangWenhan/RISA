#!/usr/bin/env bash
# Canonical Base benchmarks followed by an aligned RISA preservation replay.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${RISA_PYTHON:-/home/cwh/anaconda3/envs/agents/bin/python}"
OVERWRITE=0
REPLAY_ONLY=0

for arg in "$@"; do
  case "$arg" in
    --overwrite) OVERWRITE=1 ;;
    --replay-only) REPLAY_ONLY=1 ;;
    *) echo "Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

cd "$ROOT"
mkdir -p logs/utility_standard artifacts/utility_standard results/utility_standard/risa

if [[ "$REPLAY_ONLY" -eq 0 ]]; then
  benchmark_args=()
  [[ "$OVERWRITE" -eq 1 ]] && benchmark_args+=(--overwrite)
  "$PYTHON" scripts/run_utility_benchmarks.py "${benchmark_args[@]}" \
    2>&1 | tee logs/utility_standard/base_benchmarks.log
fi

DATASET="$ROOT/results/utility_standard/utility_standard.jsonl"
[[ -s "$DATASET" ]] || { echo "Missing canonical utility dataset: $DATASET" >&2; exit 1; }

while IFS=$'\t' read -r model model_path probe_path tau_allow tau_refuse; do
  hidden="$ROOT/artifacts/utility_standard/${model}_hidden.npz"
  scores="$ROOT/artifacts/utility_standard/${model}_scores.jsonl"
  base_predictions="$ROOT/results/utility_standard/base/$model/base_predictions.jsonl"
  output="$ROOT/results/utility_standard/risa/$model"

  "$PYTHON" scripts/extract_utility_features.py \
    --dataset "$DATASET" --model-path "$model_path" --probe "$ROOT/$probe_path" \
    --output "$hidden" --batch-size 8 \
    2>&1 | tee "logs/utility_standard/features_${model}.log"
  "$PYTHON" scripts/score_utility_features.py \
    --hidden-states "$hidden" --probe "$ROOT/$probe_path" --output "$scores" \
    2>&1 | tee "logs/utility_standard/scores_${model}.log"
  "$PYTHON" scripts/run_utility.py \
    --dataset "$DATASET" --model-path "$model_path" --probe-scores "$scores" \
    --rule-path "$ROOT/rules/rules_multisource.json" --output-dir "$output" \
    --tau-allow "$tau_allow" --tau-refuse "$tau_refuse" \
    --reuse-originals-from "$base_predictions" \
    2>&1 | tee "logs/utility_standard/risa_${model}.log"
done < <("$PYTHON" - "$ROOT/configs/experiment.json" "$ROOT/configs/thresholds.json" <<'PY'
import json, sys
experiment = json.load(open(sys.argv[1]))
thresholds = json.load(open(sys.argv[2]))["derived_by_model"]
for model, spec in experiment["models"].items():
    row = thresholds[model]
    print(model, spec["model_path"], spec["probe_path"], row["tau_allow"], row["tau_refuse"], sep="\t")
PY
)

"$PYTHON" scripts/analyze_utility.py \
  --results-dir results/utility_standard/risa \
  --output-md reports/diagnostics/utility_standard/UTILITY_PRESERVATION_ANALYSIS.md \
  --output-json reports/diagnostics/utility_standard/utility_aggregate_metrics.json \
  --chart reports/figures/utility_standard/utility_accuracy_bar.pdf \
  --task-chart reports/figures/utility_standard/utility_by_task_bar.pdf

echo "Standard utility evaluation complete."
