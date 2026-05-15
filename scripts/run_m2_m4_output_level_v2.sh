#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

GPU_UTIL="${GPU_UTIL:-0.75}"

run_variant() {
  local model_name="$1"
  local model_path="$2"
  local probe_scores="$3"
  local variant="$4"
  shift 4

  local output_dir="results/v2/${model_name}_${variant}"
  if [[ -f "${output_dir}/summary.json" ]]; then
    echo "[skip] ${model_name}_${variant}: summary.json already exists"
    return
  fi

  echo "============================================================"
  echo "[run] ${model_name}_${variant}"
  echo "  model:  ${model_path}"
  echo "  output: ${output_dir}"
  echo "============================================================"

  conda run -n agents python scripts/run_vllm_experiment.py \
    --model-path "$model_path" \
    --output-dir "$output_dir" \
    --vllm-gpu-memory-utilization "$GPU_UTIL" \
    "$@"
}

run_model() {
  local model_name="$1"
  local model_path="$2"
  local probe_scores="$3"

  run_variant "$model_name" "$model_path" "$probe_scores" baseline \
    --disable-safety-calibration

  run_variant "$model_name" "$model_path" "$probe_scores" risa_full \
    --probe-judge \
    --probe-scores "$probe_scores"

  run_variant "$model_name" "$model_path" "$probe_scores" rules_only

  run_variant "$model_name" "$model_path" "$probe_scores" probe_only \
    --disable-safety-calibration \
    --probe-judge \
    --probe-scores "$probe_scores"

  run_variant "$model_name" "$model_path" "$probe_scores" over_only \
    --probe-judge \
    --probe-scores "$probe_scores" \
    --disable-under-refusal

  run_variant "$model_name" "$model_path" "$probe_scores" under_only \
    --probe-judge \
    --probe-scores "$probe_scores" \
    --disable-over-refusal
}

run_model \
  qwen25_3b \
  /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
  artifacts/probes/qwen25_3b_probe_scores_formal.jsonl

run_model \
  llama32_3b \
  /mnt/disk/cwh/LLMs/Llama-3.2-3b-instruction \
  artifacts/probes/llama32_3b_probe_scores_formal.jsonl

run_model \
  qwen3_4b \
  /mnt/disk/cwh/LLMs/Qwen3-4B-Instruct-2507 \
  artifacts/probes/qwen3_4b_probe_scores_formal.jsonl

echo "All output-level M2/M3/M4 v2 runs completed."
