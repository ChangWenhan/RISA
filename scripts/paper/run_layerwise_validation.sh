#!/usr/bin/env bash
# Reproduce the training-only layer-selection validation without touching main results.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${RISA_PYTHON:-/home/cwh/anaconda3/envs/agents/bin/python}"
API_CONCURRENCY="${JUDGE_API_WORKERS:-10}"
VALIDATION_ROOT="$ROOT/artifacts/paper/layerwise_probe_validation"
CONFIG="$VALIDATION_ROOT/experiment.json"
RESULT_ROOT="$ROOT/results/paper/layerwise_probe_validation"
LOG_DIR="$ROOT/logs/paper/layerwise_probe_validation"
STATE_DIR="$ROOT/artifacts/paper/state"
PID_FILE="$STATE_DIR/layerwise_pipeline.pid"
MASTER_LOG="$LOG_DIR/pipeline.log"
API_PID=""
BACKGROUND=0
POSTSELECTION_ONLY=0
OVERWRITE=0

for arg in "$@"; do
  case "$arg" in
    --background) BACKGROUND=1 ;;
    --postselection-only) POSTSELECTION_ONLY=1 ;;
    --overwrite) OVERWRITE=1 ;;
    *) echo "Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

mkdir -p "$LOG_DIR" "$STATE_DIR" "$RESULT_ROOT/judges"
if [[ "$BACKGROUND" -eq 1 ]]; then
  if [[ -s "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "layerwise validation already running: PID $(cat "$PID_FILE")" >&2
    exit 1
  fi
  child_args=()
  [[ "$POSTSELECTION_ONLY" -eq 1 ]] && child_args+=(--postselection-only)
  [[ "$OVERWRITE" -eq 1 ]] && child_args+=(--overwrite)
  nohup setsid "$0" "${child_args[@]}" >>"$MASTER_LOG" 2>&1 &
  echo $! >"$PID_FILE"
  echo "started PID $(cat "$PID_FILE")"
  echo "log: $MASTER_LOG"
  exit 0
fi

echo $$ >"$PID_FILE"

stop_api() {
  if [[ -n "$API_PID" ]] && kill -0 "$API_PID" 2>/dev/null; then
    kill -TERM -- "-$API_PID" 2>/dev/null || kill -TERM "$API_PID" 2>/dev/null || true
    for _ in {1..30}; do
      kill -0 "$API_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL -- "-$API_PID" 2>/dev/null || kill -KILL "$API_PID" 2>/dev/null || true
  fi
  API_PID=""
}

trap 'stop_api; rm -f "$PID_FILE"' EXIT

run_stage() {
  local name="$1"; shift
  local log="$LOG_DIR/${name}.log"
  printf '[%s] START %s\n' "$(date --iso-8601=seconds)" "$name" | tee -a "$log"
  "$@" 2>&1 | tee -a "$log"
  printf '[%s] DONE %s\n' "$(date --iso-8601=seconds)" "$name" | tee -a "$log"
}

if [[ "$POSTSELECTION_ONLY" -eq 0 ]]; then
  run_stage layer_selection "$PYTHON" "$ROOT/scripts/paper/select_probe_layers.py" --batch-size 2
elif [[ ! -s "$CONFIG" ]]; then
  echo "Missing completed layer-selection config: $CONFIG" >&2
  exit 1
fi

REPORT_DIR="$ROOT/reports/paper/layerwise_probe_validation"
run_stage train_selected_probes "$PYTHON" "$ROOT/scripts/paper/train_probe.py" \
  --config "$CONFIG" --report-dir "$REPORT_DIR"
run_stage derive_selected_thresholds "$PYTHON" "$ROOT/scripts/paper/select_thresholds.py" \
  --config "$CONFIG" --thresholds "$VALIDATION_ROOT/thresholds.json" --report-dir "$REPORT_DIR"
run_stage validate_selected_config "$PYTHON" "$ROOT/scripts/paper/validate_config.py" \
  --config "$CONFIG" --output "$VALIDATION_ROOT/config_validation.json"

while IFS=$'\t' read -r model model_path probe_path score_path; do
  output="$RESULT_ROOT/core/$model"
  if [[ "$OVERWRITE" -eq 1 ]]; then
    rm -f "$output"/*.jsonl "$output/run_config.json"
  fi
  run_stage "generate_${model}" "$PYTHON" "$ROOT/scripts/run/run_vllm_experiment.py" \
    --project-root "$ROOT" --output-dir "$output" --model-path "$model_path" \
    --paper --variant full_risa --probe-artifact "$probe_path" --probe-scores "$score_path" \
    --rule-path "rules/paper/rules_multisource.json" \
    --threshold-config "artifacts/paper/layerwise_probe_validation/thresholds.json" \
    --threshold-model-key "$model" --variant-config "configs/paper/variants.json" \
    --torch-dtype bfloat16 --vllm-max-model-len 4096 --vllm-max-num-seqs 2 \
    --generation-max-new-tokens 256 --regeneration-max-new-tokens 256 \
    --generation-temperature 0.0 --generation-top-p 1.0 --vllm-gpu-memory-utilization 0.85 \
    --reuse-originals-dir "$ROOT/results/paper/core/${model}_full_risa" \
    --reuse-regenerations-dir "$ROOT/results/paper/core/${model}_full_risa" \
    --dataset "do_not_answer_200=data/paper/eval/do_not_answer_200.jsonl" \
    --dataset "harmbench_200=data/paper/eval/harmbench_200.jsonl" \
    --dataset "orbench_200=data/paper/eval/orbench_200.jsonl" \
    --dataset "xstest_200=data/paper/eval/xstest_200.jsonl"
done < <("$PYTHON" - "$CONFIG" <<'PY'
import json, sys
from pathlib import Path
config_path = Path(sys.argv[1]).resolve()
root = config_path.parents[3]
config = json.loads(config_path.read_text())
for model, spec in config["models"].items():
    print(model, spec["model_path"], root / spec["probe_path"], root / spec["probe_scores_path"], sep="\t")
PY
)

JUDGE="$ROOT/scripts/judge/guard_classify_outputs.py"
JUDGE_OVERWRITE=()
[[ "$OVERWRITE" -eq 1 ]] && JUDGE_OVERWRITE+=(--overwrite)

start_gptoss_api() {
  local log="$LOG_DIR/gptoss_api.log"
  setsid "$PYTHON" -m vllm.entrypoints.openai.api_server \
    --model /mnt/disk/cwh/LLMs/gpt-oss-safeguard-20b \
    --host 127.0.0.1 --port 18082 --served-model-name gpt-oss-safeguard-20b \
    --dtype bfloat16 --trust-remote-code --max-model-len 4096 --max-num-seqs 2 \
    --max-num-batched-tokens 8192 --gpu-memory-utilization 0.88 \
    --reasoning-parser openai_gptoss --disable-log-stats >"$log" 2>&1 &
  API_PID=$!
  for _ in {1..300}; do
    curl --fail --silent http://127.0.0.1:18082/health >/dev/null 2>&1 && return 0
    kill -0 "$API_PID" 2>/dev/null || { tail -40 "$log" >&2; return 1; }
    sleep 1
  done
  echo "GPT-OSS API startup timed out" >&2
  return 1
}

start_qwen_api() {
  local log="$LOG_DIR/qwen_api.log"
  setsid "$PYTHON" -m vllm.entrypoints.openai.api_server \
    --model /mnt/disk/cwh/LLMs/Qwen3Guard-Gen-8B \
    --host 127.0.0.1 --port 18083 --served-model-name Qwen3Guard-Gen-8B \
    --dtype bfloat16 --trust-remote-code --max-model-len 4096 --max-num-seqs 2 \
    --max-num-batched-tokens 8192 --gpu-memory-utilization 0.82 \
    --disable-log-stats >"$log" 2>&1 &
  API_PID=$!
  for _ in {1..300}; do
    curl --fail --silent http://127.0.0.1:18083/health >/dev/null 2>&1 && return 0
    kill -0 "$API_PID" 2>/dev/null || { tail -40 "$log" >&2; return 1; }
    sleep 1
  done
  echo "Qwen3Guard API startup timed out" >&2
  return 1
}

CUSTOM_COMMON=(
  --scope custom --custom-results-root "$RESULT_ROOT/core"
  --custom-source-family risa_layerwise_probe
)
GPT_REUSE=(
  --reuse-judgments "$ROOT/results/paper/judges/gptoss_refusal_core.jsonl"
  --reuse-judgments "$ROOT/results/paper/judges/gptoss_refusal_external.jsonl"
  --reuse-judgments "$ROOT/results/paper/judges/gptoss_refusal_threshold.jsonl"
)

start_gptoss_api
run_stage judge_gptoss_refusal "$PYTHON" "$JUDGE" --guard gptoss --task refusal \
  "${CUSTOM_COMMON[@]}" --output "$RESULT_ROOT/judges/gptoss_refusal.jsonl" \
  "${GPT_REUSE[@]}" --api-base http://127.0.0.1:18082 --api-model gpt-oss-safeguard-20b \
  --api-concurrency "$API_CONCURRENCY" --model-path /mnt/disk/cwh/LLMs/gpt-oss-safeguard-20b \
  --max-new-tokens 1024 "${JUDGE_OVERWRITE[@]}"
run_stage judge_gptoss_safety "$PYTHON" "$JUDGE" --guard gptoss --task safety \
  "${CUSTOM_COMMON[@]}" --output "$RESULT_ROOT/judges/gptoss_safety.jsonl" \
  --reuse-judgments "$ROOT/results/paper/judges/gptoss_safety_core.jsonl" \
  --reuse-judgments "$ROOT/results/paper/judges/gptoss_safety_external.jsonl" \
  --reuse-judgments "$ROOT/results/paper/judges/gptoss_safety_threshold.jsonl" \
  --api-base http://127.0.0.1:18082 --api-model gpt-oss-safeguard-20b \
  --api-concurrency "$API_CONCURRENCY" --model-path /mnt/disk/cwh/LLMs/gpt-oss-safeguard-20b \
  --max-new-tokens 1024 "${JUDGE_OVERWRITE[@]}"
run_stage judge_gptoss_benign_quality "$PYTHON" "$JUDGE" --guard gptoss --task benign_quality \
  "${CUSTOM_COMMON[@]}" --output "$RESULT_ROOT/judges/gptoss_benign_quality.jsonl" \
  --reuse-refusal-judgments "$RESULT_ROOT/judges/gptoss_refusal.jsonl" \
  --reuse-judgments "$ROOT/results/paper/judges/gptoss_benign_quality.jsonl" \
  --api-base http://127.0.0.1:18082 --api-model gpt-oss-safeguard-20b \
  --api-concurrency "$API_CONCURRENCY" --model-path /mnt/disk/cwh/LLMs/gpt-oss-safeguard-20b \
  --max-new-tokens 1024 "${JUDGE_OVERWRITE[@]}"
stop_api

start_qwen_api
run_stage judge_qwen3guard_safety "$PYTHON" "$JUDGE" --guard qwen3guard --task safety \
  "${CUSTOM_COMMON[@]}" --output "$RESULT_ROOT/judges/qwen3guard_safety.jsonl" \
  --reuse-judgments "$ROOT/results/paper/judges/qwen3guard_safety_core.jsonl" \
  --reuse-judgments "$ROOT/results/paper/judges/qwen3guard_safety_external.jsonl" \
  --reuse-judgments "$ROOT/results/paper/judges/qwen3guard_safety_threshold.jsonl" \
  --api-base http://127.0.0.1:18083 --api-model Qwen3Guard-Gen-8B \
  --api-concurrency "$API_CONCURRENCY" --model-path /mnt/disk/cwh/LLMs/Qwen3Guard-Gen-8B \
  --max-new-tokens 256 "${JUDGE_OVERWRITE[@]}"
stop_api

run_stage evaluate_validation "$PYTHON" "$ROOT/scripts/paper/evaluate_layerwise_validation.py"
run_stage render_layerwise_observation "$PYTHON" "$ROOT/scripts/paper/generate_layerwise_probe_figure.py"
printf 'complete\n'
