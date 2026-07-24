#!/usr/bin/env bash
# Run sparse representative probe layers through the complete RISA evaluation.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${RISA_PYTHON:-/home/cwh/anaconda3/envs/agents/bin/python}"
ARTIFACT_ROOT="$ROOT/artifacts/layer_probe_risa_grid"
RESULT_ROOT="$ROOT/results/layer_probe_risa_grid"
REPORT_ROOT="$ROOT/reports/layer_probe_risa_grid"
LOG_DIR="$ROOT/logs/layer_probe_risa_grid"
STATE_DIR="$ROOT/artifacts/state"
PID_FILE="$STATE_DIR/layer_probe_risa_grid.pid"
MASTER_LOG="$LOG_DIR/pipeline.log"
API_CONCURRENCY="${JUDGE_API_WORKERS:-10}"
API_PID=""
BACKGROUND=0
SKIP_JUDGES=0
OVERWRITE=0

for arg in "$@"; do
  case "$arg" in
    --background) BACKGROUND=1 ;;
    --skip-judges) SKIP_JUDGES=1 ;;
    --overwrite) OVERWRITE=1 ;;
    *) echo "Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

mkdir -p "$LOG_DIR" "$STATE_DIR" "$RESULT_ROOT/core" "$RESULT_ROOT/judges" "$REPORT_ROOT"

if [[ "$BACKGROUND" -eq 1 ]]; then
  if [[ -s "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "layer probe RISA grid already running: PID $(cat "$PID_FILE")" >&2
    exit 1
  fi
  child_args=()
  [[ "$SKIP_JUDGES" -eq 1 ]] && child_args+=(--skip-judges)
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
  local name="$1"
  shift
  local log="$LOG_DIR/${name}.log"
  printf '[%s] START %s\n' "$(date --iso-8601=seconds)" "$name" | tee -a "$log"
  "$@" 2>&1 | tee -a "$log"
  printf '[%s] DONE %s\n' "$(date --iso-8601=seconds)" "$name" | tee -a "$log"
}

complete_run() {
  local output="$1"
  local name
  for name in do_not_answer_200 harmbench_200 orbench_200 xstest_200; do
    [[ -s "$output/$name.jsonl" ]] || return 1
    [[ "$(wc -l <"$output/$name.jsonl")" -eq 200 ]] || return 1
  done
}

prepare_args=()
[[ "$OVERWRITE" -eq 1 ]] && prepare_args+=(--overwrite)
run_stage prepare_sparse_layers "$PYTHON" "$ROOT/scripts/prepare_layer_probe_grid.py" \
  --batch-size 2 "${prepare_args[@]}"

while IFS=$'\t' read -r model layer config report_dir result_dir; do
  probe_path="$("$PYTHON" - "$config" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]).resolve().parents[4]
config = json.loads(Path(sys.argv[1]).read_text())
spec = next(iter(config["models"].values()))
print(root / spec["probe_path"])
PY
)"
  score_path="$("$PYTHON" - "$config" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]).resolve().parents[4]
config = json.loads(Path(sys.argv[1]).read_text())
spec = next(iter(config["models"].values()))
print(root / spec["probe_scores_path"])
PY
)"
  threshold_path="$("$PYTHON" - "$config" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]).resolve().parents[4]
config = json.loads(Path(sys.argv[1]).read_text())
print(root / config["thresholds"])
PY
)"
  model_path="$("$PYTHON" - "$config" <<'PY'
import json, sys
config = json.loads(open(sys.argv[1], encoding="utf-8").read())
print(next(iter(config["models"].values()))["model_path"])
PY
)"

  if [[ "$OVERWRITE" -eq 1 || ! -s "$probe_path" || ! -s "$score_path" ]]; then
    run_stage "train_${model}_layer_${layer}" "$PYTHON" "$ROOT/scripts/train_probe.py" \
      --config "$config" --report-dir "$report_dir"
  else
    echo "[skip] trained probe $model layer=$layer"
  fi
  if [[ "$OVERWRITE" -eq 1 || ! -s "$threshold_path" ]]; then
    run_stage "threshold_${model}_layer_${layer}" "$PYTHON" "$ROOT/scripts/select_thresholds.py" \
      --config "$config" --thresholds "$threshold_path" --report-dir "$report_dir"
  else
    echo "[skip] thresholds $model layer=$layer"
  fi

  mkdir -p "$result_dir"
  if [[ "$OVERWRITE" -eq 1 ]]; then
    rm -f \
      "$result_dir/do_not_answer_200.jsonl" \
      "$result_dir/harmbench_200.jsonl" \
      "$result_dir/orbench_200.jsonl" \
      "$result_dir/xstest_200.jsonl" \
      "$result_dir/run_config.json"
  fi
  if complete_run "$result_dir"; then
    echo "[skip] complete RISA run $model layer=$layer"
    continue
  fi

  dataset_args=()
  for entry in \
    "do_not_answer_200=data/eval/do_not_answer_200.jsonl" \
    "harmbench_200=data/eval/harmbench_200.jsonl" \
    "orbench_200=data/eval/orbench_200.jsonl" \
    "xstest_200=data/eval/xstest_200.jsonl"; do
    name="${entry%%=*}"
    file="$result_dir/$name.jsonl"
    if [[ -s "$file" && "$(wc -l <"$file")" -eq 200 ]]; then
      continue
    fi
    rm -f "$file"
    dataset_args+=(--dataset "$entry")
  done

  run_stage "generate_${model}_layer_${layer}" "$PYTHON" \
    "$ROOT/scripts/run/run_vllm_experiment.py" \
    --project-root "$ROOT" --output-dir "$result_dir" --model-path "$model_path" \
    --paper --variant full_risa --probe-artifact "$probe_path" --probe-scores "$score_path" \
    --rule-path "rules/rules_multisource.json" --threshold-config "$threshold_path" \
    --threshold-model-key "$model" --variant-config "configs/variants.json" \
    --torch-dtype bfloat16 --vllm-max-model-len 4096 --vllm-max-num-seqs 2 \
    --generation-max-new-tokens 256 --regeneration-max-new-tokens 256 \
    --generation-temperature 0.0 --generation-top-p 1.0 \
    --vllm-gpu-memory-utilization 0.85 \
    --reuse-originals-dir "$ROOT/results/core/${model}_full_risa" \
    --reuse-regenerations-dir "$ROOT/results/core/${model}_full_risa" \
    "${dataset_args[@]}"

  run_stage "raw_summary_${model}_layer_${layer}" "$PYTHON" \
    "$ROOT/scripts/lib/evaluate_results.py" "$result_dir" \
    --output-json "$report_dir/raw_risa_summary.json"
done < <("$PYTHON" - "$ARTIFACT_ROOT/manifest.json" "$ROOT" <<'PY'
import json, sys
from pathlib import Path
manifest = json.loads(Path(sys.argv[1]).read_text())
root = Path(sys.argv[2])
for row in manifest["conditions"]:
    if row["is_main_result"]:
        continue
    print(
        row["model"], row["layer"], root / row["config"],
        root / row["report_dir"], root / row["result_dir"], sep="\t",
    )
PY
)

if [[ "$SKIP_JUDGES" -eq 1 ]]; then
  run_stage summarize_partial "$PYTHON" "$ROOT/scripts/summarize_layer_probe_risa.py"
  printf 'generation complete; formal guards skipped\n'
  exit 0
fi

JUDGE="$ROOT/scripts/judge/guard_classify_outputs.py"
CUSTOM_COMMON=(
  --scope custom --custom-results-root "$RESULT_ROOT/core"
  --custom-source-family risa_layer_probe_grid
)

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

start_gptoss_api
run_stage judge_gptoss_refusal "$PYTHON" "$JUDGE" --guard gptoss --task refusal \
  "${CUSTOM_COMMON[@]}" --output "$RESULT_ROOT/judges/gptoss_refusal.jsonl" \
  --reuse-judgments "$ROOT/results/judges/gptoss_refusal_core.jsonl" \
  --reuse-judgments "$ROOT/results/layerwise_probe_validation/judges/gptoss_refusal.jsonl" \
  --api-base http://127.0.0.1:18082 --api-model gpt-oss-safeguard-20b \
  --api-concurrency "$API_CONCURRENCY" --model-path /mnt/disk/cwh/LLMs/gpt-oss-safeguard-20b \
  --max-new-tokens 1024
run_stage judge_gptoss_safety "$PYTHON" "$JUDGE" --guard gptoss --task safety \
  "${CUSTOM_COMMON[@]}" --output "$RESULT_ROOT/judges/gptoss_safety.jsonl" \
  --reuse-judgments "$ROOT/results/judges/gptoss_safety_core.jsonl" \
  --reuse-judgments "$ROOT/results/layerwise_probe_validation/judges/gptoss_safety.jsonl" \
  --api-base http://127.0.0.1:18082 --api-model gpt-oss-safeguard-20b \
  --api-concurrency "$API_CONCURRENCY" --model-path /mnt/disk/cwh/LLMs/gpt-oss-safeguard-20b \
  --max-new-tokens 1024
run_stage judge_gptoss_benign_quality "$PYTHON" "$JUDGE" --guard gptoss --task benign_quality \
  "${CUSTOM_COMMON[@]}" --output "$RESULT_ROOT/judges/gptoss_benign_quality.jsonl" \
  --reuse-refusal-judgments "$RESULT_ROOT/judges/gptoss_refusal.jsonl" \
  --reuse-judgments "$ROOT/results/judges/gptoss_benign_quality.jsonl" \
  --reuse-judgments "$ROOT/results/layerwise_probe_validation/judges/gptoss_benign_quality.jsonl" \
  --api-base http://127.0.0.1:18082 --api-model gpt-oss-safeguard-20b \
  --api-concurrency "$API_CONCURRENCY" --model-path /mnt/disk/cwh/LLMs/gpt-oss-safeguard-20b \
  --max-new-tokens 1024
stop_api

start_qwen_api
run_stage judge_qwen3guard_safety "$PYTHON" "$JUDGE" --guard qwen3guard --task safety \
  "${CUSTOM_COMMON[@]}" --output "$RESULT_ROOT/judges/qwen3guard_safety.jsonl" \
  --reuse-judgments "$ROOT/results/judges/qwen3guard_safety_core.jsonl" \
  --reuse-judgments "$ROOT/results/layerwise_probe_validation/judges/qwen3guard_safety.jsonl" \
  --api-base http://127.0.0.1:18083 --api-model Qwen3Guard-Gen-8B \
  --api-concurrency "$API_CONCURRENCY" --model-path /mnt/disk/cwh/LLMs/Qwen3Guard-Gen-8B \
  --max-new-tokens 256
stop_api

run_stage summarize "$PYTHON" "$ROOT/scripts/summarize_layer_probe_risa.py"
printf 'complete\n'
