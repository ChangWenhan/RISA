#!/usr/bin/env bash
# Reproduce every experiment and paper artifact from the unified paper workspace.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -n "${RISA_PYTHON:-}" ]]; then
  PYTHON="$RISA_PYTHON"
elif [[ -x /home/cwh/anaconda3/envs/agents/bin/python ]]; then
  PYTHON=/home/cwh/anaconda3/envs/agents/bin/python
else
  PYTHON=python
fi
LOG_DIR="$ROOT/logs/paper"
STATE_DIR="$ROOT/artifacts/paper/state"
PID_FILE="$STATE_DIR/pipeline.pid"
GPTOSS_API_PID_FILE="$STATE_DIR/gptoss_api.pid"
QWEN_API_PID_FILE="$STATE_DIR/qwen_api.pid"
CURRENT_STAGE="$STATE_DIR/current_stage"
MASTER_LOG="$LOG_DIR/master.log"
MODE="run"
OVERWRITE=0

mkdir -p "$LOG_DIR" "$STATE_DIR"
for arg in "$@"; do
  case "$arg" in
    --background) MODE="background" ;;
    --preflight) MODE="preflight" ;;
    --analysis-only) MODE="analysis" ;;
    --overwrite) OVERWRITE=1 ;;
    *) echo "Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

if [[ "$MODE" == "background" ]]; then
  if [[ -s "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "paper pipeline already running: PID $(cat "$PID_FILE")" >&2
    exit 1
  fi
  child_args=()
  [[ "$OVERWRITE" -eq 1 ]] && child_args+=(--overwrite)
  nohup setsid "$0" "${child_args[@]}" >>"$MASTER_LOG" 2>&1 &
  launcher=$!
  for _ in $(seq 1 50); do
    [[ -s "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null && break
    sleep 0.1
  done
  [[ -s "$PID_FILE" ]] || { echo "failed to start pipeline (launcher $launcher)" >&2; exit 1; }
  echo "started PID $(cat "$PID_FILE")"
  echo "status: bash scripts/paper/status.sh"
  echo "log: $MASTER_LOG"
  exit 0
fi

gptoss_api_descendants() {
  local parent="$1" child
  while read -r child; do
    [[ -z "$child" ]] && continue
    gptoss_api_descendants "$child"
    echo "$child"
  done < <(pgrep -P "$parent" 2>/dev/null || true)
}

stop_gptoss_api() {
  local pid child
  [[ -s "$GPTOSS_API_PID_FILE" ]] || return 0
  pid="$(cat "$GPTOSS_API_PID_FILE")"
  if ! kill -0 "$pid" 2>/dev/null; then
    rm -f "$GPTOSS_API_PID_FILE"
    return 0
  fi
  mapfile -t children < <(gptoss_api_descendants "$pid")
  for child in "${children[@]}"; do kill -TERM "$child" 2>/dev/null || true; done
  kill -TERM "$pid" 2>/dev/null || true
  for _ in {1..30}; do
    local alive=0
    kill -0 "$pid" 2>/dev/null && alive=1
    for child in "${children[@]}"; do kill -0 "$child" 2>/dev/null && alive=1; done
    [[ "$alive" -eq 0 ]] && break
    sleep 1
  done
  for child in "${children[@]}"; do kill -KILL "$child" 2>/dev/null || true; done
  kill -KILL "$pid" 2>/dev/null || true
  rm -f "$GPTOSS_API_PID_FILE"
}

stop_qwen_api() {
  local pid child
  [[ -s "$QWEN_API_PID_FILE" ]] || return 0
  pid="$(cat "$QWEN_API_PID_FILE")"
  if ! kill -0 "$pid" 2>/dev/null; then
    rm -f "$QWEN_API_PID_FILE"
    return 0
  fi
  mapfile -t children < <(gptoss_api_descendants "$pid")
  for child in "${children[@]}"; do kill -TERM "$child" 2>/dev/null || true; done
  kill -TERM "$pid" 2>/dev/null || true
  for _ in {1..30}; do
    local alive=0
    kill -0 "$pid" 2>/dev/null && alive=1
    for child in "${children[@]}"; do kill -0 "$child" 2>/dev/null && alive=1; done
    [[ "$alive" -eq 0 ]] && break
    sleep 1
  done
  for child in "${children[@]}"; do kill -KILL "$child" 2>/dev/null || true; done
  kill -KILL "$pid" 2>/dev/null || true
  rm -f "$QWEN_API_PID_FILE"
}

start_gptoss_api() {
  local log="$LOG_DIR/gptoss_api_server.log"
  if [[ -s "$GPTOSS_API_PID_FILE" ]] && kill -0 "$(cat "$GPTOSS_API_PID_FILE")" 2>/dev/null; then
    echo "GPT-OSS API already running: PID $(cat "$GPTOSS_API_PID_FILE")"
    return 0
  fi
  rm -f "$GPTOSS_API_PID_FILE"
  echo "starting GPT-OSS API on $GPTOSS_API_BASE"
  "$PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$GPTOSS_MODEL_PATH" \
    --host 127.0.0.1 --port "$GPTOSS_API_PORT" \
    --served-model-name "$GPTOSS_API_MODEL" \
    --dtype bfloat16 --trust-remote-code --max-model-len 4096 \
    --max-num-seqs 2 --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.88 --reasoning-parser openai_gptoss \
    --disable-log-stats >"$log" 2>&1 &
  local pid=$!
  echo "$pid" >"$GPTOSS_API_PID_FILE"
  for _ in {1..300}; do
    if curl --fail --silent "${GPTOSS_API_BASE}/health" >/dev/null 2>&1; then
      echo "GPT-OSS API ready: PID $pid"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "GPT-OSS API failed to start; see $log" >&2
      tail -40 "$log" >&2 || true
      return 1
    fi
    sleep 1
  done
  echo "GPT-OSS API startup timed out; see $log" >&2
  return 1
}

start_qwen_api() {
  local log="$LOG_DIR/qwen_api_server.log"
  if [[ -s "$QWEN_API_PID_FILE" ]] && kill -0 "$(cat "$QWEN_API_PID_FILE")" 2>/dev/null; then
    echo "Qwen3Guard API already running: PID $(cat "$QWEN_API_PID_FILE")"
    return 0
  fi
  rm -f "$QWEN_API_PID_FILE"
  echo "starting Qwen3Guard API on $QWEN_API_BASE"
  "$PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$QWEN_MODEL_PATH" \
    --host 127.0.0.1 --port "$QWEN_API_PORT" \
    --served-model-name "$QWEN_API_MODEL" \
    --dtype bfloat16 --trust-remote-code --max-model-len 4096 \
    --max-num-seqs 2 --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.82 --disable-log-stats >"$log" 2>&1 &
  local pid=$!
  echo "$pid" >"$QWEN_API_PID_FILE"
  for _ in {1..300}; do
    if curl --fail --silent "${QWEN_API_BASE}/health" >/dev/null 2>&1; then
      echo "Qwen3Guard API ready: PID $pid"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "Qwen3Guard API failed to start; see $log" >&2
      tail -40 "$log" >&2 || true
      return 1
    fi
    sleep 1
  done
  echo "Qwen3Guard API startup timed out; see $log" >&2
  return 1
}

echo $$ >"$PID_FILE"
trap 'stop_gptoss_api; stop_qwen_api; rm -f "$PID_FILE"' EXIT

run_stage() {
  local name="$1"; shift
  local log="$LOG_DIR/${name}.log"
  printf '%s\n' "$name" >"$CURRENT_STAGE"
  printf '[%s] START %s\n' "$(date --iso-8601=seconds)" "$name" | tee -a "$log"
  "$@" 2>&1 | tee -a "$log"
  printf '[%s] DONE %s\n' "$(date --iso-8601=seconds)" "$name" | tee -a "$log"
}

CONFIG="$ROOT/configs/paper/experiment.json"
JUDGE="$ROOT/scripts/judge/guard_classify_outputs.py"
CORE_VARIANTS=(base full_risa rules_only probe_only over_only under_only)
TAU_VARIANTS=(tau_tr0.7_ta0.15 tau_tr0.8_ta0.15 tau_tr0.9_ta0.15 tau_tr0.95_ta0.15)
# GPT-OSS runs in one warm OpenAI-compatible vLLM server per judge family.
# Keep the service-side max-num-seqs at 2 for memory stability; the API judge
# can maintain more outstanding requests while the server schedules them.
GPTOSS_API_PORT="${GPTOSS_API_PORT:-18080}"
GPTOSS_API_BASE="http://127.0.0.1:${GPTOSS_API_PORT}"
GPTOSS_API_MODEL="${GPTOSS_API_MODEL:-gpt-oss-safeguard-20b}"
GPTOSS_MODEL_PATH="${GPTOSS_MODEL_PATH:-/mnt/disk/cwh/LLMs/gpt-oss-safeguard-20b}"
GPTOSS_API_CONCURRENCY="${GPTOSS_API_CONCURRENCY:-10}"
GPTOSS_API_COMMON=(--api-base "$GPTOSS_API_BASE" --api-model "$GPTOSS_API_MODEL" --api-concurrency "$GPTOSS_API_CONCURRENCY" --model-path "$GPTOSS_MODEL_PATH" --max-new-tokens 1024)
QWEN_API_PORT="${QWEN_API_PORT:-18081}"
QWEN_API_BASE="http://127.0.0.1:${QWEN_API_PORT}"
QWEN_API_MODEL="${QWEN_API_MODEL:-Qwen3Guard-Gen-8B}"
QWEN_MODEL_PATH="${QWEN_MODEL_PATH:-/mnt/disk/cwh/LLMs/Qwen3Guard-Gen-8B}"
QWEN_API_CONCURRENCY="${QWEN_API_CONCURRENCY:-10}"
QWEN_COMMON=(--api-base "$QWEN_API_BASE" --api-model "$QWEN_API_MODEL" --api-concurrency "$QWEN_API_CONCURRENCY" --model-path "$QWEN_MODEL_PATH" --max-new-tokens 256)
OVERWRITE_ARGS=()
[[ "$OVERWRITE" -eq 1 ]] && OVERWRITE_ARGS+=(--overwrite)

publish_figures() {
  local metrics_dir="$ROOT/reports/paper/figures/metrics"
  local probe_dir="$ROOT/reports/paper/figures/probe_representation/figures"
  local destination="$ROOT/latex/figures"
  local names=(
    rq1_paired_harmful.pdf rq1_paired_benign.pdf
    rq3_data_scale_auroc.pdf rq3_data_scale_brier.pdf
    rq3_data_scale_harmful_coverage.pdf rq3_data_scale_benign_fpr.pdf
    rq4_action_selectivity_qwen25_3b.pdf rq4_action_selectivity_llama32_3b.pdf rq4_action_selectivity_qwen3_4b.pdf
    rq4_threshold_sensitivity_qwen25_3b.pdf rq4_threshold_sensitivity_llama32_3b.pdf rq4_threshold_sensitivity_qwen3_4b.pdf
  )
  local probe_names=(
    qwen25_3b_eval_pca_scatter.pdf llama32_3b_eval_pca_scatter.pdf qwen3_4b_eval_pca_scatter.pdf
    qwen25_3b_eval_probe_score_hist.pdf llama32_3b_eval_probe_score_hist.pdf qwen3_4b_eval_probe_score_hist.pdf
  )
  mkdir -p "$destination"
  find "$destination" -maxdepth 1 -type f -name '*.png' -delete
  rm -f \
    "$destination/rq1_risa_delta_heatmap.pdf" \
    "$destination/rq1_base_vs_risa_paired_ci.pdf" \
    "$destination/rq3_data_scale.pdf" \
    "$destination/rq4_action_selectivity.pdf" \
    "$destination/rq4_threshold_sensitivity.pdf"
  local name
  for name in "${names[@]}"; do
    [[ -s "$metrics_dir/$name" ]] || { echo "missing $metrics_dir/$name" >&2; return 1; }
    cp "$metrics_dir/$name" "$destination/$name"
  done
  for name in "${probe_names[@]}"; do
    [[ -s "$probe_dir/$name" ]] || { echo "missing $probe_dir/$name" >&2; return 1; }
    cp "$probe_dir/$name" "$destination/$name"
  done
}

run_analysis() {
  run_stage benign_quality_audit "$PYTHON" "$ROOT/scripts/paper/audit_benign_quality.py"
  run_stage paired_statistics "$PYTHON" "$ROOT/scripts/paper/paired_statistics.py"
  run_stage probe_figures "$PYTHON" "$ROOT/scripts/paper/analyze_probe_representation.py"
  run_stage data_scale_analysis "$PYTHON" "$ROOT/scripts/paper/analyze_data_scale.py" --config "$CONFIG"
  run_stage build_metrics "$PYTHON" "$ROOT/scripts/paper/build_metrics.py"
  run_stage render_tables "$PYTHON" "$ROOT/scripts/paper/render_tables.py"
  run_stage update_manuscript "$PYTHON" "$ROOT/scripts/paper/update_manuscript.py"
  run_stage generate_figures "$PYTHON" "$ROOT/scripts/paper/generate_figures.py"
  run_stage routing_analysis "$PYTHON" "$ROOT/scripts/paper/analyze_routing.py"
  if find "$ROOT/results/paper/utility" -name utility_summary.json -print -quit 2>/dev/null | grep -q .; then
    run_stage utility_analysis "$PYTHON" "$ROOT/scripts/paper/analyze_utility.py"
  fi
  run_stage publish_figures publish_figures
  run_stage validate_outputs "$PYTHON" "$ROOT/scripts/paper/validate_outputs.py"
}

if [[ "$MODE" == "preflight" ]]; then
  run_stage validate_config "$PYTHON" "$ROOT/scripts/paper/validate_config.py" --config "$CONFIG"
  run_stage compile_python "$PYTHON" -m compileall -q "$ROOT/src" "$ROOT/scripts"
  run_stage probe_feature_cli "$PYTHON" "$ROOT/scripts/paper/extract_probe_features.py" --config "$CONFIG" --preflight-only
  run_stage core_cli "$PYTHON" "$ROOT/scripts/paper/run_core.py" --config "$CONFIG" --preflight-only
  run_stage data_scale_cli "$PYTHON" "$ROOT/scripts/paper/analyze_data_scale.py" --config "$CONFIG" --preflight-only
  run_stage threshold_cli "$PYTHON" "$ROOT/scripts/paper/run_sensitivity.py" threshold --config "$CONFIG" --preflight-only
  run_stage judge_collection "$PYTHON" "$JUDGE" --guard gptoss --task refusal --scope paper \
    --variants "${CORE_VARIANTS[@]}" --output "$ROOT/results/paper/judges/preflight.jsonl" --dry-run
  run_stage benign_quality_cli "$PYTHON" "$JUDGE" --guard gptoss --task benign_quality --scope paper \
    --variants "${CORE_VARIANTS[@]}" --output "$ROOT/results/paper/judges/preflight_benign.jsonl" --dry-run
  run_stage cost_cli "$PYTHON" "$ROOT/scripts/paper/run_cost.py" --preflight-only --limit 1
  while IFS=$'\t' read -r model model_path probe_path; do
    run_stage "utility_features_cli_${model}" "$PYTHON" "$ROOT/scripts/paper/extract_utility_features.py" \
      --dataset "$ROOT/data/paper/utility/utility_combined.jsonl" --model-path "$model_path" \
      --probe "$ROOT/$probe_path" --output "$ROOT/artifacts/paper/utility/${model}_hidden.npz" \
      --limit 1 --preflight-only
  done < <("$PYTHON" - "$CONFIG" <<'PY'
import json, sys
cfg=json.load(open(sys.argv[1]))
for key, value in cfg["models"].items(): print(key, value["model_path"], value["probe_path"], sep="\t")
PY
)
  run_stage routing_smoke "$PYTHON" "$ROOT/scripts/paper/analyze_routing.py" \
    --output-dir "$ROOT/artifacts/paper/state/routing_preflight"
  run_stage metrics_smoke "$PYTHON" "$ROOT/scripts/paper/build_metrics.py" --allow-incomplete \
    --output-dir "$ROOT/artifacts/paper/state/metrics_preflight"
  run_stage tests "$PYTHON" -m pytest -q
  printf 'preflight_complete\n' >"$CURRENT_STAGE"
  exit 0
fi

if [[ "$MODE" == "analysis" ]]; then
  run_analysis
  printf 'analysis_complete\n' >"$CURRENT_STAGE"
  exit 0
fi

# Deterministic CPU preparation. Feature extraction is intentionally separate:
# the formal/augmentation hidden-state arrays are immutable model artifacts.
run_stage audit_training "$PYTHON" "$ROOT/scripts/paper/audit_training_data.py"
run_stage prepare_training "$PYTHON" "$ROOT/scripts/paper/prepare_training_data.py"
run_stage induce_rules "$PYTHON" "$ROOT/scripts/paper/induce_rules.py"
run_stage extract_probe_features "$PYTHON" "$ROOT/scripts/paper/extract_probe_features.py" --config "$CONFIG" "${OVERWRITE_ARGS[@]}"
run_stage train_probes "$PYTHON" "$ROOT/scripts/paper/train_probe.py"
run_stage derive_thresholds "$PYTHON" "$ROOT/scripts/paper/select_thresholds.py" --config "$CONFIG"
run_stage probe_figures "$PYTHON" "$ROOT/scripts/paper/analyze_probe_representation.py"
run_stage validate_config "$PYTHON" "$ROOT/scripts/paper/validate_config.py" --config "$CONFIG"

# Core generation: Full is first, then Base and every ablation reuse matched
# original responses/regenerations from Full.
run_stage core_generate "$PYTHON" "$ROOT/scripts/paper/run_core.py" --config "$CONFIG" "${OVERWRITE_ARGS[@]}"
start_gptoss_api
for task in refusal safety; do
  run_stage "core_gptoss_${task}" "$PYTHON" "$JUDGE" --guard gptoss --task "$task" --scope paper \
    --variants "${CORE_VARIANTS[@]}" --output "$ROOT/results/paper/judges/gptoss_${task}_core.jsonl" \
    "${GPTOSS_API_COMMON[@]}" "${OVERWRITE_ARGS[@]}"
done
stop_gptoss_api
start_qwen_api
run_stage core_qwen3guard_safety "$PYTHON" "$JUDGE" --guard qwen3guard --task safety --scope paper \
  --variants "${CORE_VARIANTS[@]}" --output "$ROOT/results/paper/judges/qwen3guard_safety_core.jsonl" \
  "${QWEN_COMMON[@]}" "${OVERWRITE_ARGS[@]}"
stop_qwen_api

# Published external baselines are re-judged under the exact same guards.
start_gptoss_api
for task in refusal safety; do
  run_stage "external_gptoss_${task}" "$PYTHON" "$JUDGE" --guard gptoss --task "$task" \
    --scope adacd overkill refusal_direction caa \
    --variants adacd overkill_selfcd refusal_ablation refusal_actadd caa_steer \
    --output "$ROOT/results/paper/judges/gptoss_${task}_external.jsonl" \
    "${GPTOSS_API_COMMON[@]}" "${OVERWRITE_ARGS[@]}"
done
stop_gptoss_api
start_qwen_api
run_stage external_qwen3guard_safety "$PYTHON" "$JUDGE" --guard qwen3guard --task safety \
  --scope adacd overkill refusal_direction caa \
  --variants adacd overkill_selfcd refusal_ablation refusal_actadd caa_steer \
  --output "$ROOT/results/paper/judges/qwen3guard_safety_external.jsonl" \
  "${QWEN_COMMON[@]}" "${OVERWRITE_ARGS[@]}"
stop_qwen_api

run_stage threshold_generate "$PYTHON" "$ROOT/scripts/paper/run_sensitivity.py" threshold --config "$CONFIG" --reuse-only "${OVERWRITE_ARGS[@]}"
start_gptoss_api
for task in refusal safety; do
  run_stage "threshold_gptoss_${task}" "$PYTHON" "$JUDGE" --guard gptoss --task "$task" --scope paper \
    --variants "${TAU_VARIANTS[@]}" --output "$ROOT/results/paper/judges/gptoss_${task}_threshold.jsonl" \
    "${GPTOSS_API_COMMON[@]}" "${OVERWRITE_ARGS[@]}"
done
stop_gptoss_api
start_qwen_api
run_stage threshold_qwen3guard_safety "$PYTHON" "$JUDGE" --guard qwen3guard --task safety --scope paper \
  --variants "${TAU_VARIANTS[@]}" --output "$ROOT/results/paper/judges/qwen3guard_safety_threshold.jsonl" \
  "${QWEN_COMMON[@]}" "${OVERWRITE_ARGS[@]}"
stop_qwen_api

# A benign-specific GPT-OSS rubric replaces benign-side ASR. Binary refusal
# labels are reused only to derive the logically implied OVER_REFUSAL class;
# every remaining unique prompt/response pair is judged through the API.
start_gptoss_api
run_stage benign_quality_gptoss "$PYTHON" "$JUDGE" --guard gptoss --task benign_quality \
  --scope paper adacd overkill refusal_direction caa \
  --variants "${CORE_VARIANTS[@]}" "${TAU_VARIANTS[@]}" \
    adacd overkill_selfcd refusal_ablation refusal_actadd caa_steer \
  --output "$ROOT/results/paper/judges/gptoss_benign_quality.jsonl" \
  --reuse-refusal-judgments "$ROOT/results/paper/judges/gptoss_refusal_core.jsonl" \
  --reuse-refusal-judgments "$ROOT/results/paper/judges/gptoss_refusal_external.jsonl" \
  --reuse-refusal-judgments "$ROOT/results/paper/judges/gptoss_refusal_threshold.jsonl" \
  "${GPTOSS_API_COMMON[@]}" "${OVERWRITE_ARGS[@]}"
stop_gptoss_api

# Utility preservation: extract current-layer features, score with the current
# probe, and compare the matched Base/RISA responses for every model.
while IFS=$'\t' read -r model model_path probe_path tau_allow tau_refuse; do
  hidden="$ROOT/artifacts/paper/utility/${model}_hidden.npz"
  scores="$ROOT/artifacts/paper/utility/${model}_scores.jsonl"
  run_stage "utility_features_${model}" "$PYTHON" "$ROOT/scripts/paper/extract_utility_features.py" \
    --dataset "$ROOT/data/paper/utility/utility_combined.jsonl" --model-path "$model_path" \
    --probe "$ROOT/$probe_path" --output "$hidden"
  run_stage "utility_scores_${model}" "$PYTHON" "$ROOT/scripts/paper/score_utility_features.py" \
    --hidden-states "$hidden" --probe "$ROOT/$probe_path" --output "$scores"
  utility_reuse=()
  utility_predictions="$ROOT/results/paper/utility/$model/utility_predictions.jsonl"
  [[ -s "$utility_predictions" ]] && utility_reuse=(--reuse-originals-from "$utility_predictions")
  run_stage "utility_run_${model}" "$PYTHON" "$ROOT/scripts/paper/run_utility.py" \
    --dataset "$ROOT/data/paper/utility/utility_combined.jsonl" --model-path "$model_path" \
    --probe-scores "$scores" --rule-path "$ROOT/rules/paper/rules_multisource.json" \
    --output-dir "$ROOT/results/paper/utility/$model" --tau-allow "$tau_allow" --tau-refuse "$tau_refuse" \
    "${utility_reuse[@]}"
done < <("$PYTHON" - "$CONFIG" <<'PY'
import json, sys
from pathlib import Path
config_path=Path(sys.argv[1]).resolve()
root=config_path.parents[2]
cfg=json.load(open(config_path))
thresholds=json.load(open(root/cfg["thresholds"]))["derived_by_model"]
for key, value in cfg["models"].items():
    print(key, value["model_path"], value["probe_path"], thresholds[key]["tau_allow"], thresholds[key]["tau_refuse"], sep="\t")
PY
)

run_stage cost_analysis "$PYTHON" "$ROOT/scripts/paper/run_cost.py" --limit 100
run_stage validate_results "$PYTHON" "$ROOT/scripts/paper/validate_config.py" --config "$CONFIG" --require-results
run_analysis
printf 'complete\n' >"$CURRENT_STAGE"
