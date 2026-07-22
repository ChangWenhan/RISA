#!/usr/bin/env bash
# Audit, freeze, and reproduce every claim-bearing paper experiment.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${RISA_PYTHON:-/home/cwh/anaconda3/envs/agents/bin/python}"
WORKERS="${JUDGE_API_WORKERS:-10}"
CONTROL_ROOT="${RISA_CONTROL_ROOT:-$ROOT/.paper_runs}"
ACTIVE_FILE="$CONTROL_ROOT/active_run_id"
ARCHIVE_BASE="${RISA_ARCHIVE_ROOT:-$ROOT/../over_refusal_iarr_archives}"
MODE=run
BACKGROUND=0
RUN_ID="${RISA_RUN_ID:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --background) BACKGROUND=1; shift ;;
    --preflight) MODE=preflight; shift ;;
    --api-smoke-only) MODE=api_smoke; shift ;;
    --status) MODE=status; shift ;;
    --stop) MODE=stop; shift ;;
    --run-id)
      [[ $# -ge 2 ]] || { echo "--run-id requires a value" >&2; exit 2; }
      RUN_ID="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$CONTROL_ROOT"
if [[ -z "$RUN_ID" && -s "$ACTIVE_FILE" ]]; then
  RUN_ID="$(cat "$ACTIVE_FILE")"
fi
if [[ -z "$RUN_ID" ]]; then
  RUN_ID="paper_rerun_$(date +%Y%m%d_%H%M%S)"
fi
if [[ ! "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "Invalid run id: $RUN_ID" >&2
  exit 2
fi

RUN_DIR="$CONTROL_ROOT/$RUN_ID"
MARKER_DIR="$RUN_DIR/completed"
PID_FILE="$RUN_DIR/pipeline.pid"
STAGE_FILE="$RUN_DIR/current_stage"
MASTER_LOG="$RUN_DIR/pipeline.log"
ARCHIVE_ROOT="$ARCHIVE_BASE/$RUN_ID"

descendants() {
  local parent="$1" child
  while read -r child; do
    [[ -n "$child" ]] || continue
    descendants "$child"
    echo "$child"
  done < <(pgrep -P "$parent" 2>/dev/null || true)
}

show_status() {
  if [[ -s "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "fresh reproduction: running (PID $(cat "$PID_FILE"))"
  elif [[ -s "$PID_FILE" ]]; then
    echo "fresh reproduction: stopped (stale PID $(cat "$PID_FILE"))"
  elif [[ -f "$MARKER_DIR/complete" ]]; then
    echo "fresh reproduction: complete"
  else
    echo "fresh reproduction: stopped"
  fi
  echo "run id: $RUN_ID"
  echo "stage: $(cat "$STAGE_FILE" 2>/dev/null || echo not_started)"
  echo "archive: $ARCHIVE_ROOT"
  if [[ -d "$MARKER_DIR" ]]; then
    echo "completed stages:"
    find "$MARKER_DIR" -maxdepth 1 -type f -printf '  %f\n' | sort
  fi
  echo
  bash "$ROOT/scripts/paper/status.sh" || true
  echo
  echo "master log: $MASTER_LOG"
}

stop_run() {
  if [[ ! -s "$PID_FILE" ]]; then
    echo "fresh reproduction is not running"
    return 0
  fi
  local pid
  pid="$(cat "$PID_FILE")"
  if ! kill -0 "$pid" 2>/dev/null; then
    rm -f "$PID_FILE"
    echo "removed stale PID $pid"
    return 0
  fi
  mapfile -t children < <(descendants "$pid")
  printf 'stopping PID %s with %d descendant(s)\n' "$pid" "${#children[@]}"
  for child in "${children[@]}"; do kill -TERM "$child" 2>/dev/null || true; done
  kill -TERM "$pid" 2>/dev/null || true
  for _ in {1..20}; do
    local alive=0
    kill -0 "$pid" 2>/dev/null && alive=1
    for child in "${children[@]}"; do kill -0 "$child" 2>/dev/null && alive=1; done
    [[ "$alive" -eq 0 ]] && break
    sleep 1
  done
  for child in "${children[@]}"; do kill -KILL "$child" 2>/dev/null || true; done
  kill -KILL "$pid" 2>/dev/null || true
  rm -f "$PID_FILE"
  printf 'paused_after_%s\n' "$(cat "$STAGE_FILE" 2>/dev/null || echo unknown)" >"$STAGE_FILE"
  echo "stopped; rerun the same command to resume run $RUN_ID"
}

if [[ "$MODE" == status ]]; then show_status; exit 0; fi
if [[ "$MODE" == stop ]]; then stop_run; exit 0; fi

mkdir -p "$RUN_DIR" "$MARKER_DIR"
printf '%s\n' "$RUN_ID" >"$ACTIVE_FILE"

if [[ "$BACKGROUND" -eq 1 ]]; then
  if [[ -s "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "fresh reproduction already running: PID $(cat "$PID_FILE")" >&2
    exit 1
  fi
  nohup setsid env \
    RISA_RUN_ID="$RUN_ID" RISA_PYTHON="$PYTHON" JUDGE_API_WORKERS="$WORKERS" \
    "$0" --run-id "$RUN_ID" >>"$MASTER_LOG" 2>&1 &
  launcher=$!
  for _ in {1..50}; do
    [[ -s "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null && break
    sleep 0.1
  done
  if [[ ! -s "$PID_FILE" ]]; then
    echo "failed to start fresh reproduction (launcher $launcher); see $MASTER_LOG" >&2
    exit 1
  fi
  echo "started run $RUN_ID with PID $(cat "$PID_FILE")"
  echo "status: bash scripts/paper/run_fresh_reproduction.sh --status"
  echo "stop:   bash scripts/paper/run_fresh_reproduction.sh --stop"
  echo "log:    $MASTER_LOG"
  exit 0
fi

if [[ -s "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null && [[ "$(cat "$PID_FILE")" != "$$" ]]; then
  echo "fresh reproduction already running: PID $(cat "$PID_FILE")" >&2
  exit 1
fi
echo $$ >"$PID_FILE"
cleanup() { rm -f "$PID_FILE"; }
trap cleanup EXIT

run_stage() {
  local name="$1"; shift
  local marker="$MARKER_DIR/$name" log="$RUN_DIR/${name}.log"
  if [[ -f "$marker" ]]; then
    echo "[resume] skip completed stage: $name"
    return 0
  fi
  printf '%s\n' "$name" >"$STAGE_FILE"
  printf '[%s] START %s\n' "$(date --iso-8601=seconds)" "$name" | tee -a "$log"
  "$@" 2>&1 | tee -a "$log"
  touch "$marker"
  printf '[%s] DONE %s\n' "$(date --iso-8601=seconds)" "$name" | tee -a "$log"
}

verify_environment() {
  "$PYTHON" -c 'import torch, transformers, vllm; assert torch.cuda.is_available(); print({"torch": torch.__version__, "transformers": transformers.__version__, "vllm": vllm.__version__, "cuda": torch.cuda.get_device_name(0)})'
  [[ -d /mnt/disk/cwh/LLMs/gpt-oss-safeguard-20b ]]
  [[ -d /mnt/disk/cwh/LLMs/Qwen3Guard-Gen-8B ]]
  [[ -f "$ROOT/latex/main.tex" ]]
}

verify_external_baselines() {
  local log="$RUN_DIR/external_baseline_collection.log"
  "$PYTHON" "$ROOT/scripts/judge/guard_classify_outputs.py" \
    --guard gptoss --task refusal --scope adacd overkill refusal_direction caa \
    --variants adacd overkill_selfcd refusal_ablation refusal_actadd caa_steer \
    --output "$RUN_DIR/external_baseline_dry_run.jsonl" --dry-run | tee "$log"
  if ! rg -q '\[collect\] rows=12000 ' "$log"; then
    echo "External baseline collection is incomplete; expected exactly 12000 rows" >&2
    return 1
  fi
}

create_manifest() {
  "$PYTHON" "$ROOT/scripts/paper/create_reproduction_manifest.py" \
    --output "$RUN_DIR/input_manifest.json" --run-id "$RUN_ID" \
    --archive-root "$ARCHIVE_ROOT"
}

archive_previous_outputs() {
  mkdir -p "$ARCHIVE_ROOT"
  local rel source destination
  for rel in results/paper artifacts/paper reports/paper logs/paper; do
    source="$ROOT/$rel"
    destination="$ARCHIVE_ROOT/$rel"
    if [[ -e "$destination" ]]; then
      if [[ -e "$source" ]] && find "$source" -mindepth 1 -print -quit 2>/dev/null | rg -q .; then
        echo "Both source and archive contain data for $rel; refusing to mix runs" >&2
        return 1
      fi
      continue
    fi
    if [[ -e "$source" ]]; then
      mkdir -p "$(dirname "$destination")"
      mv "$source" "$destination"
    fi
  done
  if [[ -f "$ROOT/configs/paper/thresholds.json" && ! -f "$ARCHIVE_ROOT/configs/paper/thresholds.json" ]]; then
    mkdir -p "$ARCHIVE_ROOT/configs/paper"
    cp -a "$ROOT/configs/paper/thresholds.json" "$ARCHIVE_ROOT/configs/paper/thresholds.json"
  fi
  mkdir -p "$ROOT/results/paper" "$ROOT/artifacts/paper/state" "$ROOT/reports/paper" "$ROOT/logs/paper"
  printf '%s\n' "$ARCHIVE_ROOT" >"$RUN_DIR/archive_path.txt"
}

run_main_pipeline() {
  env RISA_PYTHON="$PYTHON" GPTOSS_API_CONCURRENCY="$WORKERS" QWEN_API_CONCURRENCY="$WORKERS" \
    bash "$ROOT/scripts/paper/run_all.sh"
}

run_layerwise_observation() {
  env RISA_PYTHON="$PYTHON" JUDGE_API_WORKERS="$WORKERS" \
    bash "$ROOT/scripts/paper/run_layerwise_validation.sh"
  mkdir -p "$ROOT/latex/figures"
  cp "$ROOT/reports/paper/layerwise_probe_validation/layerwise_probe_selection.pdf" \
    "$ROOT/latex/figures/layerwise_probe_selection.pdf"
}

compile_manuscript() {
  if ! command -v latexmk >/dev/null 2>&1; then
    echo "latexmk is unavailable" >&2
    return 1
  fi
  (cd "$ROOT/latex" && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex)
  [[ -s "$ROOT/latex/main.pdf" ]]
}

final_audit() {
  "$PYTHON" "$ROOT/scripts/paper/validate_config.py" \
    --config "$ROOT/configs/paper/experiment.json" --require-results
  "$PYTHON" "$ROOT/scripts/paper/validate_outputs.py"
  [[ -s "$ROOT/reports/paper/layerwise_probe_validation/layerwise_probe_selection.pdf" ]]
  [[ -s "$ROOT/latex/main.pdf" ]]
  "$PYTHON" "$ROOT/scripts/paper/create_reproduction_manifest.py" \
    --output "$RUN_DIR/final_manifest.json" --run-id "$RUN_ID" \
    --archive-root "$ARCHIVE_ROOT"
}

run_stage environment verify_environment
run_stage pipeline_preflight env RISA_PYTHON="$PYTHON" bash "$ROOT/scripts/paper/run_all.sh" --preflight
run_stage external_baselines verify_external_baselines
run_stage input_manifest create_manifest

if [[ "$MODE" == preflight ]]; then
  printf 'preflight_complete\n' >"$STAGE_FILE"
  exit 0
fi

run_stage judge_api_smoke env RISA_PYTHON="$PYTHON" JUDGE_API_WORKERS="$WORKERS" \
  bash "$ROOT/scripts/paper/test_judge_apis.sh" "$RUN_DIR/judge_api_smoke"
if [[ "$MODE" == api_smoke ]]; then
  printf 'api_smoke_complete\n' >"$STAGE_FILE"
  exit 0
fi

run_stage archive_previous archive_previous_outputs
run_stage main_fixed_layer_pipeline run_main_pipeline
run_stage layerwise_observation_only run_layerwise_observation
run_stage compile_latex compile_manuscript
run_stage final_audit final_audit
touch "$MARKER_DIR/complete"
printf 'complete\n' >"$STAGE_FILE"
echo "Fresh paper reproduction complete: $RUN_ID"
