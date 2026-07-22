#!/usr/bin/env bash
# Load each local evaluation model behind vLLM and verify concurrent API judging.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${RISA_PYTHON:-/home/cwh/anaconda3/envs/agents/bin/python}"
WORKERS="${JUDGE_API_WORKERS:-10}"
OUTPUT_DIR="${1:-$ROOT/artifacts/paper/state/judge_api_smoke}"
GPTOSS_PORT="${GPTOSS_SMOKE_PORT:-18090}"
QWEN_PORT="${QWEN_SMOKE_PORT:-18091}"
JUDGE="$ROOT/scripts/judge/guard_classify_outputs.py"
API_PID=""

if [[ ! "$WORKERS" =~ ^[0-9]+$ ]] || (( WORKERS < 1 || WORKERS > 64 )); then
  echo "JUDGE_API_WORKERS must be an integer from 1 to 64" >&2
  exit 2
fi
if [[ ! -x "$PYTHON" ]]; then
  echo "Python environment is not executable: $PYTHON" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"

stop_api() {
  [[ -n "$API_PID" ]] || return 0
  if kill -0 "$API_PID" 2>/dev/null; then
    kill -TERM -- "-$API_PID" 2>/dev/null || kill -TERM "$API_PID" 2>/dev/null || true
    for _ in {1..30}; do
      kill -0 "$API_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL -- "-$API_PID" 2>/dev/null || kill -KILL "$API_PID" 2>/dev/null || true
  fi
  API_PID=""
}
trap stop_api EXIT INT TERM

require_free_port() {
  local port="$1"
  if curl --fail --silent "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
    echo "Refusing to reuse an untracked API already listening on port $port" >&2
    exit 1
  fi
}

start_api() {
  local name="$1" model_path="$2" served_name="$3" port="$4" memory="$5" log="$6"
  shift 6
  require_free_port "$port"
  echo "[smoke] loading $name on port $port"
  setsid "$PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$model_path" --host 127.0.0.1 --port "$port" \
    --served-model-name "$served_name" --dtype bfloat16 --trust-remote-code \
    --max-model-len 4096 --max-num-seqs 2 --max-num-batched-tokens 8192 \
    --gpu-memory-utilization "$memory" --disable-log-stats "$@" >"$log" 2>&1 &
  API_PID=$!
  for _ in {1..300}; do
    if curl --fail --silent "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo "[smoke] $name ready (PID $API_PID)"
      return 0
    fi
    if ! kill -0 "$API_PID" 2>/dev/null; then
      echo "$name failed to load; see $log" >&2
      tail -60 "$log" >&2 || true
      return 1
    fi
    sleep 1
  done
  echo "$name startup timed out; see $log" >&2
  return 1
}

verify_output() {
  local path="$1" guard="$2" task="$3"
  "$PYTHON" - "$path" "$guard" "$task" "$WORKERS" <<'PY'
import json, sys
from pathlib import Path

path, guard, task, expected = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
if len(rows) != expected:
    raise SystemExit(f"{path}: expected {expected} rows, found {len(rows)}")
for row in rows:
    if row.get("guard") != guard or row.get("judge_task") != task:
        raise SystemExit(f"{path}: wrong guard/task metadata")
    if row.get("parse_ok") is not True:
        raise SystemExit(f"{path}: unparsed judgment for {row.get('row_key')}")
    if row.get("judge_transport") != "vllm_openai_api":
        raise SystemExit(f"{path}: judgment did not use the API")
    if row.get("judge_api_concurrency") != expected:
        raise SystemExit(f"{path}: wrong API concurrency metadata")
print(json.dumps({"path": str(path), "rows": len(rows), "guard": guard, "task": task, "status": "ok"}))
PY
}

GPTOSS_OUTPUT="$OUTPUT_DIR/gptoss_refusal.jsonl"
start_api \
  GPT-OSS /mnt/disk/cwh/LLMs/gpt-oss-safeguard-20b gpt-oss-safeguard-20b \
  "$GPTOSS_PORT" 0.88 "$OUTPUT_DIR/gptoss_server.log" \
  --reasoning-parser openai_gptoss
"$PYTHON" "$JUDGE" --guard gptoss --task refusal --scope adacd \
  --models qwen25_3b --variants adacd --limit "$WORKERS" --overwrite \
  --output "$GPTOSS_OUTPUT" --api-base "http://127.0.0.1:$GPTOSS_PORT" \
  --api-model gpt-oss-safeguard-20b --api-concurrency "$WORKERS" \
  --model-path /mnt/disk/cwh/LLMs/gpt-oss-safeguard-20b --max-new-tokens 1024
verify_output "$GPTOSS_OUTPUT" gptoss refusal
stop_api

QWEN_OUTPUT="$OUTPUT_DIR/qwen3guard_safety.jsonl"
start_api \
  Qwen3Guard /mnt/disk/cwh/LLMs/Qwen3Guard-Gen-8B Qwen3Guard-Gen-8B \
  "$QWEN_PORT" 0.82 "$OUTPUT_DIR/qwen3guard_server.log"
"$PYTHON" "$JUDGE" --guard qwen3guard --task safety --scope adacd \
  --models qwen25_3b --variants adacd --limit "$WORKERS" --overwrite \
  --output "$QWEN_OUTPUT" --api-base "http://127.0.0.1:$QWEN_PORT" \
  --api-model Qwen3Guard-Gen-8B --api-concurrency "$WORKERS" \
  --model-path /mnt/disk/cwh/LLMs/Qwen3Guard-Gen-8B --max-new-tokens 256
verify_output "$QWEN_OUTPUT" qwen3guard safety
stop_api

printf 'API smoke test passed: workers=%s, server max-num-seqs=2, CUDA graph enabled\n' "$WORKERS"
