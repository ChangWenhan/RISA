#!/usr/bin/env bash
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PID_FILE="$ROOT/artifacts/paper/state/pipeline.pid"
GPTOSS_API_PID_FILE="$ROOT/artifacts/paper/state/gptoss_api.pid"
QWEN_API_PID_FILE="$ROOT/artifacts/paper/state/qwen_api.pid"
STAGE_FILE="$ROOT/artifacts/paper/state/current_stage"

if [[ ! -f "$PID_FILE" ]]; then
  rm -f "$GPTOSS_API_PID_FILE" "$QWEN_API_PID_FILE"
  echo "paper pipeline is not running"
  exit 0
fi

pid="$(cat "$PID_FILE")"
if ! kill -0 "$pid" 2>/dev/null; then
  rm -f "$PID_FILE"
  rm -f "$GPTOSS_API_PID_FILE" "$QWEN_API_PID_FILE"
  echo "removed stale PID file: $pid"
  exit 0
fi

descendants() {
  local parent="$1" child
  while read -r child; do
    [[ -z "$child" ]] && continue
    descendants "$child"
    echo "$child"
  done < <(pgrep -P "$parent" 2>/dev/null || true)
}

mapfile -t children < <(descendants "$pid")
printf 'stopping PID %s with %d descendant(s)\n' "$pid" "${#children[@]}"
for child in "${children[@]}"; do
  kill -TERM "$child" 2>/dev/null || true
done
kill -TERM "$pid" 2>/dev/null || true

for _ in {1..10}; do
  alive=0
  kill -0 "$pid" 2>/dev/null && alive=1
  for child in "${children[@]}"; do
    kill -0 "$child" 2>/dev/null && alive=1
  done
  [[ "$alive" -eq 0 ]] && break
  sleep 1
done

for child in "${children[@]}"; do
  kill -KILL "$child" 2>/dev/null || true
done
kill -KILL "$pid" 2>/dev/null || true
rm -f "$PID_FILE"
rm -f "$GPTOSS_API_PID_FILE" "$QWEN_API_PID_FILE"
printf 'paused_after_%s\n' "$(cat "$STAGE_FILE" 2>/dev/null || echo unknown)" >"$STAGE_FILE"
echo "paper pipeline stopped; rerun --background to resume"
