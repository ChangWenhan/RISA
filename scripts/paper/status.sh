#!/usr/bin/env bash
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STATE="$ROOT/artifacts/paper/state"
LOGS="$ROOT/logs/paper"
PID_FILE="$STATE/pipeline.pid"

if [[ -s "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "pipeline: running (PID $(cat "$PID_FILE"))"
elif [[ -s "$PID_FILE" ]]; then
  echo "pipeline: stopped (stale PID $(cat "$PID_FILE"))"
else
  echo "pipeline: stopped"
fi
echo "stage: $(cat "$STATE/current_stage" 2>/dev/null || echo not_started)"

"${RISA_PYTHON:-python}" - "$ROOT" <<'PY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1])
def lines_under(path):
    return sum(sum(bool(x.strip()) for x in p.open(errors="ignore")) for p in path.glob("*/*.jsonl")) if path.exists() else 0
def parsed(path):
    if not path.exists(): return 0
    seen=set()
    for line in path.open(errors="ignore"):
        try: row=json.loads(line)
        except Exception: continue
        if row.get("parse_ok") is True: seen.add(row.get("row_key", line))
    return len(seen)
print("\ngeneration rows")
for family, expected in (("core",14400),("threshold",9600)):
    print(f"  {family:<10} {lines_under(root/'results/paper'/family):6d} / {expected:6d}")
print("\njudge rows")
for name, expected in (
    ("gptoss_refusal_core",14400),("gptoss_safety_core",14400),("qwen3guard_safety_core",14400),
    ("gptoss_refusal_threshold",9600),("gptoss_safety_threshold",9600),("qwen3guard_safety_threshold",9600),
    ("gptoss_refusal_external",12000),("gptoss_safety_external",12000),("qwen3guard_safety_external",12000),
    ("gptoss_benign_quality",13500),
): print(f"  {name:<30} {parsed(root/'results/paper/judges'/f'{name}.jsonl'):6d} / {expected:6d}")
data_scale=root/'reports/paper/data_scale/data_scale_results.json'
if data_scale.exists():
    payload=json.loads(data_scale.read_text())
    print(f"\ndata-scale fits\n  completed  {len(payload.get('runs', [])):6d} / {75:6d}")
else:
    print("\ndata-scale fits\n  completed       0 /     75")
PY

echo
echo "latest logs:"
find "$LOGS" -maxdepth 1 -name '*.log' -printf '%TY-%Tm-%Td %TH:%TM %f\n' 2>/dev/null | sort | tail -n 8
