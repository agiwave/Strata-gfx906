#!/usr/bin/env bash
# HIP VRAM budget A/B: restart the engine for each tuning group, run decode and prefill benches.
# Usage: bench/run_budget_ab.sh [group ...]
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv-strata/bin/python"
PORT="${STRATA_PORT:-8080}"
RESULTS="$ROOT/bench/results"
mkdir -p "$RESULTS"
AB_GROUPS=("$@")
if [ ${#AB_GROUPS[@]} -eq 0 ]; then
  AB_GROUPS=(cuda-hip-best hip-budget-24g hip-budget-20g hip-budget-20g-ple-cpu hip-budget-12g hip-budget-12g-ple-cpu hip-budget-8g)
fi
port_in_use() { (exec 3<>/dev/tcp/127.0.0.1/"$1") >/dev/null 2>&1; }
stop_service() {
  local pids w=0
  pids=$(pgrep -f "serve.server.*--port $PORT" 2>/dev/null || true)
  if [ -n "$pids" ]; then
    kill -TERM $pids 2>/dev/null || true
    while port_in_use "$PORT" && [ "$w" -lt 60 ]; do sleep 1; w=$((w+1)); done
    w=0
    while [ -n "$(pgrep -f "serve.server.*--port $PORT" 2>/dev/null || true)" ] && [ "$w" -lt 30 ]; do sleep 1; w=$((w+1)); done
    if [ -n "$(pgrep -f "serve.server.*--port $PORT" 2>/dev/null || true)" ]; then
      pkill -KILL -f "serve.server.*--port $PORT" 2>/dev/null || true
      sleep 2
    fi
  fi
  pkill -TERM -f "strata-hip-helper" 2>/dev/null || true
  sleep 1
  if port_in_use "$PORT"; then echo "[budget] port $PORT still busy" >&2; return 1; fi
  return 0
}
wait_ready() {
  local timeout="${1:-600}" waited=0
  while [ "$waited" -lt "$timeout" ]; do
    if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q '"loaded"'; then return 0; fi
    sleep 3; waited=$((waited+3))
  done
  return 1
}
for g in "${AB_GROUPS[@]}"; do
  echo "=== $g ==="
  stop_service || continue
  STRATA_NO_BROWSER=1 nohup "$ROOT/tools/start-chat.sh" --tuning "$ROOT/tuning/$g.json" >"$ROOT/logs/budget-$g.log" 2>&1 &
  if ! wait_ready 600; then echo "[budget] $g not ready"; tail -20 "$ROOT/logs/budget-$g.log"; continue; fi
  echo "[budget] $g ready"
  grep -E "HIP helper VRAM budget|HIP peer helper: loaded|HIP peer helper ready|device policy hot=" "$ROOT/logs/engine.log" | tail -4
  "$PY" "$ROOT/bench/decode_ab.py" --label "$g" --engine-log "$ROOT/logs/engine.log" \
    --output "$RESULTS/decode-$g.json" --trials 1 --max-tokens 128 2>&1 | tail -8
  "$PY" "$ROOT/bench/prefill_ab.py" --label "$g" --engine-log "$ROOT/logs/engine.log" \
    --output "$RESULTS/prefill-$g.json" --sizes 4096,16384 --trials 1 2>&1 | tail -8
done
stop_service
echo "[budget] done"
