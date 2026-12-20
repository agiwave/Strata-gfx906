#!/usr/bin/env bash
# 服务控制小工具：stop | start <tuning-name|-> | wait | status | restart <tuning>
# 独立脚本文件，避免 pkill -f 匹配到调用方命令行自身。
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${STRATA_PORT:-8080}"
HOST=127.0.0.1

port_in_use() { (exec 3<>/dev/tcp/127.0.0.1/"$1") >/dev/null 2>&1; }

wait_ready() {
  local timeout="${1:-600}" waited=0
  while [ "$waited" -lt "$timeout" ]; do
    if curl -fsS --max-time 2 "http://$HOST:$PORT/v1/models" 2>/dev/null | grep -q '"loaded"'; then
      return 0
    fi
    sleep 2; waited=$((waited+2))
  done
  return 1
}

stop_service() {
  local pids w=0
  pids=$(pgrep -f "serve.server.*--port $PORT" 2>/dev/null || true)
  if [ -n "$pids" ]; then
    echo "[svc] stopping pids: $pids"
    kill -TERM $pids 2>/dev/null || true
    while port_in_use "$PORT" && [ "$w" -lt 60 ]; do sleep 1; w=$((w+1)); done
    w=0
    while [ -n "$(pgrep -f "serve.server.*--port $PORT" 2>/dev/null || true)" ] && [ "$w" -lt 30 ]; do sleep 1; w=$((w+1)); done
    if [ -n "$(pgrep -f "serve.server.*--port $PORT" 2>/dev/null || true)" ]; then
      echo "[svc] SIGKILL leftovers" >&2
      pkill -KILL -f "serve.server.*--port $PORT" 2>/dev/null || true
      sleep 2
    fi
  fi
  if port_in_use "$PORT"; then echo "[svc] ERROR: port $PORT still in use" >&2; return 1; fi
  return 0
}

start_service() {
  local tuning="${1:-}"
  local args=()
  if [ -n "$tuning" ] && [ "$tuning" != "-" ]; then args=(--tuning "$ROOT/tuning/$tuning.json"); fi
  echo "[svc] starting (tuning: ${tuning:-default})"
  STRATA_NO_BROWSER=1 nohup "$ROOT/tools/start-chat.sh" "${args[@]}" >"$ROOT/logs/ab-run.log" 2>&1 &
  if ! wait_ready "${2:-600}"; then echo "[svc] ERROR: not ready in time" >&2; tail -20 "$ROOT/logs/ab-run.log" >&2; return 1; fi
  if [ -n "$tuning" ] && [ "$tuning" != "-" ]; then
    local svcpid
    svcpid=$(pgrep -f "serve.server.*--port $PORT" 2>/dev/null | head -1 || true)
    if [ -z "$svcpid" ] || ! tr '\0' ' ' < "/proc/$svcpid/cmdline" 2>/dev/null | grep -q "logs/run-$tuning.json"; then
      echo "[svc] ERROR: running config mismatch (want logs/run-$tuning.json, pid=${svcpid:-none})" >&2
      return 1
    fi
  fi
  echo "[svc] ready (tuning: ${tuning:-default})"
}

cmd="${1:-}"; shift || true
case "$cmd" in
  stop) stop_service ;;
  start) start_service "${1:-}" "${2:-600}" ;;
  restart) stop_service && start_service "${1:-}" "${2:-600}" ;;
  wait) wait_ready "${1:-600}" && echo ready ;;
  status)
    ss -ltnp 2>/dev/null | grep ":$PORT " || echo "not listening"
    pgrep -af "serve.server.*--port $PORT" || true
    ;;
  *) echo "usage: $0 stop|start <tuning|->|restart <tuning|->|wait|status" >&2; exit 2 ;;
esac
