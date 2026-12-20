#!/usr/bin/env bash
# Strata 服务停止脚本
#
# 停止 strata-chat.service 及残留引擎进程，释放 GPU 与端口。
# 用法：
#   ./tools/stop.sh          # 停止服务
#   ./tools/stop.sh --status # 只查看状态

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${STRATA_PORT:-8080}"
HOST=127.0.0.1
UNIT="strata-chat"

port_in_use() { (exec 3<>/dev/tcp/127.0.0.1/"$1") >/dev/null 2>&1; }

service_active() {
  [ "$(systemctl --user is-active "$UNIT.service" 2>/dev/null || true)" = "active" ]
}

show_status() {
  local active
  active="$(systemctl --user is-active "$UNIT.service" 2>/dev/null || true)"
  echo "服务单元: $UNIT.service → ${active:-unknown}"
  # 兼容：窗口脚本拉起的瞬态单元（strata-qwen4-restart-*）
  local extra_units
  extra_units="$(systemctl --user list-units 'strata-*restart*' --no-legend 2>/dev/null | grep -c running || true)"
  [ "$extra_units" != "0" ] && echo "另有 $extra_units 个窗口重启单元在运行"
  if [ "$active" = "active" ] || [ "$extra_units" != "0" ]; then
    if curl -fsS --max-time 3 "http://$HOST:$PORT/v1/models" >/dev/null 2>&1; then
      echo "API 就绪: http://$HOST:$PORT/"
    else
      echo "（服务运行中但 API 未就绪，可能在加载权重）"
    fi
  else
    # 检查是否有游离的 serve.server 进程
    local pids
    pids="$(pgrep -f "serve\.server.*--port $PORT" 2>/dev/null || true)"
    if [ -n "$pids" ]; then
      echo "游离进程: $pids（不归属任何 systemd 单元）"
    fi
  fi
  local pid
  pid="$(systemctl --user show -p MainPID --value "$UNIT.service" 2>/dev/null || echo 0)"
  [ "$pid" != "0" ] && echo "MainPID: $pid"
}

stop_service() {
  if service_active; then
    echo "停止 $UNIT.service ..."
    systemctl --user stop "$UNIT.service" 2>/dev/null || true
    for i in $(seq 1 30); do
      service_active || break
      sleep 1
    done
    if service_active; then
      echo "  SIGTERM 超时，SIGKILL"
      systemctl --user kill -s KILL "$UNIT.service" 2>/dev/null || true
      sleep 2
    fi
  fi
  # 兼容：停掉窗口脚本拉起的瞬态重启单元
  local restart_units
  restart_units="$(systemctl --user list-units 'strata-*restart*' --no-legend 2>/dev/null | awk '{print $1}' || true)"
  for u in $restart_units; do
    echo "停止窗口单元: $u"
    systemctl --user stop "$u" 2>/dev/null || true
  done
  # 兜底：清掉不走 systemd 单元直接拉起的残留进程
  pkill -f "serve\.server.*--port $PORT" 2>/dev/null || true
  pkill -f "start-chat\.sh" 2>/dev/null || true
  sleep 1
  if port_in_use "$PORT"; then
    echo "警告：端口 $PORT 仍被占用（可能有非 systemd 管理的进程）" >&2
    return 1
  fi
  echo "服务已停止，端口 $PORT 已释放。"
}

case "${1:-}" in
  --status) show_status ;;
  "" ) stop_service ;;
  -h|--help) echo "用法: $0 [--status]"; exit 0 ;;
  *) echo "用法: $0 [--status]" >&2; exit 2 ;;
esac