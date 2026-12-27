#!/usr/bin/env bash
# Strata 统一启动入口（交互模式）
#
# 默认（无参数）进入交互菜单：选择模型+配置 → 停旧服务 → 启动新服务 → 等就绪。
# 也可非交互直接指定配置：
#   ./tools/start.sh qwen4          # Qwen4 纯 gfx906（MI50+dflash2，默认）
#   ./tools/start.sh qwen4-mtp      # Qwen4 纯 gfx906 MTP 回退
#   ./tools/start.sh qwen4-cuda-hip # Qwen4 双卡（CUDA A3000 热/主设备 + HIP MI50 冷专家/PLE，同进程 peer）
#   ./tools/start.sh qwen4-gfx906   # 兼容别名，等同 qwen4
#   ./tools/start.sh --status       # 查看当前服务状态
#   ./tools/start.sh --stop         # 停止服务（等同 tools/stop.sh）
#
# 服务管理：
#   - 最终服务经 systemd-run 派发为独立瞬态单元 strata-chat.service（与本脚本进程树解耦）
#   - Restart=on-failure + RestartSec=5：崩溃后 systemd 自动拉起
#   - 停旧 → 启新 → 等就绪 全部在本脚本内完成（单一脚本自动重启）

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${STRATA_PORT:-8080}"
HOST=127.0.0.1
UNIT="strata-chat"
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR"

# ---------------------------------------------------------------------------
# 可选配置注册表：编号 → (标签, 配置文件, 说明)
# ---------------------------------------------------------------------------
CONFIGS=(
  "strata-gfx906-qwen4.json"
  "strata-gfx906-qwen4-mtp.json"
  "strata-cuda-hip-qwen4.json"
)
LABELS=(
  "Qwen4-35B-A3B · 纯 gfx906（MI50+dflash2）[默认]"
  "Qwen4-35B-A3B · 纯 gfx906 MTP 回退（无 dflash2）"
  "Qwen4-35B-A3B · 双卡 CUDA(A3000) 热/主设备 + HIP(MI50) 冷专家/PLE"
)
KEYS=(qwen4 qwen4-mtp qwen4-cuda-hip)

port_in_use() { (exec 3<>/dev/tcp/127.0.0.1/"$1") >/dev/null 2>&1; }

service_active() {
  [ "$(systemctl --user is-active "$UNIT.service" 2>/dev/null || true)" = "active" ]
}

current_config() {
  # 从运行中的 systemd 单元命令行推断当前配置（读 /proc cmdline 里的 --config）
  local pid
  pid="$(systemctl --user show -p MainPID --value "$UNIT.service" 2>/dev/null || echo 0)"
  [ "$pid" != "0" ] && [ -r "/proc/$pid/cmdline" ] || return 1
  local cmd
  cmd="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null)"
  case "$cmd" in
    *strata-gfx906-qwen4-mtp*) echo 1 ;;
    *strata-gfx906-qwen4*) echo 0 ;;
    *strata-cuda-hip-qwen4*) echo 2 ;;
    *) return 1 ;;
  esac
}

show_status() {
  local active
  active="$(systemctl --user is-active "$UNIT.service" 2>/dev/null || true)"
  echo "服务单元: $UNIT.service → ${active:-unknown}"
  # 兼容：窗口脚本拉起的瞬态单元（strata-*restart*）
  local extra_units
  extra_units="$(systemctl --user list-units 'strata-*restart*' --no-legend 2>/dev/null | grep -c running || true)"
  [ "$extra_units" != "0" ] && echo "另有 $extra_units 个窗口重启单元在运行"
  local api_ok=0
  curl -fsS --max-time 3 "http://$HOST:$PORT/v1/models" >/dev/null 2>&1 && api_ok=1
  if [ "$active" = "active" ] || [ "$extra_units" != "0" ]; then
    if [ "$api_ok" = "1" ]; then
      local cur
      cur="$(current_config)" && echo "当前配置: [${KEYS[$cur]}] ${LABELS[$cur]}"
      echo "API: http://$HOST:$PORT/  （/v1/chat/completions, /v1/messages）"
    else
      echo "（服务运行中但 API 未就绪，可能在加载权重）"
    fi
  else
    # 检查是否有游离的 serve.server 进程
    local pids
    pids="$(pgrep -f "serve\.server.*--port $PORT" 2>/dev/null || true)"
    if [ -n "$pids" ]; then
      echo "游离进程: $pids（不归属任何 systemd 单元）"
      [ "$api_ok" = "1" ] && echo "API: http://$HOST:$PORT/ 可用"
    else
      echo "服务未运行。"
    fi
  fi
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
    echo "警告：端口 $PORT 仍被占用" >&2
    return 1
  fi
  echo "旧服务已停止。"
}

wait_ready() {
  local timeout="${1:-300}" waited=0
  echo "等待服务就绪（最长 ${timeout}s，首次加载权重可能 1-3 分钟）..."
  while [ "$waited" -lt "$timeout" ]; do
    if curl -fsS --max-time 3 "http://$HOST:$PORT/v1/models" 2>/dev/null | grep -q '"loaded"\|"data"'; then
      echo "服务就绪（等待 ${waited}s）：http://$HOST:$PORT/"
      return 0
    fi
    sleep 3; waited=$((waited+3))
  done
  echo "等待超时（${timeout}s），请检查 logs/chat.log" >&2
  return 1
}

launch_service() {  # $1=配置文件名（仓库根下）
  local cfg_name="$1"
  local cfg="$ROOT/$cfg_name"
  [ -f "$cfg" ] || { echo "配置不存在: $cfg" >&2; return 1; }

  echo "启动配置: [$cfg_name]"
  local env_args=()
  [ -n "${STRATA_ENGINE_EXE:-}" ] && env_args+=(--setenv=STRATA_ENGINE_EXE="$STRATA_ENGINE_EXE")
  # 经 systemd-run 派发为独立单元（与本脚本解耦，脚本退出/被杀不影响服务）
  systemd-run --user --unit="$UNIT" --collect \
    --property=Restart=on-failure --property=RestartSec=5 \
    --setenv=PATH="$PATH" \
    --setenv=XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}" \
    --setenv=STRATA_NO_BROWSER=1 \
    --setenv=STRATA_CONFIG="$cfg" \
    "${env_args[@]}" \
    "$ROOT/tools/start-chat.sh" >> "$LOG_DIR/restart.log" 2>&1
  local rc=$?
  if [ "$rc" != "0" ]; then
    echo "systemd-run 派发失败（rc=$rc），回退前台启动（Ctrl+C 停止）" >&2
    STRATA_CONFIG="$cfg" STRATA_NO_BROWSER=1 exec "$ROOT/tools/start-chat.sh"
  fi
}

pick_and_restart() {  # $1=配置编号（0-based）
  local idx="$1"
  local cfg_name="${CONFIGS[$idx]}"
  local cfg="$ROOT/$cfg_name"
  if [ ! -f "$cfg" ]; then
    echo "配置不存在: $cfg" >&2
    return 1
  fi
  echo ""
  echo "=== 选择: [${KEYS[$idx]}] ${LABELS[$idx]} ==="
  stop_service
  systemctl --user reset-failed "$UNIT.service" 2>/dev/null || true
  launch_service "$cfg_name"
  wait_ready 300
}

# ---------------------------------------------------------------------------
# 交互菜单
# ---------------------------------------------------------------------------
interactive_menu() {
  echo "=========================================="
  echo "  Strata 模型服务管理"
  echo "=========================================="
  show_status
  echo ""
  echo "可选配置："
  for i in "${!KEYS[@]}"; do
    echo "  $((i+1)). ${LABELS[$i]}"
  done
  echo "  s. 查看状态"
  echo "  x. 停止服务"
  echo "  q. 退出"
  echo ""
  read -rp "选择 [1-${#CONFIGS[@]}/s/x/q]: " choice
  case "$choice" in
    s|S) show_status; interactive_menu ;;
    x|X) stop_service; show_status ;;
    q|Q) exit 0 ;;
    *)
      if [[ "$choice" =~ ^[0-9]+$ ]] && [ "$choice" -ge 1 ] && [ "$choice" -le "${#CONFIGS[@]}" ]; then
        local idx=$((choice-1))
        pick_and_restart "$idx"
      else
        echo "无效选择"; interactive_menu
      fi
      ;;
  esac
}

# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------
case "${1:-}" in
  "" ) interactive_menu ;;
  --status) show_status ;;
  --stop) stop_service ;;
  -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
  *)
    # 非交互：按 key 或编号选择
    local_idx=""
    key="$1"
    [ "$key" = "qwen4-gfx906" ] && key="qwen4"
    for i in "${!KEYS[@]}"; do
      if [ "$key" = "${KEYS[$i]}" ] || [ "$key" = "$((i+1))" ]; then
        local_idx="$i"; break
      fi
    done
    if [ -z "$local_idx" ]; then
      echo "未知配置: $1（可选: ${KEYS[*]} 或 1-${#CONFIGS[@]}）" >&2
      exit 2
    fi
    pick_and_restart "$local_idx"
    ;;
esac