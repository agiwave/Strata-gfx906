#!/usr/bin/env bash
# 重启流程本体：作为 systemd 瞬态单元（strata-restart-<ts>.service）的主进程运行。
#
# 设计要点（2026-12-18 三次失败换来的教训）：
# 1. WorkBuddy 会话本身就跑在被重启的模型上，agent 侧只能"派发后立刻退出"；
#    停旧服务/启动/等就绪必须全部在本单元内完成，agent 断连不影响流程。
# 2. 最终服务经 systemd-run（dbus）派发为独立瞬态单元 strata-chat.service ——
#    该单元由 user manager 直接 fork，不在本单元的 cgroup 里，本脚本退出后的
#    cgroup 回收（KillMode=control-group）不会波及服务。22:37 那次"就绪即被杀"
#    正是因为服务是本单元脚本的子进程。
# 3. 开头 sleep 10：给派发方（agent 回合）的收尾输出留出落盘时间。
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TUNING="${1:-}"
LOG="$ROOT/logs/restart.log"
log(){ echo "[$(date '+%F %T')] restart-flow: $*" >> "$LOG"; }

log "开始（tuning=${TUNING:-无，走默认叠加}）"
sleep 10

# ---------- 1) 停旧服务 ----------
systemctl --user stop strata-chat.service 2>>"$LOG" || true
for i in $(seq 1 15); do
  pgrep -f 'build-cuda13/strata --serve' >/dev/null 2>&1 || break
  sleep 1
done
if pgrep -f 'build-cuda13/strata --serve' >/dev/null 2>&1; then
  pkill -KILL -f 'build-cuda13/strata --serve' 2>>"$LOG" || true
  sleep 2
fi
pgrep -f 'serve\.server' >/dev/null 2>&1 && pkill -KILL -f 'serve\.server' 2>>"$LOG" || true
log "旧服务已停止"

# ---------- 2) 派发新服务单元（dbus 创建，独立 cgroup）----------
systemctl --user reset-failed strata-chat.service 2>/dev/null || true
TUN_ARG=""
if [ -n "$TUNING" ]; then
  case "$TUNING" in /*) T_ARG="$TUNING" ;; *) T_ARG="$ROOT/$TUNING" ;; esac
  [ -f "$T_ARG" ] || { log "tuning 文件不存在: $TUNING"; exit 2; }
  TUN_ARG="--tuning $T_ARG"
fi
systemd-run --user --unit=strata-chat --collect \
  --property=Restart=on-failure --property=RestartSec=5 \
  --setenv=PATH="$PATH" \
  --setenv=XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}" \
  --setenv=STRATA_NO_BROWSER=1 \
  "$ROOT/start-chat.sh" $TUN_ARG >>"$LOG" 2>&1
log "strata-chat 单元已派发"

# ---------- 3) 等就绪（最长 6 分钟），结果只写日志 ----------
for i in $(seq 1 72); do
  if curl -fsS --max-time 3 http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
    log "服务就绪（等待 $((i*5)) 秒）：http://127.0.0.1:8080/"
    exit 0
  fi
  sleep 5
done
log "等待就绪超时（6 分钟），请检查 logs/chat.log"
exit 1
