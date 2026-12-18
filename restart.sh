#!/usr/bin/env bash
# Strata 服务重启脚本（已验证可靠，2026-12-18 晚多次成功）
#
# 用法：
#   ./restart.sh              # 停旧服务并用当前二进制重启，等模型就绪
#   ./restart.sh --status     # 只查看服务状态
#
# 设计要点（血泪教训，勿改回 nohup/setsid）：
#   1. 必须用 systemd-run --user 托管：本会话跑在 Strata 模型上，nohup+setsid 派出的
#      守护进程会被 WorkBuddy 环境回收，导致重启失效；systemd 用户级 manager 不受影响。
#   2. start-chat.sh 必须是 systemd 单元的【主进程】（直接 exec，不能后台化）：
#      systemd-run 的单元脚本退出时会按默认 KillMode=control-group 杀掉整个 cgroup，
#      后台化的 start-chat.sh 连同模型服务一起被回收（22:37 那次"服务就绪后被杀"）。
#   3. 脚本必须"启动+等待就绪"一体执行：中途被打断会留下停机状态。
#      本脚本在单元内等就绪，单元保持 active，服务不回收。
#   4. Restart=on-failure 让服务崩溃后 systemd 自动拉起（RestartSec=5）。
#   5. 前置检查：新二进制必须比运行中的进程新，否则拒绝重启（避免起旧版）。
#
# 配置：默认 strata-cuda-hip-qwen4.json + tuning/cuda-hip-best.json（start-chat.sh 自动叠加）。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="$ROOT/logs/restart.log"
PORT="${STRATA_PORT:-8080}"
HOST=127.0.0.1
UNIT="strata-chat"
mkdir -p "$ROOT/logs"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

status() {
  local active
  active="$(systemctl --user is-active "$UNIT.service" 2>/dev/null || true)"
  if [ "$active" = active ] && curl -fsS --max-time 3 "http://$HOST:$PORT/v1/models" >/dev/null 2>&1; then
    echo "服务运行中（unit active，/v1/models 就绪）"
    return 0
  fi
  echo "服务未运行（unit: ${active:-unknown}）"
  return 1
}

if [ "${1:-}" = "--status" ]; then status; exit $?; fi

# ---------- 前置检查 ----------
CUDA_EXE="$ROOT/build-cuda13/strata"
HELPER_EXE="$ROOT/build-906-merged/strata-hip-helper"
[ -x "$CUDA_EXE" ] || { log "缺少可执行文件: $CUDA_EXE（先 cmake --build build-cuda13）"; exit 1; }
[ -x "$HELPER_EXE" ] || { log "缺少可执行文件: $HELPER_EXE"; exit 1; }
[ -x "$ROOT/start-chat.sh" ] || { log "缺少 start-chat.sh"; exit 1; }

SRV_PID="$(pgrep -f 'serve\.server --engine strata' | head -1 || true)"
if [ -n "${SRV_PID:-}" ]; then
  NEWEST="$(stat -c %Y "$CUDA_EXE" "$HELPER_EXE" | sort -n | tail -1)"
  SRV_START="$(ps -o lstart= -p "$SRV_PID" | xargs -I{} date -d '{}' +%s)"
  if [ "$NEWEST" -lt "$SRV_START" ]; then
    log "引擎二进制不比运行中的进程新（先重建再重启）。放弃。"
    exit 1
  fi
  log "运行中服务 pid=$SRV_PID，新二进制已就绪。"
fi

# 端口被其他程序占用的检查
if (exec 3<>/dev/tcp/$HOST/"$PORT") >/dev/null 2>&1; then
  if ! curl -fsS --max-time 2 "http://$HOST:$PORT/v1/models" >/dev/null 2>&1; then
    log "端口 $PORT 被其他程序占用，放弃重启。"
    exit 1
  fi
fi

# ---------- 停旧服务（systemd 单元或残留进程） ----------
systemctl --user stop "$UNIT.service" >/dev/null 2>&1 || true
SRV_PID="$(pgrep -f 'serve\.server --engine strata' | head -1 || true)"
if [ -n "${SRV_PID:-}" ]; then
  log "向旧服务 pid=$SRV_PID 发送 SIGTERM"
  kill -TERM "$SRV_PID" 2>/dev/null || true
  for i in $(seq 1 60); do kill -0 "$SRV_PID" 2>/dev/null || break; sleep 1; done
  kill -0 "$SRV_PID" 2>/dev/null && { kill -KILL "$SRV_PID" 2>/dev/null || true; sleep 2; }
  for i in $(seq 1 15); do pgrep -f 'strata --serve' >/dev/null 2>&1 || break; sleep 1; done
  pgrep -f 'strata --serve' >/dev/null 2>&1 && { pkill -KILL -f 'strata --serve' 2>/dev/null || true; sleep 2; }
  log "旧服务已停止。"
fi
for i in $(seq 1 20); do (exec 3<>/dev/tcp/$HOST/"$PORT") >/dev/null 2>&1 || break; sleep 1; done

# ---------- 用 systemd-run 启动（start-chat.sh 为主进程，等就绪） ----------
log "通过 systemd-run 启动 $UNIT.service…"
systemd-run --user --unit="$UNIT" --collect \
  --property=Restart=on-failure --property=RestartSec=5 \
  --setenv=PATH="$PATH" \
  --setenv=XDG_RUNTIME_DIR="$XDG_RUNTIME_DIR" \
  --setenv=STRATA_NO_BROWSER=1 \
  "$ROOT/start-chat.sh" >/dev/null 2>&1

# 等模型就绪：/v1/models 返回 200；最多等 10 分钟
READY=0
for i in $(seq 1 120); do
  if curl -fsS --max-time 3 "http://$HOST:$PORT/v1/models" >/dev/null 2>&1; then READY=1; break; fi
  sleep 5
done
if [ "$READY" = 1 ]; then
  log "服务就绪：http://$HOST:$PORT/（等待 $((i*5)) 秒）。unit: $UNIT.service"
  exit 0
else
  log "10 分钟内未就绪，查看 logs/chat.log 与 systemctl --user status $UNIT.service"
  exit 1
fi