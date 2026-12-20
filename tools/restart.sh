#!/usr/bin/env bash
# Strata 服务重启脚本 —— 派发式重启（2026-12-18 最终版）
#
# 用法：
#   ./restart.sh                    # 重启（默认配置叠加）
#   ./restart.sh --tuning <file>    # 重启并额外叠加 tuning（与默认叠加共存，同名 flag 覆盖）
#   ./restart.sh --status           # 只查看服务状态
#
# 为什么必须"派发式"（三次失败的根因，勿改回前台等待）：
#   本 WorkBuddy 会话本身就跑在被重启的模型上。agent 在工具调用里直接停旧服务时，
#   模型一死 agent 回合立即被掐断（SIGKILL/502），"启动新服务"的后续步骤永远执行
#   不到，服务停在停机状态，只能用户手动拉起。
#   解法：本脚本只把整个重启流程（restart-flow.sh）派发为 systemd 瞬态单元后
#   立刻返回。停旧→启动→等就绪全部在单元内完成，agent 断连不影响流程。
#
# restart-flow.sh 内部保证：
#   1. 最终服务经 systemd-run（dbus）派发为独立瞬态单元 strata-chat.service，
#      不在 restart-flow 的 cgroup 里 —— flow 退出后的 cgroup 回收不波及服务。
#   2. start-chat.sh 是 strata-chat 单元的主进程（不能后台化，否则单元退出时
#      KillMode=control-group 会把服务一起杀掉）。
#   3. Restart=on-failure + RestartSec=5：服务崩溃后 systemd 自动拉起。
#
# 配置：默认 strata-cuda-hip-qwen4.json + tuning/cuda-hip-best.json（start-chat.sh
# 自动叠加）；--tuning 传入的额外 tuning 与默认叠加串联合并（EXTRA_TUNING 机制）。
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG="$ROOT/logs/restart.log"
PORT="${STRATA_PORT:-8080}"
HOST=127.0.0.1
UNIT="strata-chat"
mkdir -p "$ROOT/logs"

status() {
  local active
  active="$(systemctl --user is-active "$UNIT.service" 2>/dev/null || true)"
  if [ "$active" = active ] && curl -fsS --max-time 3 "http://$HOST:$PORT/v1/models" >/dev/null 2>&1; then
    echo "服务运行中（unit active，/v1/models 就绪）"
  else
    echo "服务未就绪（unit: ${active:-unknown}）"
  fi
  echo "--- restart.log 最近 5 行 ---"
  tail -5 "$LOG" 2>/dev/null
}

if [ "${1:-}" = "--status" ]; then status; exit 0; fi

# ---------- 解析参数 ----------
TUNING_ARG=""
if [ "${1:-}" = "--tuning" ]; then
  TUNING_ARG="${2:-}"
  [ -n "$TUNING_ARG" ] || { echo "用法: $0 --tuning <tuning/<name>.json>" >&2; exit 2; }
  case "$TUNING_ARG" in /*) ;; *) TUNING_ARG="$ROOT/$TUNING_ARG" ;; esac
  [ -f "$TUNING_ARG" ] || { echo "tuning 文件不存在: $TUNING_ARG" >&2; exit 2; }
fi

# ---------- 前置检查 ----------
for f in "$ROOT/build-cuda13/strata" "$ROOT/build-906-merged/strata-hip-helper" \
         "$ROOT/tools/start-chat.sh" "$ROOT/tools/restart-flow.sh"; do
  [ -x "$f" ] || { echo "缺少可执行文件: $f" >&2; exit 1; }
done

# 防重入：已有重启流程在跑就不重复派发
if systemctl --user list-units 'strata-restart-*' --no-legend 2>/dev/null | grep -q 'active running'; then
  echo "已有重启流程在执行（strata-restart-*），本次跳过。查看进度: tail -f $LOG"
  exit 0
fi

# ---------- 派发重启流程（fire-and-forget）----------
TS="$(date +%s)"
echo "[$(date '+%F %T')] dispatch: 派发重启流程（tuning=${TUNING_ARG:-默认叠加}）" >> "$LOG"
systemd-run --user --unit="strata-restart-$TS" --collect \
  --setenv=PATH="$PATH" \
  --setenv=XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}" \
  "$ROOT/tools/restart-flow.sh" "$TUNING_ARG" >/dev/null 2>&1

echo "[$(date '+%F %T')] 重启已派发（unit: strata-restart-$TS）。" | tee -a "$LOG"
echo "模型约 10 秒后停止、60-120 秒后重新就绪；期间会话会短暂 502，等它自己回来即可。"
echo "查看进度: tail -f $LOG   或   $0 --status"
exit 0
