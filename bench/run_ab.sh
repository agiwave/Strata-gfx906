#!/usr/bin/env bash
# Prefill A/B 一键驱动：逐组「重启引擎 -> 等待就绪 -> 跑基准 -> 汇总」。
#
# 注意：会重启 Strata 服务（中断当前会话），请在宿主机终端、确认可以中断时运行。
# 每组之间引擎完全重启，保证对比公平（官方 bench 要求）。
#
# 用法：
#   bench/run_ab.sh                     # 跑默认组：baseline prefill-auto ring256 io32 prefill-combo
#   bench/run_ab.sh baseline q4arch     # 只跑指定组
#   SIZES=1024,4096 TRIALS=5 bench/run_ab.sh   # 自定义 prompt 长度与重复次数
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv-strata/bin/python"
HOST=127.0.0.1
PORT="${STRATA_PORT:-8080}"
SIZES="${SIZES:-1024,4096,16384}"
TRIALS="${TRIALS:-3}"
RESULTS="$ROOT/bench/results"
ENGINE_LOG="$ROOT/logs/engine.log"
mkdir -p "$RESULTS"

# 默认对比组（可按需增删；名称对应 tuning/<name>.json）
AB_GROUPS=("$@")
if [ ${#AB_GROUPS[@]} -eq 0 ]; then
  AB_GROUPS=(baseline prefill-auto ring256 io32 prefill-combo)
fi

# 预检：没有任何有效调优文件就什么都不动（不停止正在运行的服务）
VALID=()
for g in "${AB_GROUPS[@]}"; do
  if [ -f "$ROOT/tuning/$g.json" ]; then
    VALID+=("$g")
  else
    echo "[ab] 跳过 $g：tuning/$g.json 不存在" >&2
  fi
done
if [ ${#VALID[@]} -eq 0 ]; then
  echo "[ab] 没有可用的调优组，未改动任何服务。" >&2
  echo "[ab] 可用组: $(cd "$ROOT/tuning" && ls *.json 2>/dev/null | sed 's/\.json$//' | tr '\n' ' ')" >&2
  exit 1
fi
AB_GROUPS=("${VALID[@]}")

port_in_use() { (exec 3<>/dev/tcp/127.0.0.1/"$1") >/dev/null 2>&1; }

wait_ready() {
  # 等待引擎就绪（最多 timeout 秒）
  local timeout="${1:-600}" waited=0
  while [ "$waited" -lt "$timeout" ]; do
    if curl -fsS --max-time 2 "http://$HOST:$PORT/v1/models" 2>/dev/null | grep -q '"loaded"'; then
      return 0
    fi
    sleep 3; waited=$((waited+3))
  done
  return 1
}

stop_service() {
  # 优雅停止：脚本里通过 `nohup ... &` 起的进程会继承「忽略 SIGINT」，
  # 所以必须用 SIGTERM（serve 的 install_stop_handlers 会走 Ctrl+C 同样的 QUIT->退出路径）。
  local pids w=0
  pids=$(pgrep -f "serve.server.*--port $PORT" 2>/dev/null || true)
  if [ -n "$pids" ]; then
    echo "[ab] 停止现有服务 (pids: $pids) ..."
    kill -TERM $pids 2>/dev/null || true
    while port_in_use "$PORT" && [ "$w" -lt 60 ]; do sleep 1; w=$((w+1)); done
    # 端口释放后等进程真正退出（引擎还在做 QUIT 清理）
    w=0
    while [ -n "$(pgrep -f "serve.server.*--port $PORT" 2>/dev/null || true)" ] && [ "$w" -lt 30 ]; do sleep 1; w=$((w+1)); done
    if [ -n "$(pgrep -f "serve.server.*--port $PORT" 2>/dev/null || true)" ]; then
      echo "[ab] SIGTERM 后仍有残留进程，SIGKILL ..." >&2
      pkill -KILL -f "serve.server.*--port $PORT" 2>/dev/null || true
      sleep 2
    fi
  fi
  if port_in_use "$PORT"; then
    echo "[ab] 错误：端口 $PORT 仍被占用，跳过本组以免测到旧引擎。" >&2
    return 1
  fi
  return 0
}

start_group() {
  local tuning="$1"
  local args=()
  [ -n "$tuning" ] && [ "$tuning" != "-" ] && args=(--tuning "$ROOT/tuning/$tuning.json")
  echo "[ab] 启动引擎（调优: ${tuning:-无}）..."
  STRATA_NO_BROWSER=1 nohup "$ROOT/tools/start-chat.sh" "${args[@]}" >"$ROOT/logs/ab-run.log" 2>&1 &
  if ! wait_ready 600; then
    echo "[ab] 引擎 600s 内未就绪，跳过本组。见 $ROOT/logs/ab-run.log" >&2
    return 1
  fi
  # 防止静默复用旧服务：确认 8080 上的 serve 用的就是本组的合并配置
  if [ -n "$tuning" ] && [ "$tuning" != "-" ]; then
    local svcpid
    svcpid=$(pgrep -f "serve.server.*--port $PORT" 2>/dev/null | head -1 || true)
    if [ -z "$svcpid" ] || ! tr '\0' ' ' < "/proc/$svcpid/cmdline" 2>/dev/null | grep -q "logs/run-$tuning.json"; then
      echo "[ab] 错误：8080 上运行的不是本组配置（期望 logs/run-$tuning.json，实际 pid=${svcpid:-无}）" >&2
      return 1
    fi
  fi
  echo "[ab] 引擎就绪（配置: ${tuning:-默认}）。"
  return 0
}

run_bench() {
  local label="$1"
  echo "[ab] 跑基准: $label (sizes=$SIZES, trials=$TRIALS) ..."
  "$PY" "$ROOT/bench/prefill_ab.py" \
    --label "$label" --engine-log "$ENGINE_LOG" \
    --output "$RESULTS/$label.json" --sizes "$SIZES" --trials "$TRIALS"
}

for g in "${AB_GROUPS[@]}"; do
  if ! stop_service; then
    echo "[ab] $g 跳过（端口未释放）" >&2; continue
  fi
  start_group "$g" || { echo "[ab] $g 启动失败，继续下一组"; continue; }
  run_bench "$g" || echo "[ab] $g 基准失败" >&2
done

stop_service
echo
echo "[ab] 全部完成，汇总对比："
"$PY" "$ROOT/bench/compare.py" "$RESULTS"
echo
echo "[ab] 引擎已停止；要继续使用请启动："
echo "     $ROOT/tools/start-chat.sh --tuning tuning/baseline.json   # 回到基线"
echo "     $ROOT/tools/start-chat.sh --tuning tuning/<最佳组>.json    # 用最佳调优"