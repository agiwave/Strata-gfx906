#!/usr/bin/env bash
# Muse 测试窗口：停 Qwen4 -> Muse 全量实测 -> 重启 Qwen4（单脚本完成）
#
# 背景：Muse（15.67GB）与 Qwen4 服务（A3000 11.5G + MI50 25.4G）显存互斥，
# 双卡 Muse（stage-peer）与 Muse 基准测试必须在 Qwen4 停机窗口内进行。
#
# 已知事实（2026-12-19/20）：
#   - build-906-merged/strata-muse  = ROCm 原生 HIP 构建 -> MI50（gfx906，调优核）
#   - build-cuda13/strata-muse      = CUDA shim 构建   -> A3000（sm_86，未调优核）
#     （该构建不含 HIP 后端：无 hip 符号、不链 libamdhip64；--device hip 也是 CUDA）
#   - 12-19 基线（MI50 高时钟、无干扰）：decode 31.0 ms/token；DFlash2 49.3 tok/s；
#     prefill 1024tok 6253ms；混合 K=32 DFlash2 37.3 tok/s、prefill 9522ms
#
# 用法： ./muse-test-window.sh        （结果落 logs/muse-window-<时间戳>/）
# 无论测试成败，退出前必定尝试重启 Qwen4（trap EXIT 保证）。

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$ROOT/logs"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$LOG_DIR/muse-window-$STAMP"
mkdir -p "$OUT"

NATIVE="$ROOT/build-906-merged/strata-muse"   # HIP -> MI50
SHIM="$ROOT/build-cuda13/strata-muse"         # CUDA -> A3000
MUSE_MODEL="/home/bing/.lmstudio/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
DF2P="/home/bing/.lmstudio/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-q8_0-bf16cb.df2p"
ROCM_ENV="LD_LIBRARY_PATH=/opt/rocm/lib"

QWEN_PORT=8080
QWEN_HEALTH="http://127.0.0.1:$QWEN_PORT/health"

mi50_mhz() { grep -o '[0-9]*mhz' /sys/class/drm/card2/device/pp_dpm_sclk 2>/dev/null | tail -1; }
gpu_mem()  { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1; }

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/summary.txt"; }

# ---------------------------------------------------------------------------
# 重启 Qwen4（trap EXIT 保证必达）
# ---------------------------------------------------------------------------
qwen_pid() { pgrep -f "serve\.server --engine strata" | head -1; }

stop_qwen() {
  local pid; pid="$(qwen_pid)"
  if [ -z "$pid" ]; then
    log "Qwen4 服务未在运行（跳过停止）"
    return 0
  fi
  log "停止 Qwen4 服务 (pid=$pid) ..."
  kill -TERM "$pid" 2>/dev/null || true
  for i in $(seq 1 60); do
    [ -z "$(qwen_pid)" ] && break
    sleep 2
  done
  if [ -n "$(qwen_pid)" ]; then
    log "  SIGTERM 超时，SIGKILL"
    pkill -KILL -f "serve\.server --engine strata" 2>/dev/null || true
    sleep 3
  fi
  # 等 A3000 显存释放（引擎子进程退出）
  for i in $(seq 1 45); do
    [ "$(gpu_mem 2>/dev/null | head -1)" -lt 1000 ] 2>/dev/null && break
    sleep 2
  done
  log "  A3000 已用显存: $(gpu_mem) MiB"
}

restart_qwen() {
  log "重启 Qwen4 服务 ...（systemd-run 脱离会话树，即使本脚本被杀服务也能存活）"
  # nohup 只防 SIGHUP，防不了后台任务会话回收时的整树清理（本次窗口实测被杀）。
  # systemd-run --user 让 start-chat.sh 挂到独立的 systemd 单元上，与调用者进程树彻底解耦。
  local unit="strata-qwen4-restart-$(date +%s)"
  systemd-run --user --collect --unit="$unit" -p LimitRTTIME=infinity \
    bash -c "cd '$ROOT' && STRATA_NO_BROWSER=1 ./tools/start-chat.sh >> '$ROOT/logs/chat.log' 2>&1" \
    >> "$LOG_DIR/chat-restart.log" 2>&1 || log "  systemd-run 启动失败（退出 $?），尝试直接 nohup 兜底"
  if ! systemctl --user is-active "$unit" >/dev/null 2>&1 && ! pgrep -f "serve.server" >/dev/null 2>&1; then
    ( cd "$ROOT" && STRATA_NO_BROWSER=1 nohup ./tools/start-chat.sh >> "$LOG_DIR/chat-restart.log" 2>&1 & )
  fi
  local ok=0
  for i in $(seq 1 150); do   # 最长 5 分钟
    if curl -fsS --max-time 2 "$QWEN_HEALTH" >/dev/null 2>&1; then ok=1; break; fi
    sleep 2
  done
  if [ "$ok" = "1" ]; then
    log "Qwen4 服务已恢复: $QWEN_HEALTH ok"
  else
    log "警告：Qwen4 服务重启超时（5 分钟），请检查 logs/chat-restart.log 与 logs/chat.log"
  fi
}
trap restart_qwen EXIT

# ---------------------------------------------------------------------------
# Muse 测试
# ---------------------------------------------------------------------------
prompt_tokens() { seq -s, "$1" "$2"; }   # $1=起始 $2=结束

run_tokens() {  # $1=二进制 $2=标签 $3=prompt结束token  （32 prompt tok, n=32 decode）
  local bin="$1" tag="$2" pend="$3"
  log "--- T $tag: decode n=32（32 prompt tok, ignore_eos）---"
  ( env "$ROCM_ENV" timeout 600 "$bin" --model "$MUSE_MODEL" \
      --tokens "$(prompt_tokens 100 "$pend")" --n 32 --temperature 0 --ignore-eos \
      --device "$4" --context 4096 ) > "$OUT/$tag.log" 2>&1
  local rc=$?
  log "  exit=$rc  clocks=$(mi50_mhz)  设备行: $(grep -iom1 'nvidia[a-z0-9 ]*\|amd[a-z0-9 ]*\|gfx[0-9a-z]*' "$OUT/$tag.log" | head -1)"
  grep -E "^DONE|^prompt|ms/token|tok/s" "$OUT/$tag.log" | tail -3 | sed 's/^/  /' | tee -a "$OUT/summary.txt"
}

run_serve() {  # $1=二进制 $2=标签 $3=n $4=prompt结束token $5=额外draft参数...（数组传参）
  local bin="$1" tag="$2" n="$3" pend="$4"; shift 4
  log "--- T $tag: serve GEN n=$n, prompt $(($pend - 99)) tok ---"
  { echo "GEN $n temperature=0 ignore_eos=1 $(prompt_tokens 100 "$pend")"; } | \
    ( env "$ROCM_ENV" timeout 900 "$bin" --serve --model "$MUSE_MODEL" \
      --context 4096 "$@" ) > "$OUT/$tag.log" 2>&1
  local rc=$?
  log "  exit=$rc  clocks=$(mi50_mhz)  设备行: $(grep -iom1 'nvidia[a-z0-9 ]*\|amd[a-z0-9 ]*\|gfx[0-9a-z]*' "$OUT/$tag.log" | head -1)"
  grep -E "^PP|^DONE" "$OUT/$tag.log" | tail -2 | sed 's/^/  /' | tee -a "$OUT/summary.txt"
}

log "=== Muse 测试窗口开始（结果目录 $OUT）==="
log "MI50 初始时钟: $(mi50_mhz)  A3000 显存: $(gpu_mem) MiB"
stop_qwen

for f in "$NATIVE" "$SHIM" "$MUSE_MODEL" "$DF2P"; do
  [ -f "$f" ] || { log "缺文件: $f（终止测试，直接重启）"; exit 1; }
done

# A) decode（32 prompt + 32 decode, 无 draft）
run_tokens "$NATIVE" A1-native-decode 131 hip
run_tokens "$SHIM"   A2-shim-decode   131 gpu

# B) DFlash2（32 prompt + 64 decode）
run_serve "$NATIVE" B1-native-df2 64 131 --device hip --draft dflash2 --draft-model "$DF2P"
run_serve "$SHIM"   B2-shim-df2   64 131 --device gpu --draft dflash2 --draft-model "$DF2P"

# C) prefill 1024（GEN 1, 1024 prompt tok）
run_serve "$NATIVE" C1-native-prefill1024 1 1123 --device hip
run_serve "$SHIM"   C2-shim-prefill1024   1 1123 --device gpu

# D) 双卡 stage-peer（主=HIP/MI50 跑 [0,32)+head+drafter, peer=CUDA/A3000 跑 [32,52)）
run_serve "$NATIVE" D1-mixed-df2          64 131 --device hip --stage-peer "$SHIM" --layer-split 32 --draft dflash2 --draft-model "$DF2P"
run_serve "$NATIVE" D2-mixed-prefill1024  1 1123 --device hip --stage-peer "$SHIM" --layer-split 32

log "=== Muse 测试窗口结束 ==="
log "详细日志: $OUT/"
# trap EXIT 会自动重启 Qwen4
