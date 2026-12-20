#!/usr/bin/env bash
# Muse A3000 decode/prefill 内核调优窗口：停 Qwen4 -> 多配置实测 -> 重启 Qwen4（单脚本完成）
#
# 目标（2026-12-20）：
#   ① decode GEMV（q4k_gemv16_sdot_sh）的 WAVES/UNROLL 按 sm_86 扫描
#      （STRATA_MUSE_GEMV_CFG="shape,waves,unroll" 运行时覆盖，shape=-1 全分支）
#   ② prefill/batched GEMM 的 HFMA2 fp16 点积变体 A/B
#      （STRATA_MUSE_FDOT2_HFMA2=1，仅 CUDA/shim 构建生效，非 bitwise 等价，纯性能实验）
#   ③ DFlash2 接受率诊断（STRATA_MUSE_SPEC_STATS=1）：解释 12-19 49.3 vs 12-20 31.4 tok/s
#
# 用法： ./muse-tune-window.sh
# 无论测试成败，退出前必定尝试重启 Qwen4（trap EXIT 保证）。

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$ROOT/logs"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$LOG_DIR/muse-tune-$STAMP"
mkdir -p "$OUT"

SHIM="$ROOT/build-cuda13/strata-muse"         # CUDA -> A3000
NATIVE="$ROOT/build-906-merged/strata-muse"   # HIP -> MI50（仅 DFlash2 诊断用）
MUSE_MODEL="/home/bing/.lmstudio/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
DF2P="/home/bing/.lmstudio/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-q8_0-bf16cb.df2p"
ROCM_ENV="LD_LIBRARY_PATH=/opt/rocm/lib"

QWEN_PORT=8080
QWEN_HEALTH="http://127.0.0.1:$QWEN_PORT/health"

mi50_mhz() { grep -o '[0-9]*mhz' /sys/class/drm/card2/device/pp_dpm_sclk 2>/dev/null | tail -1; }
gpu_mem()  { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1; }
gpu_clk()  { nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits 2>/dev/null | head -1; }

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
# 测试原语
# ---------------------------------------------------------------------------
prompt_tokens() { seq -s, "$1" "$2"; }

# decode n=32（32 prompt tok），可带环境变量覆盖；记录 ms/token 与生成 token 哈希
run_decode() {  # $1=标签 $2..=环境变量（KEY=VAL 形式）
  local tag="$1"; shift
  log "--- T $tag: decode n=32 ---"
  ( env "$ROCM_ENV" "$@" timeout 600 "$SHIM" --model "$MUSE_MODEL" \
      --tokens "$(prompt_tokens 100 131)" --n 32 --temperature 0 --ignore-eos \
      --device gpu --context 4096 ) > "$OUT/$tag.log" 2>&1
  local rc=$?
  local done_line hash
  done_line="$(grep -E '^DONE' "$OUT/$tag.log" | tail -1)"
  hash="$(grep -E '^T ' "$OUT/$tag.log" | awk '{printf "%s ", $2}' | md5sum | cut -c1-8)"
  log "  exit=$rc  A3000clk=$(gpu_clk 2>/dev/null || echo '?')MHz  tokens_hash=$hash"
  log "  $done_line"
}

# prefill 1024（GEN 1），可带环境变量覆盖
run_prefill() {  # $1=标签 $2..=环境变量
  local tag="$1"; shift
  log "--- T $tag: prefill 1024 (GEN 1) ---"
  { echo "GEN 1 temperature=0 ignore_eos=1 $(prompt_tokens 100 1123)"; } | \
    ( env "$ROCM_ENV" "$@" timeout 900 "$SHIM" --serve --model "$MUSE_MODEL" \
      --context 4096 --device gpu ) > "$OUT/$tag.log" 2>&1
  local rc=$?
  local pp_line hash
  pp_line="$(grep -E '^PP' "$OUT/$tag.log" | tail -1)"
  hash="$(grep -E '^T ' "$OUT/$tag.log" | awk '{printf "%s ", $2}' | md5sum | cut -c1-8)"
  log "  exit=$rc  A3000clk=$(gpu_clk 2>/dev/null || echo '?')MHz  tokens_hash=$hash"
  log "  $pp_line"
}

# DFlash2 诊断（原生 HIP/MI50），带 spec 统计
run_df2_diag() {  # $1=标签 $2=draft-max $3..=额外 flag
  local tag="$1" dm="$2"; shift 2
  log "--- T $tag: DFlash2 n=64 draft-max=$dm（MI50, spec stats）---"
  { echo "GEN 64 temperature=0 ignore_eos=1 $(prompt_tokens 100 131)"; } | \
    ( env "$ROCM_ENV" STRATA_MUSE_SPEC_STATS=1 timeout 900 "$NATIVE" --serve --model "$MUSE_MODEL" \
      --context 4096 --device hip --draft dflash2 --draft-model "$DF2P" --draft-max "$dm" "$@" ) \
      > "$OUT/$tag.log" 2>&1
  local rc=$?
  log "  exit=$rc  MI50clk=$(mi50_mhz)"
  grep -E "^PP|^DONE|spec" "$OUT/$tag.log" | tail -4 | sed 's/^/  /' | tee -a "$OUT/summary.txt"
}

log "=== Muse 调优窗口开始（结果目录 $OUT）==="
log "MI50 初始时钟: $(mi50_mhz 2>/dev/null || echo '?')  A3000 显存: $(gpu_mem 2>/dev/null || echo '?') MiB  A3000 clk: $(gpu_clk 2>/dev/null || echo '?')MHz"
stop_qwen

for f in "$SHIM" "$NATIVE" "$MUSE_MODEL" "$DF2P"; do
  [ -f "$f" ] || { log "缺文件: $f（终止测试，直接重启）"; exit 1; }
done

# --- 基线（默认配置）---
run_decode  base-decode
run_prefill base-prefill1024

# --- ① decode GEMV 配置扫描（shape=-1 全分支；WAVES x UNROLL）---
for cfg in "-1,4,4" "-1,8,4" "-1,8,2" "-1,16,2" "-1,16,4" "-1,4,2"; do
  tag="gemv-cfg${cfg//,/-}-decode"
  run_decode "$tag" "STRATA_MUSE_GEMV_CFG=$cfg"
done

# --- ② prefill HFMA2 A/B ---
run_prefill hfma2-prefill1024 STRATA_MUSE_FDOT2_HFMA2=1
run_decode  hfma2-decode      STRATA_MUSE_FDOT2_HFMA2=1   # decode 不走 f16 GEMM，验证无副作用

# --- ③ DFlash2 接受率诊断（MI50 原生）---
run_df2_diag df2-dm8  8
run_df2_diag df2-dm4  4

log "=== Muse 调优窗口结束 ==="
log "详细日志: $OUT/"
# trap EXIT 会自动重启 Qwen4