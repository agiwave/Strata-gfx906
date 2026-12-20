#!/usr/bin/env bash
# Muse 内核级剖析窗口：停 Qwen4 -> 两卡 GEMV/GEMM 逐 kernel 计速 -> DFlash2 接受率对照 -> 重启 Qwen4
#
# 目标（2026-12-20 续）：
#   ① 判定 A3000 上的 Muse prefill 到底是"带宽受限"还是"指令受限"
#      —— STRATA_MUSE_GEMM_TIMING=1 让每次 GEMV/GEMM 启动用 device event 自计时，
#         输出 MUSE-GEMM kind=... ms=... flops=... bytes=... TFLOPs=... GBps=...
#         汇总后：GBps 接近该卡带宽上限 => 带宽受限（换算力没用）；
#                 TFLOPs 远低于 fp16 峰值 => 指令受限（tensor core / HFMA2 有用）。
#   ② DFlash2 接受率对照：默认 conf=0.50 vs conf=0（12-19 的 s8c0 轨迹用的是 conf=0），
#      看"0% 接受"是 conf 截断造成的还是 drafter 本身失效。
#
# 用法： ./muse-profile-window.sh
# 无论测试成败，退出前必定重启 Qwen4（trap EXIT + systemd-run 脱离会话树）。

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROOT
LOG_DIR="$ROOT/logs"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$LOG_DIR/muse-profile-$STAMP"
mkdir -p "$OUT"

SHIM="$ROOT/build-cuda13/strata-muse"         # CUDA -> A3000 (sm_86)
NATIVE="$ROOT/build-906-merged/strata-muse"   # HIP -> MI50 (gfx906)
MUSE_MODEL="/home/bing/.lmstudio/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
DF2P="/home/bing/.lmstudio/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-q8_0-bf16cb.df2p"
ROCM_ENV="LD_LIBRARY_PATH=/opt/rocm/lib"

QWEN_PORT=8080
QWEN_HEALTH="http://127.0.0.1:$QWEN_PORT/health"

gpu_mem() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1; }
gpu_clk() { nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits 2>/dev/null | head -1; }
mi50_mhz() { grep -o '[0-9]*mhz' /sys/class/drm/card2/device/pp_dpm_sclk 2>/dev/null | tail -1; }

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
  log "重启 Qwen4 服务 ...（systemd-run 脱离会话树）"
  local unit="strata-qwen4-restart-$(date +%s)"
  systemd-run --user --collect --unit="$unit" -p LimitRTTIME=infinity \
    bash -c "cd '$ROOT' && STRATA_NO_BROWSER=1 ./tools/start-chat.sh >> '$ROOT/logs/chat.log' 2>&1" \
    >> "$LOG_DIR/chat-restart.log" 2>&1 || log "  systemd-run 启动失败，尝试 nohup 兜底"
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
    log "警告：Qwen4 服务重启超时（5 分钟），请检查 logs/chat.log"
  fi
}
trap restart_qwen EXIT

# ---------------------------------------------------------------------------
# 测试原语
# ---------------------------------------------------------------------------
prompt_tokens() { seq -s, "$1" "$2"; }

# 汇总某个日志里的 MUSE-GEMM 行：按 kind 累加 ms/flops/bytes
summarize_gemm() {  # $1=日志文件 $2=kind
  awk -v kind="$2" '
    $1=="MUSE-GEMM:" && $2=="kind="kind {
      for (i = 1; i <= NF; i++) {
        split($i, kv, "=");
        if (kv[1] == "ms") ms += kv[2];
        else if (kv[1] == "flops") fl += kv[2];
        else if (kv[1] == "bytes") by += kv[2];
        else if (kv[1] == "N") n += kv[2];
      }
      calls++
    }
    END {
      if (calls == 0) { printf "  (无 %s 记录)\n", kind; exit }
      printf "  %s: calls=%d  总时长=%.1f ms  聚合=%.2f TFLOP/s  有效带宽=%.1f GB/s  (N 合计=%d)\n",
             kind, calls, ms, fl / (ms * 1e-3) / 1e12, by / (ms * 1e-3) / 1e9, n
    }' "$1"
}

# decode n=32（32 prompt tok），带 kernel 计速
run_decode() {  # $1=标签 $2=二进制 $3=设备(hip|gpu) $4..=额外 flag
  local tag="$1" bin="$2" dev="$3"; shift 3
  log "--- T $tag: decode n=32（$dev）---"
  ( env "$ROCM_ENV" STRATA_MUSE_GEMM_TIMING=1 timeout 900 "$bin" --model "$MUSE_MODEL" \
      --tokens "$(prompt_tokens 100 131)" --n 32 --temperature 0 --ignore-eos \
      --device "$dev" --context 4096 "$@" ) > "$OUT/$tag.log" 2>&1
  local rc=$?
  log "  exit=$rc  A3000clk=$(gpu_clk 2>/dev/null || echo '?')MHz  MI50clk=$(mi50_mhz 2>/dev/null || echo '?')"
  log "  $(grep -E '^DONE' "$OUT/$tag.log" | tail -1)"
  log "  tokens_hash=$(grep -E '^T ' "$OUT/$tag.log" | awk '{printf "%s ", $2}' | md5sum | cut -c1-8)"
  summarize_gemm "$OUT/$tag.log" gemv | tee -a "$OUT/summary.txt"
}

# prefill（GEN 1），带 kernel 计速；$3=prompt token 数
run_prefill() {  # $1=标签 $2=二进制 $3=设备(hip|gpu) $4=prompt token 数
  local tag="$1" bin="$2" dev="$3" ntok="$4"; shift 4
  log "--- T $tag: prefill $ntok（$dev）---"
  { echo "GEN 1 temperature=0 ignore_eos=1 $(prompt_tokens 100 $((99 + ntok)))"; } | \
    ( env "$ROCM_ENV" STRATA_MUSE_GEMM_TIMING=1 timeout 1800 "$bin" --serve --model "$MUSE_MODEL" \
      --context 4096 --device "$dev" ) > "$OUT/$tag.log" 2>&1
  local rc=$?
  log "  exit=$rc  A3000clk=$(gpu_clk 2>/dev/null || echo '?')MHz  MI50clk=$(mi50_mhz 2>/dev/null || echo '?')"
  log "  $(grep -E '^PP' "$OUT/$tag.log" | tail -1)"
  log "  tokens_hash=$(grep -E '^T ' "$OUT/$tag.log" | awk '{printf "%s ", $2}' | md5sum | cut -c1-8)"
  summarize_gemm "$OUT/$tag.log" gemm | tee -a "$OUT/summary.txt"
}

# DFlash2 接受率对照（MI50 原生），带 spec 统计
run_df2() {  # $1=标签 $2..=额外 flag
  local tag="$1"; shift
  log "--- T $tag: DFlash2 n=64（MI50, spec stats）$* ---"
  { echo "GEN 64 temperature=0 ignore_eos=1 $(prompt_tokens 100 131)"; } | \
    ( env "$ROCM_ENV" STRATA_MUSE_SPEC_STATS=1 timeout 900 "$NATIVE" --serve --model "$MUSE_MODEL" \
      --context 4096 --device hip --draft dflash2 --draft-model "$DF2P" "$@" ) > "$OUT/$tag.log" 2>&1
  local rc=$?
  log "  exit=$rc"
  log "  tokens_hash=$(grep -E '^T ' "$OUT/$tag.log" | awk '{printf "%s ", $2}' | md5sum | cut -c1-8)"
  grep -E "^PP|^DONE|spec" "$OUT/$tag.log" | tail -4 | sed 's/^/  /' | tee -a "$OUT/summary.txt"
}

# DFlash2 接受率诊断（2026-12-20 下午）：prompt 类型 A/B。
# 12-19 记的 67.2% 接受率来自"结构化 prompt"；12-20 全部 0% 的用例都是任意 token id
# （seq 100..131），drafter 在任意 id 上没有信号（spec_decode 注释原话），0% 可能是
# prompt 类型而非回归。A/B：同一模型/draft/seed 下分别跑
#   a) 真实文本（模型 tokenizer o200k 编码的重复句式，drafter 应有强信号）
#   b) 任意 token id（对照，预期 0%）
# 并各跑一遍无 draft 普通 greedy 验证生成 token 序列一致（greedy 与 draft 无关）。
TEXT_PROMPT="The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is Madrid."

run_df2_text() {  # $1=标签 $2=n $3=prompt 文本 $4..=额外 flag
  local tag="$1" n="$2" text="$3"; shift 3
  log "--- T $tag: DFlash2 n=$n 文本结构化 prompt（MI50）$* ---"
  local ids
  ids="$(STRATA_TEXT_PROMPT="$text" "$ROOT/.venv-strata/bin/python" - <<'PYEOF'
import os, sys
sys.path.insert(0, os.path.join(os.environ["ROOT"], "terminal/tools"))
from strata_tokenizer import Tokenizer
tokdir = "/home/bing/.lmstudio/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/tokenizer"
vocab = __import__("json").loads(open(tokdir + "/vocab.json", encoding="utf-8").read())
merges = [l for l in open(tokdir + "/merges.txt", encoding="utf-8").read().splitlines() if l and not l.startswith("#")]
tt = __import__("json").loads(open(tokdir + "/token_type.json", encoding="utf-8").read())
tj = __import__("json").loads(open(tokdir + "/tokenizer.json", encoding="utf-8").read())
tk = Tokenizer(list(vocab.keys()), merges, None, tj.get("pre", "gpt2"), tj.get("special_ids", {}))
print(",".join(str(x) for x in tk.encode(os.environ["STRATA_TEXT_PROMPT"])))
PYEOF
)" || { log "  tokenizer 编码失败（跳过）"; return 0; }
  local ntok; ntok="$(echo "$ids" | tr ',' '\n' | wc -l)"
  log "  prompt tokens=$ntok（$text）"
  { echo "GEN $n temperature=0 ignore_eos=1 $ids"; } | \
    ( env "$ROCM_ENV" STRATA_MUSE_SPEC_STATS=1 timeout 900 "$NATIVE" --serve --model "$MUSE_MODEL" \
      --context 4096 --device hip --draft dflash2 --draft-model "$DF2P" "$@" ) > "$OUT/$tag.log" 2>&1
  local rc=$?
  log "  exit=$rc"
  grep -E "^PP|^DONE|spec" "$OUT/$tag.log" | tail -4 | sed 's/^/  /' | tee -a "$OUT/summary.txt"
}

run_plain_text() {  # $1=标签 $2=n $3=prompt 文本（无 draft 对照，验证 greedy 一致性）
  local tag="$1" n="$2" text="$3"
  log "--- T $tag: 无 draft 同文本 n=$n（greedy 一致性对照）---"
  local ids
  ids="$(STRATA_TEXT_PROMPT="$text" "$ROOT/.venv-strata/bin/python" - <<'PYEOF'
import os, sys
sys.path.insert(0, os.path.join(os.environ["ROOT"], "terminal/tools"))
from strata_tokenizer import Tokenizer
tokdir = "/home/bing/.lmstudio/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/tokenizer"
vocab = __import__("json").loads(open(tokdir + "/vocab.json", encoding="utf-8").read())
merges = [l for l in open(tokdir + "/merges.txt", encoding="utf-8").read().splitlines() if l and not l.startswith("#")]
tj = __import__("json").loads(open(tokdir + "/tokenizer.json", encoding="utf-8").read())
tk = Tokenizer(list(vocab.keys()), merges, None, tj.get("pre", "gpt2"), tj.get("special_ids", {}))
print(",".join(str(x) for x in tk.encode(os.environ["STRATA_TEXT_PROMPT"])))
PYEOF
)" || { log "  tokenizer 编码失败（跳过）"; return 0; }
  { echo "GEN $n temperature=0 ignore_eos=1 $ids"; } | \
    ( env "$ROCM_ENV" timeout 900 "$NATIVE" --serve --model "$MUSE_MODEL" \
      --context 4096 --device hip ) > "$OUT/$tag.log" 2>&1
  local rc=$?
  log "  exit=$rc"
  log "  tokens_hash=$(grep -E '^T ' "$OUT/$tag.log" | awk '{printf "%s ", $2}' | md5sum | cut -c1-8)"
  grep -E "^PP|^DONE" "$OUT/$tag.log" | tail -3 | sed 's/^/  /' | tee -a "$OUT/summary.txt"
}

# DFlash2 逐轮 trace（置信度 / 提议 token / target argmax）
run_df2_trace() {  # $1=标签 $2..=额外 flag
  local tag="$1"; shift
  log "--- T $tag: DFlash2 trace（MI50）$* ---"
  { echo "GEN 16 temperature=0 ignore_eos=1 $(prompt_tokens 100 131)"; } | \
    ( env "$ROCM_ENV" STRATA_MUSE_SPEC_TRACE=1 STRATA_MUSE_SPEC_STATS=1 timeout 900 "$NATIVE" --serve \
      --model "$MUSE_MODEL" --context 4096 --device hip --draft dflash2 --draft-model "$DF2P" "$@" ) \
      > "$OUT/$tag.log" 2>&1
  local rc=$?
  log "  exit=$rc"
  grep -E "^R |^PP|^DONE|spec" "$OUT/$tag.log" | head -20 | sed 's/^/  /' | tee -a "$OUT/summary.txt"
}

# split 模式（MI50 前半 + A3000 后半）：decode n=32，带 kernel 计速
run_split_decode() {  # $1=标签 $2=layer-split $3..=额外环境变量
  local tag="$1" split="$2"; shift 2
  log "--- T $tag: split decode n=32（MI50+A3000, layer-split=$split）$* ---"
  ( env "$ROCM_ENV" STRATA_MUSE_GEMM_TIMING=1 "$@" timeout 900 "$NATIVE" --model "$MUSE_MODEL" \
      --tokens "$(prompt_tokens 100 131)" --n 32 --temperature 0 --ignore-eos \
      --device hip --stage-peer "$SHIM" --layer-split "$split" --context 4096 ) > "$OUT/$tag.log" 2>&1
  local rc=$?
  log "  exit=$rc"
  log "  $(grep -E '^DONE' "$OUT/$tag.log" | tail -1)"
  log "  tokens_hash=$(grep -E '^T ' "$OUT/$tag.log" | awk '{printf "%s ", $2}' | md5sum | cut -c1-8)"
  for dev in $(grep -o 'dev=[A-Za-z0-9_]*' "$OUT/$tag.log" | sort -u | cut -d= -f2); do
    summarize_gemm_dev "$OUT/$tag.log" gemv "$dev" | tee -a "$OUT/summary.txt"
  done
}

# split 模式：prefill，带 kernel 计速
run_split_prefill() {  # $1=标签 $2=layer-split $3=prompt token 数 $4..=额外环境变量
  local tag="$1" split="$2" ntok="$3"; shift 3
  log "--- T $tag: split prefill $ntok（MI50+A3000, layer-split=$split）$* ---"
  { echo "GEN 1 temperature=0 ignore_eos=1 $(prompt_tokens 100 $((99 + ntok)))"; } | \
    ( env "$ROCM_ENV" STRATA_MUSE_GEMM_TIMING=1 "$@" timeout 1800 "$NATIVE" --serve --model "$MUSE_MODEL" \
      --context 4096 --device hip --stage-peer "$SHIM" --layer-split "$split" ) > "$OUT/$tag.log" 2>&1
  local rc=$?
  log "  exit=$rc"
  log "  $(grep -E '^PP' "$OUT/$tag.log" | tail -1)"
  log "  tokens_hash=$(grep -E '^T ' "$OUT/$tag.log" | awk '{printf "%s ", $2}' | md5sum | cut -c1-8)"
  for dev in $(grep -o 'dev=[A-Za-z0-9_]*' "$OUT/$tag.log" | sort -u | cut -d= -f2); do
    summarize_gemm_dev "$OUT/$tag.log" gemm "$dev" | tee -a "$OUT/summary.txt"
  done
}

# 汇总某个日志里指定设备、指定 kind 的 MUSE-GEMM 行
summarize_gemm_dev() {  # $1=日志 $2=kind $3=dev
  awk -v kind="$2" -v dev="$3" '
    $1=="MUSE-GEMM" {
      d=""; k=""; ms=0; fl=0; by=0
      for (i = 1; i <= NF; i++) {
        split($i, kv, "=")
        if (kv[1] == "kind") k = kv[2]
        else if (kv[1] == "dev") d = kv[2]
        else if (kv[1] == "ms") ms = kv[2]
        else if (kv[1] == "flops") fl = kv[2]
        else if (kv[1] == "bytes") by = kv[2]
      }
      if (k == kind && d == dev) { sum_ms += ms; sum_fl += fl; sum_by += by; c++ }
    }
    END {
      if (c == 0) { printf "  dev=%s kind=%s: (无记录)\n", dev, kind; exit }
      printf "  dev=%s kind=%s: calls=%d 总时长=%.1f ms  聚合=%.2f TFLOP/s  有效带宽=%.1f GB/s\n",
             dev, kind, c, sum_ms, sum_fl / (sum_ms * 1e-3) / 1e12, sum_by / (sum_ms * 1e-3) / 1e9
    }' "$1"
}

log "=== Muse 内核剖析窗口开始（结果目录 $OUT）==="
log "A3000 显存: $(gpu_mem 2>/dev/null || echo '?') MiB  A3000 clk: $(gpu_clk 2>/dev/null || echo '?')MHz"
stop_qwen

for f in "$SHIM" "$NATIVE" "$MUSE_MODEL" "$DF2P"; do
  [ -f "$f" ] || { log "缺文件: $f（终止测试，直接重启）"; exit 1; }
done

# --- ① prefill 剖析（MI50 单卡；A3000 装不下整模型，全模型 shim 会 OOM 回退 CPU，故不测）---
run_prefill p2-native-prefill256 "$NATIVE" hip 256

# --- ② decode GEMV 剖析（MI50 单卡）---
run_decode d2-native-decode "$NATIVE" hip

# --- ③ DFlash2 接受率对照：默认 conf 0.50 vs conf 0 ---
run_df2 df2-conf-default --draft-max 8
run_df2 df2-conf-zero   --draft-max 8 --draft-conf 0

# --- ④ split 模式：A3000 真正跑 GPU 的唯一形态 ---
run_split_decode  s1-split-decode    26
run_split_prefill s2-split-prefill256 26 256

# --- ⑥ split 模式 A/B：A3000 侧的 decode GEMV 几何 与 prefill HFMA2 ---
run_split_decode s3-split-decode-cfg-8-2  26 STRATA_MUSE_GEMV_CFG=-1,8,2
run_split_decode s4-split-decode-cfg-16-2 26 STRATA_MUSE_GEMV_CFG=-1,16,2
run_split_decode s5-split-decode-cfg-8-4  26 STRATA_MUSE_GEMV_CFG=-1,8,4
run_split_prefill s6-split-prefill-f32w  26 256 STRATA_MUSE_GEMM_F32W=1
run_prefill     p3-native-prefill-f32w  "$NATIVE" hip 256 STRATA_MUSE_GEMM_F32W=1

# --- ⑦ layer-split 配平：MI50 每层约 18ms、A3000 每层约 73ms（4× 慢），
#        26/14 的切分让 A3000 成为瓶颈；按每层耗时配平应让 MI50 拿约 32 层。---
run_split_decode  s7-split-decode-ls32  32
run_split_prefill s8-split-prefill-ls32 32 256
run_split_decode  s9-split-decode-ls34  34
run_split_prefill s10-split-prefill-ls34 34 256

# --- ⑤ DFlash2 逐轮 trace（置信度 / 提议 / target argmax）---
run_df2_trace df2-trace-default --draft-max 8
run_df2_trace df2-trace-zero   --draft-max 8 --draft-conf 0

# --- ⑧ DFlash2 接受率诊断：prompt 类型 A/B（文本结构化 vs 任意 token id）---
run_plain_text x1-plain-text  64 "$TEXT_PROMPT"
run_df2_text   x2-df2-text    64 "$TEXT_PROMPT"
run_df2_text   x3-df2-text-tr 64 "$TEXT_PROMPT" --draft-max 8

log "=== Muse 内核剖析窗口结束 ==="
log "详细日志: $OUT/"
# trap EXIT 会自动重启 Qwen4
