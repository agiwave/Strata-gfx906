#!/usr/bin/env bash
# Strata 脚本启动（Qwen4-35B-A3B）
#
# 直接启动 terminal/serve/server.py，由它拉起已编译的引擎（strata）并在
# 127.0.0.1:8080 提供：
#   - OpenAI 兼容 API： /v1/chat/completions
#   - Anthropic 兼容 API： /v1/messages
#   - 自带聊天网页：     http://127.0.0.1:8080/
#
# 默认配置：<仓库根>/strata-cuda-hip-qwen4.json
#   - NVIDIA A3000 负责 dense 权重、KV cache 与热专家缓存，AMD MI50 (gfx906)
#     通过 strata-hip-helper 负责冷专家与 PLE 表（--device-policy cuda-hip）
#   - --max-context 262144   (256K 上下文)
#   - --kv int8 --kv-resident 20480
#   - --draft dflash2        (DFlash2 草稿器)
#   纯 gfx906 配置：<仓库根>/strata-gfx906-qwen4.json（--no-dflash/--mtp 回退用
#   strata-gfx906-qwen4-mtp.json）
#   默认叠加 tuning/cuda-hip-best.json（cuda-hip 长上下文最优；--no-tuning 关闭）
#   与 tuning/best.json（仅纯 gfx906 配置自动叠加）
#
# 用法：
#   <仓库根>/start-chat.sh              # 默认 cuda-hip 配置（不走 gfx906 调优）
#   <仓库根>/start-chat.sh --no-dflash  # 纯 gfx906 的 DFlash2/MTP 回退配置
#   <仓库根>/start-chat.sh --no-tuning  # 不叠加任何调优（纯基线配置）
#   <仓库根>/start-chat.sh --tuning tuning/<name>.json  # 显式叠加指定调优（env/user_args）
#   STRATA_CONFIG=<其他配置.json> ./start-chat.sh
# 按 Ctrl+C 停止（会一并结束引擎）。
#
# 调优（A/B 对比）：tuning/ 下的 JSON 只写要覆盖的部分（env / user_args），
# 由 bench/make_config.py 合并进生效配置；引擎计速日志落在 logs/engine.log。
# 自动叠加：gfx906 配置叠加 tuning/best.json（gfx906 开关集合，含 STRATA_Q8_PACKED 等，
# 套到 CUDA 热设备上会多占约 1.3 GiB 显存并挤压热专家缓存，所以不用于 cuda-hip）；
# cuda-hip 配置叠加 tuning/cuda-hip-best.json（dense TC MIN_T=4 + exact bit-plane head +
# --prefill auto；2026-12-18 16K prompt / 1000 decode 实测 decode +7.8%、prefill +28%）。
# 需要显式其他调优用 --tuning；--no-tuning 关闭自动叠加。
# 详见 bench/README.md 与 tuning/ 内各文件。

set -uo pipefail

HOST=127.0.0.1
PORT="${STRATA_PORT:-8080}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TERMINAL="$ROOT/terminal"
PY="$ROOT/.venv-strata/bin/python"
CFG="${STRATA_CONFIG:-$ROOT/strata-cuda-hip-qwen4.json}"
LOG_DIR="$ROOT/logs"
LOG="$LOG_DIR/chat.log"
NO_TUNING=0
EXTRA_TUNING=""

case "${1:-}" in
  --no-dflash|--mtp) CFG="$ROOT/strata-gfx906-qwen4-mtp.json"; shift ;;
  "" ) ;;
  -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
  --tuning) TUNING="${2:-}"; [ -n "$TUNING" ] || { echo "用法: $0 --tuning <tuning/<name>.json>" >&2; exit 2; }; shift 2 ;;
  --no-tuning) NO_TUNING=1; shift ;;
  *) echo "用法: $0 [--no-dflash] [--no-tuning] [--tuning <file>]" >&2; exit 2 ;;
esac

# 默认叠加 tuning/best.json（仅纯 gfx906 配置；可用 --no-tuning 关闭）。
# cuda-hip 会持有 CUDA 热设备：gfx906 调优里的 STRATA_Q8_PACKED 等会额外打包约 1.3 GiB
# 无收益的拷贝并压缩热专家缓存，甚至让 12 GiB 卡在加载 dense 权重时显存不足。
# --tuning 指定额外调优时，默认叠加仍然生效（EXTRA_TUNING），两者串联合并。
case "$(basename "$CFG")" in
  strata-gfx906-*.json)
    if [ "$NO_TUNING" = "0" ] && [ -z "${TUNING:-}" ] && [ -f "$ROOT/tuning/best.json" ]; then
      TUNING="$ROOT/tuning/best.json"
    fi
    if [ "$NO_TUNING" = "0" ] && [ -n "${TUNING:-}" ] && [ -f "$ROOT/tuning/best.json" ]; then
      EXTRA_TUNING="$ROOT/tuning/best.json"
    fi
    ;;
  strata-cuda-hip-*.json)
    if [ "$NO_TUNING" = "0" ] && [ -z "${TUNING:-}" ] && [ -f "$ROOT/tuning/cuda-hip-best.json" ]; then
      TUNING="$ROOT/tuning/cuda-hip-best.json"
    fi
    if [ "$NO_TUNING" = "0" ] && [ -n "${TUNING:-}" ] && [ -f "$ROOT/tuning/cuda-hip-best.json" ]; then
      EXTRA_TUNING="$ROOT/tuning/cuda-hip-best.json"
    fi
    ;;
esac

mkdir -p "$LOG_DIR"

# 调优文件合并：生效配置 = 基础配置 + tuning/<name>.json 的 env/user_args，并强制写引擎日志字段
# 即使不叠加调优也生成 run 配置：serve 只有在配置带 log 字段时才保留引擎 stderr，
# 否则 DFlash2 启动行、decode 计速行都会被丢进 DEVNULL，看起来像草稿器没启用。
RUN_CFG="$ROOT/logs/run-$(basename "$CFG" .json).json"
if [ -n "${TUNING:-}" ]; then
  [ -f "$TUNING" ] || { echo "[strata] 调优文件不存在: $TUNING" >&2; exit 2; }
  RUN_CFG="$ROOT/logs/run-$(basename "$TUNING" .json).json"
  if [ -n "${EXTRA_TUNING:-}" ]; then
    # 两个调优串联：先叠加默认（EXTRA_TUNING），再叠加显式（TUNING，同名 flag 覆盖）
    MID_CFG="$(mktemp)"
    python3 "$ROOT/bench/make_config.py" "$CFG" "$EXTRA_TUNING" "$MID_CFG" || { rm -f "$MID_CFG"; exit 2; }
    python3 "$ROOT/bench/make_config.py" "$MID_CFG" "$TUNING" "$RUN_CFG" || { rm -f "$MID_CFG"; exit 2; }
    rm -f "$MID_CFG"
    echo "[strata] 已叠加调优: $EXTRA_TUNING + $TUNING -> $RUN_CFG"
  else
    python3 "$ROOT/bench/make_config.py" "$CFG" "$TUNING" "$RUN_CFG" || exit 2
    echo "[strata] 已叠加调优: $TUNING -> $RUN_CFG"
  fi
else
  python3 "$ROOT/bench/make_config.py" "$CFG" "-" "$RUN_CFG" || exit 2
fi
CFG="$RUN_CFG"

port_in_use() { (exec 3<>/dev/tcp/127.0.0.1/"$1") >/dev/null 2>&1; }

open_page() {
  local url="$1"
  [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] || return 0
  [ "${STRATA_NO_BROWSER:-0}" = "1" ] && return 0
  if command -v google-chrome >/dev/null 2>&1; then
    (google-chrome --app="$url" --no-first-run --no-default-browser-check >/dev/null 2>&1 &) || true
  elif command -v chromium >/dev/null 2>&1; then
    (chromium --app="$url" --no-first-run >/dev/null 2>&1 &) || true
  else
    (xdg-open "$url" >/dev/null 2>&1 &) || true
  fi
}

# 已有可用的 Strata 服务时，直接复用并打开页面
if port_in_use "$PORT"; then
  if curl -fsS --max-time 2 "http://$HOST:$PORT/v1/models" >/dev/null 2>&1; then
    echo "[strata] 已有 Strata 引擎在 http://$HOST:$PORT/ 运行，直接打开聊天页面。"
    open_page "http://$HOST:$PORT/"
    exit 0
  fi
  echo "[strata] 端口 $PORT 被其他程序占用，请先释放后重试（可用 ss -ltnp | grep :$PORT 查看）。" >&2
  exit 1
fi

# DFlash2 配置要求草稿包存在，缺了就明确报错而不是加载中途失败
if grep -q '"--draft-model"' "$CFG" 2>/dev/null; then
  PACK=$(python3 -c 'import json,sys; a=json.load(open(sys.argv[1]))["args"]; print(a[a.index("--draft-model")+1])' "$CFG" 2>/dev/null || true)
  if [ -n "$PACK" ] && [ ! -f "$PACK" ]; then
    echo "[strata] 缺少 DFlash2 草稿包: $PACK" >&2
    echo "[strata] 可先用回退模式启动: $0 --no-dflash" >&2
    exit 1
  fi
fi

# KV 常驻内存（--kv-resident）需要锁定内存不被换出
ulimit -l unlimited 2>/dev/null || true
export PYTHONUNBUFFERED=1

echo "[strata] 使用配置: $CFG"
if grep -q '"--draft-model"' "$CFG" 2>/dev/null; then
  echo "[strata] DFlash2 草稿器: 已启用；上下文 262144 (256K), KV int8 (20480 常驻显存)"
else
  echo "[strata] 回退模式（未启用 DFlash2）；上下文 262144 (256K), KV int8 (20480 常驻显存)"
fi
echo "[strata] 引擎启动后可访问 http://$HOST:$PORT/ 对话；日志: $LOG"
echo "[strata] 首次加载 20GB+ 模型可能需要 1-3 分钟，按 Ctrl+C 停止。"
echo

cd "$TERMINAL" || exit 1

# 以管道接日志：终端看输出，同时落盘到 logs/chat.log
if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && [ "${STRATA_NO_BROWSER:-0}" != "1" ]; then
  "$PY" -u -m serve.server --engine strata --config "$CFG" \
    --host "$HOST" --port "$PORT" --no-api-key --open 2>&1 | tee -a "$LOG"
else
  "$PY" -u -m serve.server --engine strata --config "$CFG" \
    --host "$HOST" --port "$PORT" --no-api-key 2>&1 | tee -a "$LOG"
fi
