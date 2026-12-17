#!/usr/bin/env bash
# 三方案对比：纯 HIP / 纯 CUDA / CUDA 热 + HIP 冷 (cuda-hip)。
#
# 用法：
#   MAX_CONTEXT=262144 MAX_NEW=64 PROMPT_FILE=/tmp/split-prompts/pp_4096.txt bench/run_abc.sh
#
# 默认 max-context 262144，prompt 用 pp_4096.txt（约 4096 token），生成 64 token。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-/home/bing/文档/Strata/Models/qwen4-35b-a3b}"
PROMPT_FILE="${PROMPT_FILE:-/tmp/split-prompts/pp_4096.txt}"
MAX_CONTEXT="${MAX_CONTEXT:-262144}"
MAX_NEW="${MAX_NEW:-64}"
KV="${KV:-int8}"
KV_RESIDENT="${KV_RESIDENT:-20480}"
RESULTS="$ROOT/bench/results"
mkdir -p "$RESULTS"

COMMON=(
  --gpu 0
  --pack "$MODEL/pack-trunk40"
  --native "$MODEL/trunk40-UD-Q4_K_M.gguf"
  --native-dense-gguf "$MODEL/trunk40-UD-Q4_K_M.gguf"
  --ple-gguf "$MODEL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
  --expert-profile "$MODEL/expert-profile-40x256.bin"
  --expert-cache auto
  --vram-reserve-mib 512
  --max-context "$MAX_CONTEXT"
  --kv "$KV"
  --kv-resident "$KV_RESIDENT"
  --ple-io direct
  --prefill auto
  --draft dflash2
  --draft-model "$MODEL/dflash2/qwen4-35b-a3b-dflash2.gguf-q8_0-selq4.pack"
  --draft-tap block-input
  --draft-fallback none
  --mtp-draft-vocab "$ROOT/terminal/data/draft_vocab.bin"
  --spec 6
  --draft-conf 0.35
  --mmap-experts
  --tokens-file "$PROMPT_FILE"
  --max-new "$MAX_NEW"
)

export LD_LIBRARY_PATH=/tmp/cuda13pip/nvidia/cu13/lib:/opt/rocm/lib

run_case() {
  local name="$1"; shift
  local bin="$1"; shift
  local log="$RESULTS/abc-$name.log"
  echo "[abc] running $name ($bin) ..."
  if [[ "$name" == "cuda-hip" ]]; then
    export STRATA_HIP_HELPER_BIN="$ROOT/build-906-merged/strata-hip-helper"
    export STRATA_PREFILL_CPU_SHARE=0
    export STRATA_PEER_PROFILE=1
  fi
  timeout 580 "$bin" "${COMMON[@]}" "$@" >"$log" 2>&1
  local rc=$?
  local prefill decode
  prefill=$(grep -E '^prefill ' "$log" | tail -1)
  decode=$(grep -E '^decode ' "$log" | tail -1)
  echo "[abc] $name exit=$rc"
  echo "  $prefill"
  echo "  $decode"
  printf '%s\t%s\t%s\n' "$name" "$prefill" "$decode" >> "$RESULTS/abc.tsv"
}

rm -f "$RESULTS/abc.tsv"
echo "name	prefill	decode" > "$RESULTS/abc.tsv"

run_case "pure-hip" "$ROOT/build-906-merged/strata"
run_case "pure-cuda" "$ROOT/build-cuda13/strata"
run_case "cuda-hip" "$ROOT/build-cuda13/strata" --device-policy cuda-hip

echo
echo "[abc] 汇总："
column -t -s $'\t' "$RESULTS/abc.tsv" 2>/dev/null || cat "$RESULTS/abc.tsv"