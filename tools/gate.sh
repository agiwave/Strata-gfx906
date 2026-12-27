#!/usr/bin/env bash
# tools/gate.sh - Strata 质量门禁：构建 + 全部正确性测试套件，任一失败即门禁失败。
#
# 阶段（顺序执行，每个阶段独立硬超时，禁止无限运行）：
#   build          cmake 配置 + 构建 strata 与全部测试二进制
#   compute_plan   计算计划/调度图检查（test_compute_plan）
#   modules        模块框架/接口/生命周期检查（test_modules）
#   module_kernels 模块内核数值检查（test_module_kernels，松散容差）
#   module_bitwise 模块输出位级 golden（test_module_bitwise：随机构造输入/权重 + 输出哈希；
#                  覆盖 elementwise/quantization/gemm(18 种 GGUF 量化类型)/sampler/
#                  speculative_decoding；未映射量化类型记录 ERR/ABORT 错误契约）
#   qwen4_blocks   Qwen4 大计算块位级 golden（strata --qwen4-block-test：gr/gdn/qsa/moe/
#                  dense/shared_expert/ple/head_sampler/df2 + 单层无 PLE 的模型前向）
#
# 用法：
#   tools/gate.sh                     # 跑全部阶段
#   tools/gate.sh --only build,modules
#   tools/gate.sh --skip module_bitwise
#   tools/gate.sh --list
#   tools/gate.sh --timeout 1800      # 覆盖单阶段默认超时（秒）
#
# 环境变量：
#   GATE_BUILD_DIR   构建目录（默认 <repo>/build-ace2）
#   GATE_TIMEOUT     单阶段超时秒数（默认 build=1800，测试=1200）
#   GATE_FAIL_TAIL   失败时打印的日志尾部行数（默认 30）
#   GATE_LOG_DIR     日志目录（默认 <repo>/logs/gate）
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${GATE_BUILD_DIR:-${REPO_ROOT}/build-ace2}"
LOG_DIR="${GATE_LOG_DIR:-${REPO_ROOT}/logs/gate}"
FAIL_TAIL="${GATE_FAIL_TAIL:-30}"
ONLY=""
SKIP=""
LIST=0
BUILD_TIMEOUT="${GATE_TIMEOUT_BUILD:-${GATE_TIMEOUT:-1800}}"
TEST_TIMEOUT="${GATE_TIMEOUT_TEST:-${GATE_TIMEOUT:-1200}}"

BUILD_TARGETS=(strata test_compute_plan test_modules test_module_kernels test_module_bitwise)

usage() { sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
    case "$1" in
        --only) ONLY="$2"; shift 2 ;;
        --skip) SKIP="$2"; shift 2 ;;
        --list) LIST=1; shift ;;
        --timeout) GATE_TIMEOUT="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "gate: 未知参数 $1" >&2; exit 2 ;;
    esac
done
if [ -n "${GATE_TIMEOUT:-}" ]; then
    BUILD_TIMEOUT="$GATE_TIMEOUT"
    TEST_TIMEOUT="$GATE_TIMEOUT"
fi

# 阶段定义：名字|超时秒|命令（在参数解析后构建，保证 --timeout 生效）
BUILD_TARGET_FLAGS=""
for t in "${BUILD_TARGETS[@]}"; do BUILD_TARGET_FLAGS="${BUILD_TARGET_FLAGS} --target ${t}"; done
BUILD_CMD="cmake -S ${REPO_ROOT}/engine -B ${BUILD_DIR} && cmake --build ${BUILD_DIR}${BUILD_TARGET_FLAGS} -j"
STAGES=(
    "build|${BUILD_TIMEOUT}|${BUILD_CMD}"
    "compute_plan|${TEST_TIMEOUT}|${BUILD_DIR}/test_compute_plan"
    "modules|${TEST_TIMEOUT}|${BUILD_DIR}/test_modules"
    "module_kernels|${TEST_TIMEOUT}|${BUILD_DIR}/test_module_kernels"
    "module_bitwise|${TEST_TIMEOUT}|${BUILD_DIR}/test_module_bitwise"
    "qwen4_blocks|${TEST_TIMEOUT}|${BUILD_DIR}/strata --qwen4-block-test"
)

selected() {
    local name="$1"
    if [ -n "$ONLY" ]; then
        case ",$ONLY," in *",$name,"*) return 0 ;; *) return 1 ;; esac
    fi
    if [ -n "$SKIP" ]; then
        case ",$SKIP," in *",$name,"*) return 1 ;; *) return 0 ;; esac
    fi
    return 0
}

if [ "$LIST" = 1 ]; then
    for s in "${STAGES[@]}"; do echo "${s%%|*}"; done
    exit 0
fi

RUN_ID="$(date +%Y%m%d-%H%M%S)"
STAGE_LOG_DIR="${LOG_DIR}/${RUN_ID}"
mkdir -p "$STAGE_LOG_DIR"

PASS=(); FAIL=(); SKIPPED=()
OVERALL=0

for stage_def in "${STAGES[@]}"; do
    IFS='|' read -r name timeout cmd <<< "$stage_def"
    if ! selected "$name"; then
        SKIPPED+=("$name")
        continue
    fi
    log="${STAGE_LOG_DIR}/${name}.log"
    echo "[gate] ==== ${name} (timeout ${timeout}s) ===="
    if [ "$name" = "build" ]; then
        timeout -k 30 "$timeout" bash -c "$cmd" > "$log" 2>&1
    else
        ( cd "$REPO_ROOT" && timeout -k 30 "$timeout" bash -c "$cmd" ) > "$log" 2>&1
    fi
    rc=$?
    if [ $rc -eq 0 ]; then
        PASS+=("$name")
        echo "[gate] ${name}: PASS"
    elif [ $rc -eq 124 ] || [ $rc -eq 137 ]; then
        FAIL+=("$name(timeout)")
        OVERALL=1
        echo "[gate] ${name}: TIMEOUT (${timeout}s)"
    else
        FAIL+=("$name(rc=$rc)")
        OVERALL=1
        echo "[gate] ${name}: FAIL (rc=$rc)，日志尾部："
        tail -n "$FAIL_TAIL" "$log"
    fi
done

echo
echo "[gate] ======== 汇总（run ${RUN_ID}） ========"
printf '  PASS  : %s\n' "${PASS[*]:-（无）}"
[ ${#SKIPPED[@]} -gt 0 ] && printf '  SKIP  : %s\n' "${SKIPPED[*]}"
[ ${#FAIL[@]} -gt 0 ] && printf '  FAIL  : %s\n' "${FAIL[*]}"
echo "[gate] 日志目录：${STAGE_LOG_DIR}"
if [ "$OVERALL" -eq 0 ] && [ ${#FAIL[@]} -eq 0 ]; then
    echo "[gate] 门禁通过"
else
    echo "[gate] 门禁失败"
fi
exit $OVERALL