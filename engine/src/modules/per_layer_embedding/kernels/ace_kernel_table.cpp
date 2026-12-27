// 自动拆分自原 ace_launch.cpp：模块私有 ACE 内核描述符表（无全局注册表）。
#include "ace.h"
#include "ace_runtime.h"
#include "strata/platform/runtime.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/arch_defaults.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <mutex>
#include <string>

#include "strata/ace/kernel_registry.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <mutex>
#include <string>

extern "C" {
ace_kernel_t strata_ace_get_ple_conv_residual(void);
ace_kernel_t strata_ace_get_ple_gate(void);
ace_kernel_t strata_ace_get_ple_rms_rep(void);
ace_kernel_t strata_ace_get_ple_postops_fused(void);
ace_kernel_t strata_ace_get_ple_gather_iq4nl_raw(void);
ace_kernel_t strata_ace_get_ple_iq4nl_dequant(void);
}

namespace strata { namespace ace { namespace {



/* conv_residual_kernel(history, normalized, weights, hidden, gated, conv, result)：
 * 原生唯一启动点 native_ple_postops.cu:372，grid=D/256=32、block 256。
 * ACE 烘入 D=8192、HISTORY=9、N=2048。 */
int ple_conv_residual_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[4] || !args[5] || !args[6])
        return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_embd != 2048 || g.hc != 4) return 0;
    if (grid[0] != 8192 / 256) return 0;
    return 1;
}


/* gate_kernel(key, query, gate, scale)：原生启动点 native_ple_postops.cu:368/385/402/423/450，
 * grid=H（4）或 rows（T 的倍数）、block 512。ACE 烘入 N=2048（8 部分 lane
 * d=tid+j*512 覆盖 4096>=N，N<=2048 不漏线程；d<N 守卫防越界读）。 */
int ple_gate_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 512 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_embd != 2048) return 0;
    if (grid[0] < 1) return 0;
    return 1;
}


/* rms_rep_kernel(input, gamma, output)：native_ple_postops.cu:383-387，
 * grid=rows（T 的倍数）、block 1024。ACE 烘入 N=2048、H=4、eps=1e-6。 */
int ple_rms_rep_filter(const void*, const size_t grid[3], const size_t block[3],
                       void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 1024 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_embd != 2048 || g.hc != 4) return 0;
    if (grid[0] < 1) return 0;
    return 1;
}


int ple_postops_fused_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 15; ++i)
        if (!args[i] || !*(void* const*)args[i]) return 0;
    if (block[0] != 1024 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] != 4 || grid[1] != 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_embd != 2048 || g.hc != 4) return 0;
    if (!args[15] || *(const int*)args[15] != 2048) return 0;
    return 1;
}

    static const int conv_res_args[7] = {0, 0, 0, 0, 0, 0, 0};

    static const int ple_gate_args[4] = {0, 0, 0, (int)sizeof(float)};

    static const int ple_postops_fused_args[18] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                                   (int)sizeof(int), (int)sizeof(float), (int)sizeof(float)};

    static const int rms_rep_args[3] = {0, 0, 0};

int ple_gather_iq4nl_raw_filter(const void*, const size_t grid[3], const size_t block[3],
                                void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 6; ++i)
        if (!args[i]) return 0;
    if (grid[1] != 1 || grid[2] != 1 || block[1] != 1 || block[2] != 1) return 0;
    if (!*(void* const*)args[0] || !*(const unsigned int* const*)args[1] || !*(void* const*)args[5]) return 0;
    if (*(const long long*)args[2] <= 0 || *(const int*)args[4] <= 0) return 0;
    return 1;
}

int ple_iq4nl_dequant_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 3; ++i)
        if (!args[i]) return 0;
    if (grid[1] != 1 || grid[2] != 1 || block[1] != 1 || block[2] != 1) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[2] || *(const long long*)args[1] <= 0) return 0;
    return 1;
}

    static const int ple_gather_iq4nl_raw_args[6] = {0, 0, (int)sizeof(long long), (int)sizeof(unsigned long long), (int)sizeof(int), 0};

    static const int ple_iq4nl_dequant_args[3] = {0, (int)sizeof(long long), 0};

static const AceKernelDesc kDescs[] = {
    { strata_ace_get_ple_conv_residual, ACE_DTYPE_FLOAT32, conv_res_args, 7, nullptr, ple_conv_residual_filter, false },
    { strata_ace_get_ple_gate, ACE_DTYPE_FLOAT32, ple_gate_args, 4, nullptr, ple_gate_filter, false },
    { strata_ace_get_ple_rms_rep, ACE_DTYPE_FLOAT32, rms_rep_args, 3, nullptr, ple_rms_rep_filter, false },
    { strata_ace_get_ple_postops_fused, ACE_DTYPE_FLOAT32, ple_postops_fused_args, 18, nullptr, ple_postops_fused_filter, false },
    { strata_ace_get_ple_gather_iq4nl_raw, ACE_DTYPE_FLOAT32, ple_gather_iq4nl_raw_args, 6, nullptr, ple_gather_iq4nl_raw_filter, false },
    { strata_ace_get_ple_iq4nl_dequant, ACE_DTYPE_FLOAT32, ple_iq4nl_dequant_args, 3, nullptr, ple_iq4nl_dequant_filter, false },
};

static const DescKey kKeys[] = {
    { "conv_residual_kernel", "", 0 },
    { "gate_kernel", "", 1 },
    { "rms_rep_kernel", "", 2 },
    { "ple_postops_fused_kernel", "", 3 },
    { "ple_gather_iq4nl_raw_kernel", "", 4 },
    { "ple_iq4nl_dequant_kernel", "", 5 },
};

}  // namespace

extern "C" const void* strata_ace_module_lookup_per_layer_embedding(const char* base, const char* tkey) {
    static strata_ace_kernel_table_t table = {
        kDescs, (int)(sizeof(kDescs) / sizeof(kDescs[0])),
        kKeys, (int)(sizeof(kKeys) / sizeof(kKeys[0])),
        "per_layer_embedding",
    };
    static std::once_flag once;
    return strata_ace_table_lookup_lazy(&table, &once, base, tkey);
}

} } // namespace strata::ace
