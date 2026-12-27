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
ace_kernel_t strata_ace_get_apply_rope(void);
ace_kernel_t strata_ace_get_rms_rope_rows(void);
ace_kernel_t strata_ace_get_select_walk(void);
ace_kernel_t strata_ace_get_conv_residual_batch(void);
}

namespace strata { namespace ace { namespace {



int apply_rope_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !args[11]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[11]) return 0;
    if (block[0] != 32 && block[0] != 128) return 0;
    if (block[1] != 1 || block[2] != 1) return 0;
    if (grid[2] != 1) return 0;
    const int rows = *(const int*)args[2];
    const int width = *(const int*)args[3];
    const int n_rot = *(const int*)args[4];
    if (rows < 1 || width <= 0 || (width % 2) != 0) return 0;
    if (n_rot <= 0 || n_rot > width || (n_rot % 2) != 0) return 0;
    if (grid[0] < 1 || grid[1] != (size_t)rows) return 0;
    return 1;
}


int rms_rope_rows_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[3] || !args[5]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[3] || !*(void* const*)args[5]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const long long heads = *(const long long*)args[6];
    const long long dim = *(const long long*)args[7];
    if (heads < 1 || dim < 64 || dim > 256) return 0;
    return 1;
}


int select_walk_filter(const void*, const size_t grid[3], const size_t block[3],
                       void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !args[3] || !args[4]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] ||
        !*(void* const*)args[3] || !*(void* const*)args[4]) return 0;
    if (block[0] != 32 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] != 1 || grid[1] != 1 || grid[2] != 1) return 0;
    return *(const int*)args[2] >= 1 ? 1 : 0;
}


int conv_residual_batch_filter(const void*, const size_t grid[3], const size_t block[3],
                               void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !args[2] || !args[3] || !args[4]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[2] ||
        !*(void* const*)args[3] || !*(void* const*)args[4]) return 0;
    const int T = *(const int*)args[5];
    if (T <= 0) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    return grid[0] == (size_t)(((size_t)T * 8192 + 255) / 256) ? 1 : 0;
}

    static const int apply_rope_args[14] = {0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(int),
                                            (int)sizeof(float), (int)sizeof(float), (int)sizeof(float),
                                            (int)sizeof(float), (int)sizeof(float), (int)sizeof(float),
                                            0, 0, (int)sizeof(strata::kernels::RopeTab)};

    static const int rms_rope_rows_args[18] = {0, (int)sizeof(long long), (int)sizeof(long long), 0,
                                               (int)sizeof(long long), 0, (int)sizeof(long long),
                                               (int)sizeof(long long), (int)sizeof(float),
                                               (int)sizeof(long long), (int)sizeof(float), (int)sizeof(float),
                                               (int)sizeof(float), (int)sizeof(float), (int)sizeof(float),
                                               (int)sizeof(float), 0,
                                               (int)sizeof(strata::kernels::RopeTab)};

    static const int select_walk_args[5] = {0, 0, (int)sizeof(int), 0, 0};

    static const int conv_residual_batch_args[6] = {0, 0, 0, 0, 0, (int)sizeof(int)};

static const AceKernelDesc kDescs[] = {
    { strata_ace_get_apply_rope, ACE_DTYPE_FLOAT32, apply_rope_args, 14, nullptr, apply_rope_filter, false },
    { strata_ace_get_rms_rope_rows, ACE_DTYPE_FLOAT32, rms_rope_rows_args, 18, nullptr, rms_rope_rows_filter, false },
    { strata_ace_get_select_walk, ACE_DTYPE_FLOAT32, select_walk_args, 5, nullptr, select_walk_filter, false },
    { strata_ace_get_conv_residual_batch, ACE_DTYPE_FLOAT32, conv_residual_batch_args, 6, nullptr, conv_residual_batch_filter, false },
};

static const DescKey kKeys[] = {
    { "apply", "0", 0 },
    { "rms_rope_rows_kernel", "0", 1 },
    { "select_walk_kernel", "", 2 },
    { "conv_residual_batch_kernel", "", 3 },
};

}  // namespace

extern "C" const void* strata_ace_module_lookup_qwen4(const char* base, const char* tkey) {
    static strata_ace_kernel_table_t table = {
        kDescs, (int)(sizeof(kDescs) / sizeof(kDescs[0])),
        kKeys, (int)(sizeof(kKeys) / sizeof(kKeys[0])),
        "qwen4",
    };
    static std::once_flag once;
    return strata_ace_table_lookup_lazy(&table, &once, base, tkey);
}

} } // namespace strata::ace
