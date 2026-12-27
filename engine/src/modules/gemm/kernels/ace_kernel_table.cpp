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

ace_kernel_t strata_ace_get_bf16_mmvf256(void);
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt2(void);
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt3(void);
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt4(void);
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt5(void);
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt6(void);
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt8(void);
ace_kernel_t strata_ace_get_ace_prefill_gemm(void);
ace_kernel_t strata_ace_get_ace_prefill_gemm_f16(void);
ace_kernel_t strata_ace_get_ace_bf16_to_f16(void);
namespace strata { namespace ace { namespace {



/* bf16_f32_mmvf_kernel<256>（x, w, y, n_in, fast, n_out）：native_bf16.cu:2419，
 * grid=grid_pad(n_out, 256)、block 256。ACE 与原生同走运行期分支
 * （(fast&4)&&n_in==2048 / fast&&n_in==2560 / 通用），无烘入几何；
 * grid_pad 在 256 线程块下恒等，覆盖即 n_out 上取整。 */
int bf16_mmvf256_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const int n_in = *(const int*)args[3];
    const int n_out = *(const int*)args[5];
    if (n_in < 1 || n_out < 1) return 0;
    /* 原生一个 block 计算一行：grid = grid_pad(n_out, 256)，gfx12 填充可能 > n_out；
     * ACE 内核以 BID_X >= n_out 早退，故 grid[0] >= n_out 即可。 */
    if (grid[0] < (size_t)n_out) return 0;
    return 1;
}


/* bf16_f32_mmvf_multi_kernel<256,2,true,false>（x, ldx, w, y, ldy, n_in, n_tok, fast）：
 * native_bf16.cu:155。grid=(n_out,1,1)、block=(256,1,1)。
 * ldx/ldy 为 int64_t 按值（args[1]/args[4] 各 8 字节），n_in/n_tok/fast 为 int（args[5..7] 各 4 字节）。
 * GRID_T=false → grid[1]==1；EXACT_T=true → n_tok>=2（内核无条件处理 2 token）。 */
int bf16_mmvf_multi_nt2_filter(const void*, const size_t grid[3], const size_t block[3],
                               void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[2] || !args[3]) return 0;  /* x, w, y non-null */
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const int n_in = *(const int*)args[5];
    const int n_tok = *(const int*)args[6];
    if (n_in < 2 || n_tok < 2) return 0;
    if (grid[0] < 1) return 0;  /* n_out = grid[0]，每块一行输出 */
    return 1;
}




/* 9i：bf16 GEMV NT=8 / resident_plan / apply<false> / rms_rope_rows<false> */
int bf16_mmvf_multi256_nt8_filter(const void*, const size_t grid[3], const size_t block[3],
                                  void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[2] || !args[3]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[2] || !*(void* const*)args[3]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const int n_in = *(const int*)args[5];
    const int n_tok = *(const int*)args[6];
    if (n_in <= 0 || (n_in % 2) != 0) return 0;
    if (n_tok < 1 || n_tok > 8) return 0;
    return 1;
}

    static const int mmvf_args[6] = {0, 0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(int)};

    /* 9b：bf16_f32_mmvf_multi<256,2,true,false>（x, ldx, w, y, ldy, n_in, n_tok, fast） */
    static const int mmvf_multi_nt2_args[8] = {0, (int)sizeof(long long), 0, 0,
                                               (int)sizeof(long long), (int)sizeof(int),
                                               (int)sizeof(int), (int)sizeof(int)};

    /* 9i：bf16 GEMV NT=8 / resident_plan / apply<false> / rms_rope_rows<false> */
    static const int bf16_mmvf_multi256_nt8_args[8] = {0, (int)sizeof(long long), 0, 0,
                                                       (int)sizeof(long long), (int)sizeof(int),
                                                       (int)sizeof(int), (int)sizeof(int)};



static const int prefill_gemm_args[10] = {0, 0, 0, (int)sizeof(long long), (int)sizeof(long long), (int)sizeof(long long), (int)sizeof(long long), (int)sizeof(long long), (int)sizeof(float), (int)sizeof(int)};
static const int bf16_to_f16_args[3] = {0, 0, (int)sizeof(long long)};

static const AceKernelDesc kDescs[] = {
    { strata_ace_get_bf16_mmvf256, ACE_DTYPE_FLOAT32, mmvf_args, 6, nullptr, bf16_mmvf256_filter, false },
    { strata_ace_get_bf16_mmvf_multi256_nt2, ACE_DTYPE_FLOAT32, mmvf_multi_nt2_args, 8, nullptr, bf16_mmvf_multi_nt2_filter, false },
    { strata_ace_get_bf16_mmvf_multi256_nt3, ACE_DTYPE_FLOAT32, mmvf_multi_nt2_args, 8, nullptr, bf16_mmvf_multi_nt2_filter, false },
    { strata_ace_get_bf16_mmvf_multi256_nt4, ACE_DTYPE_FLOAT32, mmvf_multi_nt2_args, 8, nullptr, bf16_mmvf_multi_nt2_filter, false },
    { strata_ace_get_bf16_mmvf_multi256_nt5, ACE_DTYPE_FLOAT32, mmvf_multi_nt2_args, 8, nullptr, bf16_mmvf_multi_nt2_filter, false },
    { strata_ace_get_bf16_mmvf_multi256_nt6, ACE_DTYPE_FLOAT32, mmvf_multi_nt2_args, 8, nullptr, bf16_mmvf_multi_nt2_filter, false },
    { strata_ace_get_bf16_mmvf_multi256_nt8, ACE_DTYPE_FLOAT32, bf16_mmvf_multi256_nt8_args, 8, nullptr, bf16_mmvf_multi256_nt8_filter, false },
    { strata_ace_get_ace_prefill_gemm, ACE_DTYPE_FLOAT32, prefill_gemm_args, 10, nullptr, nullptr, false },
    { strata_ace_get_ace_prefill_gemm_f16, ACE_DTYPE_FLOAT32, prefill_gemm_args, 10, nullptr, nullptr, false },
    { strata_ace_get_ace_bf16_to_f16, ACE_DTYPE_FLOAT32, bf16_to_f16_args, 3, nullptr, nullptr, false },
};

static const DescKey kKeys[] = {
    { "bf16_f32_mmvf_kernel", "256", 0 },
    { "bf16_f32_mmvf_multi_kernel", "256,2,1,0", 1 },
    { "bf16_f32_mmvf_multi_kernel", "256,3,1,0", 2 },
    { "bf16_f32_mmvf_multi_kernel", "256,4,1,0", 3 },
    { "bf16_f32_mmvf_multi_kernel", "256,5,1,0", 4 },
    { "bf16_f32_mmvf_multi_kernel", "256,6,1,0", 5 },
    { "bf16_f32_mmvf_multi_kernel", "256,8,0,0", 6 },
    { "ace_prefill_gemm", "", 7 },
    { "ace_prefill_gemm_f16", "", 8 },
    { "ace_bf16_to_f16", "", 9 },
};

}  // namespace

extern "C" const void* strata_ace_module_lookup_gemm(const char* base, const char* tkey) {
    static strata_ace_kernel_table_t table = {
        kDescs, (int)(sizeof(kDescs) / sizeof(kDescs[0])),
        kKeys, (int)(sizeof(kKeys) / sizeof(kKeys[0])),
        "gemm",
    };
    static std::once_flag once;
    return strata_ace_table_lookup_lazy(&table, &once, base, tkey);
}

} } // namespace strata::ace
