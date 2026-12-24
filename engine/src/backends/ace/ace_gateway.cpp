// src/backends/ace/ace_gateway.cpp - Strata 计算后端的链接层统一接管桥接。
//
// Strata 的 HIP 内核启动在 libstrata_kernels.a 中全部收敛到单一符号 hipLaunchKernel
// （全部 <<<...>>> 不改动一行源码）。构建期给所有链接单元加
//   -Wl,--wrap=hipLaunchKernel
// 后，链接器把对该符号的引用重定向到 __wrap_hipLaunchKernel，由 ACE 统一网关
// ace_gateway_launch 接管：统一持有 ACE 设备/流上下文、统计所有启动；
// 已迁移热算子走 ACE_KERNEL，其余已调优 AOT 内核经 __real_hipLaunchKernel 直通，
// 保证计算完整接管且性能零回退。
//
// 本文件直接编入 strata_kernels，保证每个链接 strata_kernels 的可执行文件
// 都自带 __wrap_hipLaunchKernel；不反向依赖 strata_ace，避免静态库循环依赖。
#include "ace.h"
#include "ace_runtime.h"
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" {
const void* strata_ace_gdn_native_func(int all_out);
ace_kernel_t strata_ace_get_gdn_step_norm_multi(void);
}

#ifndef STRATA_ACE_BACKEND_DEFAULT
#define STRATA_ACE_BACKEND_DEFAULT "hip"
#endif
#ifndef STRATA_ACE_BACKEND_DIR
#define STRATA_ACE_BACKEND_DIR ""
#endif

extern "C" {
hipError_t __real_hipLaunchKernel(const void* function_address, dim3 numBlocks, dim3 dimBlocks,
                                  void** args, size_t sharedMemBytes, hipStream_t stream);
}

namespace {

/* 已调优原生内核的零开销直通：只做一次 ACE 回调适配，不复制参数、不额外同步 */
ace_error_t gateway_native(const void* func, const size_t grid[3], const size_t block[3],
                           void** args, size_t shared_mem, void* stream) {
    hipError_t e = __real_hipLaunchKernel(
        func,
        dim3((unsigned)grid[0], (unsigned)grid[1], (unsigned)grid[2]),
        dim3((unsigned)block[0], (unsigned)block[1], (unsigned)block[2]),
        args, shared_mem, (hipStream_t)stream);
    return e == hipSuccess ? ACE_OK : ACE_ERROR_LAUNCH;
}

/* GDN 热算子兼容性判定：仅当形状与 ABI 与 ace_gdn_step_norm_multi 完全一致时放行，
 * 其余（含 groups 窗口、q8 融合输出、n_keep/t_out_begin 变体）交回原生内核。 */
int gdn_filter(const void*, const size_t grid[3], const size_t block[3],
               void** args, size_t shared_mem, void*) {
    if (grid[1] != 1 || block[0] != 128 || block[1] != 4 || block[2] != 1 || shared_mem != 0)
        return 0;
    float* state = *(float**)args[0];
    int C = *(int*)args[2];
    int h_k = *(int*)args[9];
    int h_v = *(int*)args[10];
    int n_tok = *(int*)args[11];
    const int32_t* n_keep = *(const int32_t**)args[12];
    int t_out_begin = *(int*)args[13];
    void* xq = *(void**)args[14];
    if (!state || n_keep || xq || t_out_begin != 0 || grid[0] != (size_t)h_v) return 0;
    if (h_k <= 0 || h_v <= 0 || (h_v % h_k) || n_tok < 1 || n_tok > 8) return 0;
    if (C != 2 * 128 * h_k + 128 * h_v) return 0;
    return 1;
}

void register_hot_kernels() {
    const char* hot = std::getenv("STRATA_ACE_HOT");
    if (!hot || !*hot) return;
    if (std::strstr(hot, "gdn")) {
        const int arg_sizes[14] = {
            0, 0, (int)sizeof(int), 0, 0, 0, 0, (int)sizeof(float),
            0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(int), 0, (int)sizeof(int)
        };
        ace_kernel_t ak = strata_ace_get_gdn_step_norm_multi();
        if (ak) {
            /* 仅接管 ALL_OUT=true 主路径：与原生 gdn_step_norm_multi_kernel<true,false>
             * 位级一致且不写回 state；窗口/部分输出变体交回原生 AOT 内核。 */
            ace_gateway_register_kernel(strata_ace_gdn_native_func(1), ak,
                                        ACE_DTYPE_FLOAT32, arg_sizes, 14, gdn_filter);
        }
    }
}

void gateway_bootstrap() {
    if (!std::getenv("ACE_BACKEND_DIR") && STRATA_ACE_BACKEND_DIR[0])
        setenv("ACE_BACKEND_DIR", STRATA_ACE_BACKEND_DIR, 0);
    if (!std::getenv("ACE_GATEWAY_DEVICE") && STRATA_ACE_BACKEND_DEFAULT[0])
        setenv("ACE_GATEWAY_DEVICE", STRATA_ACE_BACKEND_DEFAULT, 0);
    if (!ace_gateway_device() && std::getenv("STRATA_ACE_GATEWAY_DEBUG"))
        std::fprintf(stderr, "[ACE gateway] failed to bind ACE device\n");
    if (std::getenv("STRATA_ACE_GATEWAY_STATS"))
        std::atexit([]() {
            unsigned long long launches = 0, ace_kernels = 0, native_kernels = 0;
            ace_gateway_stats(&launches, &ace_kernels, &native_kernels);
            std::fprintf(stderr, "[ACE gateway] stats: launches=%llu ace_kernels=%llu native_kernels=%llu\n",
                         launches, ace_kernels, native_kernels);
        });
    register_hot_kernels();
}

} // namespace

extern "C" hipError_t __wrap_hipLaunchKernel(const void* function_address,
                                             dim3 numBlocks, dim3 dimBlocks,
                                             void** args, size_t sharedMemBytes,
                                             hipStream_t stream) {
    static const bool booted = []() { gateway_bootstrap(); return true; }();
    (void)booted;

    const size_t grid[3] = {numBlocks.x, numBlocks.y, numBlocks.z};
    const size_t block[3] = {dimBlocks.x, dimBlocks.y, dimBlocks.z};
    ace_error_t e = ace_gateway_launch(function_address, grid, block, args,
                                       sharedMemBytes, stream, gateway_native);
    if (e != ACE_OK && std::getenv("STRATA_ACE_GATEWAY_DEBUG"))
        std::fprintf(stderr, "[ACE gateway] launch failed: %s\n", ace_error_string(e));
    return e == ACE_OK ? hipSuccess : hipErrorUnknown;
}
