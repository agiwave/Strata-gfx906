// 自动拆分自原 ace_launch.cpp：模块私有 ACE 内核描述符表（无全局注册表）。
#include "ace.h"
#include "ace_runtime.h"
#include "strata/platform/runtime.hpp"
#include "strata/core/geometry.hpp"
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

ace_kernel_t strata_ace_get_iota_pos(void);
ace_kernel_t strata_ace_get_copy_from_mapped(void);
ace_kernel_t strata_ace_get_copy_i32_from_mapped(void);
ace_kernel_t strata_ace_get_rope_inv(void);
ace_kernel_t strata_ace_get_rope_table_inv(void);
ace_kernel_t strata_ace_get_tap_rows(void);
ace_kernel_t strata_ace_get_copy_rows_strided(void);
ace_kernel_t strata_ace_get_copy_indexed(void);
ace_kernel_t strata_ace_get_gather_rows_u4(void);
ace_kernel_t strata_ace_get_wait_flag_ge(void);
ace_kernel_t strata_ace_get_logits_nonfinite(void);
ace_kernel_t strata_ace_get_iota(void);
ace_kernel_t strata_ace_get_broadcast_streams(void);
ace_kernel_t strata_ace_get_broadcast_batch(void);
ace_kernel_t strata_ace_get_history_batch(void);
ace_kernel_t strata_ace_get_to_bf16(void);
ace_kernel_t strata_ace_get_to_f16(void);
ace_kernel_t strata_ace_get_copy_from_mapped_multi(void);
ace_kernel_t strata_ace_get_signal_done(void);
ace_kernel_t strata_ace_get_doorbell_wait(void);
ace_kernel_t strata_ace_get_doorbell_publish(void);
ace_kernel_t strata_ace_get_doorbell_publish_value(void);
ace_kernel_t strata_ace_get_doorbell_publish_res(void);
ace_kernel_t strata_ace_get_doorbell_publish_skip(void);
ace_kernel_t strata_ace_get_scatter_rows(void);
ace_kernel_t strata_ace_get_scatter_rows_fixed(void);
ace_kernel_t strata_ace_get_scatter_signal(void);
ace_kernel_t strata_ace_get_copy_rows_from_mapped(void);
ace_kernel_t strata_ace_get_peer_plan(void);
ace_kernel_t strata_ace_get_sums_to_f16(void);
ace_kernel_t strata_ace_get_f16_to_f32_wide(void);
ace_kernel_t strata_ace_get_copy_f4(void);
namespace strata { namespace ace { namespace {



struct AceMappedCopies {
    struct {
        void* dst;
        const void* src;
        long long words;
    } c[8];
};


void adapt_copy_from_mapped_multi(void** args, void* scratch) {
    std::memcpy(scratch, args[0], sizeof(AceMappedCopies));
    args[0] = scratch;
}

int iota_pos_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !*(void* const*)args[0]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    const int rows = *(const int*)args[2];
    if (rows < 1) return 0;
    return (grid[0] == (size_t)((rows + 255) / 256) && grid[1] == 1 && grid[2] == 1) ? 1 : 0;
}


int to_bf16_filter(const void*, const size_t grid[3], const size_t block[3],
                   void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const long long n = *(const long long*)args[2];
    if (n <= 0) return 0;
    long long blocks = (n + 255) / 256;
    if (blocks > 4096) blocks = 4096;
    return grid[0] == (size_t)blocks ? 1 : 0;
}


/* 9j：mapped 拷贝 / rope 表 / dflash2 行工具 / logits 非有限 / iota / PLE 批 */
int copy_from_mapped_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[0] > 64 || grid[1] != 1 || grid[2] != 1) return 0;
    return *(const long long*)args[2] > 0 ? 1 : 0;
}


int copy_i32_from_mapped_filter(const void*, const size_t grid[3], const size_t block[3],
                                void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[0] > 64 || grid[1] != 1 || grid[2] != 1) return 0;
    return *(const long long*)args[2] > 0 ? 1 : 0;
}


int rope_inv_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[1] || !*(void* const*)args[1]) return 0;
    if (block[0] != 64 || block[1] != 1 || block[2] != 1) return 0;
    return grid[0] == 1 && grid[1] == 1 && grid[2] == 1;
}


int rope_table_inv_filter(const void*, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[2] || !args[3]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[2] || !*(void* const*)args[3]) return 0;
    if (block[0] != 64 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1 || grid[0] < 1) return 0;
    const int rows = *(const int*)args[1];
    return rows >= 1 && grid[0] >= (size_t)rows ? 1 : 0;
}


int tap_rows_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] < 1 || grid[2] != 1) return 0;
    const long long n = *(const long long*)args[3];
    const int hc = *(const int*)args[4];
    if (n <= 0 || hc <= 0) return 0;
    return grid[0] == (size_t)((n + 255) / 256) ? 1 : 0;
}


int copy_rows_strided_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[0] > 256 || grid[1] != 1 || grid[2] != 1) return 0;
    const long long rows = *(const long long*)args[2];
    const int w4 = *(const int*)args[3];
    const int src_w4 = *(const int*)args[4];
    return rows > 0 && w4 > 0 && src_w4 >= w4 ? 1 : 0;
}


int copy_indexed_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !args[3]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[3]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[0] > 64 || grid[1] != 1 || grid[2] != 1) return 0;
    return *(const long long*)args[4] > 0 ? 1 : 0;
}


int gather_rows_u4_filter(const void*, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[2] || !args[4]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[2] || !*(void* const*)args[4]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const long long row_e = *(const long long*)args[1];
    const long long n = *(const long long*)args[3];
    return row_e > 0 && n >= 0 ? 1 : 0;
}


int wait_flag_ge_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !*(void* const*)args[0]) return 0;
    if (block[0] != 1 || block[1] != 1 || block[2] != 1) return 0;
    return grid[0] == 1 && grid[1] == 1 && grid[2] == 1;
}


int logits_nonfinite_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[3] || !*(void* const*)args[0] || !*(void* const*)args[3]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] != 16 || grid[1] < 1 || grid[2] != 1) return 0;
    const int n = *(const int*)args[1];
    const int per_block = *(const int*)args[2];
    return n > 0 && per_block > 0 ? 1 : 0;
}


int iota_filter(const void*, const size_t grid[3], const size_t block[3],
                void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !*(void* const*)args[0]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const long long n = *(const long long*)args[1];
    return n > 0 && grid[0] == (size_t)((n + 255) / 256) ? 1 : 0;
}


int broadcast_streams_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] < 1 || grid[2] != 1) return 0;
    const long long n = *(const long long*)args[2];
    const int hc = *(const int*)args[3];
    if (n <= 0 || hc <= 0) return 0;
    return grid[0] == (size_t)((n * (long long)hc + 255) / 256) ? 1 : 0;
}


int broadcast_batch_filter(const void*, const size_t grid[3], const size_t block[3],
                           void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !args[2]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[2]) return 0;
    if (strata::core::kCompiledGeometry.n_embd != 2048 || strata::core::kCompiledGeometry.hc != 4) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const int T = *(const int*)args[3];
    if (T <= 0) return 0;
    return grid[0] == (size_t)(((long long)T * 8192 + 255) / 256) ? 1 : 0;
}


int history_batch_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    if (strata::core::kCompiledGeometry.n_embd != 2048 || strata::core::kCompiledGeometry.hc != 4) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] != 32 || grid[1] != 1 || grid[2] != 1) return 0;
    return *(const int*)args[2] > 0 ? 1 : 0;
}

    static const int iota_pos_args[3] = {0, (int)sizeof(int), (int)sizeof(int)};

    /* 9j：mapped 拷贝 / rope 表 / dflash2 行工具 / logits 非有限 / iota / PLE 批 */
    static const int copy_from_mapped_args[3] = {0, 0, (int)sizeof(long long)};

    static const int copy_i32_from_mapped_args[3] = {0, 0, (int)sizeof(long long)};

    static const int copy_from_mapped_multi_args[1] = {(int)sizeof(AceMappedCopies)};

    static const int rope_inv_args[2] = {(int)sizeof(float), 0};

    static const int rope_table_inv_args[4] = {0, (int)sizeof(int), 0, 0};

    static const int tap_rows_args[5] = {0, 0, (int)sizeof(long long), (int)sizeof(long long), (int)sizeof(int)};

    static const int copy_rows_strided_args[5] = {0, 0, (int)sizeof(long long), (int)sizeof(int),
                                                  (int)sizeof(int)};

    static const int copy_indexed_args[5] = {0, 0, (int)sizeof(long long), 0, (int)sizeof(long long)};

    static const int gather_rows_u4_args[5] = {0, (int)sizeof(long long), 0, (int)sizeof(long long), 0};

    static const int wait_flag_ge_args[2] = {0, (int)sizeof(unsigned int)};

    static const int logits_nonfinite_args[4] = {0, (int)sizeof(int), (int)sizeof(int), 0};

    static const int iota_args[2] = {0, (int)sizeof(long long)};

    static const int broadcast_streams_args[4] = {0, 0, (int)sizeof(long long), (int)sizeof(int)};

    static const int broadcast_batch_args[4] = {0, 0, 0, (int)sizeof(int)};

    static const int history_batch_args[3] = {0, 0, (int)sizeof(int)};

    static const int to_bf16_args[3] = {0, 0, (int)sizeof(long long)};


int signal_done_filter(const void*, const size_t grid[3], const size_t block[3],
                       void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0 || !args[0] || !args[1]) return 0;
    return grid[0] == 1 && grid[1] == 1 && grid[2] == 1 && block[0] == 1 && block[1] == 1 && block[2] == 1;
}
int doorbell_wait_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0 || !args[0] || !args[1]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    return grid[0] == 1 && grid[1] == 1 && grid[2] == 1 && block[0] == 1 && block[1] == 1 && block[2] == 1;
}
int doorbell_publish_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 10; ++i) if (!args[i]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[5] ||
        !*(void* const*)args[6] || !*(void* const*)args[8]) return 0;
    const int k = *(const int*)args[4];
    if (k < 0 || k > 1024) return 0;
    return grid[0] == 1 && grid[1] == 1 && grid[2] == 1 && block[0] == 1024 && block[1] == 1 && block[2] == 1;
}
int doorbell_publish_res_filter(const void*, const size_t grid[3], const size_t block[3],
                                void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 10; ++i) if (!args[i]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[6] ||
        !*(void* const*)args[7] || !*(void* const*)args[8]) return 0;
    const int k = *(const int*)args[5];
    if (k < 0 || k > 1024) return 0;
    return grid[0] == 1 && grid[1] == 1 && grid[2] == 1 && block[0] == 1024 && block[1] == 1 && block[2] == 1;
}
int doorbell_publish_skip_filter(const void*, const size_t grid[3], const size_t block[3],
                                 void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 10; ++i) if (!args[i]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[4] ||
        !*(void* const*)args[5] || !*(void* const*)args[6]) return 0;
    const int k = *(const int*)args[3];
    if (k < 0 || k > 1024) return 0;
    return grid[0] == 1 && grid[1] == 1 && grid[2] == 1 && block[0] == 1024 && block[1] == 1 && block[2] == 1;
}
int scatter_rows_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 5; ++i) if (!args[i]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[2]) return 0;
    const long long n = *(const long long*)args[3];
    if (n <= 0) return 0;
    return grid[0] == (size_t) n && grid[1] == 1 && grid[2] == 1 && block[0] == 128 && block[1] == 1 && block[2] == 1;
}
int scatter_rows_fixed_filter(const void*, const size_t grid[3], const size_t block[3],
                              void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 6; ++i) if (!args[i]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[2]) return 0;
    const long long n = *(const long long*)args[4];
    if (n <= 0) return 0;
    return grid[0] == (size_t) n && grid[1] == 1 && grid[2] == 1 && block[0] == 128 && block[1] == 1 && block[2] == 1;
}
int scatter_signal_filter(const void*, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 5; ++i) if (!args[i]) return 0;
    return grid[0] == 1 && grid[1] == 1 && grid[2] == 1 && block[0] == 1 && block[1] == 1 && block[2] == 1;
}
int copy_rows_from_mapped_filter(const void*, const size_t grid[3], const size_t block[3],
                                 void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 7; ++i) if (!args[i]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[3] || !*(void* const*)args[4]) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    return block[0] == 128 && block[1] == 1 && block[2] == 1;
}
int peer_plan_filter(const void*, const size_t grid[3], const size_t block[3],
                     void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 14; ++i) if (!args[i]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[3] || !*(void* const*)args[5] ||
        !*(void* const*)args[8] || !*(void* const*)args[9] || !*(void* const*)args[10] ||
        !*(void* const*)args[11] || !*(void* const*)args[12] || !*(void* const*)args[13]) return 0;
    const int n = *(const int*)args[1];
    if (n < 0 || n > 256) return 0;
    const size_t b = block[0];
    return grid[0] == 1 && grid[1] == 1 && grid[2] == 1 && (b == 128 || b == 256) && block[1] == 1 && block[2] == 1;
}

    static const int signal_done_args[2] = {0, (int)sizeof(unsigned int)};
    static const int doorbell_wait_args[2] = {0, 0};
    static const int doorbell_publish_args[10] = {0, 0, 0, (int)sizeof(int), (int)sizeof(int), 0, 0, 0, 0, (int)sizeof(int)};
    static const int doorbell_publish_value_args[10] = {0, 0, 0, (int)sizeof(int), (int)sizeof(int), 0, 0, 0, 0, (int)sizeof(unsigned int)};
    static const int doorbell_publish_res_args[10] = {0, 0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(int), 0, 0, 0, (int)sizeof(int)};
    static const int doorbell_publish_skip_args[10] = {0, 0, (int)sizeof(int), (int)sizeof(int), 0, 0, 0, 0, (int)sizeof(unsigned int), (int)sizeof(int)};
    static const int scatter_rows_args[5] = {0, 0, 0, (int)sizeof(long long), (int)sizeof(long long)};
    static const int scatter_rows_fixed_args[6] = {0, 0, 0, 0, (int)sizeof(long long), (int)sizeof(long long)};
    static const int scatter_signal_args[5] = {0, (int)sizeof(unsigned int), 0, 0, (int)sizeof(unsigned int)};
    static const int copy_rows_from_mapped_args[7] = {0, 0, (int)sizeof(long long), 0, 0, 0, (int)sizeof(unsigned int)};
    static const int peer_plan_args[14] = {0, (int)sizeof(int), (int)sizeof(int), 0, (int)sizeof(int), 0, 0, (int)sizeof(long long), 0, 0, 0, 0, 0, 0};
    static const int sums_to_f16_args[3] = {0, 0, (int)sizeof(long long)};
    static const int f16_to_f32_wide_args[3] = {0, 0, (int)sizeof(long long)};
    static const int copy_f4_args[3] = {0, 0, (int)sizeof(long long)};

static const AceKernelDesc kDescs[] = {
    { strata_ace_get_iota_pos, ACE_DTYPE_FLOAT32, iota_pos_args, 3, nullptr, iota_pos_filter, false },
    { strata_ace_get_copy_from_mapped, ACE_DTYPE_FLOAT32, copy_from_mapped_args, 3, nullptr, copy_from_mapped_filter, false },
    { strata_ace_get_copy_i32_from_mapped, ACE_DTYPE_FLOAT32, copy_i32_from_mapped_args, 3, nullptr, copy_i32_from_mapped_filter, false },
    { strata_ace_get_rope_inv, ACE_DTYPE_FLOAT32, rope_inv_args, 2, nullptr, rope_inv_filter, false },
    { strata_ace_get_rope_table_inv, ACE_DTYPE_FLOAT32, rope_table_inv_args, 4, nullptr, rope_table_inv_filter, false },
    { strata_ace_get_tap_rows, ACE_DTYPE_FLOAT32, tap_rows_args, 5, nullptr, tap_rows_filter, false },
    { strata_ace_get_copy_rows_strided, ACE_DTYPE_FLOAT32, copy_rows_strided_args, 5, nullptr, copy_rows_strided_filter, false },
    { strata_ace_get_copy_indexed, ACE_DTYPE_FLOAT32, copy_indexed_args, 5, nullptr, copy_indexed_filter, false },
    { strata_ace_get_gather_rows_u4, ACE_DTYPE_FLOAT32, gather_rows_u4_args, 5, nullptr, gather_rows_u4_filter, false },
    { strata_ace_get_wait_flag_ge, ACE_DTYPE_FLOAT32, wait_flag_ge_args, 2, nullptr, wait_flag_ge_filter, false },
    { strata_ace_get_logits_nonfinite, ACE_DTYPE_FLOAT32, logits_nonfinite_args, 4, nullptr, logits_nonfinite_filter, false },
    { strata_ace_get_iota, ACE_DTYPE_FLOAT32, iota_args, 2, nullptr, iota_filter, false },
    { strata_ace_get_broadcast_streams, ACE_DTYPE_FLOAT32, broadcast_streams_args, 4, nullptr, broadcast_streams_filter, false },
    { strata_ace_get_broadcast_batch, ACE_DTYPE_FLOAT32, broadcast_batch_args, 4, nullptr, broadcast_batch_filter, false },
    { strata_ace_get_history_batch, ACE_DTYPE_FLOAT32, history_batch_args, 3, nullptr, history_batch_filter, false },
    { strata_ace_get_to_bf16, ACE_DTYPE_FLOAT32, to_bf16_args, 3, nullptr, to_bf16_filter, false },
    { strata_ace_get_copy_from_mapped_multi, ACE_DTYPE_FLOAT32, copy_from_mapped_multi_args, 1, adapt_copy_from_mapped_multi, nullptr, true },
    { strata_ace_get_signal_done, ACE_DTYPE_FLOAT32, signal_done_args, 2, nullptr, signal_done_filter, false },
    { strata_ace_get_doorbell_wait, ACE_DTYPE_FLOAT32, doorbell_wait_args, 2, nullptr, doorbell_wait_filter, false },
    { strata_ace_get_doorbell_publish, ACE_DTYPE_FLOAT32, doorbell_publish_args, 10, nullptr, doorbell_publish_filter, false },
    { strata_ace_get_doorbell_publish_value, ACE_DTYPE_FLOAT32, doorbell_publish_value_args, 10, nullptr, doorbell_publish_filter, false },
    { strata_ace_get_doorbell_publish_res, ACE_DTYPE_FLOAT32, doorbell_publish_res_args, 10, nullptr, doorbell_publish_res_filter, false },
    { strata_ace_get_doorbell_publish_skip, ACE_DTYPE_FLOAT32, doorbell_publish_skip_args, 10, nullptr, doorbell_publish_skip_filter, false },
    { strata_ace_get_scatter_rows, ACE_DTYPE_FLOAT32, scatter_rows_args, 5, nullptr, scatter_rows_filter, false },
    { strata_ace_get_scatter_rows_fixed, ACE_DTYPE_FLOAT32, scatter_rows_fixed_args, 6, nullptr, scatter_rows_fixed_filter, false },
    { strata_ace_get_scatter_signal, ACE_DTYPE_FLOAT32, scatter_signal_args, 5, nullptr, scatter_signal_filter, false },
    { strata_ace_get_copy_rows_from_mapped, ACE_DTYPE_FLOAT32, copy_rows_from_mapped_args, 7, nullptr, copy_rows_from_mapped_filter, false },
    { strata_ace_get_peer_plan, ACE_DTYPE_FLOAT32, peer_plan_args, 14, nullptr, peer_plan_filter, false },
    { strata_ace_get_sums_to_f16, ACE_DTYPE_FLOAT32, sums_to_f16_args, 3, nullptr, nullptr, false },
    { strata_ace_get_f16_to_f32_wide, ACE_DTYPE_FLOAT32, f16_to_f32_wide_args, 3, nullptr, nullptr, false },
    { strata_ace_get_copy_f4, ACE_DTYPE_FLOAT32, copy_f4_args, 3, nullptr, nullptr, false },
    { strata_ace_get_to_f16, ACE_DTYPE_FLOAT32, to_bf16_args, 3, nullptr, to_bf16_filter, false },
};

static const DescKey kKeys[] = {
    { "iota_pos_kernel", "", 0 },
    { "copy_from_mapped_kernel", "", 1 },
    { "copy_i32_from_mapped_kernel", "", 2 },
    { "rope_inv_kernel", "", 3 },
    { "rope_table_inv_kernel", "", 4 },
    { "tap_rows_kernel", "", 5 },
    { "copy_rows_strided_kernel", "", 6 },
    { "copy_indexed_kernel", "", 7 },
    { "gather_rows_kernel", "HIP_vector_type<unsignedint,4u>", 8 },
    { "wait_flag_ge_kernel", "", 9 },
    { "logits_nonfinite_kernel", "", 10 },
    { "iota_kernel", "", 11 },
    { "broadcast_streams_kernel", "", 12 },
    { "broadcast_batch_kernel", "", 13 },
    { "history_batch_kernel", "", 14 },
    { "to_bf16_kernel", "", 15 },
    { "copy_from_mapped_multi_kernel", "", 16 },
    { "signal_done_kernel", "", 17 },
    { "doorbell_wait_kernel", "", 18 },
    { "doorbell_publish_kernel", "", 19 },
    { "doorbell_publish_value_kernel", "", 20 },
    { "doorbell_publish_res_kernel", "", 21 },
    { "doorbell_publish_skip_kernel", "", 22 },
    { "scatter_rows_kernel", "", 23 },
    { "scatter_rows_fixed_kernel", "", 24 },
    { "scatter_signal_kernel", "", 25 },
    { "copy_rows_from_mapped_kernel", "", 26 },
    { "peer_plan_kernel", "", 27 },
    { "sums_to_f16_kernel", "", 28 },
    { "f16_to_f32_wide_kernel", "", 29 },
    { "copy_f4_kernel", "", 30 },
    { "to_f16_kernel", "", 31 },
};

}  // namespace

extern "C" const void* strata_ace_module_lookup_elementwise(const char* base, const char* tkey) {
    static strata_ace_kernel_table_t table = {
        kDescs, (int)(sizeof(kDescs) / sizeof(kDescs[0])),
        kKeys, (int)(sizeof(kKeys) / sizeof(kKeys[0])),
        "elementwise",
    };
    static std::once_flag once;
    return strata_ace_table_lookup_lazy(&table, &once, base, tkey);
}

} } // namespace strata::ace
