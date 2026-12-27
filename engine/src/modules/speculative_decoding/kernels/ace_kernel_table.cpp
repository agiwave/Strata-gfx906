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

ace_kernel_t strata_ace_get_df2_gemm_rows_r1(void);
ace_kernel_t strata_ace_get_df2_gemm_rows_r4(void);
ace_kernel_t strata_ace_get_conv_quant(void);
ace_kernel_t strata_ace_get_conv_rms_quant(void);
ace_kernel_t strata_ace_get_q8_tile(void);
ace_kernel_t strata_ace_get_df2_swiglu_quant(void);
ace_kernel_t strata_ace_get_df2_quant_rows(void);
ace_kernel_t strata_ace_get_df2_rms_quant(void);
ace_kernel_t strata_ace_get_df2_topk_part(void);
ace_kernel_t strata_ace_get_df2_topk_merge(void);
ace_kernel_t strata_ace_get_df2_select_pair_q4(void);
ace_kernel_t strata_ace_get_add_streams_broadcast(void);
ace_kernel_t strata_ace_get_window_ids(void);
ace_kernel_t strata_ace_get_window_ids_floor(void);
ace_kernel_t strata_ace_get_window_ids_floors(void);
ace_kernel_t strata_ace_get_dense_steps(void);
ace_kernel_t strata_ace_get_row_top_prob(void);
ace_kernel_t strata_ace_get_copy_row_to_first(void);
ace_kernel_t strata_ace_get_mtp_select(void);
ace_kernel_t strata_ace_get_force_token(void);
ace_kernel_t strata_ace_get_map_ids(void);
ace_kernel_t strata_ace_get_ident_hits(void);
ace_kernel_t strata_ace_get_or_u32_rows(void);
ace_kernel_t strata_ace_get_fetch_blobs(void);
ace_kernel_t strata_ace_get_res_patch(void);
ace_kernel_t strata_ace_get_rebase_ptrs(void);
ace_kernel_t strata_ace_get_gpu_stamp(void);
ace_kernel_t strata_ace_get_gpu_noop(void);
ace_kernel_t strata_ace_get_wait_flag_ge_stamped(void);
namespace strata { namespace ace { namespace {



/* 9d：dflash2 gemm_rows_kernel<4,1,8>/<4,4,4> 的按值 Df2Segs 镜像（sizeof=104） */
struct AceDf2Seg { const signed char* q; const unsigned short* d; float* y; int n_out; int row0; };

struct AceDf2Segs { AceDf2Seg s[3]; int n; };

static_assert(sizeof(AceDf2Seg) == 32 && sizeof(AceDf2Segs) == 104, "df2segs ABI");


int df2_gemm_rows_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[4]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[2] != 1 || shared_mem != 0) return 0;
    const AceDf2Segs* segs = (const AceDf2Segs*)args[0];
    if (segs->n < 1 || segs->n > 3) return 0;
    const int n_in = *(const int*)args[3];
    const int ncols = *(const int*)args[4];
    if (n_in <= 0 || n_in % 512 != 0 || ncols < 1 || ncols > 8) return 0;
    return 1;
}


/* 9e：dflash2 conv_quant_kernel（grid=(ceil(H/32/8), rows), block=256） */
int conv_quant_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[3] || !args[6] || !args[7]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[2] != 1 || shared_mem != 0) return 0;
    const int H = *(const int*)args[4];
    const int group = *(const int*)args[5];
    const int block_len = *(const int*)args[8];
    if (H <= 0 || H % 32 != 0 || H > 7168 || group <= 0 || H % group != 0) return 0;
    if (block_len > 256) return 0;
    if (grid[0] != (size_t)((H / 32 + 7) / 8) || grid[1] < 1) return 0;
    return 1;
}


/* 9e：dflash2 conv_rms_quant_kernel（grid=(rows), block=1024，DF2_CONV_TILES=7） */
int conv_rms_quant_filter(const void*, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[3] || !args[4] || !args[5] ||
        !args[10] || !args[11]) return 0;
    if (block[0] != 1024 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1 || shared_mem != 0) return 0;
    const int H = *(const int*)args[7];
    const int group = *(const int*)args[8];
    const int block_len = *(const int*)args[12];
    if (H <= 0 || H % 32 != 0 || H > 7168 || group <= 0 || H % group != 0) return 0;
    if (block_len > 256) return 0;
    if (grid[0] < 1) return 0;
    return 1;
}


/* 9n：dflash2 topk_part / topk_merge / select_pair<Q4> */
int df2_topk_part_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[2] || !args[3]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[2] || !*(void* const*)args[3]) return 0;
    const int n = *(const int*)args[1];
    if (n <= 0 || (n + 63) / 64 > 4096) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    return grid[1] == 64 && grid[2] == 1 ? 1 : 0;
}


int df2_topk_merge_filter(const void*, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 5; ++i)
        if (!args[i] || !*(void* const*)args[i]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    return grid[1] == 1 && grid[2] == 1 ? 1 : 0;
}


int df2_select_pair_q4_filter(const void*, const size_t grid[3], const size_t block[3],
                              void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 8; ++i)
        if (i != 5 && (!args[i] || !*(void* const*)args[i])) return 0;
    if (*(const int*)args[5] != 256) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    return grid[1] == 1 && grid[2] == 1 ? 1 : 0;
}


/* 9g：dflash2 q8_tile/swiglu_quant/quant_rows/rms_quant（DF2 平面量化族） */
int q8_tile_filter(const void*, const size_t grid[3], const size_t block[3],
                   void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1 || shared_mem != 0) return 0;
    const int n_in = *(const int*)args[3];
    const long long count = *(const long long*)args[4];
    if (n_in <= 0 || (n_in % 32) != 0 || count < 1) return 0;
    if (grid[0] != (size_t)((count + 255) / 256)) return 0;
    return 1;
}


int df2_swiglu_quant_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[3] || !args[4]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[2] != 1 || shared_mem != 0) return 0;
    const int I = *(const int*)args[2];
    if (I <= 0 || (I % 32) != 0 || grid[1] < 1) return 0;
    if (grid[0] != (size_t)((I / 32 + 7) / 8)) return 0;
    return 1;
}


int df2_quant_rows_filter(const void*, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[2] || !args[3]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[2] != 1 || shared_mem != 0) return 0;
    const int K = *(const int*)args[1];
    if (K <= 0 || (K % 32) != 0 || grid[1] < 1) return 0;
    if (grid[0] != (size_t)((K / 32 + 7) / 8)) return 0;
    return 1;
}


int df2_rms_quant_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[5] || !args[6]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1 || shared_mem != 0) return 0;
    const int N = *(const int*)args[3];
    if (N <= 0 || (N % 32) != 0 || grid[0] < 1) return 0;
    return 1;
}

    static const int row_top_prob_args[4] = {0, (int)sizeof(int), 0, 0};

    static const int copy_row_to_first_args[7] = {0, 0, (int)sizeof(long long), 0, (int)sizeof(long long), 0, (int)sizeof(long long)};

    static const int mtp_select_args[10] = {0, (int)sizeof(long long), 0, 0, 0, 0, 0, (int)sizeof(int), 0, 0};

    static const int force_token_args[3] = {0, 0, (int)sizeof(int)};

    static const int map_ids_args[3] = {0, 0, (int)sizeof(int)};

    static const int ident_hits_args[5] = {0, (int)sizeof(int), 0, 0, 0};

    static const int or_u32_rows_args[3] = {0, 0, (int)sizeof(int)};

    static const int fetch_blobs_args[5] = {0, 0, 0, (int)sizeof(long long), 0};

    static const int res_patch_args[3] = {0, 0, (int)sizeof(int)};

    static const int rebase_ptrs_args[5] = {0, 0, (int)sizeof(unsigned long long),
                                            (int)sizeof(long long), 0};

    static const int add_streams_broadcast_args[5] = {0, 0, 0, (int)sizeof(long long), (int)sizeof(int)};

    static const int window_ids_args[4] = {0, (int)sizeof(int), 0, (int)sizeof(long long)};

    static const int window_ids_floor_args[5] = {0, (int)sizeof(int), 0, (int)sizeof(long long), 0};

    static const int dense_steps_args[3] = {0, (int)sizeof(int), 0};

    /* 9d：dflash2 gemm_rows（按值 Df2Segs + xq/xd + n_in/ncols，共 5 参） */
    static const int df2_gemm_args[5] = {(int)sizeof(AceDf2Segs), 0, 0,
                                         (int)sizeof(int), (int)sizeof(int)};

    /* 9e：dflash2 conv_quant（9 参）与 conv_rms_quant（13 参）直通参数 */
    static const int conv_quant_args[9] = {0, 0, (int)sizeof(int), 0, (int)sizeof(int),
                                           (int)sizeof(int), 0, 0, (int)sizeof(int)};

    /* 9g：dflash2 q8_tile/swiglu_quant/quant_rows/rms_quant（直通 ABI） */
    static const int q8_tile_args[5] = {0, 0, 0, (int)sizeof(int), (int)sizeof(long long)};

    static const int swiglu_quant_args[5] = {0, 0, (int)sizeof(int), 0, 0};

    static const int quant_rows_args[4] = {0, (int)sizeof(int), 0, 0};

    static const int rms_quant_args[7] = {0, 0, 0, (int)sizeof(int), (int)sizeof(float), 0, 0};

    /* 9n */
    static const int df2_topk_part_args[4] = {0, (int)sizeof(int), 0, 0};

    static const int df2_topk_merge_args[5] = {0, 0, 0, 0, 0};

    static const int df2_select_pair_args[8] = {0, 0, 0, 0, 0, (int)sizeof(int), 0, 0};

    static const int conv_rms_quant_args[13] = {0, 0, (int)sizeof(int), 0, 0, 0, 0,
                                                (int)sizeof(int), (int)sizeof(int),
                                                (int)sizeof(float), 0, 0, (int)sizeof(int)};

    /* verify profiler / 同步辅助直通 ABI */
    static const int gpu_stamp_args[2] = {0, (int)sizeof(int)};

    static const int wait_flag_ge_stamped_args[4] = {0, (int)sizeof(unsigned int), 0, 0};

static const AceKernelDesc kDescs[] = {
    { strata_ace_get_df2_gemm_rows_r1, ACE_DTYPE_FLOAT32, df2_gemm_args, 5, nullptr, df2_gemm_rows_filter, false },
    { strata_ace_get_df2_gemm_rows_r4, ACE_DTYPE_FLOAT32, df2_gemm_args, 5, nullptr, df2_gemm_rows_filter, false },
    { strata_ace_get_conv_quant, ACE_DTYPE_FLOAT32, conv_quant_args, 9, nullptr, conv_quant_filter, false },
    { strata_ace_get_conv_rms_quant, ACE_DTYPE_FLOAT32, conv_rms_quant_args, 13, nullptr, conv_rms_quant_filter, false },
    { strata_ace_get_q8_tile, ACE_DTYPE_FLOAT32, q8_tile_args, 5, nullptr, q8_tile_filter, false },
    { strata_ace_get_df2_swiglu_quant, ACE_DTYPE_FLOAT32, swiglu_quant_args, 5, nullptr, df2_swiglu_quant_filter, false },
    { strata_ace_get_df2_quant_rows, ACE_DTYPE_FLOAT32, quant_rows_args, 4, nullptr, df2_quant_rows_filter, false },
    { strata_ace_get_df2_rms_quant, ACE_DTYPE_FLOAT32, rms_quant_args, 7, nullptr, df2_rms_quant_filter, false },
    { strata_ace_get_df2_topk_part, ACE_DTYPE_FLOAT32, df2_topk_part_args, 4, nullptr, df2_topk_part_filter, false },
    { strata_ace_get_df2_topk_merge, ACE_DTYPE_FLOAT32, df2_topk_merge_args, 5, nullptr, df2_topk_merge_filter, false },
    { strata_ace_get_df2_select_pair_q4, ACE_DTYPE_FLOAT32, df2_select_pair_args, 8, nullptr, df2_select_pair_q4_filter, false },
    { strata_ace_get_add_streams_broadcast, ACE_DTYPE_FLOAT32, add_streams_broadcast_args, 5, nullptr, nullptr, false },
    { strata_ace_get_window_ids, ACE_DTYPE_FLOAT32, window_ids_args, 4, nullptr, nullptr, false },
    { strata_ace_get_window_ids_floor, ACE_DTYPE_FLOAT32, window_ids_floor_args, 5, nullptr, nullptr, false },
    { strata_ace_get_window_ids_floors, ACE_DTYPE_FLOAT32, window_ids_floor_args, 5, nullptr, nullptr, false },
    { strata_ace_get_dense_steps, ACE_DTYPE_FLOAT32, dense_steps_args, 3, nullptr, nullptr, false },
    { strata_ace_get_row_top_prob, ACE_DTYPE_FLOAT32, row_top_prob_args, 4, nullptr, nullptr, false },
    { strata_ace_get_copy_row_to_first, ACE_DTYPE_FLOAT32, copy_row_to_first_args, 7, nullptr, nullptr, false },
    { strata_ace_get_mtp_select, ACE_DTYPE_FLOAT32, mtp_select_args, 10, nullptr, nullptr, false },
    { strata_ace_get_force_token, ACE_DTYPE_FLOAT32, force_token_args, 3, nullptr, nullptr, false },
    { strata_ace_get_map_ids, ACE_DTYPE_FLOAT32, map_ids_args, 3, nullptr, nullptr, false },
    { strata_ace_get_ident_hits, ACE_DTYPE_FLOAT32, ident_hits_args, 5, nullptr, nullptr, false },
    { strata_ace_get_or_u32_rows, ACE_DTYPE_FLOAT32, or_u32_rows_args, 3, nullptr, nullptr, false },
    { strata_ace_get_fetch_blobs, ACE_DTYPE_FLOAT32, fetch_blobs_args, 5, nullptr, nullptr, false },
    { strata_ace_get_res_patch, ACE_DTYPE_FLOAT32, res_patch_args, 3, nullptr, nullptr, false },
    { strata_ace_get_rebase_ptrs, ACE_DTYPE_FLOAT32, rebase_ptrs_args, 5, nullptr, nullptr, false },
    { strata_ace_get_gpu_stamp, ACE_DTYPE_FLOAT32, gpu_stamp_args, 2, nullptr, nullptr, false },
    { strata_ace_get_gpu_noop, ACE_DTYPE_FLOAT32, nullptr, 0, nullptr, nullptr, false },
    { strata_ace_get_wait_flag_ge_stamped, ACE_DTYPE_FLOAT32, wait_flag_ge_stamped_args, 4, nullptr, nullptr, false },
};

static const DescKey kKeys[] = {
    { "gemm_rows_kernel", "4,1,8", 0 },
    { "gemm_rows_kernel", "4,4,4", 1 },
    { "conv_quant_kernel", "", 2 },
    { "conv_rms_quant_kernel", "", 3 },
    { "q8_tile_kernel", "", 4 },
    { "swiglu_quant_kernel", "", 5 },
    { "quant_rows_kernel", "", 6 },
    { "rms_quant_kernel", "", 7 },
    { "topk_part_kernel", "", 8 },
    { "topk_merge_kernel", "", 9 },
    { "select_pair_kernel", "1", 10 },
    { "add_streams_broadcast_kernel", "", 11 },
    { "window_ids_kernel", "", 12 },
    { "window_ids_floor_kernel", "", 13 },
    { "window_ids_floors_kernel", "", 14 },
    { "dense_steps_kernel", "", 15 },
    { "row_top_prob_kernel", "", 16 },
    { "copy_row_to_first_kernel", "", 17 },
    { "mtp_select_kernel", "", 18 },
    { "force_token_kernel", "", 19 },
    { "map_ids_kernel", "", 20 },
    { "ident_hits_kernel", "", 21 },
    { "or_u32_rows_kernel", "", 22 },
    { "fetch_blobs_kernel", "", 23 },
    { "res_patch_kernel", "", 24 },
    { "rebase_ptrs_kernel", "", 25 },
    { "gpu_stamp_kernel", "", 26 },
    { "noop_kernel", "", 27 },
    { "wait_flag_ge_stamped_kernel", "", 28 },
};

}  // namespace

extern "C" const void* strata_ace_module_lookup_speculative_decoding(const char* base, const char* tkey) {
    static strata_ace_kernel_table_t table = {
        kDescs, (int)(sizeof(kDescs) / sizeof(kDescs[0])),
        kKeys, (int)(sizeof(kKeys) / sizeof(kKeys[0])),
        "speculative_decoding",
    };
    static std::once_flag once;
    return strata_ace_table_lookup_lazy(&table, &once, base, tkey);
}

} } // namespace strata::ace
