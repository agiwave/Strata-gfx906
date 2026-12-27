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
ace_kernel_t strata_ace_get_qsa_norm256(void);
ace_kernel_t strata_ace_get_block_scores(void);
ace_kernel_t strata_ace_get_block_scores_multi(void);
ace_kernel_t strata_ace_get_block_topk_reg33(void);
ace_kernel_t strata_ace_get_block_topk(void);
ace_kernel_t strata_ace_get_block_topk_wide(void);
ace_kernel_t strata_ace_get_kv_append_q8(void);
ace_kernel_t strata_ace_get_kv_gather_q8(void);
ace_kernel_t strata_ace_get_qsa_kv_append16(void);
ace_kernel_t strata_ace_get_qsa_kv_append_steps16(void);
ace_kernel_t strata_ace_get_qsa_attn_chunk_f16(void);
ace_kernel_t strata_ace_get_qsa_attn_chunk_q8(void);
ace_kernel_t strata_ace_get_kv_resolve(void);
ace_kernel_t strata_ace_get_kv_copy(void);
ace_kernel_t strata_ace_get_kv_reset(void);
ace_kernel_t strata_ace_get_qsa_attn_merge(void);
ace_kernel_t strata_ace_get_indexer_key_append(void);
ace_kernel_t strata_ace_get_norm_rope_qk(void);
ace_kernel_t strata_ace_get_kv_ring(void);
ace_kernel_t strata_ace_get_attn_merge(void);
ace_kernel_t strata_ace_get_attn_part(void);
ace_kernel_t strata_ace_get_append_tail(void);
ace_kernel_t strata_ace_get_append(void);
ace_kernel_t strata_ace_get_append_first(void);
ace_kernel_t strata_ace_get_append_blocks(void);
ace_kernel_t strata_ace_get_append_layers(void);
ace_kernel_t strata_ace_get_prefill_kv_append(void);
ace_kernel_t strata_ace_get_ring_table(void);
ace_kernel_t strata_ace_get_qsa_norm_grouped256(void);
}

namespace strata { namespace ace { namespace {



/* 9h：attn_part 原生 bool causal 按值转换为 ACE 内核的 int 参数（占用 scratch 前 4 字节） */
void adapt_attn_part(void** args, void* scratch) {
    int* p = (int*)scratch;
    *p = *(const bool*)args[14] ? 1 : 0;
    args[14] = p;
}


/* norm<256>（input, gamma, output, n_cols, eps）：native_qsa.cu:140，
 * 1D grid (n_rows)、block 256。ACE 烘入 BlockSize=256，n_cols/eps 运行期直通。 */
int qsa_norm256_filter(const void*, const size_t grid[3], const size_t block[3],
                       void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const int n_cols = *(const int*)args[3];
    if (n_cols < 1) return 0;
    if (grid[0] < 1) return 0;
    return 1;
}


/* QSA block_scores_kernel（qsa_select.cu:74）：
 * 签名 (const float* pooled, const float* dead, const float* q_idx,
 *       const int32_t* steps, int64_t max_blocks, float* out)
 * grid=(ceil(reach/8), nq), block=(256,1,1), shared_mem=0。
 * steps[qi*4+1]=n_kv、steps[qi*4+2]=n_bid 驻留设备内存，故仅校验几何与指针。 */
int block_scores_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[5]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] < 1 || grid[1] < 1 || grid[2] != 1) return 0;
    const long long max_blocks = *(const long long*)args[4];
    if (max_blocks < 1) return 0;
    return 1;
}


/* QSA block_scores_multi_kernel（qsa_select.cu:2664）：native 9 参 ABI
 * (pooled, dead, q_idx, steps, int nq, int64 max_blocks, out, bool early_exit,
 *  QsaScoreRows srow 按值 136B) 展平为单个按值结构参数，规避 1B bool 与
 * 136B 按值结构体的窄参 ABI 细节。QsaScoreRows 布局：[pooled[8], dead[8], int n]。 */
struct AceBlockScoresMultiArgs {
    const float* pooled;
    const float* dead;
    const float* q_idx;
    const int* steps;
    int nq;
    long long max_blocks;
    float* out;
    int early_exit;
    const float* row_pooled[8];
    const float* row_dead[8];
    int srow_n;
};


void adapt_bs_multi(void** args, void* scratch) {
    AceBlockScoresMultiArgs* d = (AceBlockScoresMultiArgs*)scratch;
    d->pooled = *(const float**)args[0];
    d->dead = *(const float**)args[1];
    d->q_idx = *(const float**)args[2];
    d->steps = *(const int**)args[3];
    d->nq = *(const int*)args[4];
    d->max_blocks = *(const long long*)args[5];
    d->out = *(float**)args[6];
    d->early_exit = *(const bool*)args[7] ? 1 : 0;
    if (args[8]) {
        const char* srow = (const char*)args[8];
        std::memcpy(d->row_pooled, srow, 64);
        std::memcpy(d->row_dead, srow + 64, 64);
        std::memcpy(&d->srow_n, srow + 128, 4);
    } else {
        // 原生内核默认实参 QsaScoreRows srow = {}（全零）
        std::memset(d->row_pooled, 0, sizeof d->row_pooled);
        std::memset(d->row_dead, 0, sizeof d->row_dead);
        d->srow_n = 0;
    }
    args[0] = scratch;
}


int block_scores_multi_filter(const void*, const size_t grid[3], const size_t block[3],
                              void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[6]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const int nq = *(const int*)args[4];
    const long long max_blocks = *(const long long*)args[5];
    if (nq < 1 || nq > 8 || max_blocks < 1) return 0;
    return 1;
}


/* QSA block_topk_reg_kernel<33>（qsa_select.cu:1654）：
 * 签名 (const float* scores, const int32_t* steps, int64_t max_blocks,
 *       int64_t cap, int32_t* ids)
 * grid=(nq,1,1), block=(1024,1,1), shared_mem=0。 */
int block_topk_reg33_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[4]) return 0;
    if (block[0] != 1024 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const long long max_blocks = *(const long long*)args[2];
    const long long cap = *(const long long*)args[3];
    if (max_blocks < 1 || cap < 1) return 0;
    return 1;
}


/* QSA block_topk_kernel（qsa_select.cu:103）：签名与 reg33 相同，block=(256,1,1)。 */
int block_topk_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[4]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const long long max_blocks = *(const long long*)args[2];
    const long long cap = *(const long long*)args[3];
    if (max_blocks < 1 || cap < 1) return 0;
    return 1;
}

int block_topk_wide_filter(const void*, const size_t grid[3], const size_t block[3],
                           void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[4]) return 0;
    if (block[0] != 1024 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const long long max_blocks = *(const long long*)args[2];
    const long long cap = *(const long long*)args[3];
    if (max_blocks < 1 || cap < 1) return 0;
    return 1;
}


/* KV append int8（kv_q8.cu:164）：15 参 ABI（末尾 bool fp8 由 filter 限定 false，
 * KvHostPools 64B 按值）展平为单个按值结构参数。KvHostPools 布局：
 * [k_pool, v_pool, k_q, v_q, k_scale, v_scale, k_q4, v_q4]（8 指针）。 */
struct AceKvAppendQ8Args {
    signed char* k_q;
    signed char* v_q;
    unsigned short* k_scale;
    unsigned short* v_scale;
    const int* table;
    const int* step;
    const float* kcur;
    const float* vcur;
    int kv_heads;
    int head_dim;
    int page_size;
    const void* host[8];
    int step_stride;
    int cur_stride;
};


void adapt_kv_append_q8(void** args, void* scratch) {
    AceKvAppendQ8Args* d = (AceKvAppendQ8Args*)scratch;
    d->k_q = *(signed char**)args[0];
    d->v_q = *(signed char**)args[1];
    d->k_scale = *(unsigned short**)args[2];
    d->v_scale = *(unsigned short**)args[3];
    d->table = *(const int**)args[4];
    d->step = *(const int**)args[5];
    d->kcur = *(const float**)args[6];
    d->vcur = *(const float**)args[7];
    d->kv_heads = *(const int*)args[8];
    d->head_dim = *(const int*)args[9];
    d->page_size = *(const int*)args[10];
    std::memcpy(d->host, args[11], 64);
    d->step_stride = *(const int*)args[12];
    d->cur_stride = *(const int*)args[13];
    args[0] = scratch;
}


int kv_append_q8_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[4] ||
        !args[5] || !args[6] || !args[7] || !args[11]) return 0;
    if (block[0] != 64 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[2] < 2 || grid[2] % 2 != 0 || grid[0] < 1 || grid[1] < 1) return 0;
    const int kv_heads = *(const int*)args[8];
    const int head_dim = *(const int*)args[9];
    const int page_size = *(const int*)args[10];
    if (kv_heads < 1 || head_dim < 64 || head_dim % 64 != 0 || page_size < 1) return 0;
    if (grid[0] != (size_t)kv_heads || grid[1] != (size_t)(head_dim / 64)) return 0;
    if (*(const bool*)args[14]) return 0;  /* --kv fp8 路径回退原生 */
    return 1;
}


/* KV gather int8（kv_q8.cu:198）：13 参 ABI（末尾 bool fp8 由 filter 限定 false）。 */
int kv_gather_q8_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[4] ||
        !args[5] || !args[6] || !args[10] || !args[11]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] < 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const int kv_heads = *(const int*)args[7];
    const int head_dim = *(const int*)args[8];
    const int page_size = *(const int*)args[9];
    if (kv_heads < 1 || head_dim < 64 || head_dim % 64 != 0 || page_size < 1) return 0;
    if (*(const bool*)args[12]) return 0;  /* --kv fp8 路径回退原生 */
    return 1;
}


/* 9t：QSA kv_append 16-bit（qsa.cu:128/151）与 decode attention（qsa_decode_attn.cu:398/1590）。 */
struct AceKvAppend16Args {
    unsigned short* k_pool;
    unsigned short* v_pool;
    const int* table;
    const int* step;
    const int* steps;
    const float* kcur;
    const float* vcur;
    int kv_heads;
    int head_dim;
    int page_size;
    const unsigned short* host_k_pool;
    const unsigned short* host_v_pool;
    int step_stride;
    int cur_stride;
    int storage;
};


struct AcePrefillKvAppendArgs {
    const float* K;
    const float* V;
    long long pos0;
    const int* table;
    long long page_size;
    unsigned short* k_pool;
    unsigned short* v_pool;
    signed char* k_q;
    signed char* v_q;
    unsigned short* k_scale;
    unsigned short* v_scale;
    unsigned short* host_k_pool;
    unsigned short* host_v_pool;
    signed char* host_k_q;
    signed char* host_v_q;
    unsigned short* host_k_scale;
    unsigned short* host_v_scale;
    unsigned char* host_k_q4;
    unsigned char* host_v_q4;
    unsigned short* stage_k_pool;
    unsigned short* stage_v_pool;
    signed char* stage_k_q;
    signed char* stage_v_q;
    unsigned short* stage_k_scale;
    unsigned short* stage_v_scale;
    unsigned char* stage_k_q4;
    unsigned char* stage_v_q4;
    long long ld_kv;
    int storage;
    int fp8;
};


struct AceAppendLayersArgs {
    const float* raw0;
    long long raw_stride;
    const int32_t* pos_dev;
    int pos_stride;
    int n_steps;
    int pos_base;
    float epsilon;
    const float* gamma[16];
    const float* tail_src[16];
    float* tail[16];
    float* dead[16];
    float* pooled[16];
    int* block_pos[16];
    int max_cells;
    float theta_scale;
    float freq_scale;
    float corr_low;
    float corr_high;
    float ext_factor;
    float mscale;
    const int32_t* mtab;
    strata::kernels::RopeTab rt;
};


void adapt_prefill_kv_append(void** args, void* scratch) {
    AcePrefillKvAppendArgs* d = (AcePrefillKvAppendArgs*)scratch;
    d->K = *(const float**)args[0];
    d->V = *(const float**)args[1];
    d->pos0 = *(const long long*)args[2];
    d->table = *(const int**)args[3];
    d->page_size = *(const long long*)args[4];
    d->k_pool = *(unsigned short**)args[5];
    d->v_pool = *(unsigned short**)args[6];
    d->k_q = *(signed char**)args[7];
    d->v_q = *(signed char**)args[8];
    d->k_scale = *(unsigned short**)args[9];
    d->v_scale = *(unsigned short**)args[10];
    const strata::kernels::KvHostPools* host = (const strata::kernels::KvHostPools*)args[11];
    d->host_k_pool = host->k_pool;
    d->host_v_pool = host->v_pool;
    d->host_k_q = host->k_q;
    d->host_v_q = host->v_q;
    d->host_k_scale = host->k_scale;
    d->host_v_scale = host->v_scale;
    d->host_k_q4 = host->k_q4;
    d->host_v_q4 = host->v_q4;
    const strata::kernels::KvHostPools* stage = (const strata::kernels::KvHostPools*)args[12];
    d->stage_k_pool = stage->k_pool;
    d->stage_v_pool = stage->v_pool;
    d->stage_k_q = stage->k_q;
    d->stage_v_q = stage->v_q;
    d->stage_k_scale = stage->k_scale;
    d->stage_v_scale = stage->v_scale;
    d->stage_k_q4 = stage->k_q4;
    d->stage_v_q4 = stage->v_q4;
    d->ld_kv = *(const long long*)args[13];
    d->storage = *(const int*)args[14];
    d->fp8 = *(const bool*)args[15];
    args[0] = scratch;
}


void adapt_append_layers(void** args, void* scratch) {
    AceAppendLayersArgs* d = (AceAppendLayersArgs*)scratch;
    d->raw0 = *(const float**)args[0];
    d->raw_stride = *(const long long*)args[1];
    d->pos_dev = *(const int32_t**)args[2];
    d->pos_stride = *(const int*)args[3];
    d->n_steps = *(const int*)args[4];
    d->pos_base = *(const int*)args[5];
    d->epsilon = *(const float*)args[6];
    const strata::kernels::QsaIndexerLayers* L = (const strata::kernels::QsaIndexerLayers*)args[7];
    for (int k = 0; k < 16; ++k) {
        d->gamma[k] = L->gamma[k];
        d->tail_src[k] = L->tail_src[k];
        d->tail[k] = L->tail[k];
        d->dead[k] = L->dead[k];
        d->pooled[k] = L->pooled[k];
        d->block_pos[k] = L->block_pos[k];
    }
    d->max_cells = *(const int*)args[8];
    d->theta_scale = *(const float*)args[9];
    d->freq_scale = *(const float*)args[10];
    d->corr_low = *(const float*)args[11];
    d->corr_high = *(const float*)args[12];
    d->ext_factor = *(const float*)args[13];
    d->mscale = *(const float*)args[14];
    d->mtab = *(const int32_t**)args[15];
    d->rt = *(const strata::kernels::RopeTab*)args[16];
    args[0] = scratch;
}


void adapt_qsa_kv_append16(void** args, void* scratch) {
    AceKvAppend16Args* d = (AceKvAppend16Args*)scratch;
    d->k_pool = *(unsigned short**)args[0];
    d->v_pool = *(unsigned short**)args[1];
    d->table = *(const int**)args[2];
    d->step = *(const int**)args[3];
    d->steps = 0;
    d->kcur = *(const float**)args[4];
    d->vcur = *(const float**)args[5];
    d->kv_heads = *(const int*)args[6];
    d->head_dim = *(const int*)args[7];
    d->page_size = *(const int*)args[8];
    const void* host = args[9];
    d->host_k_pool = ((const unsigned short* const*)host)[0];
    d->host_v_pool = ((const unsigned short* const*)host)[1];
    d->step_stride = 0;
    d->cur_stride = 0;
    d->storage = (int)*(const unsigned char*)args[10];
    args[0] = scratch;
}


void adapt_qsa_kv_append_steps16(void** args, void* scratch) {
    AceKvAppend16Args* d = (AceKvAppend16Args*)scratch;
    d->k_pool = *(unsigned short**)args[0];
    d->v_pool = *(unsigned short**)args[1];
    d->table = *(const int**)args[2];
    d->step = 0;
    d->steps = *(const int**)args[3];
    d->kcur = *(const float**)args[5];
    d->vcur = *(const float**)args[6];
    d->step_stride = *(const int*)args[4];
    d->cur_stride = *(const int*)args[7];
    d->kv_heads = *(const int*)args[8];
    d->head_dim = *(const int*)args[9];
    d->page_size = *(const int*)args[10];
    const void* host = args[11];
    d->host_k_pool = ((const unsigned short* const*)host)[0];
    d->host_v_pool = ((const unsigned short* const*)host)[1];
    d->storage = (int)*(const unsigned char*)args[12];
    args[0] = scratch;
}


int qsa_kv_append16_filter(const void*, const size_t grid[3], const size_t block[3],
                           void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[4] || !args[5] ||
        !args[9]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const int kv_heads = *(const int*)args[6];
    const int head_dim = *(const int*)args[7];
    const int page_size = *(const int*)args[8];
    const int storage = (int)*(const unsigned char*)args[10];
    if (storage != 1 && storage != 2) return 0;
    if (kv_heads < 1 || head_dim < 1 || page_size < 1) return 0;
    if (*(const int* const*)args[2] == nullptr) return 0;
    return grid[0] == (size_t)((kv_heads * (long long)head_dim + 127) / 128) ? 1 : 0;
}


int qsa_kv_append_steps16_filter(const void*, const size_t grid[3], const size_t block[3],
                                 void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[5] || !args[6] ||
        !args[11]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    const int step_stride = *(const int*)args[4];
    const int cur_stride = *(const int*)args[7];
    const int kv_heads = *(const int*)args[8];
    const int head_dim = *(const int*)args[9];
    const int page_size = *(const int*)args[10];
    const int storage = (int)*(const unsigned char*)args[12];
    if (storage != 1 && storage != 2) return 0;
    if (kv_heads < 1 || head_dim < 1 || page_size < 1 || step_stride < 4 || cur_stride < 1) return 0;
    if (grid[0] != (size_t)((kv_heads * (long long)head_dim + 255) / 256)) return 0;
    return grid[2] == 1 ? 1 : 0;
}


struct AceQsaChunkArgs {
    const float* q;
    const unsigned short* k_pool;
    const unsigned short* v_pool;
    const int* page_table;
    const int* ids;
    const int* step;
    int n_kv_heads;
    int page_size;
    float scale;
    float* part_acc;
    float* part_m;
    float* part_l;
    int n_chunks;
    int cap;
    long long scratch_stride;
    int storage;
};


void adapt_qsa_attn_chunk(void** args, void* scratch) {
    AceQsaChunkArgs* d = (AceQsaChunkArgs*)scratch;
    const strata::kernels::QsaAttnPools& p = *(const strata::kernels::QsaAttnPools*)args[1];
    d->q = *(const float* const*)args[0];
    d->k_pool = p.k_pool;
    d->v_pool = p.v_pool;
    d->page_table = p.page_table;
    d->ids = *(const int* const*)args[2];
    d->step = *(const int* const*)args[3];
    d->n_kv_heads = *(const int*)args[4];
    d->page_size = *(const int*)args[5];
    d->scale = *(const float*)args[6];
    d->part_acc = *(float* const*)args[7];
    d->part_m = *(float* const*)args[8];
    d->part_l = *(float* const*)args[9];
    d->n_chunks = *(const int*)args[10];
    d->cap = *(const int*)args[11];
    d->scratch_stride = *(const long long*)args[12];
    d->storage = (int)p.storage;
    args[0] = scratch;
}


int qsa_attn_chunk_f16_filter(const void*, const size_t grid[3], const size_t block[3],
                              void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[7] || !args[8] || !args[9])
        return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] < 1 || grid[1] < 1 || grid[2] < 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.head_dim != 256 || g.n_head / g.n_head_kv != 8) return 0;
    const strata::kernels::QsaAttnPools& p = *(const strata::kernels::QsaAttnPools*)args[1];
    const int storage = (int)p.storage;
    if (storage != 1 && storage != 2) return 0;
    if (!p.k_pool || !p.v_pool || !p.page_table) return 0;
    const int n_kv_heads = *(const int*)args[4];
    const int page_size = *(const int*)args[5];
    const int n_chunks = *(const int*)args[10];
    const int cap = *(const int*)args[11];
    if (n_kv_heads < 1 || page_size < 1 || n_chunks < 1 || cap < 1) return 0;
    if (grid[0] != (size_t)n_chunks || grid[1] != (size_t)n_kv_heads) return 0;
    return grid[0] == (size_t)((cap + 63) / 64) ? 1 : 0;
}


struct AceQsaChunkQ8Args {
    const float* q;
    const int* page_table;
    const signed char* k_q;
    const signed char* v_q;
    const unsigned short* k_scale;
    const unsigned short* v_scale;
    const int* ids;
    const int* step;
    int n_kv_heads;
    int page_size;
    float scale;
    float* part_acc;
    float* part_m;
    float* part_l;
    int n_chunks;
    int cap;
    long long scratch_stride;
};


void adapt_qsa_attn_chunk_q8(void** args, void* scratch) {
    AceQsaChunkQ8Args* d = (AceQsaChunkQ8Args*)scratch;
    const strata::kernels::QsaAttnPools& p = *(const strata::kernels::QsaAttnPools*)args[1];
    d->q = *(const float* const*)args[0];
    d->page_table = p.page_table;
    d->k_q = p.k_q;
    d->v_q = p.v_q;
    d->k_scale = p.k_scale;
    d->v_scale = p.v_scale;
    d->ids = *(const int* const*)args[2];
    d->step = *(const int* const*)args[3];
    d->n_kv_heads = *(const int*)args[4];
    d->page_size = *(const int*)args[5];
    d->scale = *(const float*)args[6];
    d->part_acc = *(float* const*)args[7];
    d->part_m = *(float* const*)args[8];
    d->part_l = *(float* const*)args[9];
    d->n_chunks = *(const int*)args[10];
    d->cap = *(const int*)args[11];
    d->scratch_stride = *(const long long*)args[12];
    args[0] = scratch;
}


int qsa_attn_chunk_q8_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[7] || !args[8] || !args[9])
        return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] < 1 || grid[1] < 1 || grid[2] < 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.head_dim != 256 || g.n_head / g.n_head_kv != 8) return 0;
    const strata::kernels::QsaAttnPools& p = *(const strata::kernels::QsaAttnPools*)args[1];
    if ((int)p.storage != 0) return 0;
    if (!p.k_q || !p.v_q || !p.k_scale || !p.v_scale || !p.page_table) return 0;
    const int n_kv_heads = *(const int*)args[4];
    const int page_size = *(const int*)args[5];
    const int n_chunks = *(const int*)args[10];
    const int cap = *(const int*)args[11];
    if (n_kv_heads < 1 || page_size < 1 || n_chunks < 1 || cap < 1) return 0;
    if (grid[0] != (size_t)n_chunks || grid[1] != (size_t)n_kv_heads) return 0;
    return grid[0] == (size_t)((cap + 63) / 64) ? 1 : 0;
}


/* KvStreamMap resolve/copy/reset 适配器与过滤器。Runs 布局与 kv_stream.cu 相同。 */
struct AceKvRuns {
    const unsigned char* src[4];
    unsigned char* dst[4];
    int len[4];
    int n;
};

struct AceKvResolveArgs {
    int* page_table;
    int* slot_block;
    int* slot_stamp;
    int* slot_ref;
    int* ctl;
    int* miss_block;
    int* miss_slot;
    long long n_blocks;
    long long n_slots;
    const int* ids;
    const int* steps;
    int n_q;
    int cap;
    int page_size;
};

struct AceKvCopyArgs {
    int* ctl;
    int* miss_block;
    int* miss_slot;
    const unsigned char* src[4];
    unsigned char* dst[4];
    int len[4];
    int n;
};

struct AceKvResetArgs {
    int* page_table;
    int* slot_block;
    int* slot_stamp;
    int* slot_ref;
    int* ctl;
    long long n_blocks;
    long long n_slots;
};


void adapt_kv_resolve(void** args, void* scratch) {
    AceKvResolveArgs* d = (AceKvResolveArgs*)scratch;
    const strata::kernels::KvStreamMap& m = *(const strata::kernels::KvStreamMap*)args[0];
    d->page_table = m.page_table;
    d->slot_block = m.slot_block;
    d->slot_stamp = m.slot_stamp;
    d->slot_ref = m.slot_ref;
    d->ctl = m.ctl;
    d->miss_block = m.miss_block;
    d->miss_slot = m.miss_slot;
    d->n_blocks = m.n_blocks;
    d->n_slots = m.n_slots;
    d->ids = *(const int* const*)args[1];
    d->steps = *(const int* const*)args[2];
    d->n_q = *(const int*)args[3];
    d->cap = *(const int*)args[4];
    d->page_size = *(const int*)args[5];
    args[0] = scratch;
}

void adapt_kv_copy(void** args, void* scratch) {
    AceKvCopyArgs* d = (AceKvCopyArgs*)scratch;
    const strata::kernels::KvStreamMap& m = *(const strata::kernels::KvStreamMap*)args[0];
    const AceKvRuns& r = *(const AceKvRuns*)args[1];
    d->ctl = m.ctl;
    d->miss_block = m.miss_block;
    d->miss_slot = m.miss_slot;
    for (int i = 0; i < 4; ++i) {
        d->src[i] = r.src[i];
        d->dst[i] = r.dst[i];
        d->len[i] = r.len[i];
    }
    d->n = r.n;
    args[0] = scratch;
}

void adapt_kv_reset(void** args, void* scratch) {
    AceKvResetArgs* d = (AceKvResetArgs*)scratch;
    const strata::kernels::KvStreamMap& m = *(const strata::kernels::KvStreamMap*)args[0];
    d->page_table = m.page_table;
    d->slot_block = m.slot_block;
    d->slot_stamp = m.slot_stamp;
    d->slot_ref = m.slot_ref;
    d->ctl = m.ctl;
    d->n_blocks = m.n_blocks;
    d->n_slots = m.n_slots;
    args[0] = scratch;
}

int kv_resolve_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 1024 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] != 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const strata::kernels::KvStreamMap& m = *(const strata::kernels::KvStreamMap*)args[0];
    if (!m.page_table || !m.slot_block || !m.slot_stamp || !m.slot_ref || !m.ctl ||
        !m.miss_block || !m.miss_slot) return 0;
    if (m.n_blocks < 1 || m.n_slots < 1) return 0;
    const int n_q = *(const int*)args[3];
    const int cap = *(const int*)args[4];
    const int page_size = *(const int*)args[5];
    if (n_q < 0 || cap < 0 || page_size < 1) return 0;
    return 1;
}

int kv_copy_filter(const void*, const size_t grid[3], const size_t block[3],
                   void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] != 96 || grid[1] != 1 || grid[2] != 1) return 0;
    const strata::kernels::KvStreamMap& m = *(const strata::kernels::KvStreamMap*)args[0];
    const AceKvRuns& r = *(const AceKvRuns*)args[1];
    if (!m.ctl || !m.miss_block || !m.miss_slot) return 0;
    if (r.n < 0 || r.n > 4) return 0;
    for (int i = 0; i < r.n; ++i) {
        if (r.len[i] < 0) return 0;
        if (r.len[i] > 0 && (!r.src[i] || !r.dst[i])) return 0;
    }
    return 1;
}

int kv_reset_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || !args[0]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] != 128 || grid[1] != 1 || grid[2] != 1) return 0;
    const strata::kernels::KvStreamMap& m = *(const strata::kernels::KvStreamMap*)args[0];
    if (!m.page_table || !m.slot_block || !m.slot_stamp || !m.slot_ref || !m.ctl) return 0;
    if (m.n_blocks < 1 || m.n_slots < 1) return 0;
    return 1;
}


int qsa_attn_merge_filter(const void*, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[4]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[0] < 1 || grid[1] < 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.head_dim != 256 || g.n_head / g.n_head_kv != 8) return 0;
    const int n_chunks = *(const int*)args[3];
    const long long stride = *(const long long*)args[5];
    if (n_chunks < 1 || stride < 0) return 0;
    return grid[0] == (size_t)g.n_head ? 1 : 0;
}


/* QSA indexer_key_append_kernel（qsa.cu:187）：15 参 ABI，
 * grid=(1,1,1), block=(idx_dim,1,1), shared_mem=idx_dim*8B。
 * ACE 内核内静态声明 s_mean[128]，filter 限定生产几何 idx_dim=128/r=4/n_rot=64，
 * 网关经 drop_shared 透传 0 动态共享内存。 */
int indexer_key_append_filter(const void*, const size_t grid[3], const size_t block[3],
                              void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[3] || !args[5] || !args[6] ||
        !args[7] || !args[8] || !args[12] || !args[13]) return 0;
    if (grid[0] != 1 || grid[1] != 1 || grid[2] != 1) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 1024) return 0;
    const int idx_dim = *(const int*)args[9];
    const int r = *(const int*)args[10];
    const int n_rot = *(const int*)args[11];
    if (idx_dim != 128 || r != 4 || n_rot != 64) return 0;
    return 1;
}


int append_tail_filter(const void*, const size_t grid[3], const size_t block[3],
                       void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[3]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[3]) return 0;
    if (strata::core::kCompiledGeometry.idx_key_dim != 128 || strata::core::kCompiledGeometry.idx_block != 4) return 0;
    if (grid[0] != 3 || grid[1] != 1 || grid[2] != 1) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1) return 0;
    const long long n = *(const long long*)args[1];
    const long long p0 = *(const long long*)args[2];
    return n > 0 && p0 >= 0 ? 1 : 0;
}


int append_filter(const void*, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (grid[0] != 1 || grid[1] != 1 || grid[2] != 1) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (strata::core::kCompiledGeometry.idx_key_dim != 128 || strata::core::kCompiledGeometry.idx_block != 4) return 0;
    return args[0] && args[1] && args[5] && args[7] && args[9] ? 1 : 0;
}


int append_first_filter(const void*, const size_t grid[3], const size_t block[3],
                       void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (grid[0] != 1 || grid[1] != 1 || grid[2] != 1) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (strata::core::kCompiledGeometry.idx_key_dim != 128 || strata::core::kCompiledGeometry.idx_block != 4) return 0;
    /* default TAB=false, E12_MODE=0, PAGED=false: pooled_q8/page_table may be null */
    return args[0] && args[1] && args[3] && args[4] ? 1 : 0;
}


int append_blocks_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (strata::core::kCompiledGeometry.idx_key_dim != 128 || strata::core::kCompiledGeometry.idx_block != 4) return 0;
    /* default non-paged, non-e12 path: pooled_q8/page_table may be null */
    return args[0] && args[4] && args[6] && args[8] ? 1 : 0;
}


int append_layers_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (strata::core::kCompiledGeometry.idx_key_dim != 128 || strata::core::kCompiledGeometry.idx_block != 4) return 0;
    return args[0] && args[2] && args[7] ? 1 : 0;
}


int prefill_kv_append_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (grid[1] != 2 || grid[2] != 8) return 0;
    if (block[0] != 64 || block[1] != 1 || block[2] != 1) return 0;
    if (!args[0] || !args[1] || !args[3]) return 0;
    /* fp8 path not migrated: only non-fp8 launches */
    if (args[15] && *(const bool*)args[15]) return 0;
    return 1;
}


/* 9h：dflash2 norm_rope_qk / kv_ring / attn_merge<false> / attn_part */
int norm_rope_qk_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 7; ++i)
        if (!args[i] || !*(void* const*)args[i]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[2] != 1) return 0;
    const int q_heads = *(const int*)args[7];
    const int k_heads = *(const int*)args[8];
    if (q_heads <= 0 || k_heads <= 0) return 0;
    if (grid[1] != (size_t)(q_heads + k_heads)) return 0;
    return 1;
}


int kv_ring_filter(const void*, const size_t grid[3], const size_t block[3],
                   void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 7; ++i)
        if (!args[i] || !*(void* const*)args[i]) return 0;
    if (!args[11] || !*(void* const*)args[11]) return 0;   /* epoch_ptr */
    if (block[0] != 128 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[1] < 1 || grid[2] != 1) return 0;
    const int slots = *(const int*)args[7];
    const int heads = *(const int*)args[8];
    if (slots <= 0 || heads <= 0 || grid[1] != (size_t)heads) return 0;
    return 1;
}


int attn_merge_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !args[3] || !args[4]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] ||
        !*(void* const*)args[3] || !*(void* const*)args[4]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1 || grid[0] < 1) return 0;
    const int window = *(const int*)args[2];
    const int block_rows = *(const int*)args[5];
    if (window < 1) return 0;
    if (block_rows != 8 && block_rows != 16) return 0;
    const size_t per_group = (size_t)block_rows * 4;
    if ((grid[0] % per_group) != 0) return 0;
    return 1;
}


int attn_part_filter(const void*, const size_t grid[3], const size_t block[3],
                     void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    static const int ptrs[9] = {0, 1, 2, 3, 4, 5, 10, 13, 12}; /* 12 tag 可空 */
    for (int i = 0; i < 9; ++i) {
        const int k = ptrs[i];
        if (!args[k]) return 0;
        if (k != 12 && !*(void* const*)args[k]) return 0;
    }
    if (block[0] != 128 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 1 || grid[1] < 1 || grid[2] != 1) return 0;
    const int ring_slots = *(const int*)args[6];
    const int window = *(const int*)args[7];
    const int kv_heads = *(const int*)args[8];
    const int groups_per_kv = *(const int*)args[9];
    const int variant = *(const int*)args[11];
    const int block_rows = *(const int*)args[15];
    const int q_heads = *(const int*)args[16];
    if (variant != 0) return 0;
    if (ring_slots < 1 || window < 1 || kv_heads < 1 || groups_per_kv < 1) return 0;
    if (block_rows != 8 && block_rows != 16) return 0;
    const int nsplit = block_rows >> 3;
    if (q_heads < 4 || (q_heads % 4) != 0) return 0;
    if ((grid[0] % (size_t)nsplit) != 0) return 0;
    if (q_heads != 4 * (int)(grid[0] / (size_t)nsplit)) return 0;
    return 1;
}

    static const int norm256_args[5] = {0, 0, 0, (int)sizeof(int), (int)sizeof(float)};

    /* 9b：QSA block_scores（pooled, dead, q_idx, steps, max_blocks:int64, out） */
    static const int block_scores_args[6] = {0, 0, 0, 0, (int)sizeof(long long), 0};

    /* 9b：QSA block_scores_multi（适配器展平为单个按值结构参数） */
    static const int bs_multi_args[1] = {(int)sizeof(AceBlockScoresMultiArgs)};

    /* 9b：QSA block_topk_reg_kernel<33>（scores, steps, max_blocks:int64, cap:int64, ids） */
    static const int topk_reg33_args[5] = {0, 0, (int)sizeof(long long), (int)sizeof(long long), 0};

    /* 9b：QSA block_topk_kernel（参照 radix select，256 线程） */
    static const int topk_args[5] = {0, 0, (int)sizeof(long long), (int)sizeof(long long), 0};

    /* 9c：KV append int8（适配器展平为单个按值结构参数） */
    static const int kv_append_q8_args[1] = {(int)sizeof(AceKvAppendQ8Args)};

    /* 9t：QSA 16-bit KV append 与 decode attention（适配器展平） */
    static const int qsa_append16_args[1] = {(int)sizeof(AceKvAppend16Args)};

    static const int qsa_chunk_args[1] = {(int)sizeof(AceQsaChunkArgs)};

    static const int qsa_chunk_q8_args[1] = {(int)sizeof(AceQsaChunkQ8Args)};

    static const int kv_resolve_args[1] = {(int)sizeof(AceKvResolveArgs)};

    static const int kv_copy_args[1] = {(int)sizeof(AceKvCopyArgs)};

    static const int kv_reset_args[1] = {(int)sizeof(AceKvResetArgs)};

    static const int ring_table_args[3] = {0, (int)sizeof(long long), (int)sizeof(long long)};

    static const int norm_grouped_args[6] = {0, 0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(float)};

    static const int qsa_merge_args[6] = {0, 0, 0, (int)sizeof(int), 0, (int)sizeof(long long)};

    /* 9c：KV gather int8（13 参直通，末尾 bool fp8 由 filter 限定 false） */
    static const int kv_gather_q8_args[13] = {0, 0, 0, 0, 0, 0, 0,
                                              (int)sizeof(int), (int)sizeof(int), (int)sizeof(int),
                                              0, 0, (int)sizeof(bool)};

    /* 9c：QSA indexer_key_append（15 参直通） */
    static const int indexer_append_args[15] = {0, 0, (int)sizeof(int), 0, (int)sizeof(float),
                                                0, 0, 0, 0, (int)sizeof(int), (int)sizeof(int),
                                                (int)sizeof(int), 0, 0, 0};

    /* 9h：dflash2 norm_rope_qk / kv_ring / attn_merge<false> / attn_part */
    static const int norm_rope_qk_args[10] = {0, 0, 0, 0, 0, 0, 0,
                                              (int)sizeof(int), (int)sizeof(int), (int)sizeof(float)};

    static const int kv_ring_args[12] = {0, 0, 0, 0, 0, 0, 0,
                                         (int)sizeof(int), (int)sizeof(int), (int)sizeof(float), 0, 0};

    static const int attn_merge_args[6] = {0, 0, (int)sizeof(int), 0, 0, (int)sizeof(int)};

    static const int attn_part_args[17] = {0, 0, 0, 0, 0, 0,
                                           (int)sizeof(int), (int)sizeof(int), (int)sizeof(int), (int)sizeof(int),
                                           0, (int)sizeof(int), 0, 0, (int)sizeof(int),
                                           (int)sizeof(int), (int)sizeof(int)};

    static const int append_tail_args[4] = {0, (int)sizeof(long long), (int)sizeof(long long), 0};

    static const int append_args[20] = {0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(int), 0,
                                       (int)sizeof(float), 0, 0, 0, 0, (int)sizeof(int),
                                       (int)sizeof(float), (int)sizeof(float), (int)sizeof(float),
                                       (int)sizeof(float), (int)sizeof(float), (int)sizeof(float),
                                       0, (int)sizeof(strata::kernels::RopeTab)};

    static const int append_first_args[16] = {0, 0, (int)sizeof(float), 0, 0, (int)sizeof(float),
                                             (int)sizeof(float), (int)sizeof(float), (int)sizeof(float),
                                             (int)sizeof(float), (int)sizeof(float), 0,
                                             (int)sizeof(strata::kernels::RopeTab), 0, 0, 0};

    static const int append_blocks_args[23] = {0, (int)sizeof(long long), (int)sizeof(long long),
                                              (int)sizeof(int), 0, (int)sizeof(float), 0, 0, 0, 0,
                                              (int)sizeof(long long), (int)sizeof(long long),
                                              (int)sizeof(float), (int)sizeof(float), (int)sizeof(float),
                                              (int)sizeof(float), (int)sizeof(float), (int)sizeof(float),
                                              0, (int)sizeof(strata::kernels::RopeTab), 0, 0, 0};

    static const int append_layers_args[1] = {(int)sizeof(AceAppendLayersArgs)};

    static const int prefill_kv_append_args[1] = {(int)sizeof(AcePrefillKvAppendArgs)};

static const AceKernelDesc kDescs[] = {
    { strata_ace_get_qsa_norm256, ACE_DTYPE_FLOAT32, norm256_args, 5, nullptr, qsa_norm256_filter, false },
    { strata_ace_get_block_scores, ACE_DTYPE_FLOAT32, block_scores_args, 6, nullptr, block_scores_filter, false },
    { strata_ace_get_block_scores_multi, ACE_DTYPE_FLOAT32, bs_multi_args, 1, adapt_bs_multi, block_scores_multi_filter, false },
    { strata_ace_get_block_topk_reg33, ACE_DTYPE_FLOAT32, topk_reg33_args, 5, nullptr, block_topk_reg33_filter, false },
    { strata_ace_get_block_topk, ACE_DTYPE_FLOAT32, topk_args, 5, nullptr, block_topk_filter, false },
    { strata_ace_get_block_topk_wide, ACE_DTYPE_FLOAT32, topk_args, 5, nullptr, block_topk_wide_filter, false },
    { strata_ace_get_kv_append_q8, ACE_DTYPE_FLOAT32, kv_append_q8_args, 1, adapt_kv_append_q8, kv_append_q8_filter, false },
    { strata_ace_get_kv_append_q8, ACE_DTYPE_FLOAT32, kv_append_q8_args, 1, adapt_kv_append_q8, kv_append_q8_filter, false },
    { strata_ace_get_kv_gather_q8, ACE_DTYPE_FLOAT32, kv_gather_q8_args, 13, nullptr, kv_gather_q8_filter, false },
    { strata_ace_get_qsa_kv_append16, ACE_DTYPE_FLOAT32, qsa_append16_args, 1, adapt_qsa_kv_append16, qsa_kv_append16_filter, false },
    { strata_ace_get_qsa_kv_append_steps16, ACE_DTYPE_FLOAT32, qsa_append16_args, 1, adapt_qsa_kv_append_steps16, qsa_kv_append_steps16_filter, false },
    { strata_ace_get_qsa_attn_chunk_f16, ACE_DTYPE_FLOAT32, qsa_chunk_args, 1, adapt_qsa_attn_chunk, qsa_attn_chunk_f16_filter, false },
    { strata_ace_get_qsa_attn_chunk_q8, ACE_DTYPE_FLOAT32, qsa_chunk_q8_args, 1, adapt_qsa_attn_chunk_q8, qsa_attn_chunk_q8_filter, false },
    { strata_ace_get_kv_resolve, ACE_DTYPE_FLOAT32, kv_resolve_args, 1, adapt_kv_resolve, kv_resolve_filter, false },
    { strata_ace_get_kv_copy, ACE_DTYPE_FLOAT32, kv_copy_args, 1, adapt_kv_copy, kv_copy_filter, false },
    { strata_ace_get_kv_reset, ACE_DTYPE_FLOAT32, kv_reset_args, 1, adapt_kv_reset, kv_reset_filter, false },
    { strata_ace_get_qsa_attn_merge, ACE_DTYPE_FLOAT32, qsa_merge_args, 6, nullptr, qsa_attn_merge_filter, false },
    { strata_ace_get_indexer_key_append, ACE_DTYPE_FLOAT32, indexer_append_args, 15, nullptr, indexer_key_append_filter, true },
    { strata_ace_get_norm_rope_qk, ACE_DTYPE_FLOAT32, norm_rope_qk_args, 10, nullptr, norm_rope_qk_filter, false },
    { strata_ace_get_kv_ring, ACE_DTYPE_FLOAT32, kv_ring_args, 12, nullptr, kv_ring_filter, false },
    { strata_ace_get_attn_merge, ACE_DTYPE_FLOAT32, attn_merge_args, 6, nullptr, attn_merge_filter, false },
    { strata_ace_get_attn_part, ACE_DTYPE_FLOAT32, attn_part_args, 17, adapt_attn_part, attn_part_filter, false },
    { strata_ace_get_append_tail, ACE_DTYPE_FLOAT32, append_tail_args, 4, nullptr, append_tail_filter, false },
    { strata_ace_get_append, ACE_DTYPE_FLOAT32, append_args, 20, nullptr, append_filter, false },
    { strata_ace_get_append_first, ACE_DTYPE_FLOAT32, append_first_args, 16, nullptr, append_first_filter, false },
    { strata_ace_get_append_blocks, ACE_DTYPE_FLOAT32, append_blocks_args, 23, nullptr, append_blocks_filter, false },
    { strata_ace_get_append_layers, ACE_DTYPE_FLOAT32, append_layers_args, 1, adapt_append_layers, append_layers_filter, false },
    { strata_ace_get_prefill_kv_append, ACE_DTYPE_FLOAT32, prefill_kv_append_args, 1, adapt_prefill_kv_append, prefill_kv_append_filter, false },
    { strata_ace_get_ring_table, ACE_DTYPE_FLOAT32, ring_table_args, 3, nullptr, nullptr, false },
    { strata_ace_get_qsa_norm_grouped256, ACE_DTYPE_FLOAT32, norm_grouped_args, 6, nullptr, nullptr, false },
};

static const DescKey kKeys[] = {
    { "norm", "256", 0 },
    { "block_scores_kernel", "", 1 },
    { "block_scores_multi_kernel", "", 2 },
    { "block_topk_reg_kernel", "33", 3 },
    { "block_topk_kernel", "", 4 },
    { "block_topk_wide_kernel", "0,0", 5 },
    { "kv_append_q8_kernel", "0", 6 },
    { "kv_append_q8_kernel", "1", 7 },
    { "kv_gather_q8_kernel", "", 8 },
    { "kv_append_kernel", "", 9 },
    { "kv_append_steps_kernel", "", 10 },
    { "attn_chunk_kernel", "0,0,0,0", 11 },
    { "attn_chunk_kernel", "0,1,0,0", 11 },
    { "attn_chunk_kernel", "1,0,1,1", 12 },
    // 非 gfx906 后端（CUDA 等）不启用 query swizzle/lane-cell：同一 ACE q8 内核按参数变体映射
    { "attn_chunk_kernel", "1,0,0,0", 12 },
    { "attn_chunk_kernel", "1,1,0,0", 12 },
    { "attn_chunk_kernel", "1,0,1,0", 12 },
    { "resolve_kernel", "", 13 },
    { "copy_kernel", "", 14 },
    { "reset_kernel", "", 15 },
    { "attn_merge_kernel", "", 16 },
    { "indexer_key_append_kernel", "", 17 },
    { "norm_rope_qk_kernel", "", 18 },
    { "kv_ring_kernel", "", 19 },
    { "attn_merge_kernel", "0", 20 },
    { "attn_part_kernel", "", 21 },
    { "append_tail", "", 22 },
    { "append", "0", 23 },
    { "append_first", "0,0,0", 24 },
    { "append_blocks", "0,0,0", 25 },
    { "append_layers", "0", 26 },
    { "prefill_kv_append_kernel", "", 27 },
    { "ring_kernel", "", 28 },
    { "norm_grouped", "256", 29 },
};

}  // namespace

extern "C" const void* strata_ace_module_lookup_sparse_attention(const char* base, const char* tkey) {
    static strata_ace_kernel_table_t table = {
        kDescs, (int)(sizeof(kDescs) / sizeof(kDescs[0])),
        kKeys, (int)(sizeof(kKeys) / sizeof(kKeys[0])),
        "sparse_attention",
    };
    static std::once_flag once;
    return strata_ace_table_lookup_lazy(&table, &once, base, tkey);
}

} } // namespace strata::ace
