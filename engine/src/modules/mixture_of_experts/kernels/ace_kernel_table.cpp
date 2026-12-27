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

ace_kernel_t strata_ace_get_native_gu_q4k(void);
ace_kernel_t strata_ace_get_native_gu_q5k(void);
ace_kernel_t strata_ace_get_native_down_kq(void);
ace_kernel_t strata_ace_get_native_down_multi_kq(void);
ace_kernel_t strata_ace_get_native_gu_iq4xs(void);
ace_kernel_t strata_ace_get_native_down_lds_q4k(void);
ace_kernel_t strata_ace_get_native_down_lds_q5k(void);
ace_kernel_t strata_ace_get_native_down_lds_q6k(void);
ace_kernel_t strata_ace_get_moe_hist_advance(void);
ace_kernel_t strata_ace_get_moe_gather_rows16(void);
ace_kernel_t strata_ace_get_moe_gate_attn(void);
ace_kernel_t strata_ace_get_moe_swiglu_pair4(void);
ace_kernel_t strata_ace_get_moe_combine_vec4(void);
ace_kernel_t strata_ace_get_moe_combine4(void);
ace_kernel_t strata_ace_get_route_top8(void);
ace_kernel_t strata_ace_get_route_topk_w64(void);
ace_kernel_t strata_ace_get_i8_put_record(void);
ace_kernel_t strata_ace_get_native_down_multi_tq(void);
ace_kernel_t strata_ace_get_resident_plan(void);
ace_kernel_t strata_ace_get_ace_router_top10_wave(void);
ace_kernel_t strata_ace_get_group_resident(void);
ace_kernel_t strata_ace_get_group_resident_wide(void);
ace_kernel_t strata_ace_get_hit_select(void);
ace_kernel_t strata_ace_get_hit_select_multi(void);
ace_kernel_t strata_ace_get_add_hits(void);
ace_kernel_t strata_ace_get_peer_gather_add(void);
ace_kernel_t strata_ace_get_peer_scatter_add(void);
ace_kernel_t strata_ace_get_moe_combine_peer(void);
ace_kernel_t strata_ace_get_moe_combine_peer16(void);
namespace strata { namespace ace { namespace {



/* ============================================================================
 * MoE 专家 K-quant 参数适配（native_gu_kernel / native_down_kernel /
 * native_down_multi_kernel -> 按值接收单个参数结构体的 ACE_KERNEL）
 *
 * 原生参数列表：gu 为 (grp_ptr, grp_start, n_groups, ent_tok, xq, L, gate, up)，
 * down/down_multi 为 (grp_ptr, grp_start, n_groups, ent_dst, hq, L, out)；
 * L 按值传递（args[5] 指向宿主结构体）。适配器先读出全部源参数，最后才改写
 * args[0] 指向栈上参数结构体（只覆盖 args[0]，由 wrapper 恢复原指针）。
 * ============================================================================ */
struct AceNelArgs {
    int gu_type, d_type;
    long long n_embd, n_ff;
    unsigned long long gu_row, d_row, up_off, down_off, bytes, tail_off;
    int had_block, gu_nib;
    const float* d_signs;
};

struct AceGuArgs {
    const unsigned long long* grp_ptr;
    const int* grp_start;
    const int* n_groups;
    const int* ent_tok;
    const unsigned char* xq;
    float* gate;
    float* up;
    AceNelArgs L;
    int tg;
};

struct AceDnArgs {
    const unsigned long long* grp_ptr;
    const int* grp_start;
    const int* n_groups;
    const int* ent_dst;
    const unsigned char* hq;
    float* out;
    AceNelArgs L;
    int td;
};

/* 镜像内核 strata_ace_gu_iq_t / strata_ace_dn_lds_t 的嵌套布局：rpb 落在内层 base 的
 * sizeof 处（base 尾部 int 后有 4B 对齐空隙），而非扁平结构里 tg/td 后的 4B 空隙。 */
struct AceGuIqArgs { AceGuArgs base; int rpb; };

struct AceDnLdsArgs { AceDnArgs base; int rpb; };

static_assert(sizeof(AceGuArgs) == 152 && sizeof(AceGuIqArgs) == 160, "gu_iq ABI");

static_assert(sizeof(AceDnArgs) == 144 && sizeof(AceDnLdsArgs) == 152, "dn_lds ABI");

using strata::kernels::NativeExpertLayout;

static_assert(sizeof(AceNelArgs) == sizeof(NativeExpertLayout), "nel size");

static_assert(offsetof(AceNelArgs, gu_row) == offsetof(NativeExpertLayout, gu_row), "nel off gu_row");

static_assert(offsetof(AceNelArgs, tail_off) == offsetof(NativeExpertLayout, tail_off), "nel off tail");

static_assert(offsetof(AceNelArgs, gu_nib) == offsetof(NativeExpertLayout, gu_nib), "nel off gu_nib");

static_assert(offsetof(AceNelArgs, d_signs) == offsetof(NativeExpertLayout, d_signs), "nel off d_signs");


void fill_nel(AceNelArgs* d, const NativeExpertLayout* s) {
    d->gu_type = s->gu_type; d->d_type = s->d_type;
    d->n_embd = s->n_embd; d->n_ff = s->n_ff;
    d->gu_row = (unsigned long long)s->gu_row; d->d_row = (unsigned long long)s->d_row;
    d->up_off = (unsigned long long)s->up_off; d->down_off = (unsigned long long)s->down_off;
    d->bytes = (unsigned long long)s->bytes; d->tail_off = (unsigned long long)s->tail_off;
    d->had_block = s->had_block; d->gu_nib = s->gu_nib ? 1 : 0; d->d_signs = s->d_signs;
}


void adapt_gu_kq(void** args, void* scratch) {
    AceGuArgs* d = (AceGuArgs*)scratch;
    /* hipLaunchKernel 的 args[k] 指向第 k 个参数的值存储：指针参数须解引用一次，
     * 按值结构体参数 L（args[5]）本身即为结构体首址，直接取址。 */
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    const unsigned long long* grp_ptr = *(const unsigned long long**)args[0];
    const int* grp_start = *(const int**)args[1];
    const int* n_groups = *(const int**)args[2];
    const int* ent_tok = *(const int**)args[3];
    const unsigned char* xq = *(const unsigned char**)args[4];
    float* gate = *(float**)args[6];
    float* up = *(float**)args[7];
    d->grp_ptr = grp_ptr; d->grp_start = grp_start; d->n_groups = n_groups;
    d->ent_tok = ent_tok; d->xq = xq; d->gate = gate; d->up = up;
    fill_nel(&d->L, L);
    d->tg = L->gu_type;
    args[0] = scratch;
}


void adapt_dn_kq(void** args, void* scratch) {
    AceDnArgs* d = (AceDnArgs*)scratch;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    const unsigned long long* grp_ptr = *(const unsigned long long**)args[0];
    const int* grp_start = *(const int**)args[1];
    const int* n_groups = *(const int**)args[2];
    const int* ent_dst = *(const int**)args[3];
    const unsigned char* hq = *(const unsigned char**)args[4];
    float* out = *(float**)args[6];
    d->grp_ptr = grp_ptr; d->grp_start = grp_start; d->n_groups = n_groups;
    d->ent_dst = ent_dst; d->hq = hq; d->out = out;
    fill_nel(&d->L, L);
    d->td = L->d_type;
    args[0] = scratch;
}


/* IQ4_XS / LDS 布局：先完整读出源参数到嵌套 base，最后写 rpb 与 args[0] */
void adapt_gu_iq(void** args, void* scratch, int rpb) {
    AceGuIqArgs* d = (AceGuIqArgs*)scratch;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    d->base.grp_ptr = *(const unsigned long long**)args[0];
    d->base.grp_start = *(const int**)args[1];
    d->base.n_groups = *(const int**)args[2];
    d->base.ent_tok = *(const int**)args[3];
    d->base.xq = *(const unsigned char**)args[4];
    d->base.gate = *(float**)args[6];
    d->base.up = *(float**)args[7];
    fill_nel(&d->base.L, L);
    d->base.tg = L->gu_type;
    d->rpb = rpb;
    args[0] = scratch;
}

void adapt_gu_iq8(void** args, void* scratch) { adapt_gu_iq(args, scratch, 8); }

void adapt_gu_iq64(void** args, void* scratch) { adapt_gu_iq(args, scratch, 64); }


void adapt_dn_lds(void** args, void* scratch) {
    AceDnLdsArgs* d = (AceDnLdsArgs*)scratch;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    d->base.grp_ptr = *(const unsigned long long**)args[0];
    d->base.grp_start = *(const int**)args[1];
    d->base.n_groups = *(const int**)args[2];
    d->base.ent_dst = *(const int**)args[3];
    d->base.hq = *(const unsigned char**)args[4];
    d->base.out = *(float**)args[6];
    fill_nel(&d->base.L, L);
    d->base.td = L->d_type;
    d->rpb = 64;
    args[0] = scratch;
}


/* K-quant 专家内核的共用检查：原生 grid/block/参数数组完整、按值 L 在 args[5] */
bool moe_common_ok(const size_t grid[3], const size_t block[3], void** args,
                   size_t shared_mem) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[4] || !args[5] || !args[6])
        return false;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return false;
    if (grid[2] != 1 || grid[1] < 1) return false;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    if (L->gu_nib || L->n_embd <= 0 || L->n_ff <= 0) return false;
    return true;
}


int moe_gu_kq_filter(const void*, const size_t grid[3], const size_t block[3],
                     void** args, size_t shared_mem, void*) {
    if (!moe_common_ok(grid, block, args, shared_mem)) return 0;
    if (!args[7]) return 0;   /* up */
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    if (L->gu_type != 12 && L->gu_type != 13) return 0;
    if (L->n_embd % 256 != 0) return 0;
    if (grid[0] != (size_t)((2 * L->n_ff + 7) / 8)) return 0;
    return 1;
}


int moe_down_kq_filter(const void*, const size_t grid[3], const size_t block[3],
                       void** args, size_t shared_mem, void*) {
    if (!moe_common_ok(grid, block, args, shared_mem)) return 0;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    if (L->d_type != 12 && L->d_type != 13) return 0;
    if (L->n_ff % 256 != 0) return 0;
    if (grid[0] != (size_t)((L->n_embd + 7) / 8)) return 0;
    return 1;
}


int moe_down_multi_kq_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!moe_common_ok(grid, block, args, shared_mem)) return 0;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    if (L->d_type != 12 && L->d_type != 13 && L->d_type != 14) return 0;
    if (L->n_ff % 256 != 0) return 0;
    if (grid[0] != (size_t)((L->n_embd + 7) / 8)) return 0;
    return 1;
}


/* 9b：TQP-149 down_multi filter（Gyro-L pair trellis，qk=128 → n_ff%128==0） */
int moe_down_multi_tq_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!moe_common_ok(grid, block, args, shared_mem)) return 0;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    if (L->d_type != 149) return 0;
    if (L->n_ff % 128 != 0) return 0;
    if (grid[0] != (size_t)((L->n_embd + 7) / 8)) return 0;
    return 1;
}


/* 9b：i8_put_record 直拷 filter（<<<1,128>>>、smem=0、nw∈[1,128]） */
int i8_put_record_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (grid[0] != 1 || grid[1] != 1 || grid[2] != 1) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1) return 0;
    if (shared_mem != 0) return 0;
    const int nw = *(const int*)args[2];
    if (nw < 1 || nw > 128) return 0;
    return 1;
}


/* LDS 内核带动态共享内存（原生用于暂存 q8_1 激活），ACE 全局直读并经
 * drop_shared=true 丢弃该 dsm；此处校验实际几何与期望 shared_mem 以防误匹配。 */
bool moe_lds_common_ok(const size_t grid[3], const size_t block[3], void** args,
                       size_t shared_mem, size_t expect_shared) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[4] || !args[5] || !args[6])
        return false;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return false;
    if (grid[2] != 1 || grid[1] < 1 || shared_mem != expect_shared) return false;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    if (L->gu_nib || L->n_embd <= 0 || L->n_ff <= 0) return false;
    return true;
}


/* native_gu_kernel<23>（IQ4_XS CUDA layout，rpb=8、shared_mem=0） */
int moe_gu_iq_kernel_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!moe_common_ok(grid, block, args, shared_mem)) return 0;
    if (!args[7]) return 0;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    if (L->gu_type != 23 || L->n_embd % 256 != 0) return 0;
    if (grid[0] != (size_t)((2 * L->n_ff + 7) / 8)) return 0;
    return 1;
}


/* native_gu_lds_kernel<23,1,0/1>（LDS_RB=64、LDS_NT=4，rpb=64） */
int moe_gu_lds_iq_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || !args[7]) return 0;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    if (!L || L->gu_nib || L->n_embd <= 0 || L->n_ff <= 0) return 0;
    if (L->gu_type != 23 || L->n_embd % 256 != 0) return 0;
    const size_t expect_sh = (size_t)4 * (size_t)(L->n_embd / 32) * 36;
    if (!moe_lds_common_ok(grid, block, args, shared_mem, expect_sh)) return 0;
    if (grid[0] != (size_t)((2 * L->n_ff + 63) / 64)) return 0;
    return 1;
}


/* native_down_lds_kernel<12/13/14,256,...>（LDS_RB=64、LDS_NT=4，rpb=64） */
int moe_down_lds_kq_filter(const void*, const size_t grid[3], const size_t block[3],
                           void** args, size_t shared_mem, void*) {
    if (!args || !args[5]) return 0;
    const NativeExpertLayout* L = (const NativeExpertLayout*)args[5];
    if (!L || L->gu_nib || L->n_embd <= 0 || L->n_ff <= 0) return 0;
    if (L->d_type != 12 && L->d_type != 13 && L->d_type != 14) return 0;
    if (L->n_ff % 256 != 0) return 0;
    const size_t expect_sh = (size_t)4 * (size_t)(L->n_ff / 32) * 36;
    if (!moe_lds_common_ok(grid, block, args, shared_mem, expect_sh)) return 0;
    if (grid[0] != (size_t)((L->n_embd + 63) / 64)) return 0;
    return 1;
}


/* ===========================================================================
 * 9a：MoE decode / PLE / 路由 / bf16 GEMV 族。
 * 共性：原生启动点均为 blocks_for(...)/固定 256（或 128/512/1024）线程；
 * ACE 内核烘入 q4_lite 编译几何（n_embd=2048、hc=4、NG_HC_DIM=8192、
 * NG_HIST=9、KU=8），filter 校验宿主几何与启动覆盖一致，否则回退原生。
 * blocks_for 辅助（与 prefill/kernels.cu:140 同式）。 */
static inline size_t ace_blocks_for(long long n) {
    return n <= 0 ? 0 : (size_t)((n + 255) / 256);
}


/* history_advance_kernel(float* history, const float* normalized)：
 * 原生唯一启动点 ple.cu:213，grid=(NG_HC_DIM+255)/256、block 256。
 * ACE 烘入 NG_HC_DIM=8192、NG_HIST=9。 */
int moe_hist_advance_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_embd != 2048 || g.hc != 4) return 0;
    if (grid[0] != (8192 + 255) / 256) return 0;
    return 1;
}


/* gather_rows16_kernel(x, src, dst, n, width)：blocks_for(n*(width/8))、256。
 * width 烘入语义为任意 8 的倍数（per-row uint4 数运行期），无需几何校验。 */
int moe_gather_rows16_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[2]) return 0;   /* x、src、dst（src 可空时原生亦不启动） */
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const long long n = *(const long long*)args[3];
    const long long width = *(const long long*)args[4];
    if (n < 1 || width <= 0 || width % 8 != 0) return 0;
    if (grid[0] != ace_blocks_for(n * (width / 8))) return 0;
    return 1;
}


/* swiglu_pair4_kernel<false>（g, u, h16, n4）：blocks_for(n4)、256。
 * n4 为运行期参数，输出覆盖恰由启动决定，无需几何校验。 */
int moe_swiglu_pair4_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const long long n4 = *(const long long*)args[3];
    if (n4 < 1) return 0;
    if (grid[0] != ace_blocks_for(n4)) return 0;
    return 1;
}


/* gate_attn_kernel(a, qf, o16, n, ld16)：blocks_for(n)、256。n_head=16、
 * head_dim=256 烘入（q4_lite CompiledQsaQueryRows 几何，width=16*256=4096），
 * filter 仅校验启动覆盖。 */
int moe_gate_attn_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const long long n = *(const long long*)args[3];
    if (n < 1) return 0;
    if (grid[0] != ace_blocks_for(n)) return 0;
    return 1;
}


/* combine_k_vec4<false,false>（parts4, weights, shared4, output4, n4, sg）：
 * native_moe.cu:239，grid ((n4+127)/128, n_tok)、block 128。ACE 烘入 KU=8（q4_lite）；
 * n4=n_embd/4 由启动覆盖决定（parts 布局按 n4 运行期分解，与原生一致）。 */
int moe_combine_vec4_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[3]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[2] != 1 || grid[0] < 1 || grid[1] < 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_expert_used != 8) return 0;   /* ace_moe_combine_vec4 烘入 KU=8 */
    const long long n4 = *(const long long*)args[4];
    if (n4 < 1 || n4 % 1 != 0) return 0;
    if (grid[0] != (size_t)((n4 + 127) / 128)) return 0;
    return 1;
}


/* moe_combine4_kernel（Dm, slot, w, shared, sg, bo, T, row_sd）：prefill
 * kernels.cu:6707，blocks_for(T*(N/4))、256。ACE 烘入 N=2048、KU=8（q4_lite）。 */
int moe_combine4_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3] || !args[4] || !args[5])
        return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_embd != 2048 || g.n_expert_used != 8) return 0;   /* ace_moe_combine4 烘入 KU=8 */
    const long long T = *(const long long*)args[6];
    if (T < 1) return 0;
    if (grid[0] != ace_blocks_for(T * (2048 / 4))) return 0;
    return 1;
}


/* route_kernel<8>（logits, ids, wout, T, ld）：prefill kernels.cu:6469，
 * grid ((T+7)/8)、block 256。ACE 烘入 KU=8（q4_lite）；REG=8 与模板实例一致
 * （符号即 <8> 实例），ld 运行期直通（每 lane 读 8 个、XOR 树覆盖 256 列，
 * ld>=256 时安全；route() 传 stride>=n_expert=256）。 */
int route_top8_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_expert_used != 8) return 0;   /* ace_route_top8 烘入 KU=8 */
    const long long T = *(const long long*)args[3];
    const long long ld = *(const long long*)args[4];
    if (T < 1 || ld < 256) return 0;
    if (grid[0] != (size_t)((T + 7) / 8)) return 0;
    return 1;
}


/* route_topk_logits_w64<256,8>（logits, ids, weights, n_tok）：native_router.cu:389，
 * grid ((n_tok+3)/4)、block dim3(64, min(n_tok,4))。ACE 烘入 NE=256、K=8、V=4。
 * 仅 STRATA_HIP_GFX906 构建编译此实例（符号存在即该构建）。NE/K 为模板实例
 * 常量（K=8 即 q4_lite n_expert_used），与宿主几何解耦，不校验 KU。 */
int route_topk_w64_filter(const void*, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if ((block[0] != 64 && block[0] != 32) || shared_mem != 0) return 0;
    if (block[1] < 1 || block[1] > 4 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1 || grid[0] < 1) return 0;
    const int n_tok = *(const int*)args[3];
    if (n_tok < 1) return 0;
    if (block[1] != (size_t)(n_tok < 4 ? n_tok : 4)) return 0;
    if (grid[0] != (size_t)((n_tok + 3) / 4)) return 0;
    return 1;
}


int resident_plan_filter(const void*, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[3] || !args[5] || !args[8]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[3] ||
        !*(void* const*)args[5] || !*(void* const*)args[8]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] != 1 || grid[1] != 1 || grid[2] != 1) return 0;
    const int n = *(const int*)args[1];
    const int k = *(const int*)args[2];
    const int n_expert = *(const int*)args[4];
    const long long blob = *(const long long*)args[7];
    const long long capx = *(const long long*)args[9];
    if (n < 1 || n > 128 || k < 1 || n_expert < 1 || blob < 1 || capx < 1) return 0;
    return 1;
}

    static const int moe_gu_args[1] = {(int)sizeof(AceGuArgs)};

    static const int moe_dn_args[1] = {(int)sizeof(AceDnArgs)};

    static const int moe_gu_iq_args[1] = {(int)sizeof(AceGuIqArgs)};

    static const int moe_dn_lds_args[1] = {(int)sizeof(AceDnLdsArgs)};

    /* 9a：MoE decode / PLE / 路由 / bf16 GEMV 族（全直通，签名与原生 ABI 一致） */
    static const int hist_adv_args[2] = {0, 0};

    static const int gather16_args[5] = {0, 0, 0, (int)sizeof(long long), (int)sizeof(long long)};

    static const int gate_attn_args[5] = {0, 0, 0, (int)sizeof(long long), (int)sizeof(long long)};

    static const int swiglu_p4_args[4] = {0, 0, 0, (int)sizeof(long long)};

    static const int comb_vec4_args[6] = {0, 0, 0, 0, (int)sizeof(long long), 0};

    static const int comb4_args[8] = {0, 0, 0, 0, 0, 0, (int)sizeof(long long), 0};

    static const int route8_args[5] = {0, 0, 0, (int)sizeof(long long), (int)sizeof(long long)};

    static const int topk64_args[4] = {0, 0, 0, (int)sizeof(int)};

    /* 9b：i8_put_record 直通（I8RecArg 512B 按值 + dst 指针 + nw int） */
    static const int i8rec_args[3] = {512, 0, (int)sizeof(int)};

    static const int group_resident_args[10] = {0, (int)sizeof(int), (int)sizeof(int), 0, (int)sizeof(long long), 0, 0, 0, 0, 0};

    static const int hit_select_args[7] = {0, 0, (int)sizeof(int), (int)sizeof(int), 0, 0, 0};

    static const int add_hits_args[5] = {0, 0, 0, 0, (int)sizeof(int)};
    static const int peer_gather_add_args[8] = {0, 0, (int)sizeof(long long), 0, 0, 0, 0, 0};
    static const int peer_scatter_add_args[5] = {0, 0, 0, 0, (int)sizeof(long long)};
    static const int moe_combine_peer_args[9] = {0, 0, 0, 0, 0, 0, (int)sizeof(long long), 0,
                                                 (int)sizeof(long long)};
    static const int moe_combine_peer16_args[9] = {0, 0, 0, 0, 0, 0, (int)sizeof(long long), 0,
                                                   (int)sizeof(long long)};

    static const int resident_plan_args[13] = {0, (int)sizeof(int), (int)sizeof(int), 0,
                                               (int)sizeof(int), 0, 0, (int)sizeof(long long),
                                               0, (int)sizeof(long long), 0, (int)sizeof(int), 0};

static const int ace_router_top10_wave_args[] = { 0, 4, 4, 4, 0, 0 };
static const AceKernelDesc kDescs[] = {
    { strata_ace_get_native_gu_q4k, ACE_DTYPE_FLOAT32, moe_gu_args, 1, adapt_gu_kq, moe_gu_kq_filter, false },
    { strata_ace_get_native_gu_q5k, ACE_DTYPE_FLOAT32, moe_gu_args, 1, adapt_gu_kq, moe_gu_kq_filter, false },
    { strata_ace_get_native_down_kq, ACE_DTYPE_FLOAT32, moe_dn_args, 1, adapt_dn_kq, moe_down_kq_filter, false },
    { strata_ace_get_native_down_kq, ACE_DTYPE_FLOAT32, moe_dn_args, 1, adapt_dn_kq, moe_down_kq_filter, false },
    { strata_ace_get_native_down_multi_kq, ACE_DTYPE_FLOAT32, moe_dn_args, 1, adapt_dn_kq, moe_down_multi_kq_filter, false },
    { strata_ace_get_native_down_multi_kq, ACE_DTYPE_FLOAT32, moe_dn_args, 1, adapt_dn_kq, moe_down_multi_kq_filter, false },
    { strata_ace_get_native_down_multi_kq, ACE_DTYPE_FLOAT32, moe_dn_args, 1, adapt_dn_kq, moe_down_multi_kq_filter, false },
    { strata_ace_get_native_down_multi_kq, ACE_DTYPE_FLOAT32, moe_dn_args, 1, adapt_dn_kq, moe_down_multi_kq_filter, false },
    { strata_ace_get_native_gu_iq4xs, ACE_DTYPE_FLOAT32, moe_gu_iq_args, 1, adapt_gu_iq8, moe_gu_iq_kernel_filter, false },
    { strata_ace_get_native_gu_iq4xs, ACE_DTYPE_FLOAT32, moe_gu_iq_args, 1, adapt_gu_iq64, moe_gu_lds_iq_filter, true },
    { strata_ace_get_native_gu_iq4xs, ACE_DTYPE_FLOAT32, moe_gu_iq_args, 1, adapt_gu_iq64, moe_gu_lds_iq_filter, true },
    { strata_ace_get_native_down_lds_q4k, ACE_DTYPE_FLOAT32, moe_dn_lds_args, 1, adapt_dn_lds, moe_down_lds_kq_filter, true },
    { strata_ace_get_native_down_lds_q5k, ACE_DTYPE_FLOAT32, moe_dn_lds_args, 1, adapt_dn_lds, moe_down_lds_kq_filter, true },
    { strata_ace_get_native_down_lds_q6k, ACE_DTYPE_FLOAT32, moe_dn_lds_args, 1, adapt_dn_lds, moe_down_lds_kq_filter, true },
    { strata_ace_get_moe_hist_advance, ACE_DTYPE_FLOAT32, hist_adv_args, 2, nullptr, moe_hist_advance_filter, false },
    { strata_ace_get_moe_gather_rows16, ACE_DTYPE_FLOAT32, gather16_args, 5, nullptr, moe_gather_rows16_filter, false },
    { strata_ace_get_moe_gate_attn, ACE_DTYPE_FLOAT32, gate_attn_args, 5, nullptr, moe_gate_attn_filter, false },
    { strata_ace_get_moe_swiglu_pair4, ACE_DTYPE_FLOAT32, swiglu_p4_args, 4, nullptr, moe_swiglu_pair4_filter, false },
    { strata_ace_get_moe_combine_vec4, ACE_DTYPE_FLOAT32, comb_vec4_args, 6, nullptr, moe_combine_vec4_filter, false },
    { strata_ace_get_moe_combine4, ACE_DTYPE_FLOAT32, comb4_args, 8, nullptr, moe_combine4_filter, false },
    { strata_ace_get_route_top8, ACE_DTYPE_FLOAT32, route8_args, 5, nullptr, route_top8_filter, false },
    { strata_ace_get_route_topk_w64, ACE_DTYPE_FLOAT32, topk64_args, 4, nullptr, route_topk_w64_filter, false },
    { strata_ace_get_i8_put_record, ACE_DTYPE_FLOAT32, i8rec_args, 3, nullptr, i8_put_record_filter, false },
    { strata_ace_get_native_down_multi_tq, ACE_DTYPE_FLOAT32, moe_dn_args, 1, adapt_dn_kq, moe_down_multi_tq_filter, false },
    { strata_ace_get_resident_plan, ACE_DTYPE_FLOAT32, resident_plan_args, 13, nullptr, resident_plan_filter, false },
    { strata_ace_get_ace_router_top10_wave, ACE_DTYPE_FLOAT32, ace_router_top10_wave_args, 6, nullptr, nullptr, false },
    { strata_ace_get_group_resident, ACE_DTYPE_FLOAT32, group_resident_args, 10, nullptr, nullptr, false },
    { strata_ace_get_group_resident_wide, ACE_DTYPE_FLOAT32, group_resident_args, 10, nullptr, nullptr, false },
    { strata_ace_get_hit_select, ACE_DTYPE_FLOAT32, hit_select_args, 7, nullptr, nullptr, false },
    { strata_ace_get_hit_select_multi, ACE_DTYPE_FLOAT32, hit_select_args, 7, nullptr, nullptr, false },
    { strata_ace_get_add_hits, ACE_DTYPE_FLOAT32, add_hits_args, 5, nullptr, nullptr, false },
    { strata_ace_get_peer_gather_add, ACE_DTYPE_FLOAT32, peer_gather_add_args, 8, nullptr, nullptr, false },
    { strata_ace_get_peer_scatter_add, ACE_DTYPE_FLOAT32, peer_scatter_add_args, 5, nullptr, nullptr, false },
    { strata_ace_get_moe_combine_peer, ACE_DTYPE_FLOAT32, moe_combine_peer_args, 9, nullptr, nullptr, false },
    { strata_ace_get_moe_combine_peer16, ACE_DTYPE_FLOAT32, moe_combine_peer16_args, 9, nullptr, nullptr, false },
};

static const DescKey kKeys[] = {
    { "native_gu_kernel", "12", 0 },
    { "native_gu_kernel", "13", 1 },
    { "native_down_kernel", "13", 2 },
    { "native_down_kernel", "12", 3 },
    { "native_down_multi_kernel", "14,1,0,0", 4 },
    { "native_down_multi_kernel", "14,0,0,0", 5 },
    { "native_down_multi_kernel", "13,1,0,0", 6 },
    { "native_down_multi_kernel", "13,0,0,0", 7 },
    { "native_gu_kernel", "23", 8 },
    { "native_gu_lds_kernel", "23,1,1", 9 },
    { "native_gu_lds_kernel", "23,1,0", 10 },
    { "native_down_lds_kernel", "12,256,0,0,0,4,0,99999,0", 11 },
    { "native_down_lds_kernel", "13,256,0,0,0,4,0,99999,0", 12 },
    { "native_down_lds_kernel", "14,256,0,0,0,4,0,99999,0", 13 },
    { "history_advance_kernel", "", 14 },
    { "gather_rows16_kernel", "", 15 },
    { "gate_attn_kernel", "", 16 },
    { "swiglu_pair4_kernel", "0", 17 },
    { "combine_k_vec4", "0,0", 18 },
    { "moe_combine4_kernel", "", 19 },
    { "route_kernel", "8", 20 },
    { "route_topk_logits_w64", "256,8", 21 },
    { "i8_put_record_kernel", "", 22 },
    { "native_down_multi_kernel", "149,1,0,0", 23 },
    { "resident_plan_kernel", "128,0", 24 },
    { "ace_router_top10_wave", "", 25 },
    { "group_resident_kernel", "", 26 },
    { "group_resident_wide_kernel", "", 27 },
    { "hit_select_kernel", "", 28 },
    { "hit_select_multi_kernel", "", 29 },
    { "add_hits_kernel", "", 30 },
    { "peer_gather_add_kernel", "", 31 },
    { "peer_scatter_add_kernel", "", 32 },
    { "moe_combine_peer_kernel", "", 33 },
    { "moe_combine_peer16_kernel", "", 34 },
};

}  // namespace

extern "C" const void* strata_ace_module_lookup_mixture_of_experts(const char* base, const char* tkey) {
    static strata_ace_kernel_table_t table = {
        kDescs, (int)(sizeof(kDescs) / sizeof(kDescs[0])),
        kKeys, (int)(sizeof(kKeys) / sizeof(kKeys[0])),
        "mixture_of_experts",
    };
    static std::once_flag once;
    return strata_ace_table_lookup_lazy(&table, &once, base, tkey);
}

} } // namespace strata::ace
