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
ace_kernel_t strata_ace_get_gr_norm_split_fast(void);
ace_kernel_t strata_ace_get_gr_norm_fast(void);
ace_kernel_t strata_ace_get_gr_down_multi(void);
ace_kernel_t strata_ace_get_gr_down_staged(void);
ace_kernel_t strata_ace_get_gr_down_split(void);
ace_kernel_t strata_ace_get_gr_down_single(void);
ace_kernel_t strata_ace_get_gr_up_single(void);
ace_kernel_t strata_ace_get_gr_up_fast(void);
ace_kernel_t strata_ace_get_gr_down_finish(void);
ace_kernel_t strata_ace_get_gr_down_silu(void);
ace_kernel_t strata_ace_get_gr_pre_gated_fused(void);
ace_kernel_t strata_ace_get_gr_pre_gated_plain(void);
ace_kernel_t strata_ace_get_gr_post_multi(void);
ace_kernel_t strata_ace_get_gr_rms_norm_w1024(void);
ace_kernel_t strata_ace_get_gr_silu4(void);
ace_kernel_t strata_ace_get_gr_mix_r(void);
ace_kernel_t strata_ace_get_gr_write_norm_rs(void);
ace_kernel_t strata_ace_get_gr_broadcast(void);
ace_kernel_t strata_ace_get_gr_write(void);
ace_kernel_t strata_ace_get_gr_norm_rs(void);
}

namespace strata { namespace ace { namespace {


/* ============================================================================
 * 按值大结构体参数的适配层（Strata 自有策略）
 *
 * gr_* 原生内核按值接收编译期几何的 GrMulti；ACE_KERNEL 按值接收
 * strata_ace_gr_t（语义字段一一对应，另带运行期几何与切片和缓冲区）。
 * 启动前由适配器把宿主 GrMulti 逐字段拷入栈上 AceGrArgs，并把 args[0]
 * 指向该副本；ACE 后端按 sizeof(AceGrArgs) 把整个结构体按值放进内核参数。
 * ============================================================================ */
struct GrMultiMirror {
    strata::kernels::FusedGrArgs a[8];
    float* xn;
    int T;
    bool fuse;
};


struct AceGrArgs {
    const float* R[8];
    float* R_out[8];
    const float* bo_prev[8];
    const float* inj_prev[8];
    const float* w_norm[8];
    float* lo[8];
    float* rs[8];
    float* inject_out[8];
    float* mixed[8];
    unsigned char* q8_mixed[8];
    unsigned int* q8_cnt[8];
    int apply[8];
    float eps;
    const unsigned short* w_down;
    const unsigned short* w_up;
    const unsigned short* w_inject;
    float* xn;
    int ntok;
    int fuse;
    int N;
    int HC;
    int LR;
    float* part;
    int exact_t;
    int max_t;
    char _scratch_pad[2048];
};


/* 切片和缓冲区（与原生模块级 g_gr_part 同义：每设备一份、进程生命周期内复用） */
float* gr_part_buf() {
    const auto& g = strata::core::kCompiledGeometry;
    const size_t D = (size_t)g.n_embd * (size_t)g.hc;
    if (D % 2048 != 0) return nullptr;
    int dev = ::strata::rt::current_device();
    if (dev < 0 || dev >= 16) dev = 0;
    static float* bufs[16] = {};
    if (!bufs[dev]) {
        const size_t bytes = (D / 2048) * 8 * (size_t)(g.hc_lr + g.hc) * sizeof(float);
        float* p = nullptr;
        if (::strata::rt::malloc(&p, bytes) != ::strata::rt::Ok) return nullptr;
        bufs[dev] = p;
    }
    return bufs[dev];
}


/* 切片和缓冲区可用（gr_down_split / gr_down_finish / gr_up_fast 均依赖它） */
bool m_has_part(void** args) {
    (void)args;
    return gr_part_buf() != nullptr;
}


void adapt_gr(void** args, void* scratch) {
    const GrMultiMirror* src = (const GrMultiMirror*)args[0];
    AceGrArgs* d = (AceGrArgs*)scratch;
    const int T = src->T;
    for (int t = 0; t < 8; ++t) {
        const strata::kernels::FusedGrArgs& a = src->a[t < T ? t : 0];
        d->R[t] = a.R;
        d->R_out[t] = a.R_out;
        d->bo_prev[t] = a.bo_prev;
        d->inj_prev[t] = a.inj_prev;
        d->w_norm[t] = a.w_norm;
        d->lo[t] = a.lo;
        d->rs[t] = a.rs;
        d->inject_out[t] = a.inject_out;
        d->mixed[t] = a.mixed;
        d->q8_mixed[t] = a.q8_mixed;
        d->q8_cnt[t] = a.q8_cnt;
        d->apply[t] = a.apply ? 1 : 0;
    }
    d->eps = src->a[0].eps;
    d->w_down = (const unsigned short*)src->a[0].w_down;
    d->w_up = (const unsigned short*)src->a[0].w_up;
    d->w_inject = (const unsigned short*)src->a[0].w_inject;
    d->xn = src->xn;
    d->ntok = src->T;
    d->fuse = src->fuse ? 1 : 0;
    const auto& g = strata::core::kCompiledGeometry;
    d->N = (int)g.n_embd;
    d->HC = (int)g.hc;
    d->LR = (int)g.hc_lr;
    d->part = gr_part_buf();
    d->exact_t = 0;
    d->max_t = 0;
    args[0] = scratch;
}


/* 9s：gr_down_staged_kernel<MAX_T,EXACT_T> 的薄适配器（注入模板常量） */
template <int MAX_T, bool EXACT_T>
void adapt_gr_staged(void** args, void* scratch) {
    adapt_gr(args, scratch);
    AceGrArgs* d = (AceGrArgs*)scratch;
    d->exact_t = EXACT_T ? 1 : 0;
    d->max_t = MAX_T;
}


/* 9x：单 token 按值 FusedGrArgs（gr_down_kernel<false> / gr_up_kernel<false>）。
 * 原生只传一个 FusedGrArgs；填入 AceGrArgs 第 0 槽，其余槽清零。 */
void adapt_gr_single(void** args, void* scratch) {
    const strata::kernels::FusedGrArgs* a = (const strata::kernels::FusedGrArgs*)args[0];
    std::memset(scratch, 0, sizeof(AceGrArgs));
    AceGrArgs* d = (AceGrArgs*)scratch;
    d->R[0] = a->R;
    d->R_out[0] = a->R_out;
    d->bo_prev[0] = a->bo_prev;
    d->inj_prev[0] = a->inj_prev;
    d->w_norm[0] = a->w_norm;
    d->lo[0] = a->lo;
    d->rs[0] = a->rs;
    d->inject_out[0] = a->inject_out;
    d->mixed[0] = a->mixed;
    d->q8_mixed[0] = a->q8_mixed;
    d->q8_cnt[0] = a->q8_cnt;
    d->apply[0] = a->apply ? 1 : 0;
    d->eps = a->eps;
    d->w_down = (const unsigned short*)a->w_down;
    d->w_up = (const unsigned short*)a->w_up;
    d->w_inject = (const unsigned short*)a->w_inject;
    d->xn = nullptr;
    d->ntok = 1;
    d->fuse = 0;
    const auto& g = strata::core::kCompiledGeometry;
    d->N = (int)g.n_embd;
    d->HC = (int)g.hc;
    d->LR = (int)g.hc_lr;
    d->part = gr_part_buf();
    d->exact_t = 0;
    d->max_t = 0;
    args[0] = scratch;
}


/* gr 内核共用的几何/ABI 前提 */
bool gr_geom_ok() {
    const auto& g = strata::core::kCompiledGeometry;
    if (g.hc != 4) return false;
    if (g.hc_lr != 256 && g.hc_lr != 320 && g.hc_lr != 384 && g.hc_lr != 512) return false;
    if ((g.n_embd * g.hc) % 2048 != 0) return false;
    if (g.n_embd % 16 != 0) return false;
    return true;
}


bool gr_common_ok(const void* func, const size_t grid[3], const size_t block[3],
                  void** args, size_t shared_mem) {
    (void)func; (void)shared_mem;
    if (!args || !args[0]) return false;
    const GrMultiMirror* m = (const GrMultiMirror*)args[0];
    if (m->T < 1 || m->T > 8 || !m->xn) return false;
    if (grid[2] != 1) return false;
    if (!gr_geom_ok()) return false;
    if (m->a[0].s_down || m->a[0].s_up) return false;
    for (int t = 0; t < m->T; ++t) {
        if (m->a[t].q8_mixed) return false;   /* q8_1 尾（STRATA_QFUSE）未迁移 */
        if (!m->a[t].R || !m->a[t].w_norm || !m->a[t].mixed) return false;
    }
    if (!m->a[0].w_norm || !m->a[0].w_down || !m->a[0].w_up) return false;
    return true;
}


int gr_norm_filter(const void* func, const size_t grid[3], const size_t block[3],
                   void** args, size_t shared_mem, void*) {
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (!gr_common_ok(func, grid, block, args, shared_mem)) return 0;
    const GrMultiMirror* m = (const GrMultiMirror*)args[0];
    const auto& g = strata::core::kCompiledGeometry;
    if (grid[0] != (size_t)m->T || grid[1] != (size_t)g.hc) return 0;
    return 1;
}


/* 9o：gr_norm_fast_kernel（STRATA_GR_FAST=1，<<<T,256,0>>>，单 block 单 token，
 * 8 组 float4 覆盖 D=N*HC=8192）。几何校验 N=2048/HC=4 保证 NQ=8。 */
int gr_norm_fast_filter(const void* func, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (!gr_common_ok(func, grid, block, args, shared_mem)) return 0;
    const GrMultiMirror* m = (const GrMultiMirror*)args[0];
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_embd != 2048 || grid[0] != (size_t)m->T || grid[1] != 1) return 0;
    return 1;
}


/* 9r：gr_down_multi_kernel<2048,8,false>（TILEV=2048，原生动态共享内存 T*2048*4）。
 * ACE 以 TILEV=1024 静态共享内存逐位等价实现，drop_shared=true 丢弃原生 dsm。 */
int gr_down_multi_filter(const void* func, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (!gr_common_ok(func, grid, block, args, shared_mem)) return 0;
    const GrMultiMirror* m = (const GrMultiMirror*)args[0];
    const auto& g = strata::core::kCompiledGeometry;
    if (g.hc_lr != 256) return 0;   /* DOWN_BLOCKS = LR/8 = 32 -> grid.x = 33 */
    if (grid[0] != (size_t)(g.hc_lr / 8 + 1) || grid[1] != 1 || grid[2] != 1) return 0;
    return shared_mem == (size_t)m->T * 2048 * 4 ? 1 : 0;
}


/* 9x：gr_down_kernel<false> / gr_up_kernel<false> 单 token 按值 FusedGrArgs。
 * 几何与启动配置校验与原生融合读一致；只放行 bf16 权重（s_down/s_up 为空）、
 * HC==4、静态共享容量内的形态。 */
bool gr_single_common_ok(const void* func, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem) {
    (void)func;
    if (!args || !args[0]) return false;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return false;
    if (grid[1] != 1 || grid[2] != 1) return false;
    if (shared_mem != 0) return false;
    if (!gr_geom_ok()) return false;
    const strata::kernels::FusedGrArgs* a = (const strata::kernels::FusedGrArgs*)args[0];
    if (!a->R || !a->w_norm || !a->lo || !a->rs) return false;
    if (a->w_inject && !a->inject_out) return false;
    if (a->apply && (!a->bo_prev || !a->inj_prev || !a->R_out)) return false;
    if (a->s_down || a->s_up) return false;   /* HC_Q8 走 <true> 实例，未迁移 */
    return true;
}


int gr_down_single_filter(const void* func, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (!gr_single_common_ok(func, grid, block, args, shared_mem)) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    const strata::kernels::FusedGrArgs* a = (const strata::kernels::FusedGrArgs*)args[0];
    if (!a->w_down || !a->R) return 0;
    const size_t D = (size_t)g.n_embd * (size_t)g.hc;
    if (D > 8192) return 0;   /* ACE 静态 xn[8192] 容量 */
    if (D * 4 + 512 > 48 * 1024) return 0;   /* 原生 kDownDynXn=true 走动态共享，回退 */
    if (grid[0] != (size_t)(g.hc_lr / 8 + 1)) return 0;
    return 1;
}


int gr_up_single_filter(const void* func, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!gr_single_common_ok(func, grid, block, args, shared_mem)) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    const strata::kernels::FusedGrArgs* a = (const strata::kernels::FusedGrArgs*)args[0];
    if (!a->w_up || !a->mixed) return 0;
    if (g.n_embd % 32 != 0) return 0;
    if (g.hc_lr > 512) return 0;   /* ACE 静态 lo[512] 容量 */
    if (grid[0] != (size_t)(g.n_embd / 32)) return 0;
    return 1;
}


/* 9s：gr_down_staged_kernel<MAX_T,EXACT_T> 7 个实例（per_tok = 2*H_TILE(1024)*4 = 8192 B）。
 * ACE 静态 32 KiB 共享内存，drop_shared=true 丢弃原生 dsm。 */
int gr_down_staged_filter_impl(const void* func, const size_t grid[3], const size_t block[3],
                               void** args, size_t shared_mem, int exact_t, int max_t) {
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (!gr_common_ok(func, grid, block, args, shared_mem)) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.hc_lr != 256 || g.n_embd != 2048) return 0;
    if (grid[0] != (size_t)(g.hc_lr / 8 + 1) || grid[2] != 1) return 0;
    const GrMultiMirror* m = (const GrMultiMirror*)args[0];
    const int eff_t = exact_t ? max_t : m->T;
    if (shared_mem != (size_t)eff_t * 8192) return 0;
    if (exact_t) {
        if (grid[1] < 1 || (int)(grid[1] * (size_t)max_t) > 8) return 0;
        if (grid[1] * (size_t)max_t > (size_t)m->T) return 0;
    } else {
        if (grid[1] != 1 || max_t < m->T) return 0;
    }
    return 1;
}

template <int MAX_T, bool EXACT_T>
int gr_down_staged_filter(const void* func, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    return gr_down_staged_filter_impl(func, grid, block, args, shared_mem, EXACT_T ? 1 : 0, MAX_T);
}


int gr_down_split_filter(const void* func, const size_t grid[3], const size_t block[3],
                         void** args, size_t shared_mem, void*) {
    if (block[0] != 576 && block[0] != 512) return 0;   /* WAVES = 9 / 8 */
    if (block[1] != 1 || block[2] != 1) return 0;
    if (!gr_common_ok(func, grid, block, args, shared_mem)) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    const size_t D = (size_t)g.n_embd * (size_t)g.hc;
    const size_t GS_ROWS = (size_t)g.hc_lr + (size_t)g.hc;
    const size_t waves = block[0] / 64;
    if (grid[0] != (GS_ROWS + waves - 1) / waves || grid[1] != D / 2048) return 0;
    if (!m_has_part(args)) return 0;
    return 1;
}


int gr_down_finish_filter(const void* func, const size_t grid[3], const size_t block[3],
                          void** args, size_t shared_mem, void*) {
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (!gr_common_ok(func, grid, block, args, shared_mem)) return 0;
    const GrMultiMirror* m = (const GrMultiMirror*)args[0];
    const auto& g = strata::core::kCompiledGeometry;
    const size_t GS_ROWS = (size_t)g.hc_lr + (size_t)g.hc;
    if (grid[0] != ((size_t)m->T * GS_ROWS + 255) / 256) return 0;
    if (!m_has_part(args)) return 0;
    return 1;
}


int gr_up_filter(const void* func, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void*) {
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (!gr_common_ok(func, grid, block, args, shared_mem)) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (grid[0] != (size_t)g.n_embd / 16 || grid[1] != 1) return 0;
    if (!m_has_part(args)) return 0;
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


/* weighted_rms_norm<1024>（input, gamma, output, n_cols, eps）：native_gr_norm.cu:103，
 * 2D grid (n_rows, n_tok)、block 1024；仅 n_cols>=1024 实例走此分支。
 * ACE 烘入 BlockSize=1024（col 步进），n_cols/eps 运行期直通。 */
int gr_rms_norm_w1024_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2]) return 0;
    if (block[0] != 1024 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[2] != 1 || grid[0] < 1 || grid[1] < 1) return 0;
    const int n_cols = *(const int*)args[3];
    if (n_cols < 1024) return 0;   /* <1024 走 weighted_rms_norm<256> 实例 */
    return 1;
}


/* ===========================================================================
 * 9f：prefill 超连接族（prefill/kernels.cu：gr_silu4 / gr_mix_r /
 * gr_write_norm_rs）。ACE 内核烘入 q4_lite 编译几何（N=2048、HC=4、D=8192）。
 * 三内核的 act16 用原生零开销的 bf16 路径（g_act_f16==0）；prompt_f16 生效时
 * （STRATA_HIP_PROMPT_F16 或 gfx10x 默认）act16 改为 hf_sat，filter 拒绝并
 * 回退原生。判定与 prefill/gemm.cu prompt_f16() 一致。
 * 9m 起 to_bf16 / gr_norm_rs 由 getter 依据本开关选择 bf16 / hf_sat 实现。 */
bool ace_prefill_f16_active() {
    static std::atomic<int> cached[64];
    int dev = ::strata::rt::current_device();
    if (dev < 0 || dev >= 64) return true;
    const int c = cached[dev].load(std::memory_order_relaxed);
    if (c != 0) return c == 2;
    const char* e = std::getenv("STRATA_HIP_PROMPT_F16");
    ::strata::rt::DeviceProps p{};
    if (::strata::rt::get_device_properties(&p, dev) != ::strata::rt::Ok) {
        p.arch[0] = 0;
        p.integrated = 0;
    }
#if defined(_WIN32)
    constexpr bool kWin = true;
#else
    constexpr bool kWin = false;
#endif
    const bool on = strata::core::prompt_f16_resolve(e, p.arch, p.integrated != 0, kWin);
    cached[dev].store(on ? 2 : 1, std::memory_order_relaxed);
    return on;
}


/* 三个内核的 ACE 打包参数（字段布局必须与 ace_kernels.c 的
 * strata_ace_gr_silu4_t / strata_ace_gr_mix_t / strata_ace_gr_wnr_t 一致）。 */
struct AceGrSilu4Args {
    const float* lo;
    unsigned int* lo16;
    long long n4;
    int act_f16;
};

struct AceGrMixArgs {
    const float* R;
    const float* rs;
    const float* w;
    const float* g;
    float* mixed;
    unsigned short* mixed16;
    long long Tn;
    unsigned short* mixed_h;
    unsigned short* mixed16_lo;
    int act_f16;
};

struct AceGrWnrArgs {
    float* R;
    const float* bo;
    const float* inj;
    long long inj_ld;
    const float* w;
    float eps;
    float* rs_out;
    unsigned short* xn16;
    unsigned short* xn16_lo;
    long long ldx;
    int f16img;
    int act_f16;
};

static_assert(sizeof(AceGrSilu4Args) <= sizeof(AceGrArgs), "gr_silu4 packed args fit scratch");

static_assert(sizeof(AceGrMixArgs) <= sizeof(AceGrArgs), "gr_mix_r packed args fit scratch");

static_assert(sizeof(AceGrWnrArgs) <= sizeof(AceGrArgs), "gr_write_norm_rs packed args fit scratch");


void adapt_gr_silu4(void** args, void* scratch) {
    AceGrSilu4Args* d = (AceGrSilu4Args*)scratch;
    d->lo = *(const float* const*)args[0];
    d->lo16 = *(unsigned int* const*)args[1];
    d->n4 = *(const long long*)args[2];
    d->act_f16 = ace_prefill_f16_active() ? 1 : 0;
    args[0] = scratch;
}


void adapt_gr_mix_r(void** args, void* scratch) {
    AceGrMixArgs* d = (AceGrMixArgs*)scratch;
    d->R = *(const float* const*)args[0];
    d->rs = *(const float* const*)args[1];
    d->w = *(const float* const*)args[2];
    d->g = *(const float* const*)args[3];
    d->mixed = *(float* const*)args[4];
    d->mixed16 = *(unsigned short* const*)args[5];
    d->Tn = *(const long long*)args[6];
    d->mixed_h = *(unsigned short* const*)args[7];
    d->mixed16_lo = *(unsigned short* const*)args[8];
    d->act_f16 = ace_prefill_f16_active() ? 1 : 0;
    args[0] = scratch;
}


void adapt_gr_write_norm_rs(void** args, void* scratch) {
    AceGrWnrArgs* d = (AceGrWnrArgs*)scratch;
    d->R = *(float* const*)args[0];
    d->bo = *(const float* const*)args[1];
    d->inj = *(const float* const*)args[2];
    d->inj_ld = *(const long long*)args[3];
    d->w = *(const float* const*)args[4];
    d->eps = *(const float*)args[5];
    d->rs_out = *(float* const*)args[6];
    d->xn16 = *(unsigned short* const*)args[7];
    d->xn16_lo = *(unsigned short* const*)args[8];
    d->ldx = *(const long long*)args[9];
    d->f16img = *(const int*)args[10];
    d->act_f16 = ace_prefill_f16_active() ? 1 : 0;
    args[0] = scratch;
}


/* gr_silu4_kernel(lo, lo16, n4)：blocks_for(n4)、256；几何 HC=4。 */
int gr_silu4_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1 || shared_mem != 0) return 0;
    if (strata::core::kCompiledGeometry.hc != 4) return 0;
    const long long n4 = *(const long long*)args[2];
    if (n4 < 1) return 0;
    if (grid[0] != ace_blocks_for(n4)) return 0;
    return 1;
}


/* gr_mix_r_kernel(R, rs, w, g, mixed, mixed16, T, mixed_h, mixed16_lo)：
 * blocks_for(T*N)、256；几何 N=2048、HC=4。 */
int gr_mix_r_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1 || shared_mem != 0) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_embd != 2048 || g.hc != 4) return 0;
    const long long T = *(const long long*)args[6];
    if (T < 1) return 0;
    if (grid[0] != ace_blocks_for(T * 2048)) return 0;
    return 1;
}


/* gr_write_norm_rs_kernel(R, bo, inj, inj_ld, w, eps, rs_out, xn16, xn16_lo,
 *                         ldx, f16img)：grid=(T*HC)、256；几何 N=2048、HC=4。 */
int gr_write_norm_rs_filter(const void*, const size_t grid[3], const size_t block[3],
                            void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[4] || !args[6] || !args[7]) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1 || shared_mem != 0) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.n_embd != 2048 || g.hc != 4) return 0;
    if (grid[0] < 4 || (grid[0] % 4) != 0) return 0;
    const long long inj_ld = *(const long long*)args[3];
    const long long ldx = *(const long long*)args[9];
    if (inj_ld < 1 || ldx < 1) return 0;
    return 1;
}


/* 9k：prefill 超连接写/广播/行归约、to_bf16、QSA tail、i8 量化/分块、dflash2 walk */
int gr_broadcast_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    if (strata::core::kCompiledGeometry.n_embd != 2048 || strata::core::kCompiledGeometry.hc != 4) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const long long T = *(const long long*)args[2];
    if (T <= 0) return 0;
    return grid[0] == (size_t)((T * 8192 + 255) / 256) ? 1 : 0;
}


int gr_write_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[1] || !args[2]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[2]) return 0;
    if (strata::core::kCompiledGeometry.n_embd != 2048 || strata::core::kCompiledGeometry.hc != 4) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const long long inj_ld = *(const long long*)args[3];
    const long long T = *(const long long*)args[4];
    if (T <= 0 || inj_ld <= 0) return 0;
    return grid[0] == (size_t)((T * 8192 + 255) / 256) ? 1 : 0;
}


int gr_norm_rs_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    for (int i = 0; i < 2; ++i)
        if (!args[i] || !*(void* const*)args[i]) return 0;
    for (int i = 0; i < 2; ++i)
        if (!args[3 + i] || !*(void* const*)args[3 + i]) return 0;
    if (strata::core::kCompiledGeometry.n_embd != 2048 || strata::core::kCompiledGeometry.hc != 4) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    if (grid[0] < 4 || (grid[0] % 4) != 0 || grid[1] != 1 || grid[2] != 1) return 0;
    const long long ldx = *(const long long*)args[6];
    return ldx >= 2048 ? 1 : 0;
}

    static const int gr_args[1] = {(int)sizeof(AceGrArgs)};

    /* 第四批：GR postops（down_silu / pre_gated / post_multi） */
    static const int gr_down_silu_args[3] = {0, (int)sizeof(int), (int)sizeof(float)};

    static const int gr_pre_gated_args[6] = {0, 0, 0, (int)sizeof(int), (int)sizeof(int), (int)sizeof(float)};

    static const int gr_post_multi_args[10] = {0, 0, 0, 0, (int)sizeof(int), (int)sizeof(int),
                                               (int)sizeof(float), 8, 8, 8};

    static const int wnorm1024_args[5] = {0, 0, 0, (int)sizeof(int), (int)sizeof(float)};

    /* 9k：prefill 超连接写/广播/行归约、to_bf16、QSA tail、i8 量化/分块、dflash2 walk */
    static const int gr_broadcast_args[3] = {0, 0, (int)sizeof(long long)};

    static const int gr_write_args[5] = {0, 0, 0, (int)sizeof(long long), (int)sizeof(long long)};

    static const int gr_norm_rs_args[8] = {0, 0, (int)sizeof(float), 0, 0, 0,
                                           (int)sizeof(long long), (int)sizeof(int)};

    /* 9f：prefill 超连接族（经适配器打包为单个按值结构参数） */
    static const int gr_silu4_args[1] = {(int)sizeof(AceGrSilu4Args)};

    static const int gr_mix_r_args[1] = {(int)sizeof(AceGrMixArgs)};

    static const int gr_write_norm_rs_args[1] = {(int)sizeof(AceGrWnrArgs)};

static const AceKernelDesc kDescs[] = {
    { strata_ace_get_gr_norm_split_fast, ACE_DTYPE_FLOAT32, gr_args, 1, adapt_gr, gr_norm_filter, false },
    { strata_ace_get_gr_norm_fast, ACE_DTYPE_FLOAT32, gr_args, 1, adapt_gr, gr_norm_fast_filter, false },
    { strata_ace_get_gr_down_multi, ACE_DTYPE_FLOAT32, gr_args, 1, adapt_gr, gr_down_multi_filter, true },
    { strata_ace_get_gr_down_staged, ACE_DTYPE_FLOAT32, gr_args, 1, adapt_gr_staged<1, true>, gr_down_staged_filter<1, true>, true },
    { strata_ace_get_gr_down_staged, ACE_DTYPE_FLOAT32, gr_args, 1, adapt_gr_staged<2, true>, gr_down_staged_filter<2, true>, true },
    { strata_ace_get_gr_down_staged, ACE_DTYPE_FLOAT32, gr_args, 1, adapt_gr_staged<3, true>, gr_down_staged_filter<3, true>, true },
    { strata_ace_get_gr_down_staged, ACE_DTYPE_FLOAT32, gr_args, 1, adapt_gr_staged<4, true>, gr_down_staged_filter<4, true>, true },
    { strata_ace_get_gr_down_staged, ACE_DTYPE_FLOAT32, gr_args, 1, adapt_gr_staged<5, true>, gr_down_staged_filter<5, true>, true },
    { strata_ace_get_gr_down_staged, ACE_DTYPE_FLOAT32, gr_args, 1, adapt_gr_staged<6, true>, gr_down_staged_filter<6, true>, true },
    { strata_ace_get_gr_down_staged, ACE_DTYPE_FLOAT32, gr_args, 1, adapt_gr_staged<4, false>, gr_down_staged_filter<4, false>, true },
    { strata_ace_get_gr_down_staged, ACE_DTYPE_FLOAT32, gr_args, 1, adapt_gr_staged<8, false>, gr_down_staged_filter<8, false>, true },
    { strata_ace_get_gr_down_split, ACE_DTYPE_FLOAT32, gr_args, 1, adapt_gr, gr_down_split_filter, true },
    { strata_ace_get_gr_down_split, ACE_DTYPE_FLOAT32, gr_args, 1, adapt_gr, gr_down_split_filter, true },
    { strata_ace_get_gr_down_split, ACE_DTYPE_FLOAT32, gr_args, 1, adapt_gr, gr_down_split_filter, true },
    { strata_ace_get_gr_down_split, ACE_DTYPE_FLOAT32, gr_args, 1, adapt_gr, gr_down_split_filter, true },
    { strata_ace_get_gr_down_single, ACE_DTYPE_FLOAT32, gr_args, 1, adapt_gr_single, gr_down_single_filter, false },
    { strata_ace_get_gr_up_single, ACE_DTYPE_FLOAT32, gr_args, 1, adapt_gr_single, gr_up_single_filter, false },
    { strata_ace_get_gr_up_fast, ACE_DTYPE_FLOAT32, gr_args, 1, adapt_gr, gr_up_filter, false },
    { strata_ace_get_gr_down_finish, ACE_DTYPE_FLOAT32, gr_args, 1, adapt_gr, gr_down_finish_filter, false },
    { strata_ace_get_gr_down_silu, ACE_DTYPE_FLOAT32, gr_down_silu_args, 3, nullptr, nullptr, false },
    { strata_ace_get_gr_pre_gated_fused, ACE_DTYPE_FLOAT32, gr_pre_gated_args, 6, nullptr, nullptr, false },
    { strata_ace_get_gr_pre_gated_plain, ACE_DTYPE_FLOAT32, gr_pre_gated_args, 6, nullptr, nullptr, false },
    { strata_ace_get_gr_post_multi, ACE_DTYPE_FLOAT32, gr_post_multi_args, 10, nullptr, nullptr, false },
    { strata_ace_get_gr_rms_norm_w1024, ACE_DTYPE_FLOAT32, wnorm1024_args, 5, nullptr, gr_rms_norm_w1024_filter, false },
    { strata_ace_get_gr_silu4, ACE_DTYPE_FLOAT32, gr_silu4_args, 1, adapt_gr_silu4, gr_silu4_filter, false },
    { strata_ace_get_gr_mix_r, ACE_DTYPE_FLOAT32, gr_mix_r_args, 1, adapt_gr_mix_r, gr_mix_r_filter, false },
    { strata_ace_get_gr_write_norm_rs, ACE_DTYPE_FLOAT32, gr_write_norm_rs_args, 1, adapt_gr_write_norm_rs, gr_write_norm_rs_filter, false },
    { strata_ace_get_gr_broadcast, ACE_DTYPE_FLOAT32, gr_broadcast_args, 3, nullptr, gr_broadcast_filter, false },
    { strata_ace_get_gr_write, ACE_DTYPE_FLOAT32, gr_write_args, 5, nullptr, gr_write_filter, false },
    { strata_ace_get_gr_norm_rs, ACE_DTYPE_FLOAT32, gr_norm_rs_args, 8, nullptr, gr_norm_rs_filter, false },
};

static const DescKey kKeys[] = {
    { "gr_norm_split_fast_kernel", "", 0 },
    { "gr_norm_fast_kernel", "", 1 },
    { "gr_down_multi_kernel", "2048,8,0", 2 },
    { "gr_down_staged_kernel", "1,1", 3 },
    { "gr_down_staged_kernel", "2,1", 4 },
    { "gr_down_staged_kernel", "3,1", 5 },
    { "gr_down_staged_kernel", "4,1", 6 },
    { "gr_down_staged_kernel", "5,1", 7 },
    { "gr_down_staged_kernel", "6,1", 8 },
    { "gr_down_staged_kernel", "4,0", 9 },
    { "gr_down_staged_kernel", "8,0", 10 },
    { "gr_down_split_kernel", "9,1", 11 },
    { "gr_down_split_kernel", "9,0", 12 },
    { "gr_down_split_kernel", "8,1", 13 },
    { "gr_down_split_kernel", "8,0", 14 },
    { "gr_down_kernel", "0", 15 },
    { "gr_up_kernel", "0", 16 },
    { "gr_up_fast_kernel", "", 17 },
    { "gr_down_finish_kernel", "", 18 },
    { "down_silu", "", 19 },
    { "pre_gated", "1", 20 },
    { "pre_gated", "0", 21 },
    { "post_multi", "", 22 },
    { "weighted_rms_norm", "1024", 23 },
    { "gr_silu4_kernel", "", 24 },
    { "gr_mix_r_kernel", "", 25 },
    { "gr_write_norm_rs_kernel", "", 26 },
    { "gr_broadcast_kernel", "", 27 },
    { "gr_write_kernel", "", 28 },
    { "gr_norm_rs_kernel", "", 29 },
};

}  // namespace

extern "C" const void* strata_ace_module_lookup_hyper_connection(const char* base, const char* tkey) {
    static strata_ace_kernel_table_t table = {
        kDescs, (int)(sizeof(kDescs) / sizeof(kDescs[0])),
        kKeys, (int)(sizeof(kKeys) / sizeof(kKeys[0])),
        "hyper_connection",
    };
    static std::once_flag once;
    return strata_ace_table_lookup_lazy(&table, &once, base, tkey);
}

} } // namespace strata::ace
