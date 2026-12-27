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
ace_kernel_t strata_ace_get_gdn_step_norm_groups(void);
ace_kernel_t strata_ace_get_gdn_conv_l2(void);
ace_kernel_t strata_ace_get_gdn_ab(void);
ace_kernel_t strata_ace_get_gdn_gates4(void);
ace_kernel_t strata_ace_get_gdn_conv_pre(void);
ace_kernel_t strata_ace_get_gdn_l2_pre(void);
ace_kernel_t strata_ace_get_gdn_rec_quad_pp(void);
ace_kernel_t strata_ace_get_gdn_out_norm_loop(void);
ace_kernel_t strata_ace_get_prefill_gdn_conv_hist(void);
ace_kernel_t strata_ace_get_prefill_gdn_conv_l2(void);
ace_kernel_t strata_ace_get_gdn_conv_commit_layers(void);
ace_kernel_t strata_ace_get_gdn_step_commit_layers_hi(void);
}

namespace strata { namespace ace { namespace {



/* ============================================================================
 * 第六批：GDN groups 路径适配（原生 gdn_step_norm_multi_kernel<ALL_OUT,Q>
 * 16 参 -> 按值打包结构 strata_ace_gdn_t，与 ace_kernels.c 设备侧布局逐字段一致）。
 *
 * 模板常量（ALL_OUT/Q）不在运行期参数中，直通 16 参无法注入：4 个模板实例
 * 各绑一个薄适配器写入常量（tt=窗口 / ff=commit / ttq=窗口+q8 / fq=commit+q8），
 * 内核体共享一份（运行期 all_out/qout 分支，数值与模板版等价）。
 * groups 形态（grp.n>0，生产 STRATA_BATCH_GDN_GROUPS=1 默认路径）与非 groups
 * 形态（grp.n=0，单槽窗口/commit）共用同一组条目；grp 数组按 [8] 展平
 * （kGdnGroupsMax=8 构建），filter 拒绝 grp.n>8 的启动。
 * ============================================================================ */
struct AceGdnStepArgs {
    float* state;
    const float* hbuf;
    int C;
    const float* gate;
    const float* beta;
    const float* z;
    const float* gamma;
    float eps;
    float* y;
    int h_k;
    int h_v;
    int ntok;
    const int* n_keep;
    int t_out_begin;
    void* xq;
    int all_out;
    int qout;
    int grp_n;
    float* grp_state[8];
    const int* grp_keep[8];
    int grp_first[8];
    int grp_ntok[8];
};


void adapt_gdn_core(void** args, void* scratch, int all_out, int qout) {
    AceGdnStepArgs* d = (AceGdnStepArgs*)scratch;
    d->state = *(float**)args[0];
    d->hbuf = *(const float**)args[1];
    d->C = *(const int*)args[2];
    d->gate = *(const float**)args[3];
    d->beta = *(const float**)args[4];
    d->z = *(const float**)args[5];
    d->gamma = *(const float**)args[6];
    d->eps = *(const float*)args[7];
    d->y = *(float**)args[8];
    d->h_k = *(const int*)args[9];
    d->h_v = *(const int*)args[10];
    d->ntok = *(const int*)args[11];
    d->n_keep = *(const int* const*)args[12];
    d->t_out_begin = *(const int*)args[13];
    d->xq = *(void* const*)args[14];
    const strata::kernels::GdnGroups* grp = (const strata::kernels::GdnGroups*)args[15];
    d->grp_n = grp->n;
    for (int i = 0; i < 8; ++i) {
        d->grp_state[i] = grp->state[i];
        d->grp_keep[i] = grp->keep[i];
        d->grp_first[i] = grp->first[i];
        d->grp_ntok[i] = grp->ntok[i];
    }
    d->all_out = all_out;
    d->qout = qout;
    args[0] = scratch;   /* 仅覆盖 args[0]，wrapper 返回后由 __wrap 恢复 */
}

/* 4 个模板实例的薄适配器：写入各自的模板常量 */
void adapt_gdn_tt(void** args, void* scratch)  { adapt_gdn_core(args, scratch, 1, 0); }
  /* <true,false>  窗口 */
void adapt_gdn_ff(void** args, void* scratch)  { adapt_gdn_core(args, scratch, 0, 0); }
  /* <false,false> commit */
void adapt_gdn_ttq(void** args, void* scratch) { adapt_gdn_core(args, scratch, 1, 1); }
  /* <true,true>   窗口+q8 */
void adapt_gdn_fq(void** args, void* scratch)  { adapt_gdn_core(args, scratch, 0, 1); }
  /* <false,true>  commit+q8 */

/* GDN groups 路径兼容性判定：block=(128,4,1)、shared=0、grid=(h_v, grp.n 或 1)；
 * C/h_k/h_v 几何校验；STRATA_GDN_STATE_ROUND 启用（FP16/BF16 舍入写回的质量探针）
 * 必须回退原生——ACE 写回恒为 FP32。非 groups 形态要求 state 非空（内核无条件
 * 读 state）；groups 形态每组 state 非空、ntok 1..8。xq 形状由符号的 Q 常量决定：
 * 分发点保证 Q=false 符号不带 xq、Q=true 符号必带（verify_kernels.cu:2868-2878、
 * 2548-2578），内核 qout=0 时不读 xq，无需额外校验。 */
int gdn_groups_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 128 || block[1] != 4 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[2] != 1) return 0;
    if (const char* rd = std::getenv("STRATA_GDN_STATE_ROUND")) {
        const char c = rd[0];
        if (c == '1' || c == 'f' || c == 'F' || c == '2' || c == 'b' || c == 'B') return 0;
    }
    const int C = *(const int*)args[2];
    const int h_k = *(const int*)args[9];
    const int h_v = *(const int*)args[10];
    const int t_out_begin = *(const int*)args[13];
    if (h_k <= 0 || h_v <= 0 || (h_v % h_k)) return 0;
    if (C != 2 * 128 * h_k + 128 * h_v) return 0;
    if (t_out_begin < 0) return 0;
    if (grid[0] != (size_t)h_v) return 0;
    const strata::kernels::GdnGroups* grp = (const strata::kernels::GdnGroups*)args[15];
    if (grp->n == 0) {
        /* 非 groups 单槽形态：state 必须非空 */
        if (grid[1] != 1 || !*(const void* const*)args[0]) return 0;
        const int n_tok = *(const int*)args[11];
        return (n_tok >= 1 && n_tok <= strata::kernels::kVerifyLongT) ? 1 : 0;
    }
    /* groups 形态 */
    if (grp->n > 8 || grid[1] != (size_t)grp->n) return 0;
    for (int i = 0; i < grp->n; ++i) {
        if (!grp->state[i]) return 0;
        if (grp->ntok[i] < 1 || grp->ntok[i] > strata::kernels::kVerifyLongT) return 0;
    }
    return 1;
}


/* ============================================================================
 * 第七批：GDN conv_l2 族适配（gdn_conv_l2_multi_kernel 9 参直通 /
 * gdn_conv_l2_groups_kernel 按值 GdnConvGroups 8 参 -> 打包结构
 * strata_ace_conv_t，与 ace_kernels.c 设备侧布局逐字段一致）。
 * 两形态共享同一 ACE 内核（运行期 grp_n 分支），故复用同一打包结构：
 * multi 形态 grp_n=0（hist/t_begin 生效），groups 形态 grp_n=grp.n
 * （t_begin 固定 0，hist=grp_conv[g]）。kGdnGroupsMax=8 构建，filter
 * 拒绝 n>8 的启动。
 * ============================================================================ */
struct AceConvArgs {
    float* hist;
    const float* qkv;
    const float* w;
    float* h;
    int C;
    int qk_heads;
    float eps;
    int t_begin;
    int commit;
    int grp_n;
    float* grp_conv[8];
    int grp_first[8];
    int grp_ntok[8];
};


void adapt_conv_multi(void** args, void* scratch) {
    AceConvArgs* d = (AceConvArgs*)scratch;
    d->hist = *(float**)args[0];
    d->qkv = *(const float**)args[1];
    d->w = *(const float**)args[2];
    d->h = *(float**)args[3];
    d->C = *(const int*)args[4];
    d->qk_heads = *(const int*)args[5];
    d->eps = *(const float*)args[6];
    d->t_begin = *(const int*)args[7];
    d->commit = *(const bool*)args[8];
    d->grp_n = 0;
    args[0] = scratch;   /* 仅覆盖 args[0]，wrapper 返回后由 __wrap 恢复 */
}


void adapt_conv_groups(void** args, void* scratch) {
    /* 按值 GdnConvGroups 在 args[0]（ABI 指针），先展平再覆盖 */
    const strata::kernels::GdnConvGroups* grp = (const strata::kernels::GdnConvGroups*)args[0];
    AceConvArgs* d = (AceConvArgs*)scratch;
    d->hist = nullptr;
    d->qkv = *(const float**)args[1];
    d->w = *(const float**)args[2];
    d->h = *(float**)args[3];
    d->C = *(const int*)args[4];
    d->qk_heads = *(const int*)args[5];
    d->eps = *(const float*)args[6];
    d->commit = *(const bool*)args[7];
    d->t_begin = 0;
    d->grp_n = grp->n;
    for (int i = 0; i < 8; ++i) {
        d->grp_conv[i] = grp->conv[i];
        d->grp_first[i] = grp->first[i];
        d->grp_ntok[i] = grp->ntok[i];
    }
    args[0] = scratch;
}


/* conv_l2 形态兼容性判定（镜像原生启动器校验，verify_kernels.cu:2261-2291）：
 * block=(128,1,1)、shared=0。multi：grid=(C/128, n_tok, 1)，n_tok 1..8，
 * commit 时 n_tok==1 且 t_begin==0。groups：grid=(C/128, n, max_tok)，
 * n 1..8、grid[2]==max(ntok[i])、每组 conv 非空 / first>=0 / ntok 1..8 /
 * first+ntok<=kVerifyMaxT、commit 时每组 ntok==1。kGdnGroupsMax 大于 8 的
 * 构建（ACE 打包数组 [8]）由 n>8 分支回退原生。 */
int conv_multi_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[2] != 1) return 0;
    if (!*(const void* const*)args[0] || !*(const void* const*)args[1] ||
        !*(const void* const*)args[2] || !*(const void* const*)args[3]) return 0;
    const int C = *(const int*)args[4];
    const int t_begin = *(const int*)args[7];
    const bool commit = *(const bool*)args[8];
    if (C % 128 != 0 || grid[0] != (size_t)(C / 128)) return 0;
    const size_t n_tok = grid[1];
    if (n_tok < 1 || n_tok > 8) return 0;
    if (commit && (n_tok != 1 || t_begin != 0)) return 0;
    return 1;
}


int conv_groups_filter(const void*, const size_t grid[3], const size_t block[3],
                       void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    const strata::kernels::GdnConvGroups* grp = (const strata::kernels::GdnConvGroups*)args[0];
    if (!grp || grp->n < 1 || grp->n > 8 || grid[1] != (size_t)grp->n) return 0;
    if (!*(const void* const*)args[1] || !*(const void* const*)args[2] ||
        !*(const void* const*)args[3]) return 0;
    const int C = *(const int*)args[4];
    const bool commit = *(const bool*)args[7];
    if (C % 128 != 0 || grid[0] != (size_t)(C / 128)) return 0;
    int max_tok = 0;
    for (int i = 0; i < grp->n; ++i) {
        if (!grp->conv[i] || grp->first[i] < 0 || grp->ntok[i] < 1 || grp->ntok[i] > 8) return 0;
        if (grp->first[i] + grp->ntok[i] > strata::kernels::kVerifyMaxT) return 0;
        if (commit && grp->ntok[i] != 1) return 0;
        if (grp->ntok[i] > max_tok) max_tok = grp->ntok[i];
    }
    if (grid[2] != (size_t)max_tok) return 0;
    return 1;
}


/* ============================================================================
 * 第八批：GDN ab 投影 + prefill GDN 小内核族适配（Qwen4 实测启动清单收敛：
 * 只迁 Qwen4 实际启动的内核）。
 *
 * gdn_ab_multi_kernel<NARROW,true> 11 参直通，模板常量 NARROW 由两个薄适配器
 * 写入 max_t（与第六批 step_norm 模板常量注入同范式）；原生三条读取路径按位
 * 一致，ACE 内核仅通用循环路径（见 ace_kernels.c ace_gdn_ab 注释）。
 * prefill 三内核（gates4/conv/l2）编译期几何烘入 q4_lite（S=128、HK=16、
 * HV=32、C=2*128*16+128*32=8192，geometry_checks static_assert 强制），filter 校验
 * kCompiledGeometry 一致，不一致回退原生（broadcast 先例）。
 * ============================================================================ */
struct AceAbArgs {
    const float* x;
    const unsigned short* wa;
    const unsigned short* wb;
    const float* dt;
    const float* ssm_a;
    float* gate;
    float* beta;
    int n;
    int h_v;
    int t_n;
    int fast;
    int max_t;
};


void adapt_ab_core(void** args, void* scratch, int max_t) {
    AceAbArgs* d = (AceAbArgs*)scratch;
    d->x = *(const float* const*)args[0];
    d->wa = *(const unsigned short* const*)args[1];
    d->wb = *(const unsigned short* const*)args[2];
    d->dt = *(const float* const*)args[3];
    d->ssm_a = *(const float* const*)args[4];
    d->gate = *(float* const*)args[5];
    d->beta = *(float* const*)args[6];
    d->n = *(const int*)args[7];
    d->h_v = *(const int*)args[8];
    d->t_n = *(const int*)args[9];
    d->fast = *(const int*)args[10];
    d->max_t = max_t;
    args[0] = scratch;   /* 仅覆盖 args[0]，wrapper 返回后由 __wrap 恢复 */
}

void adapt_ab_n1(void** args, void* scratch) { adapt_ab_core(args, scratch, 1); }
  /* <1,true>  */
void adapt_ab_n2(void** args, void* scratch) { adapt_ab_core(args, scratch, 2); }
  /* <2,true>  */
void adapt_ab_n3(void** args, void* scratch) { adapt_ab_core(args, scratch, 3); }

void adapt_ab_n4(void** args, void* scratch) { adapt_ab_core(args, scratch, 4); }

void adapt_ab_n5(void** args, void* scratch) { adapt_ab_core(args, scratch, 5); }

void adapt_ab_n6(void** args, void* scratch) { adapt_ab_core(args, scratch, 6); }

void adapt_ab_n8(void** args, void* scratch) { adapt_ab_core(args, scratch, 8); }
  /* <8,false>：MAX_T=8，循环 t < min(T,8) */

/* ab filter（两个 NARROW 实例各一）：block=(64,1,1)、grid=((2*h_v+1)/2,1,1)、
 * n % 8 == 0（通用循环 n/8 语义；Qwen4 n=2048）、T == NARROW（原生 switch
 * 分发保证 case N 启动 <N,true> 符号，此处双重校验）。 */
int ab_n1_filter(const void*, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 64 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    for (int i = 0; i < 7; ++i)
        if (!*(const void* const*)args[i]) return 0;
    const int n = *(const int*)args[7];
    const int h_v = *(const int*)args[8];
    const int t_n = *(const int*)args[9];
    if (n <= 0 || (n % 8) != 0 || h_v < 1) return 0;
    if (grid[0] != (size_t)((2 * h_v + 1) / 2)) return 0;
    return t_n == 1 ? 1 : 0;
}

int ab_n2_filter(const void*, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 64 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    for (int i = 0; i < 7; ++i)
        if (!*(const void* const*)args[i]) return 0;
    const int n = *(const int*)args[7];
    const int h_v = *(const int*)args[8];
    const int t_n = *(const int*)args[9];
    if (n <= 0 || (n % 8) != 0 || h_v < 1) return 0;
    if (grid[0] != (size_t)((2 * h_v + 1) / 2)) return 0;
    return t_n == 2 ? 1 : 0;
}

/* 9o：<kVerifyNarrowT=8,false> 为 switch default（n_tok >= 7）启动；ACE 内核以
 * nt = min(t_n, max_t=8) 精确复现原生 if (!EXACT_T && t >= T) break。 */
int ab_n8_filter(const void*, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 64 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    for (int i = 0; i < 7; ++i)
        if (!*(const void* const*)args[i]) return 0;
    const int n = *(const int*)args[7];
    const int h_v = *(const int*)args[8];
    const int t_n = *(const int*)args[9];
    if (n <= 0 || (n % 8) != 0 || h_v < 1 || t_n < 7) return 0;
    if (grid[0] != (size_t)((2 * h_v + 1) / 2)) return 0;
    return 1;
}

int ab_n_filter_n(const void* f, const size_t grid[3], const size_t block[3],
                  void** args, size_t shared_mem, void* s, int want) {
    if (!args) return 0;
    if (block[0] != 64 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    for (int i = 0; i < 7; ++i)
        if (!*(const void* const*)args[i]) return 0;
    const int n = *(const int*)args[7];
    const int h_v = *(const int*)args[8];
    const int t_n = *(const int*)args[9];
    (void)f; (void)s;
    if (n <= 0 || (n % 8) != 0 || h_v < 1) return 0;
    if (grid[0] != (size_t)((2 * h_v + 1) / 2)) return 0;
    return t_n == want ? 1 : 0;
}

int ab_n3_filter(const void* f, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void* s) { return ab_n_filter_n(f, grid, block, args, shared_mem, s, 3); }

int ab_n4_filter(const void* f, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void* s) { return ab_n_filter_n(f, grid, block, args, shared_mem, s, 4); }

int ab_n5_filter(const void* f, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void* s) { return ab_n_filter_n(f, grid, block, args, shared_mem, s, 5); }

int ab_n6_filter(const void* f, const size_t grid[3], const size_t block[3],
                 void** args, size_t shared_mem, void* s) { return ab_n_filter_n(f, grid, block, args, shared_mem, s, 6); }


/* prefill gates4：block=(256,1,1)、HV=32 烘焙校验（ACE 内核烘入 HV4=8） */
int gdn_gates4_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    if (strata::core::kCompiledGeometry.ssm_v_heads != 32) return 0;
    for (int i = 0; i < 5; ++i)
        if (!*(const void* const*)args[i]) return 0;
    return 1;
}


/* prefill conv：C=8192 烘焙校验；grid=(C/128,1,1) */
int gdn_conv_pre_filter(const void*, const size_t grid[3], const size_t block[3],
                        void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    if (strata::core::kCompiledGeometry.ssm_conv_channels != 8192) return 0;
    if (grid[0] != 8192 / 128) return 0;
    for (int i = 0; i < 4; ++i)
        if (!*(const void* const*)args[i]) return 0;
    return 1;
}


/* prefill l2：C/S 烘焙校验；grid=(2*HK=32, T, 1) */
int gdn_l2_pre_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[2] != 1) return 0;
    if (strata::core::kCompiledGeometry.ssm_k_heads != 16) return 0;
    if (grid[0] != 32) return 0;
    if (!*(const void* const*)args[0]) return 0;
    return 1;
}


/* 8b：GDN prefill 递归（STRATA_GDN_HEAD=1 + STRATA_GDN_PP=1 + STRATA_GDN_NOY=1
 * 的 gfx906 默认生产路径）。几何烘入 q4_lite：S=128、HK=16、HV=32、C=8192、
 * HT=4、QCB=32、QTH=128、QRS=36、QPF=2；kCompiledGeometry 一致校验，
 * 不一致回退原生（与第八批 prefill 三内核同范式）。 */
int gdn_rec_pp_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.ssm_state_size != 128 || g.ssm_k_heads != 16 || g.ssm_v_heads != 32) return 0;
    if (g.ssm_conv_channels != 2 * 128 * 16 + 128 * 32) return 0;
    /* grid = HV * (S/QCB) = 32 * 4 = 128 */
    if (grid[0] != 128) return 0;
    for (int i = 0; i < 5; ++i)
        if (!*(const void* const*)args[i]) return 0;
    const long long T = *(const long long*)args[5];
    return T >= 1;
}


/* gdn_out_norm_loop<false>：grid = min(T*HV, 4096)、block = S=128；
 * rows = T*HV、ld16 = HV*S（gdn_recurrence_impl 里 ld16<=0 时默认 HV*S）。
 * ACE 内核烘入 S=128、HV=32（row/HV 与 row%HV 的 head 分解）。 */
int gdn_out_norm_loop_filter(const void*, const size_t grid[3], const size_t block[3],
                             void** args, size_t shared_mem, void*) {
    if (!args) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    if (grid[1] != 1 || grid[2] != 1) return 0;
    const auto& g = strata::core::kCompiledGeometry;
    if (g.ssm_state_size != 128 || g.ssm_v_heads != 32) return 0;
    if (!*(const void* const*)args[0]) return 0;   /* z */
    if (!*(const void* const*)args[1]) return 0;   /* gamma */
    if (!*(const void* const*)args[3]) return 0;   /* y */
    if (!*(const void* const*)args[4]) return 0;   /* y16 */
    const long long rows = *(const long long*)args[5];
    const long long ld16 = *(const long long*)args[6];
    if (rows < 1) return 0;
    if (ld16 <= 0) return 0;
    if (grid[0] != (size_t)std::min<long long>(rows, 4096)) return 0;
    return 1;
}


struct AcePconvHistArgs {
    float* hist;
    const float* qkv;
    long long T;
    long long qkv_ld;
    int C;
};

struct AcePconvL2Args {
    const float* hist;
    const float* qkv;
    const float* w;
    float* h;
    long long T;
    float eps;
    int C;
    int HK;
};

void adapt_pconv_hist(void** args, void* scratch) {
    AcePconvHistArgs* d = (AcePconvHistArgs*)scratch;
    d->hist = *(float* const*)args[0];
    d->qkv = *(const float* const*)args[1];
    d->T = *(const long long*)args[2];
    d->qkv_ld = *(const long long*)args[3];
    d->C = strata::core::kCompiledGeometry.ssm_conv_channels;
    args[0] = scratch;
}

void adapt_pconv_l2(void** args, void* scratch) {
    AcePconvL2Args* d = (AcePconvL2Args*)scratch;
    d->hist = *(const float* const*)args[0];
    d->qkv = *(const float* const*)args[1];
    d->w = *(const float* const*)args[2];
    d->h = *(float* const*)args[3];
    d->T = *(const long long*)args[4];
    d->eps = *(const float*)args[5];
    d->C = strata::core::kCompiledGeometry.ssm_conv_channels;
    d->HK = strata::core::kCompiledGeometry.ssm_k_heads;
    args[0] = scratch;
}

int pconv_hist_filter(const void*, const size_t grid[3], const size_t block[3],
                      void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !*(void* const*)args[0] || !*(void* const*)args[1]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    const int C = strata::core::kCompiledGeometry.ssm_conv_channels;
    if (grid[0] != (size_t)((C + 127) / 128) || grid[1] != 1 || grid[2] != 1) return 0;
    const long long T = *(const long long*)args[2];
    const long long ld = *(const long long*)args[3];
    return (T >= 0 && ld > 0) ? 1 : 0;
}

int pconv_l2_filter(const void*, const size_t grid[3], const size_t block[3],
                    void** args, size_t shared_mem, void*) {
    if (!args || !args[0] || !args[1] || !args[2] || !args[3]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[1] || !*(void* const*)args[2] ||
        !*(void* const*)args[3]) return 0;
    if (block[0] != 128 || block[1] != 1 || block[2] != 1 || shared_mem != 0) return 0;
    const int C = strata::core::kCompiledGeometry.ssm_conv_channels;
    const long long T = *(const long long*)args[4];
    if (T <= 0) return 0;
    if (grid[0] != (size_t)((C + 127) / 128)) return 0;
    if (grid[1] != (size_t)((T + 63) / 64) || grid[2] != 1) return 0;
    return 1;
}


int gdn_conv_commit_layers_filter(const void*, const size_t grid[3], const size_t block[3],
                                  void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[2] || !args[5]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[2] || !*(void* const*)args[5]) return 0;
    const int C = *(const int*)args[4];
    if (C <= 0) return 0;
    if (block[0] != 256 || block[1] != 1 || block[2] != 1) return 0;
    return grid[0] == (size_t)((C + 255) / 256) && grid[2] == 1 ? 1 : 0;
}


int gdn_step_commit_layers_hi_filter(const void*, const size_t grid[3], const size_t block[3],
                                    void** args, size_t shared_mem, void*) {
    if (!args || shared_mem != 0) return 0;
    if (!args[0] || !args[2] || !args[3] || !args[5] || !args[6] || !args[9]) return 0;
    if (!*(void* const*)args[0] || !*(void* const*)args[2] || !*(void* const*)args[5] ||
        !*(void* const*)args[6] || !*(void* const*)args[9]) return 0;
    const int h_v = *(const int*)args[8];
    const int h_k = *(const int*)args[7];
    if (h_v <= 0 || h_k <= 0) return 0;
    if (block[0] != 32 || block[1] != 4 || block[2] != 1) return 0;
    if (grid[1] != 4) return 0;
    return 1;
}



    /* 第六批：GDN groups 路径 4 条目共用单参数（按值打包结构） */
    static const int gdn_step_args[1] = {(int)sizeof(AceGdnStepArgs)};

    /* 第七批：GDN conv_l2 族（multi 9 参 / groups 8 参经适配器打包为单个按值
     * AceConvArgs；ACE 内核签名为 void ace_gdn_conv_l2(strata_ace_conv_t a)，
     * 故网关侧 nargs=1、arg_sizes[0]=sizeof(AceConvArgs)）。 */
    static const int conv_args[1] = {(int)sizeof(AceConvArgs)};

    /* 第八批：GDN ab（按值打包）+ prefill 三内核（直通） */
    static const int ab_args[1] = {(int)sizeof(AceAbArgs)};

    static const int gates4_args[6] = {0, 0, 0, 0, 0, (int)sizeof(long long)};

    static const int conv_pre_args[5] = {0, 0, 0, 0, (int)sizeof(long long)};

    static const int l2_pre_args[2] = {0, (int)sizeof(float)};

    /* 8b：GDN prefill 递归两内核（rec_quad_pp 6 参 / out_norm_loop<false> 7 参直通） */
    static const int rec_pp_args[6] = {0, 0, 0, 0, 0, (int)sizeof(long long)};

    static const int out_norm_args[7] = {0, 0, (int)sizeof(float), 0, 0,
                                         (int)sizeof(long long), (int)sizeof(long long)};

    static const int pconv_hist_args[1] = {(int)sizeof(AcePconvHistArgs)};

    static const int pconv_l2_args[1] = {(int)sizeof(AcePconvL2Args)};

    static const int gdn_conv_commit_layers_args[6] = {0, (int)sizeof(long long), 0,
                                                       (int)sizeof(long long),
                                                       (int)sizeof(int), 0};

    static const int gdn_step_commit_layers_hi_args[11] = {0, (int)sizeof(long long), 0,
                                                          (int)sizeof(long long),
                                                          (int)sizeof(int), 0, 0,
                                                          (int)sizeof(long long),
                                                          (int)sizeof(int), (int)sizeof(int), 0};

static const AceKernelDesc kDescs[] = {
    { strata_ace_get_gdn_step_norm_groups, ACE_DTYPE_FLOAT32, gdn_step_args, 1, adapt_gdn_tt, gdn_groups_filter, false },
    { strata_ace_get_gdn_step_norm_groups, ACE_DTYPE_FLOAT32, gdn_step_args, 1, adapt_gdn_ff, gdn_groups_filter, false },
    { strata_ace_get_gdn_step_norm_groups, ACE_DTYPE_FLOAT32, gdn_step_args, 1, adapt_gdn_ttq, gdn_groups_filter, false },
    { strata_ace_get_gdn_step_norm_groups, ACE_DTYPE_FLOAT32, gdn_step_args, 1, adapt_gdn_fq, gdn_groups_filter, false },
    { strata_ace_get_gdn_conv_l2, ACE_DTYPE_FLOAT32, conv_args, 1, adapt_conv_multi, conv_multi_filter, false },
    { strata_ace_get_gdn_conv_l2, ACE_DTYPE_FLOAT32, conv_args, 1, adapt_conv_groups, conv_groups_filter, false },
    { strata_ace_get_gdn_ab, ACE_DTYPE_FLOAT32, ab_args, 1, adapt_ab_n1, ab_n1_filter, false },
    { strata_ace_get_gdn_ab, ACE_DTYPE_FLOAT32, ab_args, 1, adapt_ab_n2, ab_n2_filter, false },
    { strata_ace_get_gdn_ab, ACE_DTYPE_FLOAT32, ab_args, 1, adapt_ab_n3, ab_n3_filter, false },
    { strata_ace_get_gdn_ab, ACE_DTYPE_FLOAT32, ab_args, 1, adapt_ab_n4, ab_n4_filter, false },
    { strata_ace_get_gdn_ab, ACE_DTYPE_FLOAT32, ab_args, 1, adapt_ab_n5, ab_n5_filter, false },
    { strata_ace_get_gdn_ab, ACE_DTYPE_FLOAT32, ab_args, 1, adapt_ab_n6, ab_n6_filter, false },
    { strata_ace_get_gdn_ab, ACE_DTYPE_FLOAT32, ab_args, 1, adapt_ab_n8, ab_n8_filter, false },
    { strata_ace_get_gdn_gates4, ACE_DTYPE_FLOAT32, gates4_args, 6, nullptr, gdn_gates4_filter, false },
    { strata_ace_get_gdn_conv_pre, ACE_DTYPE_FLOAT32, conv_pre_args, 5, nullptr, gdn_conv_pre_filter, false },
    { strata_ace_get_gdn_l2_pre, ACE_DTYPE_FLOAT32, l2_pre_args, 2, nullptr, gdn_l2_pre_filter, false },
    { strata_ace_get_gdn_rec_quad_pp, ACE_DTYPE_FLOAT32, rec_pp_args, 6, nullptr, gdn_rec_pp_filter, false },
    { strata_ace_get_gdn_out_norm_loop, ACE_DTYPE_FLOAT32, out_norm_args, 7, nullptr, gdn_out_norm_loop_filter, false },
    { strata_ace_get_prefill_gdn_conv_hist, ACE_DTYPE_FLOAT32, pconv_hist_args, 1, adapt_pconv_hist, pconv_hist_filter, true },
    { strata_ace_get_prefill_gdn_conv_l2, ACE_DTYPE_FLOAT32, pconv_l2_args, 1, adapt_pconv_l2, pconv_l2_filter, true },
    { strata_ace_get_gdn_conv_commit_layers, ACE_DTYPE_FLOAT32, gdn_conv_commit_layers_args, 6, nullptr, gdn_conv_commit_layers_filter, false },
    { strata_ace_get_gdn_step_commit_layers_hi, ACE_DTYPE_FLOAT32, gdn_step_commit_layers_hi_args, 11, nullptr, gdn_step_commit_layers_hi_filter, false },
};

static const DescKey kKeys[] = {
    { "gdn_step_norm_multi_kernel", "1,0", 0 },
    { "gdn_step_norm_multi_kernel", "0,0", 1 },
    { "gdn_step_norm_multi_kernel", "1,1", 2 },
    { "gdn_step_norm_multi_kernel", "0,1", 3 },
    { "gdn_conv_l2_multi_kernel", "", 4 },
    { "gdn_conv_l2_groups_kernel", "", 5 },
    { "gdn_ab_multi_kernel", "1,1", 6 },
    { "gdn_ab_multi_kernel", "2,1", 7 },
    { "gdn_ab_multi_kernel", "3,1", 8 },
    { "gdn_ab_multi_kernel", "4,1", 9 },
    { "gdn_ab_multi_kernel", "5,1", 10 },
    { "gdn_ab_multi_kernel", "6,1", 11 },
    { "gdn_ab_multi_kernel", "8,0", 12 },
    { "gdn_gates4_kernel", "", 13 },
    { "gdn_conv_kernel", "", 14 },
    { "gdn_l2_kernel", "", 15 },
    { "gdn_rec_quad_pp_kernel", "", 16 },
    { "gdn_out_norm_loop_kernel", "0", 17 },
    { "gdn_conv_hist_kernel", "", 18 },
    { "gdn_conv_l2_kernel", "", 19 },
    { "gdn_conv_commit_layers_kernel", "", 20 },
    { "gdn_step_commit_layers_hi_kernel", "", 21 },
};

}  // namespace

extern "C" const void* strata_ace_module_lookup_gated_deltanet(const char* base, const char* tkey) {
    static strata_ace_kernel_table_t table = {
        kDescs, (int)(sizeof(kDescs) / sizeof(kDescs[0])),
        kKeys, (int)(sizeof(kKeys) / sizeof(kKeys[0])),
        "gated_deltanet",
    };
    static std::once_flag once;
    return strata_ace_table_lookup_lazy(&table, &once, base, tkey);
}

} } // namespace strata::ace
