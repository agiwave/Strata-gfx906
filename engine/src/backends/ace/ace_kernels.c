/* src/backends/ace/ace_kernels.c - Strata 推理算子在 AgierCompute (ACE) 上的可移植实现。
 *
 * 每个算子都是普通 ACE_KERNEL，只使用公开原语，面向 CUDA/HIP/OpenCL/Vulkan/CPU 统一编译。
 * 与 Strata 原生内核使用完全一致的权重/激活 ABI（GGUF 量化块、Q8_1 激活、GDN state 布局），
 * 因而可在 Strata 的流与设备指针上零拷贝直接执行，并在同一批数据上做数值与性能 A/B。
 */
#include "ace.h"
#include <math.h>   /* fmaf：strata_ace_fmadd_rn 宿主侧实现（GPU 侧经源码串注入） */

/* 设备侧公共 helper：未对齐 32 位读（GGUF Q8_0 块的 qs 在 half d 之后、仅 2 字节对齐）、
 * 与 Strata 原生内核位级一致的快速指数 / warp XOR 归约、sigmoid。
 * 以 ACE_DEVICE_LIB 注入所有内核；GPU 条件分支在注入源码内由后端编译器求值。 */
ACE_DEVICE_LIB(strata_ace_common,
    /* gr_* 融合超连接内核的按值参数结构（宿主侧由 ace_gateway 适配层逐字段填充；
     * 与原生 GrMulti 语义一致，但额外携带运行期几何 N/HC/LR 与切片和缓冲区，
     * 使同一份 ACE_KERNEL 适配不同编译期几何）。 */
    typedef struct {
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
        int exact_t;   /* 9s：gr_down_staged_kernel<MAX_T,true> 的 EXACT_T */
        int max_t;     /* 9s：staged 模板常量 MAX_T（k0 = BID_Y * max_t） */
    } strata_ace_gr_t;
    /* 9f：prefill 超连接族打包参数（宿主侧由 ace_gateway 适配层逐字段填充；
     * act_f16 对应原生设备全局 g_act_f16：0=act16 走 bf()，1=act16 走 hf_sat()）。 */
    typedef struct {
        const float* lo;
        unsigned int* lo16;
        long long n4;
        int act_f16;
    } strata_ace_gr_silu4_t;
    typedef struct {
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
    } strata_ace_gr_mix_t;
    typedef struct {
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
    } strata_ace_gr_wnr_t;
    /* 9i：RopeTab 镜像（native_rope.cu / prefill kernels.cu 按值参数） */
    typedef struct {
        const float* cos;
        const float* sin;
        int max_pos;
    } strata_ace_ropetab_t;

    /* QSA append_layers 打包参数 */
    typedef struct {
        const float* raw0;
        long long raw_stride;
        const int* pos_dev;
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
        const int* mtab;
        strata_ace_ropetab_t rt;
    } strata_ace_append_layers_args_t;

    /* QSA layers 镜像（native_qsa_indexer.hpp::QsaIndexerLayers） */
    typedef struct {
        const float* gamma[16];
        const float* tail_src[16];
        float* tail[16];
        float* dead[16];
        float* pooled[16];
        int* block_pos[16];
        const int* page_table[16];
        long long pooled_pages[16];
    } strata_ace_qsa_layers_t;
    /* 第六批：GDN groups 路径打包参数（宿主侧由 ace_gateway 适配层逐字段填充，
     * 与宿主 AceGdnStepArgs 布局逐字段一致）。原生 gdn_step_norm_multi_kernel
     * 的模板常量 ALL_OUT/Q 不在运行期参数里，由 all_out/qout 字段承载，
     * 4 个模板实例共享同一份内核体（运行期分支与模板版数值等价）。
     * grp_* 为 GdnGroups 展平（kGdnGroupsMax=8 构建；grp_n=0 为非 groups
     * 单槽形态）。xq 与原生 GdnQ81 同布局（36B/块：4B ds + 32B int8）。 */
    typedef struct {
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
        int ntok;                /* 原生 T（token 数）；T/T2 为 ACE #define 保留泛型宏，不可作标识符 */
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
    } strata_ace_gdn_t;
    /* GdnQ81 镜像：ds 与 half2 位级一致（低半 d、高半 sum），qs 为 32 个 int8 */
    typedef struct {
        unsigned int ds;
        signed char qs[32];
    } strata_ace_gdn_q81_t;
    /* 第七批：GDN conv_l2 族打包参数（multi 与 groups 共享同一内核体，
     * 由 grp_n 运行期分支选择形态；宿主侧由 ace_gateway 适配层逐字段填充）。
     * grp_n=0：multi 形态（hist/qkv/w/h/C/qk_heads/eps/t_begin/commit 生效，
     *          对应原生 gdn_conv_l2_multi_kernel）；
     * grp_n>0：groups 形态（grp_* 为 GdnConvGroups 展平，kGdnGroupsMax=8 构建，
     *          对应原生 gdn_conv_l2_groups_kernel，qkv/w/h/C/qk_heads/eps/commit 生效，
     *          hist=grp_conv[g]、t_begin 固定 0）。 */
    typedef struct {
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
    } strata_ace_conv_t;
    /* 第八批：GDN ab 投影打包参数（gdn_ab_multi_kernel<NARROW,true> 11 参直通，
     * 模板常量 NARROW 由 max_t 字段承载——2 个薄适配器按符号写入 1/2）。
     * 原生三条读取路径（Q4W n==2048 / BW-DENSE n==2560 / 通用循环）经源码
     * 注释保证按位一致（"same FMAs in the same order ... bitwise the loop
     * below"），ACE 侧仅实现通用循环路径即可对任意 fast/n 逐位一致。
     * t_n 为原生 T（EXACT_T=true 实例忽略之，仅 filter 校验用）。 */
    typedef struct {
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
    } strata_ace_ab_t;
    float strata_ace_u32_as_f32(unsigned int u) {
        union { unsigned int u; float f; } v;
        v.u = u;
        return v.f;
    }
    /* 24 位整数乘：原生 i8 专家内核用 __mul24（gfx906 v_mul_i32_i24）；
     * 调用方保证两个操作数在 signed 24 位内，此时与普通 int 乘法结果一致。 */
    int strata_ace_mul24(int a, int b) {
#if defined(__HIPCC__) || defined(__HIP__) || defined(__HIP_PLATFORM_AMD__) || defined(__CUDACC__)
        return __mul24(a, b);
#else
        return a * b;
#endif
    }
    /* prefill/kernels.cu 的 bf()（f32->bf16 RNE，NaN 保持 quiet）与 bf_lo /
     * bf_to_hf_conv：gr_silu4 / gr_mix_r / gr_write_norm_rs 的激活镜像逐位一致。 */
    unsigned short strata_ace_bf16_from_f32(float f) {
        union { float f; unsigned int u; } c;
        c.f = f;
        unsigned int u = c.u;
        if ((u & 0x7fffffffu) > 0x7f800000u) return (unsigned short)((u >> 16) | 64u);
        u += 0x7fffu + ((u >> 16) & 1u);
        return (unsigned short)(u >> 16);
    }
    unsigned short strata_ace_bf_lo(float f, unsigned short hi) {
        return strata_ace_bf16_from_f32(f - strata_ace_u32_as_f32((unsigned int)hi << 16));
    }
    unsigned short strata_ace_bf_to_hf_conv(unsigned short b) {
        float f = strata_ace_u32_as_f32((unsigned int)b << 16);
        union { float f; unsigned int u; } c;
        c.f = f;
        const int inf = ((c.u & 0x7fffffffu) == 0x7f800000u);
        if (f > 65504.0f && !inf) f = 65504.0f;
        else if (f < -65504.0f && !inf) f = -65504.0f;
        return k_f32_to_f16(f);
    }
    /* 8 个 bf16（打包在一个 uint4 的 4 个 u32）与 8 个 float 的 fma 链，
     * 顺序与原生 dot8u / unpack8 逐位一致。 */
    float strata_ace_dot8_u4(unsigned int a, unsigned int b, unsigned int c, unsigned int d,
                             const float* x) {
        /* 调用方保证 x 16 字节对齐：用两条 128-bit 读取取代 8 条标量 LDS/global 读 */
        float x0;
        float x1;
        float x2;
        float x3;
        float x4;
        float x5;
        float x6;
        float x7;
        k_vload4f_a(x, 0, x0, x1, x2, x3);
        k_vload4f_a(x, 1, x4, x5, x6, x7);
        float acc = 0.0f;
        acc = k_fma(strata_ace_u32_as_f32(a << 16), x0, acc);
        acc = k_fma(strata_ace_u32_as_f32(a & 0xffff0000u), x1, acc);
        acc = k_fma(strata_ace_u32_as_f32(b << 16), x2, acc);
        acc = k_fma(strata_ace_u32_as_f32(b & 0xffff0000u), x3, acc);
        acc = k_fma(strata_ace_u32_as_f32(c << 16), x4, acc);
        acc = k_fma(strata_ace_u32_as_f32(c & 0xffff0000u), x5, acc);
        acc = k_fma(strata_ace_u32_as_f32(d << 16), x6, acc);
        acc = k_fma(strata_ace_u32_as_f32(d & 0xffff0000u), x7, acc);
        return acc;
    }
    /* 转置共享布局的 8-FMA：8 个激活元素位于 x[0],x[64],...,x[448]，
     * 每个 lane 的 LDS 读跨连续 bank，消除 32-byte stride 的 bank conflict。
     * FMA 顺序与 dot8_u4 完全一致，因此结果逐位相等。 */
    float strata_ace_dot8_t_u4(unsigned int a, unsigned int b, unsigned int c, unsigned int d,
                               const float* x) {
        float acc = 0.0f;
        acc = k_fma(strata_ace_u32_as_f32(a << 16), x[0], acc);
        acc = k_fma(strata_ace_u32_as_f32(a & 0xffff0000u), x[64], acc);
        acc = k_fma(strata_ace_u32_as_f32(b << 16), x[128], acc);
        acc = k_fma(strata_ace_u32_as_f32(b & 0xffff0000u), x[192], acc);
        acc = k_fma(strata_ace_u32_as_f32(c << 16), x[256], acc);
        acc = k_fma(strata_ace_u32_as_f32(c & 0xffff0000u), x[320], acc);
        acc = k_fma(strata_ace_u32_as_f32(d << 16), x[384], acc);
        acc = k_fma(strata_ace_u32_as_f32(d & 0xffff0000u), x[448], acc);
        return acc;
    }
    /* 8-lane 子组 XOR 归约（4, 2, 1），与原生 xor8 一致 */
    float strata_ace_xor8(float v) {
        v += k_shuffle_xor_w(v, 4, 8);
        v += k_shuffle_xor_w(v, 2, 8);
        v += k_shuffle_xor_w(v, 1, 8);
        return v;
    }
    /* 与 Strata 原生 AMD 内核一致的 2 字节对齐 32 位读：AMD GCN 允许未对齐 dword
     * global load，单条 load_dword 取代 4 次字节拼装；其他后端保持逐字节安全读。 */
    unsigned int strata_ace_ld_u32(const unsigned char* p) {
#if defined(__HIPCC__) || defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
        /* 显式 global 地址空间：避免 flat_load 计入 lgkmcnt 后阻塞 LDS 预取 */
        typedef unsigned int strata_ace_u32a __attribute__((aligned(2)));
        typedef const __attribute__((address_space(1))) strata_ace_u32a* strata_ace_gp32a;
        return *reinterpret_cast<strata_ace_gp32a>((unsigned long long)(unsigned long)p);
#elif defined(__CUDACC__)
        unsigned int v;
        __builtin_memcpy(&v, p, 4);
        return v;
#else
        return (unsigned int)p[0] | ((unsigned int)p[1] << 8) |
               ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
#endif
    }
    void strata_ace_st_u32(unsigned char* p, unsigned int v) {
#if defined(__HIPCC__) || defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
        typedef unsigned int strata_ace_su32a __attribute__((aligned(2)));
        typedef __attribute__((address_space(1))) strata_ace_su32a* strata_ace_gp32w;
        *reinterpret_cast<strata_ace_gp32w>((unsigned long long)(unsigned long)p) = v;
#else
        p[0] = (unsigned char)(v & 0xffu);
        p[1] = (unsigned char)((v >> 8) & 0xffu);
        p[2] = (unsigned char)((v >> 16) & 0xffu);
        p[3] = (unsigned char)((v >> 24) & 0xffu);
#endif
    }
    unsigned long long strata_ace_ld_u64(const unsigned char* p) {
#if defined(__HIPCC__) || defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
        typedef unsigned long long strata_ace_u64a __attribute__((aligned(8)));
        typedef const __attribute__((address_space(1))) strata_ace_u64a* strata_ace_gp64a;
        return *reinterpret_cast<strata_ace_gp64a>((unsigned long long)(unsigned long)p);
#elif defined(__CUDACC__)
        unsigned long long v;
        __builtin_memcpy(&v, p, 8);
        return v;
#else
        return (unsigned long long)strata_ace_ld_u32(p) |
               ((unsigned long long)strata_ace_ld_u32(p + 4) << 32);
#endif
    }
    unsigned int strata_ace_f32_bits(float x) {
        union { float f; unsigned int u; } v;
        v.f = x;
        return v.u;
    }
    float strata_ace_exp_fast(float x) {
#if defined(__HIPCC__) || defined(__CUDACC__) || defined(__HIP_PLATFORM_AMD__)
        return __expf(x);
#else
        return kexp(x);
#endif
    }
    /* 32-lane 子组 XOR shuffle：使用 ACE 通用固定宽度 subgroup 原语，
     * 在 wave64（gfx906）上显式 32-lane 子组，与原生 WARP=32 归约语义一致；
     * 无需宿主侧 __HIPCC__ / __CUDACC__ 分支。 */
    float strata_ace_shfl_xor(float v, int m) {
        return k_shuffle_xor_w(v, m, 32);
    }
    float strata_ace_sigmoid(float x) {
        return 1.0f / (1.0f + strata_ace_exp_fast(-x));
    }
    float strata_ace_shfl_xor32(float v, int m) {
        return k_shuffle_xor_w(v, m, 32);
    }
    /* 32-lane 子组内按绝对 lane 广播（原生 __shfl_sync(mask, v, lane) 的等价物，
     * 8-lane 行组列归约用：src0 = lane & 7，组 j 的 lane 为 src0 + 8j）。
     * 与 k_shuffle_xor_w 不同：这里交换的是绝对 lane 号而非异或掩码。 */
    float strata_ace_shfl_lane32(float v, int lane) {
        return k_shuffle_w(v, lane, 32);
    }
    /* 与 Strata iq_kernels.cu / native_mmvq.cu 的 32-lane XOR 归约顺序位级一致 */
    float strata_ace_warp_sum_xor(float v) {
        return k_subgroup_reduce_sum(v, 32);
    }
    float strata_ace_warp_max_xor(float v) {
        return k_subgroup_reduce_max(v, 32);
    }
    float strata_ace_q8_1_finite(float v) {
        return (v > 65504.0f || v < -65504.0f) ? ((v < 0.0f) ? -65504.0f : 65504.0f) : v;
    }
    int strata_ace_q8_1_quant(float xi, float d, float amax) {
        if (amax == 0.0f) return 0;
        float q = roundf(xi / d);
        return (int)(q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
    }
    unsigned int strata_ace_q8_1_ds(float d, float sum) {
        return (unsigned int)k_f32_to_f16(strata_ace_q8_1_finite(d)) |
               ((unsigned int)k_f32_to_f16(strata_ace_q8_1_finite(sum)) << 16);
    }
    /* SwiGLU 与 native_swiglu_quantize_q8_1_kernel 的表达式一致：
     * __fmul_rn(__fdividef(g, __fadd_rn(1.0f, __expf(-g))), u)。
     * 原生在 GPU 上使用 __expf；ACE 的 HIP 后端已把 __fmul_rn/__fadd_rn
     * 包装为 contract(off) 的独立舍入（与 CUDA 语义一致）。 */
    float strata_ace_swiglu_q8_1(float g, float u) {
#if defined(__HIPCC__) || defined(__CUDACC__) || defined(__HIP_PLATFORM_AMD__)
        return __fmul_rn(g / __fadd_rn(1.0f, __expf(-g)), u);
#else
        return (g / (1.0f + kexp(-g))) * u;
#endif
    }
    /* Q8_PACKED wave64 GEMV 主体（native_q8_0_packed_wave_kernel 的逐位移植）。
     * 几何：block=256，4 个 64-lane wave；L = 每个 32 元素块占用的 lane 数
     * （L=4 时 16 块/wave 遍，L=2 时 32 块/wave 遍），R = 每个 wave 并发的行数，
     * NCOLS = 同时计算的激活列数。归约顺序 32,16,8,4,2,1 与原生
     * __shfl_xor(v, off, 64) 完全一致。 */
    void strata_ace_q8p_load_w(const unsigned char* p, int L, unsigned int* w) {
        if (L == 2) {
            k_vload4u_a(p, 0, w[0], w[1], w[2], w[3]);
        } else if (L == 4) {
            const unsigned long long v = strata_ace_ld_u64(p);
            w[0] = (unsigned int)v;
            w[1] = (unsigned int)(v >> 32);
        } else {
            k_vload4u_a(p, 0, w[0], w[1], w[2], w[3]);
            k_vload4u_a(p + 16, 0, w[4], w[5], w[6], w[7]);
        }
    }
    float strata_ace_q8p_load_x(const unsigned char* xb, int NI, int sub, unsigned int* uv) {
        const unsigned char* u = xb + 4 + 4 * NI * sub;
        for (int i = 0; i < NI; ++i) uv[i] = strata_ace_ld_u32(u + 4 * i);
        const unsigned int dsv = strata_ace_ld_u32(xb);
        return k_f16_to_f32((unsigned short)(dsv & 0xFFFFu));
    }
    int strata_ace_q8p_dot(const unsigned int* w, const unsigned int* uv, int NI) {
        int s = 0;
        for (int i = 0; i < NI; ++i) s = k_dot4_i8((int)w[i], (int)uv[i], s);
        return s;
    }
    void strata_ace_q8p_wave(const signed char* qs, const unsigned short* dpl,
                             const unsigned char* x, float* y,
                             int n_in, int n_out, int row_stride, int grid_blocks,
                             int ncols, int R, int L) {
        const int tid = LID;
        const int lane = tid & 63;
        const int warp = tid >> 6;
        const int nb = n_in / 32;
        const int x_stride = n_in / 32;
        const int sub = lane & (L - 1);
        const int blk0 = lane / L;
        const int BPIW = 64 / L;
        const int NI = 8 / L;
        const int total_groups = (n_out + 4 * R - 1) / (4 * R);
        if (ncols == 1 && R == 1 && (L == 2 || L == 4)) {
            for (int g = BID_X; g < total_groups; g += grid_blocks) {
                const int row = g * 4 + warp;
                if (row >= n_out) continue;
                const unsigned char* wp = (const unsigned char*)qs +
                    (long long)row * row_stride + (long long)blk0 * 32 + (32 / L) * sub;
                const unsigned short* dp = dpl + (long long)row * nb + blk0;
                const unsigned char* xp = x + (long long)blk0 * 36;
                float tmp = 0.0f;
                int k = blk0;
                for (; k + 3 * BPIW < nb; k += 4 * BPIW) {
                    unsigned int wa[8];
                    unsigned int wb[8];
                    unsigned int wc[8];
                    unsigned int wd[8];
                    unsigned int ua[8];
                    unsigned int ub[8];
                    unsigned int uc[8];
                    unsigned int ud[8];
                    strata_ace_q8p_load_w(wp, L, wa);
                    strata_ace_q8p_load_w(wp + BPIW * 32, L, wb);
                    strata_ace_q8p_load_w(wp + 2 * BPIW * 32, L, wc);
                    strata_ace_q8p_load_w(wp + 3 * BPIW * 32, L, wd);
                    const float d0a = k_f16_to_f32(dp[0]);
                    const float d0b = k_f16_to_f32(dp[BPIW]);
                    const float d0c = k_f16_to_f32(dp[2 * BPIW]);
                    const float d0d = k_f16_to_f32(dp[3 * BPIW]);
                    const float d1a = strata_ace_q8p_load_x(xp, NI, sub, ua);
                    const float d1b = strata_ace_q8p_load_x(xp + BPIW * 36, NI, sub, ub);
                    const float d1c = strata_ace_q8p_load_x(xp + 2 * BPIW * 36, NI, sub, uc);
                    const float d1d = strata_ace_q8p_load_x(xp + 3 * BPIW * 36, NI, sub, ud);
                    tmp += d0a * d1a * (float)strata_ace_q8p_dot(wa, ua, NI);
                    tmp += d0b * d1b * (float)strata_ace_q8p_dot(wb, ub, NI);
                    tmp += d0c * d1c * (float)strata_ace_q8p_dot(wc, uc, NI);
                    tmp += d0d * d1d * (float)strata_ace_q8p_dot(wd, ud, NI);
                    wp += 4 * BPIW * 32;
                    dp += 4 * BPIW;
                    xp += 4 * BPIW * 36;
                }
                for (; k + BPIW < nb; k += 2 * BPIW) {
                    unsigned int wa[8];
                    unsigned int wb[8];
                    unsigned int ua[8];
                    unsigned int ub[8];
                    strata_ace_q8p_load_w(wp, L, wa);
                    strata_ace_q8p_load_w(wp + BPIW * 32, L, wb);
                    const float d0a = k_f16_to_f32(dp[0]);
                    const float d0b = k_f16_to_f32(dp[BPIW]);
                    const float d1a = strata_ace_q8p_load_x(xp, NI, sub, ua);
                    const float d1b = strata_ace_q8p_load_x(xp + BPIW * 36, NI, sub, ub);
                    tmp += d0a * d1a * (float)strata_ace_q8p_dot(wa, ua, NI);
                    tmp += d0b * d1b * (float)strata_ace_q8p_dot(wb, ub, NI);
                    wp += 2 * BPIW * 32;
                    dp += 2 * BPIW;
                    xp += 2 * BPIW * 36;
                }
                if (k < nb) {
                    unsigned int wa[8];
                    unsigned int ua[8];
                    strata_ace_q8p_load_w(wp, L, wa);
                    const float d0a = k_f16_to_f32(dp[0]);
                    const float d1a = strata_ace_q8p_load_x(xp, NI, sub, ua);
                    tmp += d0a * d1a * (float)strata_ace_q8p_dot(wa, ua, NI);
                }
                if (k_wave_size() >= 64) {
                    for (int off = 32; off > 0; off >>= 1)
                        tmp += k_shuffle_xor_w(tmp, off, 64);
                } else {
                    tmp = k_subgroup_reduce_sum(tmp, 32);
                }
                if (lane == 0) y[row] = tmp;
            }
            return;
        }
        for (int g = BID_X; g < total_groups; g += grid_blocks) {
            const int row0 = (g * 4 + warp) * R;
            if (row0 >= n_out) continue;
            float tmp[4][8];
            for (int r = 0; r < R; ++r)
                for (int j = 0; j < ncols; ++j) tmp[r][j] = 0.0f;
            const unsigned char* wp[4];
            const unsigned short* dp[4];
            for (int r = 0; r < R; ++r) {
                if (row0 + r < n_out) {
                    wp[r] = (const unsigned char*)qs +
                        (long long)(row0 + r) * row_stride +
                        (long long)blk0 * 32 + (32 / L) * sub;
                    dp[r] = dpl + (long long)(row0 + r) * nb + blk0;
                } else {
                    wp[r] = 0;
                    dp[r] = 0;
                }
            }
            const unsigned char* xb0 = x + (long long)blk0 * 36;
            for (int kbx = blk0; kbx < nb; kbx += BPIW) {
                unsigned int wv[4][8];
                float d0[4];
                for (int r = 0; r < R; ++r) {
                    if (wp[r]) {
                        const unsigned char* p = wp[r];
                        if (L == 2) {
                            k_vload4u_a(p, 0, wv[r][0], wv[r][1], wv[r][2], wv[r][3]);
                        } else if (L == 4) {
                            unsigned long long w64 = strata_ace_ld_u64(p);
                            wv[r][0] = (unsigned int)w64;
                            wv[r][1] = (unsigned int)(w64 >> 32);
                        } else {
                            k_vload4u_a(p, 0, wv[r][0], wv[r][1], wv[r][2], wv[r][3]);
                            k_vload4u_a(p + 16, 0, wv[r][4], wv[r][5], wv[r][6], wv[r][7]);
                        }
                        d0[r] = k_f16_to_f32(dp[r][0]);
                    } else {
                        for (int i = 0; i < NI; ++i) wv[r][i] = 0;
                        d0[r] = 0.0f;
                    }
                }
                for (int j = 0; j < ncols; ++j) {
                    const unsigned char* xb = xb0 + (long long)j * x_stride * 36;
                    const unsigned char* u = xb + 4 + 4 * NI * sub;
                    unsigned int uv[8];
                    for (int i = 0; i < NI; ++i) uv[i] = strata_ace_ld_u32(u + 4 * i);
                    const unsigned int dsv = strata_ace_ld_u32(xb);
                    const float d1 = k_f16_to_f32((unsigned short)(dsv & 0xFFFFu));
                    for (int r = 0; r < R; ++r) {
                        if (wp[r]) {
                            int sumi = 0;
                            for (int i = 0; i < NI; ++i)
                                sumi = k_dot4_i8((int)wv[r][i], (int)uv[i], sumi);
                            tmp[r][j] += d0[r] * d1 * (float)sumi;
                        }
                    }
                }
                for (int r = 0; r < R; ++r) {
                    if (wp[r]) {
                        wp[r] += BPIW * 32;
                        dp[r] += BPIW;
                    }
                }
                xb0 += BPIW * 36;
            }
            for (int r = 0; r < R; ++r) {
                if (row0 + r >= n_out) continue;
                for (int j = 0; j < ncols; ++j) {
                    float v = tmp[r][j];
                    /* gfx906 wave64 与原生 64-lane XOR 树逐位一致；窄 wave 后端
                     * （CUDA 32-lane）退化为 32-lane 子组归约，仅作功能验证。 */
                    if (k_wave_size() >= 64) {
                        for (int off = 32; off > 0; off >>= 1)
                            v += k_shuffle_xor_w(v, off, 64);
                    } else {
                        v = k_subgroup_reduce_sum(v, 32);
                    }
                    if (lane == 0) y[(long long)j * n_out + row0 + r] = v;
                }
            }
        }
    }
    /* Q8_PACKED wave64 GEMV 的共享激活暂存变体（native_q8_0_packed_wave_smem_kernel
     * 的逐位移植）：每个 block 把当前 kb0 分片的 NCOLS 个激活块载入 LDS，
     * 供 4 个 wave 共用，减少全局激活读流量。布局：sq 每块 8 个 uint，
     * 前 4 个为 qs[0..15]，后 4 个为 qs[16..31]。 */
    void strata_ace_q8p_wave_smem(const signed char* qs, const unsigned short* dpl,
                                  const unsigned char* x, float* y,
                                  int n_in, int n_out, int row_stride, int grid_blocks,
                                  int ncols, int R, int L,
                                  unsigned int* sq, float* sd) {
        const int tid = LID;
        const int lane = tid & 63;
        const int warp = tid >> 6;
        const int nb = n_in / 32;
        const int x_stride = n_in / 32;
        const int sub = lane & (L - 1);
        const int blk0 = lane / L;
        const int BPIW = 64 / L;
        const int NI = 8 / L;
        const int total_groups = (n_out + 4 * R - 1) / (4 * R);
        for (int g = BID_X; g < total_groups; g += grid_blocks) {
            const int row0 = (g * 4 + warp) * R;
            const bool valid = row0 < n_out;
            float tmp[4][8];
            for (int r = 0; r < R; ++r)
                for (int j = 0; j < ncols; ++j) tmp[r][j] = 0.0f;
            for (int kb0 = 0; kb0 < nb; kb0 += BPIW) {
                const int sb = (nb - kb0 < BPIW) ? (nb - kb0) : BPIW;
                if (sb == BPIW) {
                    for (int idx = tid; idx < ncols * BPIW * 2; idx += 256) {
                        const int half16 = idx & 1;
                        const int q = idx >> 1;
                        const int b = q % BPIW;
                        const int j = q / BPIW;
                        const unsigned char* xb = x +
                            ((long long)j * x_stride + kb0 + b) * 36;
                        const unsigned char* u = xb + 4 + 16 * half16;
                        const unsigned int v0 = strata_ace_ld_u32(u);
                        const unsigned int v1 = strata_ace_ld_u32(u + 4);
                        const unsigned int v2 = strata_ace_ld_u32(u + 8);
                        const unsigned int v3 = strata_ace_ld_u32(u + 12);
                        k_vstore4u_a(sq, (j * BPIW + b) * 2 + half16, v0, v1, v2, v3);
                    }
                    for (int idx = tid; idx < ncols * BPIW; idx += 256) {
                        const int b = idx % BPIW;
                        const int j = idx / BPIW;
                        const unsigned char* xb = x +
                            ((long long)j * x_stride + kb0 + b) * 36;
                        const unsigned int dsv = strata_ace_ld_u32(xb);
                        sd[j * BPIW + b] = k_f16_to_f32((unsigned short)(dsv & 0xFFFFu));
                    }
                } else {
                    const int chunks = ncols * sb * 2;
                    for (int idx = tid; idx < chunks; idx += 256) {
                        int rr = idx;
                        const int half16 = rr & 1;
                        rr >>= 1;
                        const int b = rr % sb;
                        const int j = rr / sb;
                        const unsigned char* xb = x +
                            ((long long)j * x_stride + kb0 + b) * 36;
                        const unsigned char* u = xb + 4 + 16 * half16;
                        const unsigned int v0 = strata_ace_ld_u32(u);
                        const unsigned int v1 = strata_ace_ld_u32(u + 4);
                        const unsigned int v2 = strata_ace_ld_u32(u + 8);
                        const unsigned int v3 = strata_ace_ld_u32(u + 12);
                        k_vstore4u_a(sq, (j * BPIW + b) * 2 + half16, v0, v1, v2, v3);
                    }
                    for (int idx = tid; idx < ncols * sb; idx += 256) {
                        const int b = idx % sb;
                        const int j = idx / sb;
                        const unsigned char* xb = x +
                            ((long long)j * x_stride + kb0 + b) * 36;
                        const unsigned int dsv = strata_ace_ld_u32(xb);
                        sd[j * BPIW + b] = k_f16_to_f32((unsigned short)(dsv & 0xFFFFu));
                    }
                }
                BARRIER();
                if (valid && blk0 < sb) {
                    const int blk = kb0 + blk0;
                    unsigned int wv[4][8];
                    float d0[4];
                    for (int r = 0; r < R; ++r) {
                        if (row0 + r < n_out) {
                            const unsigned char* p = (const unsigned char*)qs +
                                (long long)(row0 + r) * row_stride +
                                (long long)blk * 32 + (32 / L) * sub;
                            strata_ace_q8p_load_w(p, L, wv[r]);
                            d0[r] = k_f16_to_f32(dpl[(long long)(row0 + r) * nb + blk]);
                        } else {
                            for (int i = 0; i < NI; ++i) wv[r][i] = 0;
                            d0[r] = 0.0f;
                        }
                    }
                    for (int j = 0; j < ncols; ++j) {
                        unsigned int uv[8];
                        if (L == 2) {
                            k_vload4u_a(sq, (j * BPIW + blk0) * 2 + sub,
                                        uv[0], uv[1], uv[2], uv[3]);
                        } else if (L == 4) {
                            const int su = (j * BPIW + blk0) * 8 + 2 * sub;
                            uv[0] = sq[su];
                            uv[1] = sq[su + 1];
                        } else {
                            const int su = (j * BPIW + blk0) * 8;
                            for (int i = 0; i < NI; ++i) uv[i] = sq[su + i];
                        }
                        const float d1 = sd[j * BPIW + blk0];
                        for (int r = 0; r < R; ++r) {
                            if (row0 + r < n_out) {
                                int sumi = 0;
                                for (int i = 0; i < NI; ++i)
                                    sumi = k_dot4_i8((int)wv[r][i], (int)uv[i], sumi);
                                tmp[r][j] += d0[r] * d1 * (float)sumi;
                            }
                        }
                    }
                }
                BARRIER();
            }
            if (!valid) continue;
            for (int r = 0; r < R; ++r) {
                if (row0 + r >= n_out) continue;
                for (int j = 0; j < ncols; ++j) {
                    float v = tmp[r][j];
                    if (k_wave_size() >= 64) {
                        for (int off = 32; off > 0; off >>= 1)
                            v += k_shuffle_xor_w(v, off, 64);
                    } else {
                        v = k_subgroup_reduce_sum(v, 32);
                    }
                    if (lane == 0) y[(long long)j * n_out + row0 + r] = v;
                }
            }
        }
    }
    /* ================= MoE 专家 K-quant（iq_kernels.cu 逐位移植） =================
     * dp4a 与 bytesum 均为精确整数运算，用可移植字节展开即可逐位复现 __dp4a；
     * 点积的浮点运算与累加顺序按 vec_dot_q*_K_q8_1 / Split<14> 原样保留。 */
    typedef struct {
        int gu_type; int d_type;
        long long n_embd; long long n_ff;
        unsigned long long gu_row;
        unsigned long long d_row;
        unsigned long long up_off;
        unsigned long long down_off;
        unsigned long long bytes;
        unsigned long long tail_off;
        int had_block; int gu_nib;
        const float* d_signs;
    } strata_ace_nel_t;
    typedef struct {
        const unsigned long long* grp_ptr;
        const int* grp_start;
        const int* n_groups;
        const int* ent_tok;
        const unsigned char* xq;
        float* gate;
        float* up;
        strata_ace_nel_t L;
        int tg;
    } strata_ace_gu_t;
    typedef struct {
        const unsigned long long* grp_ptr;
        const int* grp_start;
        const int* n_groups;
        const int* ent_dst;
        const unsigned char* hq;
        float* out;
        strata_ace_nel_t L;
        int td;
    } strata_ace_dn_t;
    typedef struct {
        strata_ace_gu_t base;
        int rpb;
    } strata_ace_gu_iq_t;
    typedef struct {
        strata_ace_dn_t base;
        int rpb;
    } strata_ace_dn_lds_t;
    int strata_ace_dp4a(int a, int b, int acc) {
        return k_dot4_i8(a, b, acc);
    }
    int strata_ace_bytesum2(int a, int b) {
        return k_dot4_i8(0x01010101, a, k_dot4_i8(0x01010101, b, 0));
    }
    unsigned short strata_ace_ld_u16(const unsigned char* p) {
#if defined(__HIPCC__) || defined(__HIP__) || defined(__HIP_PLATFORM_AMD__)
        typedef unsigned short strata_ace_u16a __attribute__((aligned(2)));
        typedef const __attribute__((address_space(1))) strata_ace_u16a* strata_ace_gp16a;
        return *reinterpret_cast<strata_ace_gp16a>((unsigned long long)(unsigned long)p);
#elif defined(__CUDACC__)
        unsigned short v;
        __builtin_memcpy(&v, p, 2);
        return v;
#else
        return (unsigned short)((unsigned int)p[0] | ((unsigned int)p[1] << 8));
#endif
    }
    int strata_ace_vsubss4(int a, int b) {
        unsigned int r = 0;
        for (int i = 0; i < 4; ++i) {
            int d = ((a >> (8 * i)) & 0xff) - ((b >> (8 * i)) & 0xff);
            if (d > 127) d = 127;
            if (d < -128) d = -128;
            r |= ((unsigned int)d & 0xffu) << (8 * i);
        }
        return (int)r;
    }
    /* k_scale_min：输出 4 字节 aux（sc = aux[0..1]，m = aux[2..3]，小端） */
    void strata_ace_k_scale_min(const unsigned char* scales8, int bq8_offset,
                                unsigned char* aux) {
        const unsigned int j = (unsigned int)(bq8_offset / 2);
        const unsigned int jm = j & 1u;
        const unsigned int s0 = (unsigned int)strata_ace_ld_u16(scales8 + 2 * jm);
        const unsigned int s2 = (unsigned int)strata_ace_ld_u16(scales8 + 2 * (jm + 2));
        const unsigned int s4 = (unsigned int)strata_ace_ld_u16(scales8 + 2 * (jm + 4));
        const unsigned int hi = (j >= 2u) ? 0xffffffffu : 0u;
        const unsigned int a0 = ((s0 & 0x3f3fu) & ~hi) |
            (((s4 & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi);
        const unsigned int a1 = ((s2 & 0x3f3fu) & ~hi) |
            ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi);
        aux[0] = (unsigned char)(a0 & 0xffu);
        aux[1] = (unsigned char)((a0 >> 8) & 0xffu);
        aux[2] = (unsigned char)(a1 & 0xffu);
        aux[3] = (unsigned char)((a1 >> 8) & 0xffu);
    }
    /* vec_dot_q4_K_q8_1（block_q4_K 144B：dm@0, scales@4, qs@16；block_q8_1 36B：ds@0, qs@4） */
    float strata_ace_dot_q4k(const unsigned char* row, const unsigned char* xq, int kbx, int iqs) {
        const unsigned char* b = row + (size_t)kbx * 144;
        const int bq8_offset = 2 * ((iqs / 2) / 4);
        const int qoff = 16 * bq8_offset + 4 * ((iqs / 2) % 4);
        const int j = (iqs / 2) % 4;
        int v[2];
        int u[4];
        unsigned char aux[4];
        float d8[2];
        v[0] = (int)strata_ace_ld_u32(b + 16 + qoff);
        v[1] = (int)strata_ace_ld_u32(b + 16 + qoff + 16);
        strata_ace_k_scale_min(b + 4, bq8_offset, aux);
        ACE_LOOP_UNROLL
        for (int i = 0; i < 2; ++i) {
            const unsigned char* q8 = xq + (size_t)(kbx * 8 + bq8_offset + i) * 36;
            d8[i] = k_f16_to_f32(strata_ace_ld_u16(q8));
            u[2 * i + 0] = (int)strata_ace_ld_u32(q8 + 4 + 4 * j);
            u[2 * i + 1] = (int)strata_ace_ld_u32(q8 + 4 + 4 * (j + 4));
        }
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
        ACE_LOOP_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
            const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
            const int dot1 = strata_ace_dp4a(v1i, u[2 * i + 1], strata_ace_dp4a(v0i, u[2 * i + 0], 0));
            const int dot2 = strata_ace_bytesum2(u[2 * i + 1], u[2 * i + 0]);
            sumf_d += d8[i] * (dot1 * (int)aux[i]);
            sumf_m += d8[i] * (dot2 * (int)aux[2 + i]);
        }
        const float d = k_f16_to_f32(strata_ace_ld_u16(b));
        const float dmin = k_f16_to_f32(strata_ace_ld_u16(b + 2));
        return d * sumf_d - dmin * sumf_m;
    }
    /* 单次舍入 float×float → f16（RNE）：float×float 精确乘积在 double 尾数 48 位内
     * 无舍入表示，直接对 double 做 RNE→f16，消除「先舍入到 float 再转 f16」的双重舍入。
     * 与原生 hipcc 生成的融合乘加转 f16（gfx906 v_fma_mixlo_f16）逐位等价，
     * 避免半精度中点处 1-ULP 分歧。纯软件实现，五端一致。 */
    unsigned short strata_ace_f32_mul_to_f16(float a, float b) {
        double p = (double)a * (double)b;
        union { double d; unsigned long long u; } v;
        v.d = p;
        const unsigned long long sign = (v.u >> 63) & 1ull;
        const unsigned long long absu = v.u & 0x7FFFFFFFFFFFFFFFull;
        const unsigned short s = (unsigned short)(sign << 15);
        if (absu >= 0x7FF0000000000000ull)
            return (unsigned short)(s | (absu > 0x7FF0000000000000ull ? 0x7E00u : 0x7C00u));
        if (absu == 0ull) return s;
        const int e = (int)(absu >> 52) - 1023;
        const unsigned long long mant = (absu & 0x000FFFFFFFFFFFFFull) | (1ull << 52);
        int shift = 42 + (e < -14 ? -14 - e : 0);
        if (shift >= 64) return s;
        unsigned long long q = mant >> shift;   /* 正规 1024..2047（含隐含位）；次正规 0..1023 */
        const unsigned long long rem = mant & ((1ull << shift) - 1ull);
        const unsigned long long half = 1ull << (shift - 1);
        if (rem > half || (rem == half && (q & 1ull))) q++;
        if (e < -14) {
            if (q >= 1024ull) return (unsigned short)(s | (1u << 10));
            return (unsigned short)(s | (unsigned short)q);
        }
        int E = e + 15;
        if (q >= 2048ull) { q >>= 1; E++; }
        if (E >= 31) return (unsigned short)(s | 0x7C00u);
        return (unsigned short)(s | ((unsigned)E << 10) | (unsigned)(q & 0x3FFull));
    }
)

/* ============================================================================
 * 第二设备库 strata_ace_ext：K-quant / IQ4_XS 点积 helper + 9a MoE decode helper。
 *
 * 拆分原因（agierCompute 框架约束，见 ace_backend_api.h）：ace_device_lib_emit
 * 对每个 ACE_DEVICE_LIB 只分配 32 个顶层块预算（ace_split_functions(src, funcs,
 * 32)），typedef struct 与函数各占一块。strata_ace_common 已用满 32 块（至
 * dot_q4k 为止），其后的块（dot_q5k 起）此前被静默截断，导致 JIT 编译报
 * "use of undeclared identifier"。拆出第二库获得独立的 32 块预算。
 *
 * 依赖方向（保证注入顺序正确）：本库 helper 只调用 strata_ace_common 的 helper
 * （先注入：ld_u32 / ld_u16 / dp4a / bytesum2 / vsubss4 / k_scale_min /
 * q8_1_finite / u32_as_f32）与 ACE 内建（k_f16_to_f32 / k_f32_to_f16 /
 * k_shuffle_xor_w，不占 devlib 块）；库内源码顺序保证被调者在前
 * （iq4nl_val -> iq4xs_pack -> dot_iq4xs，f32_as_u32 -> route_key）。
 * strata_ace_common 定义于本库之前，__attribute__((constructor)) 按源码顺序
 * 执行，保证 common 先注册、先注入。
 * ========================================================================== */
ACE_DEVICE_LIB(strata_ace_ext,
    /* dflash2 gemm_rows_kernel 的按值 Df2Segs 镜像（sizeof=104，与宿主逐字段一致） */
    typedef struct {
        const signed char* q;
        const unsigned short* d;   /* __half 位模式 */
        float* y;
        int n_out;
        int row0;
    } strata_ace_df2seg_t;
    typedef struct {
        strata_ace_df2seg_t s[3];
        int n;
    } strata_ace_df2segs_t;
    /* vec_dot_q5_K_q8_1（block_q5_K 176B：dm@0, scales@4, qh@16, qs@48） */
    float strata_ace_dot_q5k(const unsigned char* row, const unsigned char* xq, int kbx, int iqs) {
        const unsigned char* b = row + (size_t)kbx * 176;
        const int bq8_offset = 2 * ((iqs / 2) / 4);
        const int j = (iqs / 2) % 4;
        const int qoff = 16 * bq8_offset + 4 * j;
        const int hoff = 4 * j;
        int vl[2];
        int vh[2];
        int u[4];
        unsigned char aux[4];
        float d8[2];
        vl[0] = (int)strata_ace_ld_u32(b + 48 + qoff);
        vl[1] = (int)strata_ace_ld_u32(b + 48 + qoff + 16);
        vh[0] = (int)(strata_ace_ld_u32(b + 16 + hoff) >> bq8_offset);
        vh[1] = (int)(strata_ace_ld_u32(b + 16 + hoff + 16) >> bq8_offset);
        strata_ace_k_scale_min(b + 4, bq8_offset, aux);
        ACE_LOOP_UNROLL
        for (int i = 0; i < 2; ++i) {
            const unsigned char* q8 = xq + (size_t)(kbx * 8 + bq8_offset + i) * 36;
            d8[i] = k_f16_to_f32(strata_ace_ld_u16(q8));
            u[2 * i + 0] = (int)strata_ace_ld_u32(q8 + 4 + 4 * j);
            u[2 * i + 1] = (int)strata_ace_ld_u32(q8 + 4 + 4 * (j + 4));
        }
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
        ACE_LOOP_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
            const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
            const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
            const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
            const int v0i = vl0i | vh0i;
            const int v1i = vl1i | vh1i;
            const int dot1 = strata_ace_dp4a(v0i, u[2 * i + 0], strata_ace_dp4a(v1i, u[2 * i + 1], 0));
            const int dot2 = strata_ace_bytesum2(u[2 * i + 0], u[2 * i + 1]);
            sumf_d += d8[i] * (dot1 * (int)aux[i]);
            sumf_m += d8[i] * (dot2 * (int)aux[2 + i]);
        }
        const float d = k_f16_to_f32(strata_ace_ld_u16(b));
        const float dmin = k_f16_to_f32(strata_ace_ld_u16(b + 2));
        return d * sumf_d - dmin * sumf_m;
    }
    /* Split<14>::apply（Q6_K，block_q6_K 210B：ql@0, qh@128, scales@192, d@208） */
    float strata_ace_dot_q6k(const unsigned char* row, const unsigned char* xq, int kbx, int iqs) {
        const unsigned char* b = row + (size_t)kbx * 210;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        const int vl = (int)strata_ace_ld_u32(b + 4 * iqs);
        const int vh = (int)(strata_ace_ld_u32(b + 128 + 4 * (8 * (iqs / 16) + iqs % 8)) >> vh_shift);
        const unsigned char* scales = b + 192 + scale_offset;
        int vi[2];
        int sc[2];
        ACE_LOOP_UNROLL
        for (int i = 0; i < 2; ++i) {
            sc[i] = (int)(signed char)scales[4 * i];
            const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
            /* Q6_K 字节恒在 0..63，等价于 -32 的饱和减法，按原生 gfx906 的无借位写法 */
            vi[i] = (int)(((unsigned int)(vil | vih) + 0x60606060u) ^ 0x80808080u);
        }
        const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        float sumf = 0.0f;
        ACE_LOOP_UNROLL
        for (int i = 0; i < 2; ++i) {
            const unsigned char* q8 = xq + (size_t)(kbx * 8 + bq8_offset + 2 * i) * 36;
            const int u = (int)strata_ace_ld_u32(q8 + 4 + 4 * (iqs % 8));
            const float d8 = k_f16_to_f32(strata_ace_ld_u16(q8));
            sumf += d8 * (strata_ace_dp4a(vi[i], u, 0) * sc[i]);
        }
        return k_f16_to_f32(strata_ace_ld_u16(b + 208)) * sumf;
    }
    /* IQ4_XS（block_iq4_xs 136B：d@0, scales_h@2, scales_l@4, qs@8；
     * 256 值为 8 个 32 值子块，每子块 16B qs + 6-bit scale）。
     * kvalues_iq4nl 与 get_int_from_table_16 的偶/奇半字节查表逐位一致。 */
    int strata_ace_iq4nl_val(int idx) {
        switch (idx) {
            case 0: return -127;
            case 1: return -104;
            case 2: return -83;
            case 3: return -65;
            case 4: return -49;
            case 5: return -35;
            case 6: return -22;
            case 7: return -10;
            case 8: return 1;
            case 9: return 13;
            case 10: return 25;
            case 11: return 38;
            case 12: return 53;
            case 13: return 69;
            case 14: return 89;
            default: return 113;
        }
    }
    /* 一次把 uint32 的 8 个半字节解成低/高两组 4 个 int8（与原生 i8_table16 一致）。
     * HIP/CUDA 用 __byte_perm 实现为单条 v_perm_b32，避免逐半字节分支查表。 */
    void strata_ace_iq4xs_pair(unsigned int a, unsigned int* lo_out, unsigned int* hi_out) {
#if defined(__HIPCC__) || defined(__HIP__) || defined(__HIP_PLATFORM_AMD__) || defined(__CUDACC__)
        const unsigned int t0 = 0xBFAD9881u; /* -127, -104, -83, -65 */
        const unsigned int t1 = 0xF6EADDCFu; /* -49, -35, -22, -10 */
        const unsigned int t2 = 0x26190D01u; /* 1, 13, 25, 38 */
        const unsigned int t3 = 0x71594535u; /* 53, 69, 89, 113 */
        const unsigned int sel = 0x32103210u | ((a & 0x88888888u) >> 1);
        const unsigned int l0 = __byte_perm(t0, t1, a);
        const unsigned int h0 = __byte_perm(t2, t3, a);
        const unsigned int l1 = __byte_perm(t0, t1, a >> 16);
        const unsigned int h1 = __byte_perm(t2, t3, a >> 16);
        const unsigned int tmp0 = __byte_perm(l0, h0, sel);
        const unsigned int tmp1 = __byte_perm(l1, h1, sel >> 16);
        *lo_out = __byte_perm(tmp0, tmp1, 0x6420u);
        *hi_out = __byte_perm(tmp0, tmp1, 0x7531u);
#else
        unsigned int lo = 0u;
        unsigned int hi = 0u;
        for (int k = 0; k < 4; ++k) {
            const int byte = (int)((a >> (8 * k)) & 0xffu);
            lo |= ((unsigned int)(strata_ace_iq4nl_val(byte & 15) & 0xff)) << (8 * k);
            hi |= ((unsigned int)(strata_ace_iq4nl_val((byte >> 4) & 15) & 0xff)) << (8 * k);
        }
        *lo_out = lo;
        *hi_out = hi;
#endif
    }
    int strata_ace_iq4xs_pack(unsigned int a, int odd) {
        unsigned int lo;
        unsigned int hi;
        strata_ace_iq4xs_pair(a, &lo, &hi);
        return (int)(odd ? hi : lo);
    }
    float strata_ace_dot_iq4xs(const unsigned char* row, const unsigned char* xq,
                               int kbx, int iqs) {
        const unsigned char* b = row + (size_t)kbx * 136;
        const unsigned char* q = b + 8 + 4 * iqs;
        const unsigned char* q8blk = xq + (size_t)(kbx * 8 + iqs / 4) * 36;
        int sumi = 0;
        for (int j = 0; j < 4; ++j) {
            const unsigned int a = strata_ace_ld_u32(q + 4 * j);
            unsigned int vx;
            unsigned int vy;
            strata_ace_iq4xs_pair(a, &vx, &vy);
            const int u0 = (int)strata_ace_ld_u32(q8blk + 4 + 4 * j);
            const int u1 = (int)strata_ace_ld_u32(q8blk + 4 + 4 * (j + 4));
            sumi = strata_ace_dp4a((int)vx, u0, sumi);
            sumi = strata_ace_dp4a((int)vy, u1, sumi);
        }
        const int scales_h = (int)strata_ace_ld_u16(b + 2);
        const int ls = (((int)b[4 + iqs / 8] >> (iqs & 4)) & 15) | (((scales_h >> (iqs / 2)) & 3) << 4);
        sumi *= ls - 32;
        const float d = k_f16_to_f32(strata_ace_ld_u16(b)) *
                        k_f16_to_f32(strata_ace_ld_u16(q8blk));
        return d * (float)sumi;
    }
    /* ---- 9a（MoE decode 族）helper ---- */
    /* 精确 expf：gate_attn / gate_kernel / route / route_w64 / conv_residual 的原生
     * expf 语义（区别于 strata_ace_exp_fast 的 __expf 近似）。GPU 侧为 HIP 设备
     * expf，宿主侧为 math.h expf。原生构建无 fast-math，ACE 默认编译配置同样
     * 无 fast-math（fast_math=0），两侧逐位一致。 */
    float strata_ace_exp_acc(float x) {
        return expf(x);
    }
    /* hf_sat 等价（prefill/kernels.cu:85）：clamp ±65504 + NaN 直通 + RNE f32→f16。
     * q8_1_finite 的三目 clamp 对有限值与 inf 与 hf_sat 的 fminf/fmaxf 逐位等价，
     * NaN 在两者中都直通；k_f32_to_f16 为 RNE 软件转换（此前批次已逐位验证）。 */
    unsigned short strata_ace_hf_sat(float f) {
        return k_f32_to_f16(strata_ace_q8_1_finite(f));
    }
    /* float→uint 位reinterpret（strata_ace_u32_as_f32 的逆；route_key 用） */
    unsigned int strata_ace_f32_as_u32(float f) {
        union { unsigned int u; float f; } v;
        v.f = f;
        return v.u;
    }
    /* 保序 float→uint key 及逆变换（native_router.cu:215/220 逐位移植；
     * x==0 规范化把 -0 并入 +0，保证 key 比较中 -0.0 == +0.0） */
    unsigned int strata_ace_route_key(float x) {
        if (x == 0.0f) x = 0.0f;
        const unsigned int b = strata_ace_f32_as_u32(x);
        return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    }
    float strata_ace_route_unkey(unsigned int kk) {
        return strata_ace_u32_as_f32((kk & 0x80000000u) ? (kk ^ 0x80000000u) : ~kk);
    }
    /* 软件 RNE f32→f16 位转换与精确 f16→f32（f16_bits.hpp 逐位移植）：
     * fp32 inf/NaN 保留 NaN 载荷，有限溢出饱和到 inf；次正规 f16 精确还原。 */
    unsigned short strata_ace_f16_from_f32(float f) {
        union { unsigned int u; float f; } cvt;
        cvt.f = f;
        const unsigned int x = cvt.u;
        const unsigned int sign = (x >> 16) & 0x8000u;
        const unsigned int rawexp = (x >> 23) & 0xFFu;
        int exp = (int)rawexp - 127 + 15;
        unsigned int man = x & 0x7FFFFFu;
        if (rawexp == 0xFFu) return (unsigned short)(sign | 0x7C00u | (man ? 0x200u : 0u));
        if (exp >= 31) return (unsigned short)(sign | 0x7C00u);
        if (exp <= 0) {
            if (exp < -10) return (unsigned short)sign;
            man |= 0x800000u;
            const unsigned int sh = (unsigned int)(14 - exp);
            unsigned int h = (man >> sh) & 0x3FFu;
            const unsigned int rem = man & ((1u << sh) - 1u);
            if (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (h & 1u))) ++h;
            return (unsigned short)(sign | h);
        }
        unsigned short h = (unsigned short)(sign | ((unsigned int)exp << 10) | (man >> 13));
        const unsigned int rem = man & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
        return h;
    }
    float strata_ace_f32_from_f16(unsigned short bits) {
        const unsigned int sign = (unsigned int)(bits & 0x8000u) << 16;
        const unsigned int ex = (bits >> 10) & 0x1Fu;
        const unsigned int man = bits & 0x3FFu;
        unsigned int out = 0u;
        if (ex == 0) {
            if (man == 0) out = sign;
            else {
                unsigned int m = man;
                int s = 0;
                while ((m & 0x400u) == 0) { m <<= 1; ++s; }
                out = sign | ((unsigned int)(113 - s) << 23) | ((m & 0x3FFu) << 13);
            }
        } else if (ex == 31) {
            out = sign | 0x7F800000u | (man << 13);
        } else {
            out = sign | (((ex - 15 + 127) & 0xFFu) << 23) | (man << 13);
        }
        union { unsigned int u; float f; } cvt;
        cvt.u = out;
        return cvt.f;
    }
    /* 32-lane int XOR shuffle（route_kernel 的专家索引归约；浮版为 strata_ace_shfl_xor） */
    int strata_ace_shfl_xor_i(int v, int m) {
        return k_shuffle_xor_w(v, m, 32);
    }
    /* 64-lane XOR shuffle（route_topk_logits_w64 的 wave64 路径；HIP 下即
     * __shfl_xor(v, m, 64)。width 大于 wave 大小时 k_shuffle_xor_w 退化为恒等，
     * 该内核仅用于 wave64 生产路径，适配层负责设备校验）。 */
    float strata_ace_shfl_xor64(float v, int m) {
        return k_shuffle_xor_w(v, m, 64);
    }
    int strata_ace_shfl_xor64_i(int v, int m) {
        return k_shuffle_xor_w(v, m, 64);
    }
    unsigned int strata_ace_shfl_xor64_u(unsigned int v, int m) {
        return k_shuffle_xor_w(v, m, 64);
    }
    /* dflash2 gemm_rows_kernel<WARPS=4, R, UNR> 公共体。
     * s26ts::tsum<R> 与 R 路独立 XOR butterfly 逐位等价；R=1 由 lane 0 写，
     * R=4 由 lane=((r_out>>1)&1)*16+(r_out&1)*8 写（与 tsum_lane<4> 一致）。
     * gfx906 无 PDL，省略 pdl_wait/pdl_trigger。 */
    typedef struct { int x; int y; int z; int w; } strata_ace_i4_t;
    void strata_ace_df2_gemm_rows_body(strata_ace_df2segs_t segs,
                                       const signed char* xq, const float* xd,
                                       int n_in, int ncols, int R) {
        const int lane = LID & 31;
        const int warp = LID >> 5;
        const int SUBS = 8 / R;
        const int wi = BID_X * 4 + warp;
        const int row_g = (wi / SUBS) * 8;
        const int sub = wi % SUBS;
        strata_ace_df2seg_t sg = segs.s[0];
        if (segs.n > 1 && row_g >= segs.s[1].row0) sg = segs.s[1];
        if (segs.n > 2 && row_g >= segs.s[2].row0) sg = segs.s[2];
        const int row0 = row_g - sg.row0;
        const int nb = n_in / 32;
        const int steps = nb / 16;
        const strata_ace_i4_t* wq = (const strata_ace_i4_t*)(sg.q + (size_t)row0 * n_in)
                                     + lane + sub * R * 32;
        const unsigned short* wd = sg.d + (size_t)row0 * nb + (lane >> 1) + sub * R * 16;
        const strata_ace_i4_t* xv = (const strata_ace_i4_t*)xq + lane;
        float acc[4][8];
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
        for (int st = 0; st < steps; ++st) {
            strata_ace_i4_t w[4];
            float dw[4];
            for (int r = 0; r < R; ++r) {
                const strata_ace_i4_t* wp = wq + (size_t)st * 256 + r * 32;
                w[r] = *wp;
                dw[r] = strata_ace_f32_from_f16(wd[(size_t)st * 128 + r * 16]);
            }
            float xs[8];
            for (int c = 0; c < 8; ++c)
                xs[c] = xd[(size_t)c * nb + st * 16 + (lane >> 1)];
            for (int c = 0; c < 8; ++c) {
                const strata_ace_i4_t* xp = xv + (size_t)c * (n_in / 16) + st * 32;
                const strata_ace_i4_t x = *xp;
                for (int r = 0; r < R; ++r) {
                    int isum = strata_ace_dp4a(w[r].x, x.x, 0);
                    isum = strata_ace_dp4a(w[r].y, x.y, isum);
                    isum = strata_ace_dp4a(w[r].z, x.z, isum);
                    isum = strata_ace_dp4a(w[r].w, x.w, isum);
                    acc[r][c] = k_fma(dw[r] * xs[c], (float)isum, acc[r][c]);
                }
            }
        }
        for (int c = 0; c < 8; ++c) {
            if (c >= ncols) break;
            if (R == 1) {
                const float sum = strata_ace_warp_sum_xor(acc[0][c]);
                if (lane == 0) sg.y[(size_t)c * sg.n_out + row0 + sub] = sum;
            } else {
                /* s26ts::tsum<4> 的 4 路在全部 lane 上无分支执行；shuffle 归约
                 * 不能在 lane 分支内做，否则发散导致 XOR butterfly 读错 partner。 */
                float sums[4];
                sums[0] = strata_ace_warp_sum_xor(acc[0][c]);
                sums[1] = strata_ace_warp_sum_xor(acc[1][c]);
                sums[2] = strata_ace_warp_sum_xor(acc[2][c]);
                sums[3] = strata_ace_warp_sum_xor(acc[3][c]);
                for (int r_out = 0; r_out < 4; ++r_out) {
                    const int write_lane = ((r_out >> 1) & 1) * 16 + (r_out & 1) * 8;
                    if (lane == write_lane)
                        sg.y[(size_t)c * sg.n_out + row0 + sub * R + r_out] = sums[r_out];
                }
            }
        }
    }
    /* dflash2 quant_block：每 32 元素一个 block，warp 内 amax=df2_wave_max(fabsf(v))，
     * d=amax/127，inv=amax>0?127/amax:0，q=__float2int_rn(v*inv) 写入 int8 平面布局。
     * df2_wave_max 为 5 步 fmaxf+fmaxf(x, XOR-shuffle) 与 strata_ace_warp_max_xor 逐位等价；
     * __float2int_rn 为 IEEE round-to-nearest-even，宿主侧以 nearbyintf 等价实现。 */
    void strata_ace_df2_quant_block(float v, int blk, int col, int K,
                                    signed char* xq, float* xd) {
        const int lane = LID & 31;
        const float amax = strata_ace_warp_max_xor(kabs(v));
        const float d = amax / 127.0f;
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
#if defined(__CUDACC__) || defined(__HIPCC__)
        const int q = __float2int_rn(v * inv);
#else
        const int q = (int)nearbyintf(v * inv);
#endif
        xq[(size_t) col * K + blk * 32 + lane] = (signed char) q;
        if (lane == 0) xd[(size_t) col * (K / 32) + blk] = d;
    }
)

/* 第六批：GDN groups 路径（4 个模板实例共享，all_out/qout 运行期分支） */
/* 第七批：GDN conv_l2 族（multi/groups 共享，grp_n 运行期分支） */
/* 第八批：GDN ab 投影 + prefill GDN 小内核族 */

/* ============================================================================
 * 防 FMA 收缩辅助 strata_ace_fadd_rn（宏外定义 + 手工注册设备库）
 *
 * 背景：clang HIP 语言模式默认按 -ffp-contract=fast-honor-pragmas 编译，
 * 所有 fmul/fadd 携带 contract 标志，LLVM 会把 sum + (x*w) 融合成
 * fma(x,w,sum)——gr_pre_gated_plain 的 1-ULP 逐位失配即此根因（原生侧
 * __fadd_rn 经 hip_compat 垫片的 contract(off) pragma 保证独立舍入）。
 * 与 strata/platform/hip_compat/strata_hip.h 的 strata_fadd_rn 同法修复。
 *
 * 为何不能放进 ACE_DEVICE_LIB：#pragma 指令不允许出现在宏实参内（会被
 * #code 字符串化拒绝，clang 报 "embedding a #pragma directive within macro
 * arguments is not supported"）。故在此定义真实 C 函数，并把同一份源码
 * 字符串经 ace_device_lib_register 注册：GPU 后端翻译任何内核时注入该
 * helper（与 ACE_DEVICE_LIB 等效），CPU/宿主路径直接使用真实函数。
 * 凡需与原生 __fadd_rn 逐位对齐的累加链必须经此辅助，不得写普通 +。
 * ============================================================================ */
static const char strata_ace_fadd_rn_src[] =
    "float strata_ace_fadd_rn(float a, float b) {\n"
    "#pragma clang fp contract(off)\n"
    "    return a + b;\n"
    "}\n";
static const char strata_ace_fmul_rn_src[] =
    "float strata_ace_fmul_rn(float a, float b) {\n"
    "#pragma clang fp contract(off)\n"
    "    return a * b;\n"
    "}\n";
static const char strata_ace_fmadd_rn_src[] =
    "float strata_ace_fmadd_rn(float a, float b, float c) {\n"
    "#pragma clang fp contract(off)\n"
    "    return fmaf(a, b, c);\n"
    "}\n";
#if defined(__GNUC__) || defined(__clang__)
__attribute__((constructor)) static void strata_ace_fadd_rn_register(void) {
    ace_device_lib_register(strata_ace_fadd_rn_src);
    ace_device_lib_register(strata_ace_fmul_rn_src);
    ace_device_lib_register(strata_ace_fmadd_rn_src);
}
#endif
float strata_ace_fadd_rn(float a, float b) {
#pragma clang fp contract(off)
    return a + b;
}
float strata_ace_fmul_rn(float a, float b) {
#pragma clang fp contract(off)
    return a * b;
}
float strata_ace_fmadd_rn(float a, float b, float c) {
#pragma clang fp contract(off)
    return fmaf(a, b, c);
}




/* f16 变体存在后于本处定义，strata_ace_get_gr_norm_rs / strata_ace_get_to_bf16
 * 的按 prompt_f16 分流定义置于文件末尾 9m 段。 */

/* ============================================================================
 * 第四设备库 strata_ace_dequant：dequant_flat / dequant_gu 所需 K-quant 与
 * IQ4_XS 反量化 helper（dst 为 __half 位模式 unsigned short）。
 * 覆盖 q4_lite 生产实际使用的 ty=12(Q4_K)/13(Q5_K)/14(Q6_K)/23(IQ4_XS)，
 * 与 iq_kernels.cu 的 dq_q4_k/dq_q5_k/dq_q6_k/dq_iq4_xs + cvt<__half> 逐位等价。
 * 依赖：strata_ace_common（ld_u16/ld_u32/u32_as_f32）、strata_ace_ext（iq4nl_val）。
 * ========================================================================== */
ACE_DEVICE_LIB(strata_ace_dequant,
    void strata_ace_dq_scale_min(int j, const unsigned char* q, int* pd, int* pm) {
        if (j < 4) {
            *pd = q[j] & 63;
            *pm = q[j + 4] & 63;
        } else {
            *pd = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
            *pm = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        }
    }
    /* ty=12 Q4_K: block 144B（dm@0, scales@4, qs@16） */
    void strata_ace_dq_q4_k(const unsigned char* vx, long long ibs, unsigned short* yy, int tid) {
        const unsigned char* b = vx + (size_t)ibs * 144;
        const int il = tid / 8;
        const int ir = tid % 8;
        const int is = 2 * il;
        const float dall = k_f16_to_f32(strata_ace_ld_u16(b));
        const float dmin = k_f16_to_f32(strata_ace_ld_u16(b + 2));
        const unsigned char* q = b + 16 + 32 * il + 4 * ir;
        int sc; int m;
        strata_ace_dq_scale_min(is + 0, b + 4, &sc, &m);
        const float d1 = dall * (float)sc;
        const float m1 = dmin * (float)m;
        strata_ace_dq_scale_min(is + 1, b + 4, &sc, &m);
        const float d2 = dall * (float)sc;
        const float m2 = dmin * (float)m;
        unsigned short* y = yy + 64 * il + 4 * ir;
        for (int l = 0; l < 4; ++l) {
            y[l + 0] = (unsigned short)k_f32_to_f16(d1 * (float)(q[l] & 0x0F) - m1);
            y[l + 32] = (unsigned short)k_f32_to_f16(d2 * (float)(q[l] >> 4) - m2);
        }
    }
    /* ty=13 Q5_K: block 176B（dm@0, scales@4, qh@16, qs@48） */
    void strata_ace_dq_q5_k(const unsigned char* vx, long long ibs, unsigned short* yy, int tid) {
        const unsigned char* b = vx + (size_t)ibs * 176;
        const float dall = k_f16_to_f32(strata_ace_ld_u16(b));
        const float dmin = k_f16_to_f32(strata_ace_ld_u16(b + 2));
        for (int tt = tid; tt < 64; tt += 32) {
            const int il = tt / 16;
            const int ir = tt % 16;
            const int is = 2 * il;
            unsigned short* y = yy + 64 * il + 2 * ir;
            const unsigned char* ql = b + 48 + 32 * il + 2 * ir;
            const unsigned char* qh = b + 16 + 2 * ir;
            int sc; int m;
            strata_ace_dq_scale_min(is + 0, b + 4, &sc, &m);
            const float d1 = dall * (float)sc;
            const float m1 = dmin * (float)m;
            strata_ace_dq_scale_min(is + 1, b + 4, &sc, &m);
            const float d2 = dall * (float)sc;
            const float m2 = dmin * (float)m;
            int hm = 1 << (2 * il);
            y[0] = (unsigned short)k_f32_to_f16(d1 * (float)((ql[0] & 0x0F) + ((qh[0] & hm) ? 16 : 0)) - m1);
            y[1] = (unsigned short)k_f32_to_f16(d1 * (float)((ql[1] & 0x0F) + ((qh[1] & hm) ? 16 : 0)) - m1);
            hm <<= 1;
            y[32] = (unsigned short)k_f32_to_f16(d2 * (float)((ql[0] >> 4) + ((qh[0] & hm) ? 16 : 0)) - m2);
            y[33] = (unsigned short)k_f32_to_f16(d2 * (float)((ql[1] >> 4) + ((qh[1] & hm) ? 16 : 0)) - m2);
        }
    }
    /* ty=14 Q6_K: block 210B（ql@0, qh@128, scales@192, d@208） */
    void strata_ace_dq_q6_k(const unsigned char* vx, long long ibs, unsigned short* yy, int tid) {
        const unsigned char* b = vx + (size_t)ibs * 210;
        const float d = k_f16_to_f32(strata_ace_ld_u16(b + 208));
        for (int tt = tid; tt < 64; tt += 32) {
            const int ip = tt / 32;
            const int il = tt - 32 * ip;
            const int is = 8 * ip + il / 16;
            unsigned short* y = yy + 128 * ip + il;
            const unsigned char* ql = b + 64 * ip + il;
            const unsigned char qh = b[128 + 32 * ip + il];
            const signed char* sc = (const signed char*)(b + 192 + is);
            y[0]  = (unsigned short)k_f32_to_f16(d * (float)sc[0] * (float)((int)((ql[0]  & 0x0F) | (((qh >> 0) & 3) << 4)) - 32));
            y[32] = (unsigned short)k_f32_to_f16(d * (float)sc[2] * (float)((int)((ql[32] & 0x0F) | (((qh >> 2) & 3) << 4)) - 32));
            y[64] = (unsigned short)k_f32_to_f16(d * (float)sc[4] * (float)((int)((ql[0]  >> 4) | (((qh >> 4) & 3) << 4)) - 32));
            y[96] = (unsigned short)k_f32_to_f16(d * (float)sc[6] * (float)((int)((ql[32] >> 4) | (((qh >> 6) & 3) << 4)) - 32));
        }
    }
    /* ty=23 IQ4_XS: block 136B（d@0, scales_h@2, scales_l@4, qs@8） */
    void strata_ace_dq_iq4_xs(const unsigned char* vx, long long ibs, unsigned short* yy, int tid) {
        const unsigned char* b = vx + (size_t)ibs * 136;
        const int il = tid / 8;
        const int ib = tid % 8;
        unsigned short* y = yy + 32 * ib + 4 * il;
        const unsigned char* q4 = b + 8 + 16 * ib + 4 * il;
        const unsigned int sh = (unsigned int)strata_ace_ld_u16(b + 2);
        const int sc = (int)(((b[4 + ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4));
        const float d = k_f16_to_f32(strata_ace_ld_u16(b)) * (float)(sc - 32);
        for (int j = 0; j < 4; ++j) {
            y[j + 0] = (unsigned short)k_f32_to_f16(d * (float)strata_ace_iq4nl_val(q4[j] & 0x0F));
            y[j + 16] = (unsigned short)k_f32_to_f16(d * (float)strata_ace_iq4nl_val(q4[j] >> 4));
        }
    }
    void strata_ace_dequant_f16(int ty, const unsigned char* vx, long long ibs, unsigned short* yy, int tid) {
        if (ty == 12) strata_ace_dq_q4_k(vx, ibs, yy, tid);
        else if (ty == 13) strata_ace_dq_q5_k(vx, ibs, yy, tid);
        else if (ty == 14) strata_ace_dq_q6_k(vx, ibs, yy, tid);
        else if (ty == 23) strata_ace_dq_iq4_xs(vx, ibs, yy, tid);
    }
    /* 9q：embed_rows_kernel 的 dq_dispatch<float> 路径（输出 fp32，不经 fp16 舍入）。
     * 与上面 half 版同一解码公式，仅去掉 k_f32_to_f16；float 乘减由 JIT 的 hipcc
     * 按原生相同收缩规则编译，逐位一致性由 embed_rows 逐位测试验证。 */
    void strata_ace_dq_f32_q4_k(const unsigned char* vx, long long ibs, float* yy, int tid) {
        const unsigned char* b = vx + (size_t)ibs * 144;
        const int il = tid / 8;
        const int ir = tid % 8;
        const int is = 2 * il;
        const float dall = k_f16_to_f32(strata_ace_ld_u16(b));
        const float dmin = k_f16_to_f32(strata_ace_ld_u16(b + 2));
        const unsigned char* q = b + 16 + 32 * il + 4 * ir;
        int sc; int m;
        strata_ace_dq_scale_min(is + 0, b + 4, &sc, &m);
        const float d1 = dall * (float)sc;
        const float m1 = dmin * (float)m;
        strata_ace_dq_scale_min(is + 1, b + 4, &sc, &m);
        const float d2 = dall * (float)sc;
        const float m2 = dmin * (float)m;
        float* y = yy + 64 * il + 4 * ir;
        for (int l = 0; l < 4; ++l) {
            y[l + 0] = d1 * (float)(q[l] & 0x0F) - m1;
            y[l + 32] = d2 * (float)(q[l] >> 4) - m2;
        }
    }
    void strata_ace_dq_f32_q5_k(const unsigned char* vx, long long ibs, float* yy, int tid) {
        const unsigned char* b = vx + (size_t)ibs * 176;
        const float dall = k_f16_to_f32(strata_ace_ld_u16(b));
        const float dmin = k_f16_to_f32(strata_ace_ld_u16(b + 2));
        for (int tt = tid; tt < 64; tt += 32) {
            const int il = tt / 16;
            const int ir = tt % 16;
            const int is = 2 * il;
            float* y = yy + 64 * il + 2 * ir;
            const unsigned char* ql = b + 48 + 32 * il + 2 * ir;
            const unsigned char* qh = b + 16 + 2 * ir;
            int sc; int m;
            strata_ace_dq_scale_min(is + 0, b + 4, &sc, &m);
            const float d1 = dall * (float)sc;
            const float m1 = dmin * (float)m;
            strata_ace_dq_scale_min(is + 1, b + 4, &sc, &m);
            const float d2 = dall * (float)sc;
            const float m2 = dmin * (float)m;
            int hm = 1 << (2 * il);
            y[0] = d1 * (float)((ql[0] & 0x0F) + ((qh[0] & hm) ? 16 : 0)) - m1;
            y[1] = d1 * (float)((ql[1] & 0x0F) + ((qh[1] & hm) ? 16 : 0)) - m1;
            hm <<= 1;
            y[32] = d2 * (float)((ql[0] >> 4) + ((qh[0] & hm) ? 16 : 0)) - m2;
            y[33] = d2 * (float)((ql[1] >> 4) + ((qh[1] & hm) ? 16 : 0)) - m2;
        }
    }
    void strata_ace_dq_f32_q6_k(const unsigned char* vx, long long ibs, float* yy, int tid) {
        const unsigned char* b = vx + (size_t)ibs * 210;
        const float d = k_f16_to_f32(strata_ace_ld_u16(b + 208));
        for (int tt = tid; tt < 64; tt += 32) {
            const int ip = tt / 32;
            const int il = tt - 32 * ip;
            const int is = 8 * ip + il / 16;
            float* y = yy + 128 * ip + il;
            const unsigned char* ql = b + 64 * ip + il;
            const unsigned char qh = b[128 + 32 * ip + il];
            const signed char* sc = (const signed char*)(b + 192 + is);
            y[0]  = d * (float)sc[0] * (float)((int)((ql[0]  & 0x0F) | (((qh >> 0) & 3) << 4)) - 32);
            y[32] = d * (float)sc[2] * (float)((int)((ql[32] & 0x0F) | (((qh >> 2) & 3) << 4)) - 32);
            y[64] = d * (float)sc[4] * (float)((int)((ql[0]  >> 4) | (((qh >> 4) & 3) << 4)) - 32);
            y[96] = d * (float)sc[6] * (float)((int)((ql[32] >> 4) | (((qh >> 6) & 3) << 4)) - 32);
        }
    }
    void strata_ace_dq_f32_iq4_xs(const unsigned char* vx, long long ibs, float* yy, int tid) {
        const unsigned char* b = vx + (size_t)ibs * 136;
        const int il = tid / 8;
        const int ib = tid % 8;
        float* y = yy + 32 * ib + 4 * il;
        const unsigned char* q4 = b + 8 + 16 * ib + 4 * il;
        const unsigned int sh = (unsigned int)strata_ace_ld_u16(b + 2);
        const int sc = (int)(((b[4 + ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4));
        const float d = k_f16_to_f32(strata_ace_ld_u16(b)) * (float)(sc - 32);
        for (int j = 0; j < 4; ++j) {
            y[j + 0] = d * (float)strata_ace_iq4nl_val(q4[j] & 0x0F);
            y[j + 16] = d * (float)strata_ace_iq4nl_val(q4[j] >> 4);
        }
    }
    void strata_ace_embed_f32(int ty, const unsigned char* vx, long long ibs, float* yy, int tid) {
        if (ty == 12) strata_ace_dq_f32_q4_k(vx, ibs, yy, tid);
        else if (ty == 13) strata_ace_dq_f32_q5_k(vx, ibs, yy, tid);
        else if (ty == 14) strata_ace_dq_f32_q6_k(vx, ibs, yy, tid);
        else if (ty == 23) strata_ace_dq_f32_iq4_xs(vx, ibs, yy, tid);
    }
)

/* 静态库链接锚点：本翻译单元只含 ACE_DEVICE_LIB（无 getter 被网关直接引用）。
 * 若网关不引用本目标的任何符号，链接器会从 libstrata_kernels.a 丢弃
 * ace_kernels.c.o，导致设备库 constructor 未执行、GPU JIT 缺少公共 helper。
 * register_hot_kernels() 显式调用本空函数，确保设备库在 main 前完成注册。 */
void strata_ace_kernels_devlib_pullin(void) {}

ACE_DEVICE_LIB(strata_ace_sampler,
    typedef struct {
        const float* logits;
        int n_vocab;
        const int* history;
        int history_len;
        int top_k;
        float top_p;
        float min_p;
        float temperature;
        int min_keep;
        int penalty_last_n;
        float penalty_repeat;
        float penalty_freq;
        float penalty_present;
        unsigned long long seed;
        unsigned long long counter;
        int greedy;
        const float* logit_bias;
        int gumbel;
        int pmin;
        int plen;
        int* out;
    } strata_ace_sampler_greedy_args_t;

    static int strata_ace_sampler_hist_count(const int* h, int n, int v) {
        int c = 0;
        for (int i = 0; i < n; ++i) if (h[i] == v) ++c;
        return c;
    }

    static unsigned int strata_ace_sampler_umulhi(unsigned int a, unsigned int b) {
        unsigned long long p = (unsigned long long) a * (unsigned long long) b;
        return (unsigned int) (p >> 32);
    }

    /* Philox 4x32-10：与原生实现一致，流只依赖 (seed, counter)。 */
    static float strata_ace_sampler_philox_uniform(unsigned long long seed, unsigned long long counter) {
        unsigned int c0 = (unsigned int) counter;
        unsigned int c1 = (unsigned int) (counter >> 32);
        unsigned int c2 = (unsigned int) seed;
        unsigned int c3 = (unsigned int) (seed >> 32);
        for (int i = 0; i < 10; ++i) {
            const unsigned int hi0 = strata_ace_sampler_umulhi(0x9E3779B9u, c0);
            const unsigned int hi1 = strata_ace_sampler_umulhi(0xBB67AE85u, c2);
            const unsigned int lo0 = 0x9E3779B9u * c0;
            const unsigned int lo1 = 0xBB67AE85u * c2;
            const unsigned int n0 = hi1 ^ c1 ^ (unsigned int) i;
            const unsigned int n1 = lo1;
            const unsigned int n2 = hi0 ^ c3;
            const unsigned int n3 = lo0;
            c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        }
        return (float) (c0 >> 8) * (1.0f / 16777216.0f);
    }

    static double strata_ace_sampler_gumbel_exp(unsigned long long seed, unsigned long long counter, unsigned int token) {
        unsigned long long z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^
                               ((unsigned long long) token * 0xD1B54A32D192ED03ull);
        z += 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        const double u = ((double) (z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        return -(double) klog((float) u);
    }
)

ACE_DEVICE_LIB(strata_ace_prefill_kv,
    typedef struct {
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
    } strata_ace_prefill_kv_append_args_t;
)
