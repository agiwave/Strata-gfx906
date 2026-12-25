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
        float acc = 0.0f;
        acc = k_fma(strata_ace_u32_as_f32(a << 16), x[0], acc);
        acc = k_fma(strata_ace_u32_as_f32(a & 0xffff0000u), x[1], acc);
        acc = k_fma(strata_ace_u32_as_f32(b << 16), x[2], acc);
        acc = k_fma(strata_ace_u32_as_f32(b & 0xffff0000u), x[3], acc);
        acc = k_fma(strata_ace_u32_as_f32(c << 16), x[4], acc);
        acc = k_fma(strata_ace_u32_as_f32(c & 0xffff0000u), x[5], acc);
        acc = k_fma(strata_ace_u32_as_f32(d << 16), x[6], acc);
        acc = k_fma(strata_ace_u32_as_f32(d & 0xffff0000u), x[7], acc);
        return acc;
    }
    /* 8-lane 子组 XOR 归约（4, 2, 1），与原生 xor8 一致 */
    float strata_ace_xor8(float v) {
        v += k_shuffle_xor_w(v, 4, 8);
        v += k_shuffle_xor_w(v, 2, 8);
        v += k_shuffle_xor_w(v, 1, 8);
        return v;
    }
    unsigned int strata_ace_ld_u32(const unsigned char* p) {
        return (unsigned int)p[0] | ((unsigned int)p[1] << 8) |
               ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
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
        for (int g = BID_X; g < total_groups; g += grid_blocks) {
            const int row0 = (g * 4 + warp) * R;
            if (row0 >= n_out) continue;
            float tmp[4][8];
            for (int r = 0; r < R; ++r)
                for (int j = 0; j < ncols; ++j) tmp[r][j] = 0.0f;
            for (int kbx = blk0; kbx < nb; kbx += BPIW) {
                int wv[4][8];
                float d0[4];
                for (int r = 0; r < R; ++r) {
                    if (row0 + r < n_out) {
                        const unsigned char* p = (const unsigned char*)qs +
                            (long long)(row0 + r) * row_stride + (long long)kbx * 32 + (32 / L) * sub;
                        for (int i = 0; i < NI; ++i)
                            wv[r][i] = (int)strata_ace_ld_u32(p + 4 * i);
                        d0[r] = k_f16_to_f32(dpl[(long long)(row0 + r) * nb + kbx]);
                    } else {
                        for (int i = 0; i < NI; ++i) wv[r][i] = 0;
                        d0[r] = 0.0f;
                    }
                }
                for (int j = 0; j < ncols; ++j) {
                    const unsigned char* xb = x + ((long long)j * x_stride + kbx) * 36;
                    const unsigned char* u = xb + 4 + 4 * NI * sub;
                    int uv[8];
                    for (int i = 0; i < NI; ++i) uv[i] = (int)strata_ace_ld_u32(u + 4 * i);
                    const float d1 = k_f16_to_f32((unsigned short)(xb[0] | ((unsigned short)xb[1] << 8)));
                    for (int r = 0; r < R; ++r) {
                        if (row0 + r < n_out) {
                            int sumi = 0;
                            for (int i = 0; i < NI; ++i) sumi = k_dot4_i8(wv[r][i], uv[i], sumi);
                            tmp[r][j] += d0[r] * d1 * (float)sumi;
                        }
                    }
                }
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
        int r = acc;
        for (int i = 0; i < 4; ++i) {
            int va = (a >> (8 * i)) & 0xff;
            int vb = (b >> (8 * i)) & 0xff;
            if (va >= 128) va -= 256;
            if (vb >= 128) vb -= 256;
            r += va * vb;
        }
        return r;
    }
    int strata_ace_bytesum2(int a, int b) {
        return strata_ace_dp4a(0x01010101, a, strata_ace_dp4a(0x01010101, b, 0));
    }
    unsigned short strata_ace_ld_u16(const unsigned char* p) {
        return (unsigned short)((unsigned int)p[0] | ((unsigned int)p[1] << 8));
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
        for (int i = 0; i < 2; ++i) {
            const unsigned char* q8 = xq + (size_t)(kbx * 8 + bq8_offset + i) * 36;
            d8[i] = k_f16_to_f32(strata_ace_ld_u16(q8));
            u[2 * i + 0] = (int)strata_ace_ld_u32(q8 + 4 + 4 * j);
            u[2 * i + 1] = (int)strata_ace_ld_u32(q8 + 4 + 4 * (j + 4));
        }
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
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
        for (int i = 0; i < 2; ++i) {
            const unsigned char* q8 = xq + (size_t)(kbx * 8 + bq8_offset + i) * 36;
            d8[i] = k_f16_to_f32(strata_ace_ld_u16(q8));
            u[2 * i + 0] = (int)strata_ace_ld_u32(q8 + 4 + 4 * j);
            u[2 * i + 1] = (int)strata_ace_ld_u32(q8 + 4 + 4 * (j + 4));
        }
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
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
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 8;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        const int vl = (int)strata_ace_ld_u32(b + 4 * iqs);
        const int vh = (int)(strata_ace_ld_u32(b + 128 + 4 * (8 * (iqs / 16) + iqs % 8)) >> vh_shift);
        const unsigned char* scales = b + 192 + scale_offset;
        int vi[2];
        int sc[2];
        for (int i = 0; i < 2; ++i) {
            sc[i] = (int)(signed char)scales[4 * i];
            const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
            vi[i] = strata_ace_vsubss4(vil | vih, 0x20202020);
        }
        const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        float sumf = 0.0f;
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
    int strata_ace_iq4xs_pack(unsigned int a, int odd) {
        unsigned int r = 0u;
        for (int k = 0; k < 4; ++k) {
            const int byte = (int)((a >> (8 * k)) & 0xffu);
            const int idx = odd ? ((byte >> 4) & 15) : (byte & 15);
            r |= ((unsigned int)(strata_ace_iq4nl_val(idx) & 0xff)) << (8 * k);
        }
        return (int)r;
    }
    float strata_ace_dot_iq4xs(const unsigned char* row, const unsigned char* xq,
                               int kbx, int iqs) {
        const unsigned char* b = row + (size_t)kbx * 136;
        const unsigned char* q = b + 8 + 4 * iqs;
        const unsigned char* q8blk = xq + (size_t)(kbx * 8 + iqs / 4) * 36;
        int sumi = 0;
        for (int j = 0; j < 4; ++j) {
            const unsigned int a = strata_ace_ld_u32(q + 4 * j);
            const int vx = strata_ace_iq4xs_pack(a, 0);
            const int vy = strata_ace_iq4xs_pack(a, 1);
            const int u0 = (int)strata_ace_ld_u32(q8blk + 4 + 4 * j);
            const int u1 = (int)strata_ace_ld_u32(q8blk + 4 + 4 * (j + 4));
            sumi = strata_ace_dp4a(vx, u0, sumi);
            sumi = strata_ace_dp4a(vy, u1, sumi);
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

/* ============================================================================
 * GDN 递推 + 输出归一化（对齐 strata::kernels::gdn_step_norm_multi）
 *
 * 几何：grid=(h_v), block=(S, 4)（S=128，4 个 row-group，每线程 32 行 state 常驻寄存器）。
 * state[r][head][col] = state[r * h_v * S + head * S + col]；
 * h[t] = [q(S*h_k) | k(S*h_k) | v(S*h_v)]，C = 2*S*h_k + S*h_v；
 * gate/beta[t][head]，z[t][head*S+col]，gamma[col]，y[t][head*S+col]。
 * 每个 token：g=exp(gate)、kv=sum_r s[r]*k[r]、delta=(v-g*kv)*beta、
 * s[r]=g*s[r]+k[r]*delta、o=sum_r s[r]*q[r]，
 * oc=o*rsqrt(S)、scale=rsqrt(sum(oc^2)/S+eps)、y=oc*scale*gamma*sigmoid(z)。
 * ============================================================================ */
/* 参数顺序与 Strata 原生 gdn_step_norm_multi_kernel 的前 14 个参数逐位一致，
 * 因而 ACE 统一网关可直接零拷贝转发原生启动参数，无需任何参数重排。 */
ACE_KERNEL(ace_gdn_step_norm_multi,
    void ace_gdn_step_norm_multi(float* state, const float* h, int C,
                                 const float* gate, const float* beta, const float* z,
                                 const float* gamma, float eps, float* y,
                                 int h_k, int h_v, int n_tok_arg,
                                 const int* n_keep, int t_out_begin) {
        (void)n_keep;
        (void)t_out_begin;
        const int S = 128;
        const int pair_mode = 0;   /* STRATA_GDN_PAIR_GROUPED 关闭时的默认 head 配对 */
        const int col = LID_X;
        const int rg = LID_Y;
        const int head = BID_X;
        const int RPG = S / 4;
        const int qh = pair_mode ? (head / (h_v / h_k)) : (head % h_k);
        const int qk = S * h_k;
        const int value_dim = S * h_v;
        const int row_stride = h_v * S;

        ACE_SHARED(float, sk, 256);     /* sk[2][S] 双缓冲预取 */
        ACE_SHARED(float, sq, 256);
        ACE_SHARED(float, red_kv, 512);
        ACE_SHARED(float, red_o, 512);
        ACE_SHARED(float, wsum, 4);

        float* base = state + ((size_t)(rg * RPG) * h_v + head) * S + col;
        const float gam = (rg == 0) ? gamma[col] : 0.0f;
        float s[32];
        for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];

        if (rg == 0) sk[col] = h[qk + qh * S + col];
        else if (rg == 1) sq[col] = h[qh * S + col];

        for (int t = 0; t < n_tok_arg; ++t) {
            const int cur = t & 1;
            const int nxt = (t + 1) & 1;
            const float* ht = h + (size_t)t * C;
            BARRIER();
            if (t + 1 < n_tok_arg) {
                const float* ht_next = ht + C;
                if (rg == 0) sk[nxt * 128 + col] = ht_next[qk + qh * S + col];
                else if (rg == 1) sq[nxt * 128 + col] = ht_next[qh * S + col];
            }

            const float g = strata_ace_exp_fast(gate[(size_t)t * h_v + head]);
            float kv = 0.0f;
            for (int r = 0; r < RPG; ++r) kv = k_fma(s[r], sk[cur * 128 + rg * RPG + r], kv);
            red_kv[rg * 128 + col] = kv;
            BARRIER();
            const float kv_col = red_kv[col] + red_kv[S + col] +
                                 red_kv[2 * S + col] + red_kv[3 * S + col];
            const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t)t * h_v + head];

            float o = 0.0f;
            for (int r = 0; r < RPG; ++r) {
                s[r] = k_fma(g, s[r], sk[cur * 128 + rg * RPG + r] * delta);
                o = k_fma(s[r], sq[cur * 128 + rg * RPG + r], o);
            }
            red_o[rg * 128 + col] = o;
            BARRIER();
            float oc = 0.0f;
            float sq_part = 0.0f;
            if (rg == 0) {
                oc = (red_o[col] + red_o[S + col] + red_o[2 * S + col] + red_o[3 * S + col]) * krsqrt((float)S);
                sq_part = oc * oc;
            }
            for (int o2 = 16; o2 > 0; o2 >>= 1)
                sq_part += strata_ace_shfl_xor(sq_part, o2);
            if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
            BARRIER();
            if (rg == 0) {
                const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
                const float scale = krsqrt(ss / (float)S + eps);
                const float zz = z[(size_t)t * value_dim + head * S + col];
                y[(size_t)t * value_dim + head * S + col] =
                    oc * scale * gam * strata_ace_sigmoid(zz);
            }
        }
        /* 与原生 gdn_step_norm_multi_kernel<true,false> 一致：ALL_OUT 路径不写回 state，
         * state 由 gdn_step_commit 单独提交，避免破坏窗口/并行提交语义。 */
        (void)base;
    }
)

/* ============================================================================
 * 第六批：GDN groups 路径（原生 gdn_step_norm_multi_kernel<ALL_OUT,Q> 逐位移植）
 *
 * 生产 batch decode（STRATA_BATCH_GDN_GROUPS=1 默认开启）走 groups 路径：
 * grid=(h_v, n_groups)、block=(S,4)，第 1 参 state=nullptr，每组从
 * grp.state[gi] 重指派、T/n_keep 取 grp.ntok/keep（verify_kernels.cu:589-600
 * 的 groups 分支）。4 个模板实例（ALL_OUT x Q）共享本内核：all_out/qout
 * 运行期分支与模板版数值等价——
 *   all_out=1 窗口形态（n=T、只写 y、不写回 state）；
 *   all_out=0 commit 形态（n=*n_keep、写回 state、y 可为 scratch）；
 *   qout=1 融合 q8_1 输出（gdn_q8_1_store：XOR 树 amax/sum、d=amax/127、
 *          roundf(xi/d) 量化、ds=(d,sum) fp16 对）。
 * q8_1 的 sum 累加链经 strata_ace_fadd_rn（contract(off)）阻断 fma 融合，
 * 与原生 gdn_q8_1_store 的 #pragma clang fp contract(off) 区逐位等价
 * （原生注释：xi 为乘积时 fma(a,b,shfl) 会让首个和舍入不同）。
 * state 写回恒为 FP32：STRATA_GDN_STATE_ROUND（质量探针）由网关 filter 拒绝。
 * ============================================================================ */
ACE_KERNEL(ace_gdn_step_norm_groups,
    void ace_gdn_step_norm_groups(strata_ace_gdn_t a) {
        const int S = 128;
        const int RPG = 32;              /* S / RG，RG=4 row-group */
        float* state = a.state;
        const float* hbuf = a.hbuf;
        const float* gate = a.gate;
        const float* beta = a.beta;
        const float* z = a.z;
        const float* gamma = a.gamma;
        float* y = a.y;
        strata_ace_gdn_q81_t* xq = (strata_ace_gdn_q81_t*)a.xq;
        const int C = a.C;
        const int h_k = a.h_k;
        const int h_v = a.h_v;
        int ntok = a.ntok;
        const int* n_keep = a.n_keep;
        const int t_out_begin = a.t_out_begin;
        const int all_out = a.all_out;
        const int qout = a.qout;
        if (a.grp_n > 0) {               /* groups 形态：blockIdx.y = 组号 */
            const int gi = BID_Y;
            const int f = a.grp_first[gi];
            state = a.grp_state[gi];
            hbuf += (size_t) f * C;
            gate += (size_t) f * h_v;
            beta += (size_t) f * h_v;
            z += (size_t) f * S * h_v;
            y += (size_t) f * S * h_v;
            if (qout && xq) xq += (size_t) f * (size_t) (S * h_v / 32);
            ntok = a.grp_ntok[gi];
            n_keep = a.grp_keep[gi];
        }
        ACE_SHARED(float, sk, 256);      /* sk[2][S] 双缓冲预取 */
        ACE_SHARED(float, sq, 256);
        ACE_SHARED(float, red_kv, 512);
        ACE_SHARED(float, red_o, 512);
        ACE_SHARED(float, wsum, 4);
        const int head = BID_X;
        const int col = LID_X;
        const int rg = LID_Y;
        const int qh = head % h_k;       /* STRATA_GDN_PAIR_GROUPED 关闭时的默认 head 配对 */
        const int qk = S * h_k;          /* q at [0, qk), k at [qk, 2qk), v at [2qk, ...) */
        const int value_dim = S * h_v;
        const int n = all_out ? ntok : (n_keep ? *n_keep : ntok);
        if (n > 0) {
            if (rg == 0) sk[col] = hbuf[qk + qh * S + col];
            else if (rg == 1 && (all_out || 0 >= t_out_begin)) sq[col] = hbuf[qh * S + col];
        }
        const float gam = (rg == 0) ? gamma[col] : 0.0f;
        float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
        const size_t row_stride = (size_t) h_v * S;
        float s[32];
        for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
        for (int t = 0; t < n; ++t) {
            /* ACE_KERNEL 宏实参内花括号不保护逗号（clang 预处理按参数分隔），
             * 内核体内禁止多声明符/顶层逗号——拆成独立语句 */
            const int cur = t & 1;
            const int nxt = (t + 1) & 1;
            const float* ht = hbuf + (size_t) t * C;
            const int need_out = all_out || (t >= t_out_begin);
            BARRIER();
            if (t + 1 < n) {
                const float* ht_next = ht + C;
                const int need_next = all_out || (t + 1 >= t_out_begin);
                if (rg == 0) sk[nxt * 128 + col] = ht_next[qk + qh * S + col];
                else if (rg == 1 && need_next) sq[nxt * 128 + col] = ht_next[qh * S + col];
            }
            const float g = strata_ace_exp_fast(gate[(size_t) t * h_v + head]);
            float kv = 0.0f;
            for (int r = 0; r < RPG; ++r) kv = k_fma(s[r], sk[cur * 128 + rg * RPG + r], kv);
            red_kv[rg * 128 + col] = kv;
            BARRIER();
            const float kv_col = red_kv[col] + red_kv[128 + col] +
                                 red_kv[256 + col] + red_kv[384 + col];
            const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
            if (!need_out) {
                for (int r = 0; r < RPG; ++r) s[r] = k_fma(g, s[r], sk[cur * 128 + rg * RPG + r] * delta);
                continue;
            }
            float o = 0.0f;
            for (int r = 0; r < RPG; ++r) {
                s[r] = k_fma(g, s[r], sk[cur * 128 + rg * RPG + r] * delta);
                o = k_fma(s[r], sq[cur * 128 + rg * RPG + r], o);
            }
            red_o[rg * 128 + col] = o;
            BARRIER();
            float oc = 0.0f;
            float sq_part = 0.0f;
            if (rg == 0) {
                oc = (red_o[col] + red_o[128 + col] + red_o[256 + col] + red_o[384 + col]) * krsqrt((float) S);
                sq_part = oc * oc;
            }
            /* 所有线程都参与 shuffle（原生注释：放进 rg==0 分支内曾在
             * gfx1151 的 hipcc 上给 3% 输出带来另一种舍入） */
            for (int o2 = 16; o2 > 0; o2 >>= 1)
                sq_part += strata_ace_shfl_xor(sq_part, o2);
            if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
            BARRIER();
            if (rg == 0) {
                const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
                const float scale = krsqrt(ss / (float) S + a.eps);
                const float zz = z[(size_t) t * value_dim + head * S + col];
                const float yv = oc * scale * gam * strata_ace_sigmoid(zz);
                y[(size_t) t * value_dim + head * S + col] = yv;
                if (qout) {
                    /* gdn_q8_1_store：原生 contract(off) 区——amax 为 32-lane
                     * XOR 树最大（与原生 warp_max 同，有限值下序无关），
                     * sum 累加链逐位镜像原生 o=16..1 顺序且不得融合 */
                    const size_t idx = (size_t) (t - t_out_begin) * value_dim + head * S + col;
                    const float amax = strata_ace_warp_max_xor(kabs(yv));
                    float sum = yv;
                    for (int o = 16; o > 0; o >>= 1)
                        sum = strata_ace_fadd_rn(sum, strata_ace_shfl_xor(sum, o));
                    const float d = strata_ace_q8_1_finite(amax / 127.0f);
                    const int q = strata_ace_q8_1_quant(yv, d, amax);
                    xq[idx / 32].qs[idx % 32] = (signed char) q;
                    if (idx % 32 == 0) xq[idx / 32].ds = strata_ace_q8_1_ds(d, sum);
                }
            }
        }
        if (!all_out && n_keep && n > 0) {
            /* commit 形态写回 state（FP32 直接存储；round 探针已由 filter 拒绝） */
            for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
        }
    }
)

/* ============================================================================
 * 第七批：GDN conv_l2 族（gdn_conv_l2_multi_kernel + gdn_conv_l2_groups_kernel
 * 共享 gdn_conv_l2_body 的逐位镜像，单内核运行期 grp_n 分支承载两形态）。
 *
 * 原生语义（verify_kernels.cu gdn_conv_l2_body）：
 *   - 3 帧滑窗：win[j] = src<3 ? hist[c*3+src] : qkv[(src-3)*C+c]，src=t+j；
 *   - commit（单 token 解码步）先读 v1/v2/x 再写 hist（先读后写序保持一致）；
 *   - 4-tap 卷积 sum 为裸乘加表达式（不得改写为 fma/收缩形式——原生同为裸
 *     表达式，HIP fp-contract 行为一致已由第六批先例实证）；
 *   - SiLU 为除法形式 y = sum/(1+__expf(-sum))，与 step_norm 输出的乘积形式
 *     不同（sum/d 与 sum*(1/d) 双重舍入差可达 1 ULP），必须保持除法；
 *   - bx<qk_heads 时对 128 维做 L2 归一化：4 warp 内 sq 平方和 XOR 树
 *     （o=16..1）→ lane0 写 part[warp] → __syncthreads → part[0..3] 求和
 *     → y *= rsqrtf(ss+eps)。
 *
 * 启动形态：
 *   multi： grid=(C/128, n_tok), block=128，t = t_begin + BID_Y；
 *   groups：grid=(C/128, n, max_tok)，g=BID_Y、t=BID_Z，
 *           t>=grp_ntok[g] 早退（块一致分支，BARRIER 无发散），
 *           off=grp_first[g]*C、hist=grp_conv[g]、t_begin=0。
 * 注意：ACE_KERNEL 宏实参内花括号不保护顶层逗号——v0/v1/v2 拆独立语句；
 *       T/T2 为 ACE #define 保留泛型宏，字段名已避开。
 * ============================================================================ */
ACE_KERNEL(ace_gdn_conv_l2,

    void ace_gdn_conv_l2(strata_ace_conv_t a) {
        const int S = 128;
        ACE_SHARED(float, part, 4);

        const int bx = BID_X;
        const int c = bx * S + LID_X;

        float* hist;
        const float* qkv;
        const float* w = a.w;
        float* h;
        int t;
        if (a.grp_n > 0) {
            const int g = BID_Y;
            if (BID_Z >= a.grp_ntok[g]) return;
            const size_t off = (size_t) a.grp_first[g] * a.C;
            hist = a.grp_conv[g];
            qkv = a.qkv + off;
            h = a.h + off;
            t = BID_Z;
        } else {
            hist = a.hist;
            qkv = a.qkv;
            h = a.h;
            t = a.t_begin + BID_Y;
        }

        float win[3];
        for (int j = 0; j < 3; ++j) {
            const int src = t + j;
            win[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * a.C + c];
        }
        const float v0 = win[0];
        const float v1 = win[1];
        const float v2 = win[2];
        const float x = qkv[(size_t) t * a.C + c];

        if (a.commit) {
            hist[c * 3] = v1;
            hist[c * 3 + 1] = v2;
            hist[c * 3 + 2] = x;
        }

        /* 4-tap 卷积：与原生同形裸表达式（不得收缩为 fma） */
        const float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];

        /* SiLU：除法形式（与原生 __expf 除法逐位一致） */
        float y = sum / (1.0f + strata_ace_exp_fast(-sum));

        if (bx < a.qk_heads) {
            float sq = y * y;
            for (int o = 16; o > 0; o >>= 1)
                sq += strata_ace_shfl_xor(sq, o);
            if ((LID_X & 31) == 0) part[LID_X >> 5] = sq;
            BARRIER();
            const float ss = part[0] + part[1] + part[2] + part[3];
            y = y * krsqrt(ss + a.eps);
        }

        h[(size_t) t * a.C + c] = y;
    }
)

/* ============================================================================
 * 第八批：GDN ab 投影 + prefill GDN 小内核族（Qwen4 实测启动清单收敛：
 * 只迁 Qwen4 实际启动的内核，迁移表其余实例不启动、无需迁移）。
 *
 * ace_gdn_ab：gdn_ab_multi_kernel<NARROW,true> 的逐位镜像（通用循环路径，
 * 三条原生路径按位一致故单路径承载全部实例；NARROW 由 max_t 承载）。
 *   row = bx*2 + warp（0..2*h_v-1，前 h_v 为 alpha、后 h_v 为 beta）；
 *   bf16 权重左移 16 位还原 fp32，与 x 的 8-fma 链逐 token 累加（k_fma）；
 *   32-lane XOR 树（o=16..1 裸加，与原生 += shfl 一致）；
 *   beta = 1/(1+expf(-a))（除法形式）；gate = softplus(a+dt)*ssm_a，
 *   softplus = v>20 ? v : log1pf(expf(v))。
 *
 * ace_gdn_gates4 / ace_gdn_conv_pre / ace_gdn_l2_pre：strata::prefill 的
 * prefill GDN 三内核，编译期几何烘入 q4_lite（static_assert 强制：
 * S=128、HK=16、HV=32 -> HV4=8、C=2*128*16+128*32=8192），filter 校验
 * kCompiledGeometry 与烘焙值一致，不一致回退原生（broadcast 先例）。
 * 注意：ACE_KERNEL 宏实参内花括号不保护顶层逗号；T/T2 为保留泛型宏。
 * ============================================================================ */
ACE_KERNEL(ace_gdn_ab,

    void ace_gdn_ab(strata_ace_ab_t a) {
        const int row = BID_X * 2 + (LID_X >> 5);
        const int lane = LID_X & 31;
        if (row >= 2 * a.h_v) return;
        const int is_beta = row >= a.h_v;
        const int r = is_beta ? row - a.h_v : row;
        const int nt = a.t_n < a.max_t ? a.t_n : a.max_t;   /* EXACT_T=false: t < min(T, MAX_T) */
        const unsigned int* wu = (const unsigned int*)((const unsigned short*)(is_beta ? a.wb : a.wa) + (size_t) r * a.n);
        float acc[8];
        for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
        /* 通用循环路径：j = lane, lane+32, ... < n/8，每步 16B 权重（8 个 bf16）
         * 与两个 float4 激活，8-fma 链（pass 升序、token 内层——与原生一致） */
        /* uint32 视角下 8 个 bf16 = 4 个字：wu[j*4 .. j*4+3]（= 原生 uint4 w4[j]
         * 的 16 字节）。注意不是 j*2——word w 只含元素 2w/2w+1，j*2 会错位到 4j。 */
        for (int j = lane; j < a.n / 8; j += 32) {
            const unsigned int w0 = wu[j * 4];
            const unsigned int w1 = wu[j * 4 + 1];
            const unsigned int w2 = wu[j * 4 + 2];
            const unsigned int w3 = wu[j * 4 + 3];
            for (int t = 0; t < nt; ++t) {
                const float* xt = a.x + (size_t) t * a.n + j * 8;
                float av = acc[t];
                av = k_fma(strata_ace_u32_as_f32(w0 << 16), xt[0], av);
                av = k_fma(strata_ace_u32_as_f32(w0 & 0xffff0000u), xt[1], av);
                av = k_fma(strata_ace_u32_as_f32(w1 << 16), xt[2], av);
                av = k_fma(strata_ace_u32_as_f32(w1 & 0xffff0000u), xt[3], av);
                av = k_fma(strata_ace_u32_as_f32(w2 << 16), xt[4], av);
                av = k_fma(strata_ace_u32_as_f32(w2 & 0xffff0000u), xt[5], av);
                av = k_fma(strata_ace_u32_as_f32(w3 << 16), xt[6], av);
                av = k_fma(strata_ace_u32_as_f32(w3 & 0xffff0000u), xt[7], av);
                acc[t] = av;
            }
        }
        for (int t = 0; t < nt; ++t) {
            float v = acc[t];
            for (int o = 16; o > 0; o >>= 1)
                v += strata_ace_shfl_xor(v, o);
            if (lane != 0) continue;
            if (is_beta) {
                a.beta[(size_t) t * a.h_v + r] = 1.0f / (1.0f + strata_ace_exp_fast(-v));
            } else {
                const float vv = v + a.dt[r];
                const float sp = vv > 20.0f ? vv : log1pf(strata_ace_exp_fast(vv));
                a.gate[(size_t) t * a.h_v + r] = sp * a.ssm_a[r];
            }
        }
    }
)

ACE_KERNEL(ace_gdn_gates4,

    void ace_gdn_gates4(const float* ab, const float* dt, const float* ssm_a,
                        float* gate, float* beta, long long tn) {
        /* HV=32 烘入（q4_lite）：HV4=8，float4 视角等价于连续 4 个 float */
        const long long i = (long long) BID_X * 256 + LID_X;
        if (i >= tn * 8) return;
        const long long t = i / 8;
        const int h = (int) (i % 8) * 4;
        /* ab 为 (T, 2, HV) float：原生 float4 下标 ab[t*2*HV4+h4] 的 float
         * 偏移 = (t*16+h4)*4 = 64t + h（h=4*h4）；beta 段再 +HV=32 */
        const float* a4 = ab + t * 64 + h;
        const float* b4 = ab + t * 64 + 32 + h;
        for (int q = 0; q < 4; ++q) {
            const float v = a4[q] + dt[h + q];
            const float g = (v > 20.0f ? v : log1pf(strata_ace_exp_fast(v))) * ssm_a[h + q];
            gate[i * 4 + q] = g;
            beta[i * 4 + q] = 1.0f / (1.0f + strata_ace_exp_fast(-b4[q]));
        }
    }
)

ACE_KERNEL(ace_gdn_conv_pre,

    void ace_gdn_conv_pre(float* hist, const float* qkv, const float* w, float* h, long long tn) {
        /* C=8192 烘入（q4_lite）；单线程逐通道走 T，4-tap 裸乘加 + SiLU 除法 */
        const int c = BID_X * 128 + LID_X;
        if (c >= 8192) return;
        float v0 = hist[c * 3];
        float v1 = hist[c * 3 + 1];
        float v2 = hist[c * 3 + 2];
        const float w0 = w[c * 4];
        const float w1 = w[c * 4 + 1];
        const float w2 = w[c * 4 + 2];
        const float w3 = w[c * 4 + 3];
        for (long long t = 0; t < tn; ++t) {
            const float x = qkv[(size_t) t * 8192 + c];
            const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
            h[(size_t) t * 8192 + c] = s / (1.0f + strata_ace_exp_fast(-s));
            v0 = v1;
            v1 = v2;
            v2 = x;
        }
        hist[c * 3] = v0;
        hist[c * 3 + 1] = v1;
        hist[c * 3 + 2] = v2;
    }
)

ACE_KERNEL(ace_gdn_l2_pre,

    void ace_gdn_l2_pre(float* h, float eps) {
        /* C=8192、S=128 烘入（q4_lite）；block (t, head)，q/k 头 2*HK=32 块 */
        ACE_SHARED(float, part, 4);
        float* x = h + (size_t) BID_Y * 8192 + BID_X * 128;
        const float v = x[LID_X];
        float sq = v * v;
        for (int o = 16; o > 0; o >>= 1)
            sq += strata_ace_shfl_xor(sq, o);
        if ((LID_X & 31) == 0) part[LID_X >> 5] = sq;
        BARRIER();
        const float ss = part[0] + part[1] + part[2] + part[3];
        x[LID_X] = v * krsqrt(ss + eps);
    }
)

/* ============================================================================
 * 8b：GDN prefill 递归两内核（STRATA_GDN_HEAD=1 + STRATA_GDN_PP=1 +
 * STRATA_GDN_NOY=1 的 gfx906 默认生产路径，gdn_recurrence_impl variant 1）。
 *
 * ace_gdn_rec_quad_pp：gdn_rec_quad_pp_kernel 逐位镜像（S23 PP 版）。
 * 几何烘入 q4_lite：S=128、HK=16、HV=32、C=8192、HT=4、QCB=32、QTH=128、
 * QRS=36、QPF=2（kCompiledGeometry 一致由网关 filter 校验）。
 * 与原生逐行对应：32 状态行寄存器 s[]、双缓冲 chunk 流水线（buffer = c&1）、
 * 8-lane 行组（g = lane>>3，原生 wave64 上为 4 个硬件 wave x 8 个逻辑组）、
 * 4 次 lane 广播求和（src0 / +8 / +16 / +24）、状态末写回。
 * 两处非算术差异（数值恒等，见函数内注释）：
 *  - 状态末写回不加 asm volatile("" : "+v")（原生为 VGPR 压力手段，语义无影响）；
 *  - pp 的双寄存器组交替（nt==HT 时 s/s2 交替）简化为单组原地更新——
 *    与基础版 gdn_rec_quad_kernel 相同，逐位语义一致。
 * ============================================================================ */
ACE_KERNEL(ace_gdn_rec_quad_pp,

    void ace_gdn_rec_quad_pp(float* state, const float* h,
                             const float* gate, const float* beta,
                             float* oc_out, long long Tlen) {
        /* 烘入几何（q4_lite）：S=128、HK=16、HV=32、C=8192、HT=4、QCB=32、
         * QTH=128、QRS=36、QPF=2；LDS：sqk 2*4*2*144 + sgb 2*2*4 + sv 2*4*32
         * = 3120 floats（原生 12480 B，静态 shared 均可容纳） */
        ACE_SHARED(float, sqk, (2 * 4 * 2 * 4 * 36));  /* [buffer][token][q|k][group][row padded] */
        ACE_SHARED(float, sgb, 2 * 2 * 4);             /* [buffer][gate|beta][token] */
        ACE_SHARED(float, sv, 2 * 4 * 32);             /* [buffer][token][column] */
        /* 注意：ACE_KERNEL 的 code 实参中一切逗号都是宏参数分隔符
         *（仅圆括号可保护；声明中的逗号必须拆成独立语句） */
        const int head = BID_X / 4;                    /* S/QCB = 128/32 = 4 */
        const int cb = BID_X % 4;
        const int tid = LID_X;
        const int lane = tid & 31;
        const int wave = tid >> 5;
        const int g = lane >> 3;
        const int cl = wave * 8 + (lane & 7);
        const int col = cb * 32 + cl;
        const int qh = head % 16;                      /* head % HK */
        float s[32];
        {
            const float* sb = state + (size_t) head * 128;
            const unsigned int voff = (unsigned int) ((g * 32) * 32 * 128 + col);
            for (int r = 0; r < 32; ++r) s[r] = sb[(size_t) r * 32 * 128 + voff];
        }
        float pf[2][4];                                /* QPF=2 个 float4 */
        float pv[4];
        float pgb = 0.0f;
        /* chunk c 的输入进寄存器：q/k（chunk 的 [token][q|k][S/4] 块第 tid+u*QTH
         * 个 float4）、组 0 lane 的列 v、tid<2*HT 线程的 gate/beta（token tid%HT） */
        {
            const long long t0 = 0;
            for (int u = 0; u < 2; ++u) {
                const int i = tid + u * 128;
                const int tt = i / (2 * 128 / 4);
                const int rem = i % (2 * 128 / 4);
                const int part = rem / (128 / 4);
                const int r4 = rem % (128 / 4);
                const long long t = t0 + tt;
                if (t < Tlen) {
                    const float* p = h + t * 8192 + (long long) part * 16 * 128 + qh * 128 + r4 * 4;
                    pf[u][0] = p[0]; pf[u][1] = p[1]; pf[u][2] = p[2]; pf[u][3] = p[3];
                } else {
                    pf[u][0] = pf[u][1] = pf[u][2] = pf[u][3] = 0.0f;
                }
            }
            if (g == 0) {
                for (int tt = 0; tt < 4; ++tt) {
                    const long long t = t0 + tt;
                    pv[tt] = t < Tlen ? h[t * 8192 + 2 * 16 * 128 + head * 128 + col] : 0.0f;
                }
            }
            if (tid < 2 * 4) {
                const long long t = t0 + (tid % 4);
                pgb = t < Tlen ? (tid < 4 ? gate : beta)[t * 32 + head] : 0.0f;
            }
        }
        const float rs_s = krsqrt(128.0f);             /* rsqrtf((float)S) */
        const int src0 = lane & 7;                     /* 组 0 中本列的 lane；组 j 为 src0+8j */
        const long long nch = (Tlen + 4 - 1) / 4;
        for (long long c = 0; c < nch; ++c) {
            const int b = (int) (c & 1);
            if (g == 0) {
                for (int tt = 0; tt < 4; ++tt) sv[b * 4 * 32 + tt * 32 + cl] = pv[tt];
            }
            for (int u = 0; u < 2; ++u) {
                const int i = tid + u * 128;
                const int tt = i / (2 * 128 / 4);
                const int rem = i % (2 * 128 / 4);
                const int part = rem / (128 / 4);
                const int r4 = rem % (128 / 4);
                const int row = r4 * 4;
                float* dst = &sqk[((b * 4 + tt) * 2 + part) * 4 * 36 + (row >> 5) * 36 + (row & 31)];
                dst[0] = pf[u][0]; dst[1] = pf[u][1]; dst[2] = pf[u][2]; dst[3] = pf[u][3];
            }
            if (tid < 2 * 4) sgb[(b * 2 + tid / 4) * 4 + tid % 4] = pgb;
            BARRIER();                                 /* chunk c 已入 shared */
            /* 预取下一 chunk（原生在 barrier 后、compute 前；寄存器写，顺序无关） */
            if (c + 1 < nch) {
                const long long t0 = (c + 1) * 4;
                for (int u = 0; u < 2; ++u) {
                    const int i = tid + u * 128;
                    const int tt = i / (2 * 128 / 4);
                    const int rem = i % (2 * 128 / 4);
                    const int part = rem / (128 / 4);
                    const int r4 = rem % (128 / 4);
                    const long long t = t0 + tt;
                    if (t < Tlen) {
                        const float* p = h + t * 8192 + (long long) part * 16 * 128 + qh * 128 + r4 * 4;
                        pf[u][0] = p[0]; pf[u][1] = p[1]; pf[u][2] = p[2]; pf[u][3] = p[3];
                    } else {
                        pf[u][0] = pf[u][1] = pf[u][2] = pf[u][3] = 0.0f;
                    }
                }
                if (g == 0) {
                    for (int tt = 0; tt < 4; ++tt) {
                        const long long t = t0 + tt;
                        pv[tt] = t < Tlen ? h[t * 8192 + 2 * 16 * 128 + head * 128 + col] : 0.0f;
                    }
                }
                if (tid < 2 * 4) {
                    const long long t = t0 + (tid % 4);
                    pgb = t < Tlen ? (tid < 4 ? gate : beta)[t * 32 + head] : 0.0f;
                }
            }
            const long long t0 = c * 4;
            const int nt = (int) (Tlen - t0 < 4 ? Tlen - t0 : 4);
            for (int tt = 0; tt < nt; ++tt) {
                /* 局部数组命名避开 k 与 q 单字母前缀：ACE GPU 翻译器按全小写 k
                 * 开头标识符紧跟左括号做内核算子注入，k 与 q 数组名会被误改写 */
                float kk[32];
                float qq[32];
                {
                    const float* k4 = &sqk[((b * 4 + tt) * 2 + 1) * 4 * 36 + g * 36];
                    const float* q4 = &sqk[((b * 4 + tt) * 2 + 0) * 4 * 36 + g * 36];
                    for (int j = 0; j < 8; ++j) {
                        kk[4 * j] = k4[j * 4]; kk[4 * j + 1] = k4[j * 4 + 1];
                        kk[4 * j + 2] = k4[j * 4 + 2]; kk[4 * j + 3] = k4[j * 4 + 3];
                        qq[4 * j] = q4[j * 4]; qq[4 * j + 1] = q4[j * 4 + 1];
                        qq[4 * j + 2] = q4[j * 4 + 2]; qq[4 * j + 3] = q4[j * 4 + 3];
                    }
                }
                const float g_exp = strata_ace_exp_fast(sgb[(b * 2 + 0) * 4 + tt]);
                float kv = 0.0f;
                for (int r = 0; r < 32; ++r) kv = k_fma(s[r], kk[r], kv);
                const float p0 = strata_ace_shfl_lane32(kv, src0);
                const float p1 = strata_ace_shfl_lane32(kv, src0 + 8);
                const float p2 = strata_ace_shfl_lane32(kv, src0 + 16);
                const float p3 = strata_ace_shfl_lane32(kv, src0 + 24);
                const float kv_col = p0 + p1 + p2 + p3;
                const float cvt = sv[b * 4 * 32 + tt * 32 + cl];
                const float cbt = sgb[(b * 2 + 1) * 4 + tt];
                const float delta = (cvt - g_exp * kv_col) * cbt;
                float o = 0.0f;
                for (int r = 0; r < 32; ++r) {
                    s[r] = k_fma(g_exp, s[r], kk[r] * delta);
                    o = k_fma(s[r], qq[r], o);
                }
                const float o0 = strata_ace_shfl_lane32(o, src0);
                const float o1 = strata_ace_shfl_lane32(o, src0 + 8);
                const float o2 = strata_ace_shfl_lane32(o, src0 + 16);
                const float o3 = strata_ace_shfl_lane32(o, src0 + 24);
                if (g == 0) oc_out[(t0 + tt) * 32 * 128 + head * 128 + col] = (o0 + o1 + o2 + o3) * rs_s;
            }
        }
        {
            float* sb = state + (size_t) head * 128;
            const unsigned int voff = (unsigned int) ((g * 32) * 32 * 128 + col);
            for (int r = 0; r < 32; ++r) sb[(size_t) r * 32 * 128 + voff] = s[r];
        }
    }
)

/* ============================================================================
 * ace_gdn_out_norm_loop：gdn_out_norm_loop_kernel<false> 逐位镜像
 * （STRATA_GDN_NOY=1：只写 FP16 输出 y16，不写 FP32 y）。
 * 几何烘入 q4_lite：S=128、HV=32（wsum[4]、rsqrtf(ss/S+eps)）；
 * grid-stride 行遍历（rows = T*HV）、每行一个 128 线程块语义。
 * 与原生逐位对齐要点：
 *  - 首步平方项显式 fma（v_fma_mixlo 路径前 oc*oc 不得被重结合）；
 *  - 归约树 16,8,4,2,1 用显式舍入（strata_ace_fadd_rn / strata_ace_fmul_rn，
 *    contract(off) pragma 阻断 LLVM 收缩——gr_pre_gated_plain 同款教训）；
 *  - wsum[4] 的 0+1+2+3 顺序求和（跨 32-lane 子组部分和，逐位同原生）；
 *  - sigmoid 用 __expf（strata_ace_exp_fast），不得用 kexp；
 *  - 输出经 v_fma_mixlo_f16 内联汇编（gfx906+ 分支，与原生一致：
 *    fp32 乘积一次性舍入到 fp16 的低半）。
 * ============================================================================ */
ACE_KERNEL(ace_gdn_out_norm_loop,

    void ace_gdn_out_norm_loop(const float* z, const float* gamma, float eps,
                               float* y, unsigned short* y16, long long rows, long long ld16) {
        ACE_SHARED(float, wsum, 4);
        const int col = LID_X;
        for (long long row = BID_X; row < rows; row += GRID_X) {
            const size_t at = (size_t) row * 128 + col;
            const float oc = y[at];
            /* (warp_sum 原样：首步是 fma(oc, oc, 对方舍入平方)——自身平方不先舍入；
             * 经显式舍入辅助（contract-off）阻断 LLVM 收缩，与原生 __fmaf_rn/__fmul_rn
             * 逐位一致。注意首步不能用 fadd(fmul, shfl)：那会多一次自身平方舍入，
             * 在特定值上产生 1-ULP fp16 差异——T=200 实测教训) */
            float sp = strata_ace_fmadd_rn(oc, oc,
                                           strata_ace_shfl_xor(strata_ace_fmul_rn(oc, oc), 16));
            for (int o = 8; o > 0; o >>= 1)
                sp = strata_ace_fadd_rn(sp, strata_ace_shfl_xor(sp, o));
            BARRIER();
            if ((col & 31) == 0) wsum[col >> 5] = sp;
            BARRIER();
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float bp = oc * krsqrt(ss / 128.0f + eps) * gamma[col];
            /* 原生 sigm(x) = 1/(1+__expf(-x))：必须用 strata_ace_exp_fast（__expf），
             * 不得用 kexp（=expf）——两者在 gfx906 上并非逐位一致 */
            const float sg = 1.0f / (1.0f + strata_ace_exp_fast(-z[at]));
            const size_t o16 = (size_t) (row / 32) * (size_t) ld16 + (size_t) (row % 32) * 128 + col;
#if defined(__gfx900__) || defined(__gfx801__) || defined(__gfx802__) || defined(__gfx803__) || defined(__gfx810__)
            y16[o16] = k_f32_to_f16(bp * sg);
#else
            unsigned r;
            asm("v_fma_mixlo_f16 %0, %1, %2, 0" : "=v"(r) : "v"(sg), "v"(bp));
            y16[o16] = (unsigned short) r;
#endif
        }
    }
)

/* ============================================================================
 * Q8_0 (GGUF 34B/32) × Q8_1 激活 (36B/32) 的量化 GEMV。
 *
 * 对齐 strata::kernels::native_q8_0_mmvq 的公式（int8 dp4a 整数点积后乘两个 fp16 缩放）：
 *   y[row] = sum_b d_w[b] * d_x[b] * sum_{j=0..7} dp4a(w_qs[b][4j], x_qs[b][4j])
 * grid=(n_out), block=(64)：每线程负责一个 32 元素权重块，跨 64 线程块级归约。
 * ============================================================================ */
ACE_KERNEL(ace_mmvq_q8_0_q8_1,
    void ace_mmvq_q8_0_q8_1(const unsigned char* w, const unsigned char* x, float* y,
                            int n_in, int n_out, int ncols) {
        const int row = BID_X;
        if (row >= n_out) return;
        const int nb = n_in / 32;
        const int lane = LID;
        ACE_SHARED(float, work, 64);    /* block=64 */

        const unsigned char* wrow = w + (size_t)row * (size_t)nb * 34;
        for (int c = 0; c < ncols; ++c) {
            const unsigned char* xcol = x + (size_t)c * (size_t)nb * 36;
            float acc = 0.0f;
            for (int b = lane; b < nb; b += BSIZE) {
                const unsigned char* wb = wrow + (size_t)b * 34;
                const unsigned char* xb = xcol + (size_t)b * 36;
                const float dw = k_f16_to_f32((unsigned short)(wb[0] | (wb[1] << 8)));
                const float dx = k_f16_to_f32((unsigned short)(xb[0] | (xb[1] << 8)));
                int s = 0;
                for (int j = 0; j < 8; ++j) {
                    const unsigned int wv = strata_ace_ld_u32(wb + 2 + j * 4);
                    const unsigned int xv = strata_ace_ld_u32(xb + 4 + j * 4);
                    s = k_dot4_i8((int)wv, (int)xv, s);
                }
                acc += dw * dx * (float)s;
            }
            k_reduce_sum(acc, work);
            if (LID == 0) y[(size_t)c * n_out + row] = work[0];
            BARRIER();
        }
    }
)

/* ============================================================================
 * 与 Strata 热点内核位级对齐的 ACE_KERNEL（按 profile 启动次数优先移植）。
 *
 *  widen: rdna2_f16_to_f32_kernel / rdna2_bf16_to_f32_kernel (710 / 446 次)
 *  swiglu: swiglu_entries_kernel (194 次)
 *  参数顺序、grid/block 与原内核完全一致，网关零拷贝转发，按符号名登记迁移。
 * ============================================================================ */
/* 硬件 __half2float 把 NaN 强制为 quiet（置 f32 bit22），k_f16_to_f32 则原样保留
 * 载荷（sNaN -> f32 sNaN，如 0x7C01 -> 0x7f802000 而硬件为 0x7fc02000）。
 * 这里在 Strata 内核对齐硬件语义（不改框架原语）：结果为 NaN（exp 全 1 且尾数非 0）
 * 时补 quiet 位；inf / 有限值 / 零不受影响。 */
ACE_KERNEL(ace_rdna2_f16_to_f32,
    void ace_rdna2_f16_to_f32(const unsigned short* in, float* out, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n) return;
        unsigned b = __float_as_uint(k_f16_to_f32(in[i]));
        if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x007FFFFFu) != 0u) b |= 0x00400000u;
        out[i] = __uint_as_float(b);
    }
)

ACE_KERNEL(ace_rdna2_bf16_to_f32,
    void ace_rdna2_bf16_to_f32(const unsigned short* in, float* out, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i < n) out[i] = k_bf16_to_f32(in[i]);
    }
)

ACE_KERNEL(ace_swiglu_entries,
    void ace_swiglu_entries(const float* gate, const float* up, float* h, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n) return;
        const float g = gate[i];
        h[i] = (g / (1.0f + strata_ace_exp_fast(-g))) * up[i];
    }
)

/* copy_i32_kernel (120 次)：网格跨步拷贝，int32 元素 */
ACE_KERNEL(ace_copy_i32,
    void ace_copy_i32(int* dst, const int* src, long long n) {
        const long long stride = (long long)GRID_X * BSIZE_X;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < n; i += stride)
            dst[i] = src[i];
    }
)

/* q8_1 量化内核：每个 warp 拥有一个 32 元素块（block_q8_1 / Q81Block 同为 36 字节：
 * half2 ds + int8_t qs[32]）。覆盖 quantize_q8_1_kernel (312) 与
 * native_quantize_q8_1_kernel (242)，仅 n 类型与块索引基不同。 */
ACE_KERNEL(ace_quantize_q8_1,
    void ace_quantize_q8_1(const float* x, unsigned char* y, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n) return;
        const float xi = x[i];
        const float amax = strata_ace_warp_max_xor(kabs(xi));
        const float sum = strata_ace_warp_sum_xor(xi);
        const float d = strata_ace_q8_1_finite(amax / 127.0f);
        const int q = strata_ace_q8_1_quant(xi, d, amax);
        const long long ib = i >> 5;
        const long long iqs = i & 31;
        unsigned char* blk = y + ib * 36;
        blk[4 + iqs] = (unsigned char)(signed char)q;
        if (iqs == 0) {
            const unsigned int ds = strata_ace_q8_1_ds(d, sum);
            blk[0] = (unsigned char)(ds & 0xffu);
            blk[1] = (unsigned char)((ds >> 8) & 0xffu);
            blk[2] = (unsigned char)((ds >> 16) & 0xffu);
            blk[3] = (unsigned char)((ds >> 24) & 0xffu);
        }
    }
)

/* native_quantize_q8_1_kernel 的第三个参数是 int n_in（4 字节），而上面的
 * ace_quantize_q8_1 为 long long n（8 字节）。hipModuleLaunchKernel 按内核
 * 声明的形参宽度读取 kernelParams，若二者不匹配会多读 4 字节栈上脏值；
 * 当高 4 字节为负时 n 变成巨大负数，所有线程 i>=n 直接 return，输出缓冲
 * 保持全 0，进而 head GEMV 与 logits 全 0（偶发 0 0 0 0 的根因）。
 * 因此必须为 int 形参提供 ABI 逐位一致的内核变体。 */
ACE_KERNEL(ace_quantize_q8_1_i32,
    void ace_quantize_q8_1_i32(const float* x, unsigned char* y, int n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= (long long)n) return;
        const float xi = x[i];
        const float amax = strata_ace_warp_max_xor(kabs(xi));
        const float sum = strata_ace_warp_sum_xor(xi);
        const float d = strata_ace_q8_1_finite(amax / 127.0f);
        const int q = strata_ace_q8_1_quant(xi, d, amax);
        const long long ib = i >> 5;
        const long long iqs = i & 31;
        unsigned char* blk = y + ib * 36;
        blk[4 + iqs] = (unsigned char)(signed char)q;
        if (iqs == 0) {
            const unsigned int ds = strata_ace_q8_1_ds(d, sum);
            blk[0] = (unsigned char)(ds & 0xffu);
            blk[1] = (unsigned char)((ds >> 8) & 0xffu);
            blk[2] = (unsigned char)((ds >> 16) & 0xffu);
            blk[3] = (unsigned char)((ds >> 24) & 0xffu);
        }
    }
)

/* ============================================================================
 * 第二批按 profile 热点移植的简单算子（逐元素 / 行缩放 / SwiGLU 量化）
 * ============================================================================ */

/* gate<false> (native_qsa.cu:94)：attn[i] * sigmoid(q_full[head*2*head_dim + head_dim + channel]) */
ACE_KERNEL(ace_gate,
    void ace_gate(const float* attn, const float* q_full, float* output, int n_head, int head_dim) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= (long long)n_head * head_dim) return;
        const long long head = i / head_dim;
        const long long channel = i % head_dim;
        const float raw = q_full[head * 2 * head_dim + head_dim + channel];
        /* 原生 gate：attn[i] * (1.0f / (1.0f + expf(-raw)))；乘法与除法
         * 末位舍入不同，保持与原生一致的乘法形式。 */
        const float sigmoid = 1.0f / (1.0f + kexp(-raw));
        output[i] = attn[i] * sigmoid;
    }
)

/* sigmoid_scale_rows_vec4_kernel (shared_expert.cu:195)：按 token 行门控缩放 float4 输出。
 * 参数 out4 以 float* 承接，按 4 分量跨度访问，保持 CPU/CUDA/HIP/OpenCL/Vulkan 可移植。 */
ACE_KERNEL(ace_sigmoid_scale_rows_vec4,
    void ace_sigmoid_scale_rows_vec4(float* out4, const float* g, int n4) {
        const int t = BID_Y;
        const int i = BID_X * BSIZE_X + LID_X;
        if (i < n4) {
            const float gt = 1.0f / (1.0f + strata_ace_exp_fast(-g[t]));
            const long long base = ((long long)t * n4 + i) * 4;
            for (int k = 0; k < 4; ++k) out4[base + k] *= gt;
        }
    }
)

/* broadcast_kernel (native_ple_postops.cu:71)：gated[i] = value[i%N] * gate[i/N]（i<D=N*H）。
 * N/H 为编译期常量、无运行时几何参数：内核烘入 q4_lite 编译几何（N=2048, H=4, D=8192），
 * 网关 broadcast_filter 校验宿主编译几何一致后才放行，否则回退原生。
 * `*` 与原生 __fmul_rn 同为 IEEE 最近舍入乘（无加数、不发生 FMA 收缩），逐位一致。 */
ACE_KERNEL(ace_broadcast,
    void ace_broadcast(const float* value, const float* gate, float* gated) {
        const int i = BID_X * BSIZE_X + LID_X;
        if (i < 8192) gated[i] = value[i % 2048] * gate[i / 2048];
    }
)

/* post (native_gr_postops.cu:69)：残差 + 门控块输出（grid.y = token）。 */
ACE_KERNEL(ace_post,
    void ace_post(const float* residual, const float* block_out, const float* inject,
                  float* output, int n_embd, int hc, float scale) {
        const int t = BID_Y;
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        const long long total = (long long)n_embd * hc;
        if (i >= total) return;
        const long long c = i / n_embd;
        const long long d = i % n_embd;
        const long long base = (long long)t * total;
        const float z = k_fma(scale, inject[(long long)t * hc + c], 0.0f);
        const float weight = k_fma(2.0f, 1.0f / (1.0f + kexp(-z)), 0.0f);
        output[base + i] = k_fma(block_out[(long long)t * n_embd + d], weight, residual[base + i]);
    }
)

/* swiglu_il_kernel (prefill/kernels.cu:3958)：h16[i] = hf_sat(g/(1+exp(-g))*u)。
 * gu 读取下标 r*(2F)+2k ≡ 2i 与 FFC 无关、输出下标即 i，故烘入 FFC=640 只影响行边界
 * （网关 swiglu_il_filter 要求编译几何 n_ff ≤ 640 且启动覆盖恰为 n*n_ff 后放行）。
 * hf_sat (kernels.cu:85)：NaN 原样直通（kmin/kmax 三目比较会把 NaN 钳成 ±65504，
 * 掩盖来源），有限值饱和到 ±65504 再转 FP16；`v != v` 为 JIT 安全的 NaN 判定。 */
ACE_KERNEL(ace_swiglu_il,
    void ace_swiglu_il(const float* gu, unsigned short* h16, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n * 640) return;
        const long long r = i / 640;
        const long long k = i % 640;
        const float g = gu[r * 1280 + 2 * k];
        const float u = gu[r * 1280 + 2 * k + 1];
        const float v = (g / (1.0f + strata_ace_exp_fast(-g))) * u;
        const float s = (v != v) ? v : kmin(kmax(v, -65504.0f), 65504.0f);
        h16[i] = (unsigned short)k_f32_to_f16(s);
    }
)

/* native_swiglu_quantize_q8_1_kernel (native_mmvq.cu:233)：SwiGLU + 32-lane q8_1 量化。 */
ACE_KERNEL(ace_native_swiglu_quantize_q8_1,
    void ace_native_swiglu_quantize_q8_1(const float* gate, const float* up, unsigned char* y, int n_in) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n_in) return;
        const float gi = gate[i];
        const float xi = strata_ace_swiglu_q8_1(gi, up[i]);
        const float amax = strata_ace_warp_max_xor(kabs(xi));
        const float sum = strata_ace_warp_sum_xor(xi);
        const float d = strata_ace_q8_1_finite(amax / 127.0f);
        const int q = strata_ace_q8_1_quant(xi, d, amax);
        const long long ib = i >> 5;
        const long long iqs = i & 31;
        unsigned char* blk = y + ib * 36;
        blk[4 + iqs] = (unsigned char)(signed char)q;
        if (iqs == 0) {
            const unsigned int ds = strata_ace_q8_1_ds(d, sum);
            blk[0] = (unsigned char)(ds & 0xffu);
            blk[1] = (unsigned char)((ds >> 8) & 0xffu);
            blk[2] = (unsigned char)((ds >> 16) & 0xffu);
            blk[3] = (unsigned char)((ds >> 24) & 0xffu);
        }
    }
)


/* ============================================================================
 * 第三批（按 profile 启动次数）：dequant_q8_0_packed<H16,true>
 *
 * 原生：strata::kernels::{anonymous}::dequant_q8_0_packed_kernel<H16,true>
 * 参数：qs(int8*), dpl(__half*), row0, rows, cols, groups_per_row, ld (均 int64_t), out(H16*)
 * 每线程处理 32 元素块中的 8 个值（piece = i & 3），输出 8 个 fp16。
 * ============================================================================ */
ACE_KERNEL(ace_dequant_q8_0_packed_h16,
    void ace_dequant_q8_0_packed_h16(const signed char* qs, const unsigned short* dpl,
                                     long long row0, long long rows, long long cols,
                                     long long gpr, long long ld, unsigned short* out) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= rows * gpr * 4) return;
        const long long g = i >> 2;
        const long long r = g / gpr;
        const long long gi = g % gpr;
        const int piece = (int)(i & 3);
        const float d = k_f16_to_f32(dpl[(row0 + r) * gpr + gi]);
        const unsigned char* qp = (const unsigned char*)qs +
            (row0 + r) * cols + gi * 32 + 8 * piece;
        unsigned short* dst = out + r * ld + gi * 32 + 8 * piece;
        for (int k = 0; k < 8; ++k) {
            const int q = (int)(signed char)qp[k];
            dst[k] = k_f32_to_f16((float)q * d);
        }
    }
)

/* ============================================================================
 * 第三批：native_q8_0_packed_wave<NC,1,L>
 * gfx906 Q8_PACKED（int8 行主序 + fp16 每 32 元素缩放）x Q8_1 激活。
 * 逐位对齐原生模板实例；按 NCOLS(1..8) 与 L(2/4) 生成薄包装。
 * ============================================================================ */
ACE_KERNEL(ace_q8p_wave_nc1_l2,
    void ace_q8p_wave_nc1_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 1, 1, 2);
    }
)
ACE_KERNEL(ace_q8p_wave_nc2_l2,
    void ace_q8p_wave_nc2_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 2, 1, 2);
    }
)
ACE_KERNEL(ace_q8p_wave_nc3_l2,
    void ace_q8p_wave_nc3_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 3, 1, 2);
    }
)
ACE_KERNEL(ace_q8p_wave_nc4_l2,
    void ace_q8p_wave_nc4_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 4, 1, 2);
    }
)
ACE_KERNEL(ace_q8p_wave_nc5_l2,
    void ace_q8p_wave_nc5_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 5, 1, 2);
    }
)
ACE_KERNEL(ace_q8p_wave_nc6_l2,
    void ace_q8p_wave_nc6_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 6, 1, 2);
    }
)
ACE_KERNEL(ace_q8p_wave_nc7_l2,
    void ace_q8p_wave_nc7_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 7, 1, 2);
    }
)
ACE_KERNEL(ace_q8p_wave_nc8_l2,
    void ace_q8p_wave_nc8_l2(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 8, 1, 2);
    }
)
ACE_KERNEL(ace_q8p_wave_nc1_l4,
    void ace_q8p_wave_nc1_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 1, 1, 4);
    }
)
ACE_KERNEL(ace_q8p_wave_nc2_l4,
    void ace_q8p_wave_nc2_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 2, 1, 4);
    }
)
ACE_KERNEL(ace_q8p_wave_nc3_l4,
    void ace_q8p_wave_nc3_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 3, 1, 4);
    }
)
ACE_KERNEL(ace_q8p_wave_nc4_l4,
    void ace_q8p_wave_nc4_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 4, 1, 4);
    }
)
ACE_KERNEL(ace_q8p_wave_nc5_l4,
    void ace_q8p_wave_nc5_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 5, 1, 4);
    }
)
ACE_KERNEL(ace_q8p_wave_nc6_l4,
    void ace_q8p_wave_nc6_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 6, 1, 4);
    }
)
ACE_KERNEL(ace_q8p_wave_nc7_l4,
    void ace_q8p_wave_nc7_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 7, 1, 4);
    }
)
ACE_KERNEL(ace_q8p_wave_nc8_l4,
    void ace_q8p_wave_nc8_l4(const signed char* qs, const unsigned short* dpl,
                const unsigned char* x, float* y,
                int n_in, int n_out, int row_stride, int grid_blocks) {
        strata_ace_q8p_wave(qs, dpl, x, y, n_in, n_out, row_stride, grid_blocks, 8, 1, 4);
    }
)
/* ============================================================================
 * 第三批：融合超连接读（STRATA_GR_SPLIT / GR_FUSE / GR_W9 路径，gfx906 默认）
 *
 * 原生内核：
 *   gr_norm_split_fast_kernel<<<dim3(n_tok, HC), 256>>>        (fused_gr.cu:1251)
 *   gr_down_split_kernel<9,true><<<dim3(29, GS_S), 576, dsm>>> (fused_gr.cu:2324)
 *   gr_up_fast_kernel<<<128, 256>>>                            (fused_gr.cu:2196)
 *   gr_down_finish_kernel                                      (fused_gr.cu:2376)
 *
 * 原生按值接收 GrMulti（编译期几何）；这里按值接收 strata_ace_gr_t：语义与
 * 字段一一对应，并额外携带运行期几何（N/HC/LR）与切片和缓冲区 part，
 * 同一份 ACE_KERNEL 可适配任意编译期几何。数值运算与累加顺序逐位对齐。
 *
 * gr_down_split 的转置 tile（FT=true）只改变共享内存布局；其点积在数学上
 * 等价于对每个 lane 读取 8 个连续 float 做同一顺序的 8 次 fma，因此这里直接
 * 从 xn 全局内存读取（免动态共享内存），结果逐位一致。
 * ============================================================================ */
ACE_KERNEL(ace_gr_norm_split_fast,
    void ace_gr_norm_split_fast(strata_ace_gr_t m) {
        const int tok = BID_X;
        const int c = BID_Y;
        const int N = m.N;
        const int HC = m.HC;
        const int D = N * HC;
        const int t = LID;
        const int lane = t & 31;
        const int warp = t >> 5;
        const int WARPS = BSIZE / 32;
        ACE_SHARED(float, part, 16);
        ACE_SHARED(float, s_rs_buf, 1);
        float* xn = m.xn + (size_t)tok * D;
        const int apply = m.apply[tok];
        const float gw = apply ? 2.0f * strata_ace_sigmoid(m.inj_prev[tok][c] / (float)HC) : 0.0f;
        const int KS = 3;
        int k0 = (c * N - 4 * t + 256 * 4 - 1) / (256 * 4);
        if (k0 < 0) k0 = 0;
        float rr[3][4];
        float gg[3][4];
        int ok[3];
        for (int j = 0; j < KS; ++j) {
            const int i = t * 4 + (k0 + j) * 256 * 4;
            ok[j] = i < (c + 1) * N;
            if (ok[j]) {
                const float* Rp = m.R[tok] + i;
                const float* Wp = m.w_norm[tok] + i;
                rr[j][0] = Rp[0]; rr[j][1] = Rp[1]; rr[j][2] = Rp[2]; rr[j][3] = Rp[3];
                gg[j][0] = Wp[0]; gg[j][1] = Wp[1]; gg[j][2] = Wp[2]; gg[j][3] = Wp[3];
                if (apply) {
                    const float* bp = m.bo_prev[tok] + (i - c * N);
                    rr[j][0] = k_fma(bp[0], gw, rr[j][0]);
                    rr[j][1] = k_fma(bp[1], gw, rr[j][1]);
                    rr[j][2] = k_fma(bp[2], gw, rr[j][2]);
                    rr[j][3] = k_fma(bp[3], gw, rr[j][3]);
                }
            }
        }
        float ss = 0.0f;
        for (int j = 0; j < KS; ++j) {
            if (ok[j]) {
                const float sq = rr[j][0] * rr[j][0] + rr[j][1] * rr[j][1] +
                                 rr[j][2] * rr[j][2] + rr[j][3] * rr[j][3];
                ss += sq;
                rr[j][0] = rr[j][0] * gg[j][0];
                rr[j][1] = rr[j][1] * gg[j][1];
                rr[j][2] = rr[j][2] * gg[j][2];
                rr[j][3] = rr[j][3] * gg[j][3];
            }
        }
        const float v = strata_ace_warp_sum_xor(ss);
        if (lane == 0) part[warp] = v;
        BARRIER();
        if (t == 0) {
            float s = 0.0f;
            for (int w = 0; w < WARPS; ++w) s += part[w];
            s_rs_buf[0] = krsqrt(s / (float)N + m.eps);
            m.rs[tok][c] = s_rs_buf[0];
        }
        BARRIER();
        const float rs = s_rs_buf[0];
        for (int j = 0; j < KS; ++j) {
            if (ok[j]) {
                float* xp = xn + t * 4 + (k0 + j) * 256 * 4;
                xp[0] = rr[j][0] * rs;
                xp[1] = rr[j][1] * rs;
                xp[2] = rr[j][2] * rs;
                xp[3] = rr[j][3] * rs;
            }
        }
    }
)

ACE_KERNEL(ace_gr_up_fast,
    void ace_gr_up_fast(strata_ace_gr_t m) {
        ACE_SHARED(float, slo, 8 * 512);
        ACE_SHARED(float, sg, 8 * 4 * 16);
        const int t = LID;
        const int j = t & 7;
        const int grp = t >> 3;
        const int nt = m.ntok;
        const int N = m.N;
        const int HC = m.HC;
        const int LR = m.LR;
        const int D = N * HC;
        const int d0 = BID_X * 16;
        const int TM = (LR / 8 - 32) / 8;
        const int GS_SL = 2048;
        const int GS_S = D / GS_SL;
        const int GS_ROWS = LR + HC;
        const int apply = (j < nt) && (m.apply[j < nt ? j : 0] != 0);
        for (int i = t; i < nt * LR; i += 256) {
            const int k = i / LR;
            const int r = i - k * LR;
            float lv;
            if (m.fuse) {
                float s = 0.0f;
                for (int sl = 0; sl < GS_S; ++sl)
                    s += m.part[((size_t)sl * 8 + k) * GS_ROWS + r];
                const float x = s / (float)HC;
                lv = x / (1.0f + strata_ace_exp_fast(-x));
                if (BID_X == 0) m.lo[k][r] = lv;
            } else {
                lv = m.lo[k][r];
            }
            slo[k * 512 + r] = lv;
        }
        if (m.fuse && m.w_inject != 0 && BID_X == 0) {
            for (int i = t; i < nt * HC; i += 256) {
                const int k = i / HC;
                const int r = i - k * HC;
                float s = 0.0f;
                for (int sl = 0; sl < GS_S; ++sl)
                    s += m.part[((size_t)sl * 8 + k) * GS_ROWS + LR + r];
                m.inject_out[k][r] = s;
            }
        }
        BARRIER();
        for (int p = 0; p < 2; ++p) {
            const int r = grp + 32 * p;
            const int c = r / 16;
            const int dd = r - c * 16;
            const int i = c * N + d0 + dd;
            const unsigned int* w4 = (const unsigned int*)(m.w_up + (size_t)i * LR);
            unsigned int wv[8][4];
            for (int q = 0; q < 4; ++q) {
                const unsigned int* p4 = w4 + (size_t)(j + 8 * q) * 4;
                wv[q][0] = p4[0]; wv[q][1] = p4[1]; wv[q][2] = p4[2]; wv[q][3] = p4[3];
            }
            for (int mm = 0; mm < TM; ++mm) {
                const unsigned int* p4 = w4 + (size_t)(32 + j + 8 * mm) * 4;
                wv[4 + mm][0] = p4[0]; wv[4 + mm][1] = p4[1];
                wv[4 + mm][2] = p4[2]; wv[4 + mm][3] = p4[3];
            }
            float rv = 0.0f;
            float wn = 0.0f;
            float rsc = 0.0f;
            float bo = 0.0f;
            float ip = 0.0f;
            if (j < nt) {
                rv = m.R[j][i];
                wn = m.w_norm[j][i];
                rsc = m.rs[j][c];
                if (apply) { bo = m.bo_prev[j][d0 + dd]; ip = m.inj_prev[j][c]; }
            }
            float mine = 0.0f;
            for (int k = 0; k < 8; ++k) {
                if (k >= nt) break;
                const float* l = slo + k * 512;
                float pq[4];
                for (int mm = 0; mm < 4; ++mm) {
                    pq[mm] = strata_ace_dot8_u4(wv[mm][0], wv[mm][1], wv[mm][2], wv[mm][3],
                                                l + (j + 8 * mm) * 8);
                    if (mm < TM)
                        pq[mm] += strata_ace_dot8_u4(wv[4 + mm][0], wv[4 + mm][1],
                                                     wv[4 + mm][2], wv[4 + mm][3],
                                                     l + (32 + j + 8 * mm) * 8);
                }
                const float s = strata_ace_xor8((pq[0] + pq[2]) + (pq[1] + pq[3]));
                if (j == k) mine = s;
            }
            if (j < nt) {
                float x0 = rv;
                if (apply) {
                    x0 = k_fma(bo, 2.0f * strata_ace_sigmoid(ip / (float)HC), x0);
                    m.R_out[j][i] = x0;
                }
                const float x = x0 * wn * rsc;
                sg[(j * 4 + c) * 16 + dd] = x * strata_ace_sigmoid(mine);
            }
        }
        BARRIER();
        for (int i = t; i < nt * 16; i += 256) {
            const int k = i / 16;
            const int col = i - k * 16;
            float s = 0.0f;
            for (int c = 0; c < HC; ++c) s += sg[(k * 4 + c) * 16 + col];
            m.mixed[k][d0 + col] = s / (float)HC;
        }
    }
)

ACE_KERNEL(ace_gr_down_split,
    void ace_gr_down_split(strata_ace_gr_t m) {
        const int t = LID;
        const int lane = t & 63;
        const int wave = t >> 6;
        const int nt = m.ntok;
        const int sl = BID_Y;
        const int WAVES = BSIZE / 64;
        const int GS_ROWS = m.LR + m.HC;
        const int D = m.N * m.HC;
        const int row = BID_X * WAVES + wave;
        const bool inject = row >= m.LR;
        const bool active = row < GS_ROWS && (!inject || m.w_inject != 0);
        const unsigned short* wrow = active
            ? ((inject ? m.w_inject : m.w_down) +
               (size_t)(inject ? row - m.LR : row) * (size_t)D)
            : m.w_down;
        unsigned int wv[4][4];
        if (active) {
            for (int q = 0; q < 4; ++q) {
                const unsigned int* p4 = (const unsigned int*)wrow +
                                         (size_t)(sl * 256 + lane + 64 * q) * 4;
                wv[q][0] = p4[0]; wv[q][1] = p4[1]; wv[q][2] = p4[2]; wv[q][3] = p4[3];
            }
        }
        float acc[8];
        for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
        if (active) {
            for (int q = 0; q < 4; ++q) {
                for (int k = 0; k < 8; ++k) {
                    if (k >= nt) continue;
                    const float* x = m.xn + (size_t)k * D + (size_t)sl * 2048 +
                                     (size_t)(lane + 64 * q) * 8;
                    acc[k] += strata_ace_dot8_u4(wv[q][0], wv[q][1], wv[q][2], wv[q][3], x);
                }
            }
        }
        if (k_wave_size() >= 64) {
            if (!active) return;
            for (int k = 0; k < 8; ++k) {
                if (k >= nt) break;
                float v = acc[k];
                for (int off = 32; off > 0; off >>= 1) v += k_shuffle_xor_w(v, off, 64);
                if (lane == 0) m.part[((size_t)sl * 8 + k) * GS_ROWS + row] = v;
            }
            return;
        }
        /* 32-lane wave 后端（CUDA/OpenCL 验证用）：块内共享内存按 64-lane XOR 树
         * 的加法顺序折叠，结果与 wave64 分支逐位一致。 */
        ACE_SHARED(float, red, 576);
        for (int k = 0; k < 8; ++k) {
            if (k >= nt) break;
            red[wave * 64 + lane] = acc[k];
            BARRIER();
            if (lane == 0 && active) {
                for (int off = 32; off > 0; off >>= 1)
                    for (int i = 0; i < off; ++i)
                        red[wave * 64 + i] += red[wave * 64 + i + off];
                m.part[((size_t)sl * 8 + k) * GS_ROWS + row] = red[wave * 64];
            }
            BARRIER();
        }
    }
)

ACE_KERNEL(ace_gr_down_finish,
    void ace_gr_down_finish(strata_ace_gr_t m) {
        const int i = BID_X * BSIZE_X + LID_X;
        const int GS_ROWS = m.LR + m.HC;
        const int GS_S = (m.N * m.HC) / 2048;
        const int k = i / GS_ROWS;
        const int r = i - k * GS_ROWS;
        if (k >= m.ntok) return;
        const bool inject = r >= m.LR;
        if (inject && m.w_inject == 0) return;
        float s = 0.0f;
        for (int sl = 0; sl < GS_S; ++sl)
            s += m.part[((size_t)sl * 8 + k) * GS_ROWS + r];
        if (inject) {
            m.inject_out[k][r - m.LR] = s;
        } else {
            const float x = s / (float)m.HC;
            m.lo[k][r] = x / (1.0f + strata_ace_exp_fast(-x));
        }
    }
)

/* ============================================================================
 * MoE 路由专家：gate/up 与 down（iq_kernels.cu 的 native_gu_kernel /
 * native_down_kernel / native_down_multi_kernel 通用分支）
 *
 * 原生按值接收 NativeExpertLayout（字段镜像为 strata_ace_nel_t，与宿主
 * AceNelArgs 布局一致），另外把 TG/TD 放到运行期参数 tg/td。
 * 每行由一个 32-lane 子组负责（block=256 → 每块 8 行），lane 内按 k = lane
 * 步长 32 累加，最后 32-lane XOR 归约（16,8,4,2,1）与原生 warp_sum 一致。
 * ============================================================================ */
ACE_KERNEL(ace_native_gu_kq,
    void ace_native_gu_kq(strata_ace_gu_t m) {
        const int lane = LID & 31;
        const int warp = LID >> 5;
        const long long nff = m.L.n_ff;
        const int row = BID_X * 8 + warp;
        if (row >= 2 * nff) return;
        const bool is_up = row >= nff;
        const int r = is_up ? row - (int)nff : row;
        const size_t off = (size_t)(is_up ? m.L.up_off : 0ULL) + (size_t)r * (size_t)m.L.gu_row;
        const int nb = (int)(m.L.n_embd / 256);
        const size_t xstride = (size_t)(m.L.n_embd / 32) * 36;
        const int ng = *m.n_groups;
        for (int g = BID_Y; g < ng; g += GRID_Y) {
            const int e0 = m.grp_start[g];
            const int e1 = m.grp_start[g + 1];
            if (e0 >= e1) continue;
            const unsigned char* blob = (const unsigned char*)(size_t)m.grp_ptr[g];
            const unsigned char* wr = blob + off;
            for (int e = e0; e < e1; ++e) {
                const unsigned char* x = m.xq + (size_t)m.ent_tok[e] * xstride;
                float s = 0.0f;
                for (int k = lane; k < nb * 16; k += 32) {
                    const int kbx = k / 16;
                    const int iqs = 2 * (k % 16);
                    if (m.tg == 12) s += strata_ace_dot_q4k(wr, x, kbx, iqs);
                    else s += strata_ace_dot_q5k(wr, x, kbx, iqs);
                }
                s = strata_ace_warp_sum_xor(s);
                if (lane == 0) {
                    if (is_up) m.up[(size_t)e * nff + r] = s;
                    else m.gate[(size_t)e * nff + r] = s;
                }
            }
        }
    }
)

ACE_KERNEL(ace_native_down_kq,
    void ace_native_down_kq(strata_ace_dn_t m) {
        const int lane = LID & 31;
        const int warp = LID >> 5;
        const int r = BID_X * 8 + warp;
        if (r >= m.L.n_embd) return;
        const size_t off = (size_t)m.L.down_off + (size_t)r * (size_t)m.L.d_row;
        const int nb = (int)(m.L.n_ff / 256);
        const size_t hstride = (size_t)(m.L.n_ff / 32) * 36;
        const int ng = *m.n_groups;
        for (int g = BID_Y; g < ng; g += GRID_Y) {
            const int e0 = m.grp_start[g];
            const int e1 = m.grp_start[g + 1];
            if (e0 >= e1) continue;
            const unsigned char* blob = (const unsigned char*)(size_t)m.grp_ptr[g];
            const unsigned char* wr = blob + off;
            for (int e = e0; e < e1; ++e) {
                const unsigned char* x = m.hq + (size_t)e * hstride;
                float s = 0.0f;
                for (int k = lane; k < nb * 16; k += 32) {
                    const int kbx = k / 16;
                    const int iqs = 2 * (k % 16);
                    if (m.td == 13) s += strata_ace_dot_q5k(wr, x, kbx, iqs);
                    else s += strata_ace_dot_q4k(wr, x, kbx, iqs);
                }
                s = strata_ace_warp_sum_xor(s);
                if (lane == 0) m.out[(size_t)m.ent_dst[e] * (size_t)m.L.n_embd + r] = s;
            }
        }
    }
)

/* native_down_multi_kernel<TD, SUB_DOWN, false, false> 的通用分支（SUB_DOWN=true 时覆盖
 * Q6_K 等非 kq_type 类型；SUB_DOWN=false 的 hb==16 分支在数值上等价于同一 row_dot_multi）。
 * 同一 entry 的逐 k 累加顺序与 row_dot_multi 一致，warp_sum 后各 lane 值相同，
 * 故 lane==0 写出等价于原生 lane==c 写出。 */
ACE_KERNEL(ace_native_down_multi_kq,
    void ace_native_down_multi_kq(strata_ace_dn_t m) {
        const int lane = LID & 31;
        const int warp = LID >> 5;
        const int r = BID_X * 8 + warp;
        const bool valid_r = r < m.L.n_embd;
        const size_t off = (size_t)m.L.down_off + (size_t)(valid_r ? r : 0) * (size_t)m.L.d_row;
        const int nb = (int)(m.L.n_ff / 256);
        const int ipb = (m.td == 14) ? 32 : 16;
        const int step = (m.td == 14) ? 1 : 2;
        const size_t hstride = (size_t)(m.L.n_ff / 32) * 36;
        const int ng = *m.n_groups;
        if (!valid_r) return;
        for (int g = BID_Y; g < ng; g += GRID_Y) {
            const int e0 = m.grp_start[g];
            const int e1 = m.grp_start[g + 1];
            if (e0 >= e1) continue;
            const unsigned char* blob = (const unsigned char*)(size_t)m.grp_ptr[g];
            const unsigned char* wr = blob + off;
            for (int e = e0; e < e1; e += 4) {
                const int n = (e1 - e < 4) ? (e1 - e) : 4;
                for (int c = 0; c < n; ++c) {
                    const unsigned char* x = m.hq + (size_t)(e + c) * hstride;
                    float s = 0.0f;
                    for (int k = lane; k < nb * ipb; k += 32) {
                        const int kbx = k / ipb;
                        const int iqs = step * (k % ipb);
                        if (m.td == 14) s += strata_ace_dot_q6k(wr, x, kbx, iqs);
                        else if (m.td == 13) s += strata_ace_dot_q5k(wr, x, kbx, iqs);
                        else s += strata_ace_dot_q4k(wr, x, kbx, iqs);
                    }
                    s = strata_ace_warp_sum_xor(s);
                    if (lane == 0)
                        m.out[(size_t)m.ent_dst[e + c] * (size_t)m.L.n_embd + r] = s;
                }
            }
        }
    }
)

/* ============================================================================
 * MoE 路由专家 LDS 布局（gfx906 默认 STRATA_EXP_MODE=7）：
 * native_gu_lds_kernel<23,1,0/1> / native_gu_kernel<23> 与
 * native_down_lds_kernel<12/13/14,256,...>。
 * 原生把激活暂存到动态共享内存后按 (row, entry) 做 lane 步长 32 的逐 k 累加
 * 与 32-lane XOR 归约；暂存不改变浮点累加顺序，故 ACE 直接全局直读，
 * 并按行块 rpb（native_gu_kernel 为 8，native_gu_lds_kernel 为 64，
 * native_down_lds_kernel 为 64）做网格步进，逐位等价。
 * ============================================================================ */
ACE_KERNEL(ace_native_gu_iq4xs,
    void ace_native_gu_iq4xs(strata_ace_gu_iq_t m) {
        const int lane = LID & 31;
        const int warp = LID >> 5;
        const int nw = BSIZE >> 5;
        const long long nff = m.base.L.n_ff;
        const int nb = (int)(m.base.L.n_embd / 256);
        const size_t xstride = (size_t)(m.base.L.n_embd / 32) * 36;
        const int ng = *m.base.n_groups;
        const int rpb = m.rpb;
        for (int g = BID_Y; g < ng; g += GRID_Y) {
            const int e0 = m.base.grp_start[g];
            const int e1 = m.base.grp_start[g + 1];
            if (e0 >= e1) continue;
            const unsigned char* blob = (const unsigned char*)(size_t)m.base.grp_ptr[g];
            for (int rr = warp; rr < rpb; rr += nw) {
                const int row = (int)BID_X * rpb + rr;
                if (row >= 2 * nff) continue;
                const bool is_up = row >= nff;
                const int r = is_up ? row - (int)nff : row;
                const size_t off = (size_t)(is_up ? m.base.L.up_off : 0ULL) +
                                   (size_t)r * (size_t)m.base.L.gu_row;
                const unsigned char* wr = blob + off;
                for (int e = e0; e < e1; ++e) {
                    const unsigned char* x = m.base.xq + (size_t)m.base.ent_tok[e] * xstride;
                    float s = 0.0f;
                    for (int k = lane; k < nb * 8; k += 32) {
                        const int kbx = k / 8;
                        const int iqs = 4 * (k % 8);
                        s += strata_ace_dot_iq4xs(wr, x, kbx, iqs);
                    }
                    s = strata_ace_warp_sum_xor(s);
                    if (lane == 0) {
                        if (is_up) m.base.up[(size_t)e * nff + r] = s;
                        else m.base.gate[(size_t)e * nff + r] = s;
                    }
                }
            }
        }
    }
)

ACE_KERNEL(ace_native_down_lds_kq,
    void ace_native_down_lds_kq(strata_ace_dn_lds_t m) {
        const int lane = LID & 31;
        const int warp = LID >> 5;
        const int nw = BSIZE >> 5;
        const long long nembd = m.base.L.n_embd;
        const int nb = (int)(m.base.L.n_ff / 256);
        const int ipb = (m.base.td == 14) ? 32 : 16;
        const int step = (m.base.td == 14) ? 1 : 2;
        const int n_items = nb * ipb;
        const size_t hstride = (size_t)(m.base.L.n_ff / 32) * 36;
        const int ng = *m.base.n_groups;
        const int rpb = m.rpb;
        if (BID_Y >= ng) return;
        for (int ci = (int)BID_Y; ci < ng; ci += (int)GRID_Y) {
            const int e0 = m.base.grp_start[ci];
            const int e1 = m.base.grp_start[ci + 1];
            if (e0 >= e1) continue;
            const unsigned char* blob = (const unsigned char*)(size_t)m.base.grp_ptr[ci];
            for (int rr = warp; rr < rpb; rr += nw) {
                const int r = (int)BID_X * rpb + rr;
                if (r >= nembd) continue;
                const unsigned char* wr = blob + (size_t)m.base.L.down_off +
                                          (size_t)r * (size_t)m.base.L.d_row;
                for (int e = e0; e < e1; ++e) {
                    const unsigned char* x = m.base.hq + (size_t)e * hstride;
                    float s = 0.0f;
                    for (int k = lane; k < n_items; k += 32) {
                        const int kbx = k / ipb;
                        const int iqs = step * (k % ipb);
                        if (m.base.td == 14) s += strata_ace_dot_q6k(wr, x, kbx, iqs);
                        else if (m.base.td == 13) s += strata_ace_dot_q5k(wr, x, kbx, iqs);
                        else s += strata_ace_dot_q4k(wr, x, kbx, iqs);
                    }
                    s = strata_ace_warp_sum_xor(s);
                    if (lane == 0) m.base.out[(size_t)m.base.ent_dst[e] * (size_t)nembd + r] = s;
                }
            }
        }
    }
)

ace_kernel_t strata_ace_get_gdn_step_norm_multi(void) { return _ace_get_ace_gdn_step_norm_multi(); }
/* 第六批：GDN groups 路径（4 个模板实例共享，all_out/qout 运行期分支） */
ace_kernel_t strata_ace_get_gdn_step_norm_groups(void) { return _ace_get_ace_gdn_step_norm_groups(); }
/* 第七批：GDN conv_l2 族（multi/groups 共享，grp_n 运行期分支） */
ace_kernel_t strata_ace_get_gdn_conv_l2(void) { return _ace_get_ace_gdn_conv_l2(); }
/* 第八批：GDN ab 投影 + prefill GDN 小内核族 */
ace_kernel_t strata_ace_get_gdn_ab(void) { return _ace_get_ace_gdn_ab(); }
ace_kernel_t strata_ace_get_gdn_gates4(void) { return _ace_get_ace_gdn_gates4(); }
ace_kernel_t strata_ace_get_gdn_conv_pre(void) { return _ace_get_ace_gdn_conv_pre(); }
ace_kernel_t strata_ace_get_gdn_l2_pre(void) { return _ace_get_ace_gdn_l2_pre(); }
ace_kernel_t strata_ace_get_gdn_rec_quad_pp(void) { return _ace_get_ace_gdn_rec_quad_pp(); }
ace_kernel_t strata_ace_get_gdn_out_norm_loop(void) { return _ace_get_ace_gdn_out_norm_loop(); }
ace_kernel_t strata_ace_get_mmvq_q8_0_q8_1(void) { return _ace_get_ace_mmvq_q8_0_q8_1(); }
ace_kernel_t strata_ace_get_rdna2_f16_to_f32(void) { return _ace_get_ace_rdna2_f16_to_f32(); }
ace_kernel_t strata_ace_get_rdna2_bf16_to_f32(void) { return _ace_get_ace_rdna2_bf16_to_f32(); }
ace_kernel_t strata_ace_get_swiglu_entries(void) { return _ace_get_ace_swiglu_entries(); }
ace_kernel_t strata_ace_get_copy_i32(void) { return _ace_get_ace_copy_i32(); }
ace_kernel_t strata_ace_get_quantize_q8_1(void) { return _ace_get_ace_quantize_q8_1(); }
ace_kernel_t strata_ace_get_quantize_q8_1_i32(void) { return _ace_get_ace_quantize_q8_1_i32(); }
ace_kernel_t strata_ace_get_gate(void) { return _ace_get_ace_gate(); }
ace_kernel_t strata_ace_get_sigmoid_scale_rows_vec4(void) { return _ace_get_ace_sigmoid_scale_rows_vec4(); }
ace_kernel_t strata_ace_get_broadcast(void) { return _ace_get_ace_broadcast(); }
ace_kernel_t strata_ace_get_post(void) { return _ace_get_ace_post(); }
ace_kernel_t strata_ace_get_swiglu_il(void) { return _ace_get_ace_swiglu_il(); }
/* swiglu_q8_1_entries_kernel (iq_kernels.cu:3727)：SwiGLU + q8_1 量化，仅处理
 * [grp_start[0], grp_start[*n_groups]) 范围。SwiGLU 乘积独立舍入、q8_1_store 逐位一致；
 * n_ff 为 32 倍数且 lo/hi 为 n_ff 倍数、stride=GRID_X*BSIZE_X 为 32 倍数，
 * 故同一 warp 的 32 lane 恒落在同一 32 元素块，XOR 归约与原生 warp_sum/warp_max 一致。 */
ACE_KERNEL(ace_swiglu_q8_1_entries,
    void ace_swiglu_q8_1_entries(const float* gate, const float* up, const int* grp_start,
                                 const int* n_groups, int n_ff, unsigned char* hq) {
        const long long lo = (long long)grp_start[0] * n_ff;
        const long long hi = (long long)grp_start[*n_groups] * n_ff;
        const long long stride = (long long)GRID_X * BSIZE_X;
        for (long long i = lo + (long long)BID_X * BSIZE_X + LID_X; i < hi; i += stride) {
            const float xi = strata_ace_swiglu_q8_1(gate[i], up[i]);
            const float amax = strata_ace_warp_max_xor(kabs(xi));
            const float sum = strata_ace_warp_sum_xor(xi);
            const float d = strata_ace_q8_1_finite(amax / 127.0f);
            const int q = strata_ace_q8_1_quant(xi, d, amax);
            const long long ib = i >> 5;
            const long long iqs = i & 31;
            unsigned char* blk = hq + ib * 36;
            blk[4 + iqs] = (unsigned char)(signed char)q;
            if (iqs == 0) {
                const unsigned int ds = strata_ace_q8_1_ds(d, sum);
                blk[0] = (unsigned char)(ds & 0xffu);
                blk[1] = (unsigned char)((ds >> 8) & 0xffu);
                blk[2] = (unsigned char)((ds >> 16) & 0xffu);
                blk[3] = (unsigned char)((ds >> 24) & 0xffu);
            }
        }
    }
)

ace_kernel_t strata_ace_get_native_swiglu_quantize_q8_1(void) { return _ace_get_ace_native_swiglu_quantize_q8_1(); }
ace_kernel_t strata_ace_get_swiglu_q8_1_entries(void) { return _ace_get_ace_swiglu_q8_1_entries(); }
ace_kernel_t strata_ace_get_dequant_q8_0_packed_h16(void) { return _ace_get_ace_dequant_q8_0_packed_h16(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc1_l2(void) { return _ace_get_ace_q8p_wave_nc1_l2(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc2_l2(void) { return _ace_get_ace_q8p_wave_nc2_l2(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc3_l2(void) { return _ace_get_ace_q8p_wave_nc3_l2(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc4_l2(void) { return _ace_get_ace_q8p_wave_nc4_l2(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc5_l2(void) { return _ace_get_ace_q8p_wave_nc5_l2(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc6_l2(void) { return _ace_get_ace_q8p_wave_nc6_l2(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc7_l2(void) { return _ace_get_ace_q8p_wave_nc7_l2(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc8_l2(void) { return _ace_get_ace_q8p_wave_nc8_l2(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc1_l4(void) { return _ace_get_ace_q8p_wave_nc1_l4(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc2_l4(void) { return _ace_get_ace_q8p_wave_nc2_l4(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc3_l4(void) { return _ace_get_ace_q8p_wave_nc3_l4(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc4_l4(void) { return _ace_get_ace_q8p_wave_nc4_l4(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc5_l4(void) { return _ace_get_ace_q8p_wave_nc5_l4(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc6_l4(void) { return _ace_get_ace_q8p_wave_nc6_l4(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc7_l4(void) { return _ace_get_ace_q8p_wave_nc7_l4(); }
ace_kernel_t strata_ace_get_ace_q8p_wave_nc8_l4(void) { return _ace_get_ace_q8p_wave_nc8_l4(); }
ace_kernel_t strata_ace_get_gr_norm_split_fast(void) { return _ace_get_ace_gr_norm_split_fast(); }
ace_kernel_t strata_ace_get_gr_up_fast(void) { return _ace_get_ace_gr_up_fast(); }
ace_kernel_t strata_ace_get_gr_down_split(void) { return _ace_get_ace_gr_down_split(); }
ace_kernel_t strata_ace_get_gr_down_finish(void) { return _ace_get_ace_gr_down_finish(); }
ace_kernel_t strata_ace_get_native_gu_kq(void) { return _ace_get_ace_native_gu_kq(); }
ace_kernel_t strata_ace_get_native_down_kq(void) { return _ace_get_ace_native_down_kq(); }
ace_kernel_t strata_ace_get_native_down_multi_kq(void) { return _ace_get_ace_native_down_multi_kq(); }
ace_kernel_t strata_ace_get_native_gu_iq4xs(void) { return _ace_get_ace_native_gu_iq4xs(); }
ace_kernel_t strata_ace_get_native_down_lds_kq(void) { return _ace_get_ace_native_down_lds_kq(); }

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

/* ============================================================================
 * 第四批：GR postops（native_gr_postops.cu:42/49/85，匿名命名空间）
 * down_silu / pre_gated<true,false> / post_multi。与已迁移 ace_post 同族：
 * sigmoid 用精确 expf（ACE kexp 在 gfx906 与原生 expf 逐位一致，ace_post
 * 逐位验证已证实），scale_zero_bias(x,s) = __fmaf_rn(s,x,0) => k_fma(s,x,0)。
 * 注意：__fmul_rn 对应普通 *（无加数、不收缩），但 __fadd_rn 不能对应普通 + ——
 * clang HIP 默认 contract 标志会把 sum + (x*w) 融合成 fma；plain 变体的累加链
 * 必须经 strata_ace_fadd_rn（contract(off) pragma）阻断融合，见该辅助函数注释。
 * ============================================================================ */
ACE_KERNEL(ace_gr_down_silu,
    void ace_gr_down_silu(float* lo, int count, float scale) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= (long long)count) return;
        const float x = k_fma(scale, lo[i], 0.0f);
        lo[i] = x / (1.0f + kexp(-x));
    }
)
/* pre_gated<Fused=true>：sum 用 __fmaf_rn 链，mixed = scale * sum（普通乘） */
ACE_KERNEL(ace_gr_pre_gated_fused,
    void ace_gr_pre_gated_fused(const float* xn, float* gate, float* mixed,
                                int n_embd, int hc, float scale) {
        const long long d = (long long)BID_X * BSIZE_X + LID_X;
        if (d >= (long long)n_embd) return;
        const long long t = BID_Y;
        const long long nE = n_embd;
        const long long base = t * nE * hc;
        float sum = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const long long i = base + (long long)c * nE + d;
            const float x = xn[i];
            const float w = 1.0f / (1.0f + kexp(-gate[i]));
            const float product = x * w;
            gate[i] = product;
            sum = k_fma(x, w, sum);
        }
        mixed[t * nE + d] = scale * sum;
    }
)
/* pre_gated<Fused=false>：sum 首项取 product、后续 __fadd_rn；mixed = fma(scale,sum,0) */
ACE_KERNEL(ace_gr_pre_gated_plain,
    void ace_gr_pre_gated_plain(const float* xn, float* gate, float* mixed,
                                int n_embd, int hc, float scale) {
        const long long d = (long long)BID_X * BSIZE_X + LID_X;
        if (d >= (long long)n_embd) return;
        const long long t = BID_Y;
        const long long nE = n_embd;
        const long long base = t * nE * hc;
        float sum = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const long long i = base + (long long)c * nE + d;
            const float x = xn[i];
            const float w = 1.0f / (1.0f + kexp(-gate[i]));
            const float product = x * w;
            gate[i] = product;
            sum = c == 0 ? product : strata_ace_fadd_rn(sum, product);
        }
        mixed[t * nE + d] = k_fma(scale, sum, 0.0f);
    }
)
/* post_multi（native_gr_postops.cu:85）：post 的 stride 版（r/b/i 各自 token 步长） */
ACE_KERNEL(ace_gr_post_multi,
    void ace_gr_post_multi(const float* residual, const float* block_out, const float* inject,
                           float* output, int n_embd, int hc, float scale,
                           long long r_stride, long long b_stride, long long i_stride) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= (long long)n_embd * hc) return;
        const long long t = BID_Y;
        residual += t * r_stride;
        output += t * r_stride;
        block_out += t * b_stride;
        inject += t * i_stride;
        const long long c = i / n_embd;
        const long long d = i % n_embd;
        const float z = k_fma(scale, inject[c], 0.0f);
        const float weight = k_fma(2.0f, 1.0f / (1.0f + kexp(-z)), 0.0f);
        output[i] = k_fma(block_out[d], weight, residual[i]);
    }
)
ace_kernel_t strata_ace_get_gr_down_silu(void) { return _ace_get_ace_gr_down_silu(); }
ace_kernel_t strata_ace_get_gr_pre_gated_fused(void) { return _ace_get_ace_gr_pre_gated_fused(); }
ace_kernel_t strata_ace_get_gr_pre_gated_plain(void) { return _ace_get_ace_gr_pre_gated_plain(); }
ace_kernel_t strata_ace_get_gr_post_multi(void) { return _ace_get_ace_gr_post_multi(); }

/* ============================================================================
 * 9a 子批：MoE decode 族（Qwen4 实测启动清单，逐位镜像原生内核）
 * ==========================================================================*/

/* history_advance_kernel（ple.cu:47）：PLE history 列移位 + 末行写入。
 * 每线程一个通道；column[row] = column[row+1] 顺序移位后写 normalized。
 * 原生签名为 2 参（网关直通 ABI），编译期几何烘入：NG_HC_DIM = hc*n_embd
 * = 4*2048 = 8192、NG_HIST = 9（ngram.hpp；filter 校验宿主常量一致，
 * 几何变化即回退原生）。 */
ACE_KERNEL(ace_moe_hist_advance,
    void ace_moe_hist_advance(float* history, const float* normalized) {
        const int channel = BID_X * BSIZE_X + LID_X;
        if (channel >= 8192) return;
        float* column = history + (long long)channel * 9;
        for (int row = 0; row + 1 < 9; ++row) column[row] = column[row + 1];
        column[8] = normalized[channel];
    }
)

/* gather_rows16_kernel（prefill/kernels.cu:4031）：按 src 行号做 uint4（16B =
 * 8 个 bf16）整行拷贝。原生以 uint4 视图读写；ACE 侧分解为 4 个 u32 拷贝，
 * 纯搬运逐位一致（避免 CPU 路径的向量类型依赖）。 */
ACE_KERNEL(ace_moe_gather_rows16,
    void ace_moe_gather_rows16(const unsigned short* x, const int* src,
                               unsigned short* dst, long long n, long long width) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        const long long per = width / 8;
        if (i >= n * per) return;
        const long long r = i / per;
        const long long j = i % per;
        const unsigned int* sx = (const unsigned int*)x;
        unsigned int* sd = (unsigned int*)dst;
        const long long srow = (long long)src[r] * per * 4;
        const long long scol = srow + j * 4;
        const long long drow = (r * per + j) * 4;
        sd[drow] = sx[scol];
        sd[drow + 1] = sx[scol + 1];
        sd[drow + 2] = sx[scol + 2];
        sd[drow + 3] = sx[scol + 3];
    }
)

/* gate_attn_kernel（prefill/kernels.cu:4224）：QSA 注意力输出按 query 行尾 gate
 * 做 sigmoid 门控并写 f16（hf = __float2half_rn）。原生签名为 5 参（网关直通
 * ABI），CompiledQsaQueryRows 编译期几何烘入（q4_lite：n_head=16、head_dim=256，
 * width=16*256=4096；filter 仅校验启动覆盖）：query_offset(i) = (i/256)*512 + i%256
 * （只依赖 head_dim），gate 在该 2*head_dim 段末尾（+256）；output_offset(i, ld16)
 * = (i/4096)*ld16 + i%4096。expf 为精确版（strata_ace_exp_acc），尾乘 hf(a*sig)
 * 由 hipcc 融合为 gfx906 v_fma_mixlo_f16（float×float 精确积单次舍入到 f16），
 * ACE 侧以 strata_ace_f32_mul_to_f16 等价实现，避免双重舍入在半精度中点处
 * 产生 1-ULP 差异（T=7 逐位回归已覆盖）。
 * 注：n_head 必须取 q4_lite 的 16（非 flash_next 默认 24），否则 width 错误、
 * output_offset 在 i>=4096 处与原生发散。 */
ACE_KERNEL(ace_moe_gate_attn,
    void ace_moe_gate_attn(const float* a, const float* qf, unsigned short* o16,
                           long long n, long long ld16) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n) return;
        const long long width = 16 * 256;
        const long long qo = (i / 256) * (2 * 256) + i % 256;
        const long long oo = (i / width) * ld16 + i % width;
        const float gate = qf[qo + 256];
        const float sig = 1.0f / (1.0f + strata_ace_exp_acc(-gate));
        o16[oo] = strata_ace_f32_mul_to_f16(a[i], sig);
    }
)

/* swiglu_pair4_kernel<false>（prefill/kernels.cu:4014）：SwiGLU(g)*u → 饱和 f16。
 * 逐元素 gv/(1+__expf(-gv))*uv（除法/乘法均普通舍入，__expf 近似指数），
 * hf_sat 饱和转换。原生 float4/uint2 视图分解为标量读写（纯 reshape 逐位一致）。
 * OUT_BF16=false 实例（hf_sat 路径）；OUT_BF16=true 实例不在本批。 */
ACE_KERNEL(ace_moe_swiglu_pair4,
    void ace_moe_swiglu_pair4(const float* g, const float* u, unsigned int* h16,
                              long long n4) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n4) return;
        const long long b = i * 4;
        const float g0 = g[b];
        const float g1 = g[b + 1];
        const float g2 = g[b + 2];
        const float g3 = g[b + 3];
        const float v0 = g0 / (1.0f + strata_ace_exp_fast(-g0)) * u[b];
        const float v1 = g1 / (1.0f + strata_ace_exp_fast(-g1)) * u[b + 1];
        const float v2 = g2 / (1.0f + strata_ace_exp_fast(-g2)) * u[b + 2];
        const float v3 = g3 / (1.0f + strata_ace_exp_fast(-g3)) * u[b + 3];
        const unsigned int lo = (unsigned int)strata_ace_hf_sat(v0) |
                                ((unsigned int)strata_ace_hf_sat(v1) << 16);
        const unsigned int hi = (unsigned int)strata_ace_hf_sat(v2) |
                                ((unsigned int)strata_ace_hf_sat(v3) << 16);
        h16[i * 2] = lo;
        h16[i * 2 + 1] = hi;
    }
)
ace_kernel_t strata_ace_get_moe_hist_advance(void) { return _ace_get_ace_moe_hist_advance(); }
ace_kernel_t strata_ace_get_moe_gather_rows16(void) { return _ace_get_ace_moe_gather_rows16(); }
ace_kernel_t strata_ace_get_moe_gate_attn(void) { return _ace_get_ace_moe_gate_attn(); }
ace_kernel_t strata_ace_get_moe_swiglu_pair4(void) { return _ace_get_ace_moe_swiglu_pair4(); }

/* conv_residual_kernel（native_ple_postops.cu:75）：PLE 因果卷积（4 抽头，
 * history 列布局 [c][HISTORY]，第 3 抽头取 normalized）+ SiLU（精确 expf）
 * + 残差 result = hidden + (gated + activation)。全部显式舍入
 * （__fmul_rn/__fadd_rn → strata_ace_fmul_rn/fadd_rn），循环变量避开单字母。
 * D = n_embd*hc（生产 8192），HISTORY=9 由适配层传入。 */
ACE_KERNEL(ace_ple_conv_residual,
    void ace_ple_conv_residual(const float* history, const float* normalized,
                               const unsigned short* weights, const float* hidden,
                               const float* gated, float* conv, float* result) {
        const int c = BID_X * BSIZE_X + LID_X;
        if (c >= 8192) return;
        float sum = 0.0f;
        for (int idx = 0; idx < 4; ++idx) {
            const float x = idx == 3 ? normalized[c]
                                     : history[(long long)c * 9 + 3 * idx];
            const float w = k_f16_to_f32(weights[(long long)c * 4 + idx]);
            const float term = strata_ace_fmul_rn(x, w);
            sum = idx == 0 ? term : strata_ace_fadd_rn(sum, term);
        }
        const float activation = sum / (1.0f + strata_ace_exp_acc(-sum));
        conv[c] = activation;
        result[c] = strata_ace_fadd_rn(hidden[c], strata_ace_fadd_rn(gated[c], activation));
    }
)

/* gate_kernel（native_ple_postops.cu:44）：PLE 超连接 key/query 点积门控。
 * 512 线程 × 8 个部分lane（d = tid + j*512），乘积显式 __fmul_rn（注释明确
 * "materialized MUL rounding (never a dot FMA)"），部分和顺序累加后 32-lane
 * XOR 树归约 + shared 二级归约（lane < 16）。尾步 fma(scale,sum,0)、
 * sqrt(fmax(fabs,1e-6))、符号sigmoid（精确 expf）。N=n_embd 运行期参数。 */
ACE_KERNEL(ace_ple_gate,
    void ace_ple_gate(const float* key, const float* query, float* gate,
                      float scale) {
        float sums[8];
        for (int j = 0; j < 8; ++j) sums[j] = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const int d = LID_X + j * 512;
            const float p = d < 2048
                ? strata_ace_fmul_rn(key[(long long)BID_X * 2048 + d],
                                     query[(long long)BID_X * 2048 + d])
                : 0.0f;
            sums[j] += p;
        }
        float sum = 0.0f;
        for (int j = 0; j < 8; ++j) sum += sums[j];
        ACE_SHARED(float, partials, 32);
        sum = strata_ace_warp_sum_xor(sum);
        const int lane = LID_X % 32;
        if (!lane) partials[LID_X / 32] = sum;
        BARRIER();
        sum = lane < 16 ? partials[lane] : 0.0f;
        sum = strata_ace_warp_sum_xor(sum);
        if (LID_X == 0) {
            const float s = strata_ace_fmadd_rn(scale, sum, 0.0f);
            const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            const float sign = (float)((s > 0.0f) - (s < 0.0f));
            gate[BID_X] = 1.0f / (1.0f + strata_ace_exp_acc(-strata_ace_fmul_rn(sign, mag)));
        }
    }
)

/* rms_rep_kernel（native_ple_postops.cu:100）：PLE 的 RMSNorm，gamma 行按
 * H 循环重复（row % H 取组）。原生签名为 (input, gamma, output) 3 参，N=2048、
 * H=4、NG_RMS_EPS=1e-6f、BlockSize=1024 全部烘入（网关直通 ABI，filter 校验
 * 宿主几何一致）。partial += value*value 依赖编译器 contract（原生与 ACE
 * 同为 clang -O2 contract=on，均融合为 fma，逐位一致）；输出链
 * scale*input*gamma 普通乘法；mean = partial / 2048（原生以编译期常量 N 除，
 * 无 fast-math 下同为真除法，见 native_ple_postops.cu:125 注释）。 */
ACE_KERNEL(ace_ple_rms_rep,
    void ace_ple_rms_rep(const float* input, const float* gamma, float* output) {
        const int tid = LID_X;
        const long long row_offset = (long long)BID_X * 2048;
        input += row_offset;
        output += row_offset;
        gamma += (long long)(BID_X % 4) * 2048;
        float partial = 0.0f;
        for (int col = tid; col < 2048; col += 1024) {
            const float value = input[col];
            partial += value * value;
        }
        ACE_SHARED(float, sums, 32);
        partial = strata_ace_warp_sum_xor(partial);
        const int lane = tid % 32;
        if (lane == 0) sums[tid / 32] = partial;
        BARRIER();
        partial = 0.0f;
        if (lane < 32) partial = sums[lane];
        partial = strata_ace_warp_sum_xor(partial);
        const float mean = partial / 2048;
        const float scale = krsqrt(mean + 1e-6f);
        for (int col = tid; col < 2048; col += 1024) output[col] = scale * input[col] * gamma[col];
    }
)

/* weighted_rms_norm<1024>（native_gr_norm.cu:46）：GR 每 token 路径的加权
 * RMSNorm。2D grid（n_rows, n_tok）：row = BID_Y*GRID_X + BID_X，gamma 组偏移
 * BID_X*n_cols（每 gamma 组一块行带）。与 rms_rep 同为 contract 依赖的平方和、
 * 运行期 n_cols 除法、krsqrt、普通乘输出链；BlockSize=1024（n_cols>=1024 分支）。 */
ACE_KERNEL(ace_gr_rms_norm_w1024,
    void ace_gr_rms_norm_w1024(const float* input, const float* gamma, float* output,
                               int n_cols, float eps) {
        const int tid = LID_X;
        const long long row = (long long)BID_Y * GRID_X + BID_X;
        const long long row_offset = row * n_cols;
        input += row_offset;
        gamma += (long long)BID_X * n_cols;
        output += row_offset;
        float partial = 0.0f;
        for (int col = tid; col < n_cols; col += 1024) {
            const float value = input[col];
            partial += value * value;
        }
        ACE_SHARED(float, sums, 32);
        partial = strata_ace_warp_sum_xor(partial);
        const int lane = tid % 32;
        if (lane == 0) sums[tid / 32] = partial;
        BARRIER();
        partial = 0.0f;
        if (lane < 32) partial = sums[lane];
        partial = strata_ace_warp_sum_xor(partial);
        const float mean = partial / n_cols;
        const float scale = krsqrt(mean + eps);
        for (int col = tid; col < n_cols; col += 1024) output[col] = scale * input[col] * gamma[col];
    }
)

/* norm<256>（native_qsa.cu:45）：QSA 路径 RMSNorm。1D grid（每块一行），
 * gamma 无组偏移，BlockSize=256（8 个 warp，二级归约 lane < 8 三目取数）。
 * 其余语义与 weighted_rms_norm 相同（contract 平方和、运行期除法、krsqrt）。 */
ACE_KERNEL(ace_qsa_norm256,
    void ace_qsa_norm256(const float* input, const float* gamma, float* output,
                         int n_cols, float eps) {
        const int tid = LID_X;
        const long long row_offset = (long long)BID_X * n_cols;
        input += row_offset;
        output += row_offset;
        float partial = 0.0f;
        for (int col = tid; col < n_cols; col += 256) {
            const float x = input[col];
            partial += x * x;
        }
        ACE_SHARED(float, sums, 32);
        partial = strata_ace_warp_sum_xor(partial);
        const int lane = tid % 32;
        if (lane == 0) sums[tid / 32] = partial;
        BARRIER();
        partial = lane < 8 ? sums[lane] : 0.0f;
        partial = strata_ace_warp_sum_xor(partial);
        const float mean = partial / n_cols;
        const float scale = krsqrt(mean + eps);
        for (int col = tid; col < n_cols; col += 256) output[col] = scale * input[col] * gamma[col];
    }
)
ace_kernel_t strata_ace_get_ple_conv_residual(void) { return _ace_get_ace_ple_conv_residual(); }
ace_kernel_t strata_ace_get_ple_gate(void) { return _ace_get_ace_ple_gate(); }
ace_kernel_t strata_ace_get_ple_rms_rep(void) { return _ace_get_ace_ple_rms_rep(); }
ace_kernel_t strata_ace_get_gr_rms_norm_w1024(void) { return _ace_get_ace_gr_rms_norm_w1024(); }
ace_kernel_t strata_ace_get_qsa_norm256(void) { return _ace_get_ace_qsa_norm256(); }

/* combine_k_vec4<false,false>（native_moe.cu:90）：MoE 专家部分和组合。
 * 原生 6 参 ABI：(parts4, weights, shared4, output4, n4, sg)，ZADD=false/
 * GATED=false 实例不读取 shared4/sg。首专家乘积普通舍入（p0*w0，注释明确
 * "the first product rounded"），随后 KU-1=7 个专家按序 fmaf 链（逐位契约，
 * 见 native_moe.cu:126 注释），KU=8 烘入（q4_lite n_expert_used；生产
 * Qwen4-35B-A3B 即 q4_lite 形状，见 docs/QWEN4_35B.md）。grid ((n4+127)/128, n_tok)、
 * block 128；tk=BID_Y。原生 float4 视图分解为标量（4 float/组），
 * fmaf → k_fma（GPU fmaf，与原生 fmaf() 逐位一致）。 */
ACE_KERNEL(ace_moe_combine_vec4,
    void ace_moe_combine_vec4(const float* parts, const float* weights,
                              const float* shared4, float* output,
                              long long n4, const float* sg) {
        (void)sg;
        const long long tk = BID_Y;
        parts += tk * 8 * n4 * 4;
        weights += tk * 8;
        output += tk * n4 * 4;
        const float* sh = shared4 ? shared4 + tk * n4 * 4 : nullptr;
        const long long c4 = (long long)BID_X * BSIZE_X + LID_X;
        if (c4 >= n4) return;
        const long long b = c4 * 4;
        const float w0 = weights[0];
        float sx = parts[b] * w0;
        float sy = parts[b + 1] * w0;
        float sz = parts[b + 2] * w0;
        float sw = parts[b + 3] * w0;
        for (int expert = 1; expert < 8; ++expert) {
            const float w = weights[expert];
            const long long pb = (long long)expert * n4 * 4 + b;
            sx = k_fma(parts[pb], w, sx);
            sy = k_fma(parts[pb + 1], w, sy);
            sz = k_fma(parts[pb + 2], w, sz);
            sw = k_fma(parts[pb + 3], w, sw);
        }
        if (sh) {
            sx += sh[b];
            sy += sh[b + 1];
            sz += sh[b + 2];
            sw += sh[b + 3];
        }
        output[b] = sx;
        output[b + 1] = sy;
        output[b + 2] = sz;
        output[b + 3] = sw;
    }
)

/* moe_combine4_kernel（prefill/kernels.cu:4058）：slot 间接寻址的专家行组合。
 * 原生 8 参 ABI：(Dm, slot, w, shared, sg, bo, T, row_sd)，N=2048、KU=8 烘入
 * （q4_lite n_expert_used）。每线程 4 列（float4），8 个专家的权重/行先全部
 * 载入（ww/vx 数组，行乘 row_sd 可选缩放），再按专家序 fmaf 链；尾步 shared
 * 门控 s + sh*g（contract 依赖，原生与 ACE 同融合）。sigm = 1/(1+__expf(-x))。
 * grid blocks_for(T*(N/4))、block 256。vx[32]/ww[8] 数组尺寸按 KU=8 烘入。 */
ACE_KERNEL(ace_moe_combine4,
    void ace_moe_combine4(const float* Dm, const int* slot, const float* w,
                          const float* shared, const float* sg, float* bo,
                          long long ntok, const float* row_sd) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        const long long nq = 2048 / 4;
        if (i >= ntok * nq) return;
        const long long t = i / nq;
        const long long d = (i % nq) * 4;
        float vx[32];
        float ww[8];
        for (int j = 0; j < 8; ++j) {
            ww[j] = w[t * 8 + j];
            const long long r = slot[t * 8 + j];
            const long long rb = r * 2048 + d;
            vx[4 * j] = Dm[rb];
            vx[4 * j + 1] = Dm[rb + 1];
            vx[4 * j + 2] = Dm[rb + 2];
            vx[4 * j + 3] = Dm[rb + 3];
            if (row_sd) {
                const float sd = row_sd[r];
                vx[4 * j] *= sd;
                vx[4 * j + 1] *= sd;
                vx[4 * j + 2] *= sd;
                vx[4 * j + 3] *= sd;
            }
        }
        float sx = 0.0f;
        float sy = 0.0f;
        float sz = 0.0f;
        float sw = 0.0f;
        for (int j = 0; j < 8; ++j) {
            sx = k_fma(ww[j], vx[4 * j], sx);
            sy = k_fma(ww[j], vx[4 * j + 1], sy);
            sz = k_fma(ww[j], vx[4 * j + 2], sz);
            sw = k_fma(ww[j], vx[4 * j + 3], sw);
        }
        const float g = strata_ace_sigmoid(sg[t]);
        const long long ob = i * 4;
        bo[ob] = sx + shared[ob] * g;
        bo[ob + 1] = sy + shared[ob + 1] * g;
        bo[ob + 2] = sz + shared[ob + 2] * g;
        bo[ob + 3] = sw + shared[ob + 3] * g;
    }
)

/* route_kernel<8>（prefill/kernels.cu:3881）：prefill 路由 top-K（REG=8，
 * 原生 5 参 ABI (logits, ids, wout, T, ld)，ld 为原生默认实参 REG*32=256，
 * KU=8 烘入（q4_lite n_expert_used））。32-lane warp，256 线程 = 8 warp，每 warp
 * 一个 token。softmax（精确 expf、1/warp_sum 普通除、NaN→-FLT_MAX）后 8 轮
 * warp 内 top-k：局部 8 寄存器扫描 + XOR 树（best 浮点 / expert 整型双 shuffle，
 * 最小 id 胜平局），胜者 lane 以常量索引展开置 -INFINITY（避免动态索引
 * 溢出到 local memory）。selected_sum 经 warp_sum 后 fmax 下限
 * 6.103515625e-5。ids/wout 前 8 lane 写出。
 * ACE JIT 无 math.h 的 INFINITY/FLT_MAX，以 strata_ace_u32_as_f32 位模式
 * （0xff800000=-INF、0xff7fffff=-FLT_MAX）等价替换，逐位一致。 */
ACE_KERNEL(ace_route_top8,
    void ace_route_top8(const float* logits, int* ids, float* wout,
                        long long ntok, long long ld) {
        const long long t = (long long)BID_X * (BSIZE_X >> 5) + (LID_X >> 5);
        if (t >= ntok) return;
        const int lane = LID_X & 31;
        const float* lg = logits + t * ld;
        float v[8];
        for (int j = 0; j < 8; ++j) v[j] = lg[lane + j * 32];
        float mx = strata_ace_u32_as_f32(0xff800000u);   /* -INFINITY：ACE JIT 无 math.h 常量，位模式等价 */
        for (int j = 0; j < 8; ++j) mx = fmaxf(mx, v[j]);
        mx = strata_ace_warp_max_xor(mx);
        float sum = 0.0f;
        for (int j = 0; j < 8; ++j) { v[j] = strata_ace_exp_acc(v[j] - mx); sum += v[j]; }
        const float rcp = 1.0f / strata_ace_warp_sum_xor(sum);
        for (int j = 0; j < 8; ++j) { v[j] *= rcp; if (isnan(v[j])) v[j] = strata_ace_u32_as_f32(0xff7fffffu); }   /* -FLT_MAX */
        float selected = 0.0f;
        float selected_sum = 0.0f;
        int sel_id = 0;
        for (int rank = 0; rank < 8; ++rank) {
            float best = v[0];
            int ex = lane;
            for (int j = 1; j < 8; ++j) if (v[j] > best) { best = v[j]; ex = lane + j * 32; }
            for (int m = 16; m; m >>= 1) {
                const float ob = strata_ace_shfl_xor(best, m);
                const int oi = strata_ace_shfl_xor_i(ex, m);
                if (ob > best || (ob == best && oi < ex)) { best = ob; ex = oi; }
            }
            if ((ex & 31) == lane) {
                const int idx = ex >> 5;
                for (int j = 0; j < 8; ++j) if (j == idx) v[j] = strata_ace_u32_as_f32(0xff800000u);   /* -INFINITY */
                selected_sum += best;
            }
            if (rank == lane) { selected = best; sel_id = ex; }
        }
        selected_sum = fmaxf(strata_ace_warp_sum_xor(selected_sum), 6.103515625e-5f);
        if (lane < 8) {
            ids[t * 8 + lane] = sel_id;
            wout[t * 8 + lane] = selected / selected_sum;
        }
    }
)

/* route_topk_logits_w64<256,8>（native_router.cu:285，gfx906 生产路径）：
 * 64-lane wavefront 路由 top-K。每 wavefront 一个 token（block dim3(64,4)，
 * tk = BID_X*4 + LID_Y——LID_Y=threadIdx.y 是块内 token 行；误用 BID_Y=blockIdx.y
 * 会令 grid[1]=1 时块内 4 行全算同一 token、漏写其余 token），V = NE/64 = 4 个 key/lane。
 * route_key 保序整数键
 * （NaN→-FLT_MAX、-0 并入 +0），KU 轮 64-lane XOR 树（mask 32..1，浮点键 +
 * 整型索引双 shuffle，最小 id 胜平局），胜者 lane 置键 0。权重 = 选中 logit
 * 减 top0 的 expf（精确）再按 32-lane 子组和（XOR 距离 16..1、width 64，
 * 两个 32-lane 子组独立归约；lane>=32 的 w_raw 为 0 不影响）归一，
 * 下限 6.103515625e-5。 */
ACE_KERNEL(ace_route_topk_w64,
    void ace_route_topk_w64(const float* logits, int* ids, float* weights,
                            int n_tok) {
        const int tk = BID_X * 4 + (int)LID_Y;   /* threadIdx.y（块内行），非 blockIdx.y */
        if (tk >= n_tok) return;
        logits += (long long)tk * 256;
        ids += (long long)tk * 8;
        weights += (long long)tk * 8;
        const int lane = LID_X;
        unsigned int rkey[4];
        for (int j = 0; j < 4; ++j) {
            float x = logits[lane + j * 64];
            if (isnan(x)) x = strata_ace_u32_as_f32(0xff7fffffu);   /* -FLT_MAX（ACE JIT 无 math.h 常量） */
            rkey[j] = strata_ace_route_key(x);
        }
        float sel_logit = strata_ace_u32_as_f32(0xff7fffffu);   /* -FLT_MAX */
        float top0_logit = strata_ace_u32_as_f32(0xff7fffffu);  /* -FLT_MAX */
        for (int rank = 0; rank < 8; ++rank) {
            unsigned int best = rkey[0];
            int expert = lane;
            for (int j = 1; j < 4; ++j) {
                const int bb = rkey[j] > best;
                best = bb ? rkey[j] : best;
                expert = bb ? (lane + j * 64) : expert;
            }
            for (int mask = 32; mask; mask >>= 1) {
                const unsigned int other = strata_ace_shfl_xor64_u(best, mask);
                const int other_id = strata_ace_shfl_xor64_i(expert, mask);
                const int bb = (other > best) || (other == best && other_id < expert);
                best = bb ? other : best;
                expert = bb ? other_id : expert;
            }
            const float bestf = strata_ace_route_unkey(best);
            if (rank == 0) top0_logit = bestf;
            const int win = (expert & 63) == lane;
            for (int j = 0; j < 4; ++j) {
                if (win && lane + j * 64 == expert) rkey[j] = 0u;
            }
            if (win) ids[rank] = expert;
            if (rank == (lane & 31)) sel_logit = bestf;
        }
        const float w_raw = (lane < 8) ? strata_ace_exp_acc(sel_logit - top0_logit) : 0.0f;
        float selected_sum = w_raw;
        for (int mask = 16; mask; mask >>= 1) selected_sum += strata_ace_shfl_xor64(selected_sum, mask);
        selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
        if (lane < 8) weights[lane] = w_raw / selected_sum;
    }
)

/* bf16_f32_mmvf_kernel<256>（native_bf16.cu:87）：bf16 权重 × f32 激活的单行
 * GEMV（每块一个输出）。原生 6 参 ABI 全匹配。build-ace 定义 STRATA_Q4_OPT
 * （strata_geometry.cmake 对 q4_lite+CUDA/HIP 恒定义）且 HIP 下 STRATA_MMVF_Q4W
 * 需 fast 位 2（mmvf_fast() 在 q4_opt_enabled() 时置位），故生产 Qwen4
 * n_in=2048 走 Q4 分支：4 遍展开（wv[4]/xv 先行载入，低/高半各一次有序 fma，
 * 与通用循环同序）。另有 fast!=0 且 n_in==2560 的 5 遍展开与通用步进循环。
 * CHK 诊断分支（fast==2）只写统计缓冲（g_mmvf_chk），不影响输出，省略。
 * 归约：32-lane XOR 树 → shared partials（8 warp）→ 32-lane XOR 树，t==0 写出。
 * grid = grid_pad(n_out, 256)（gfx906 上恒等；padded 块由 n_out 守卫）。 */
ACE_KERNEL(ace_bf16_mmvf256,
    void ace_bf16_mmvf256(const float* x, const unsigned short* w, float* y,
                          int n_in, int fast, int n_out) {
        if ((int)BID_X >= n_out) return;
        const int t = LID_X;
        const unsigned int* weights2 = (const unsigned int*)(w + (long long)BID_X * n_in);
        ACE_SHARED(float, partials, 32);
        if (t < 32) partials[t] = 0.0f;
        BARRIER();
        float acc = 0.0f;
        if ((fast & 4) != 0 && n_in == 2048) {
            unsigned int wv[4];
            float xv[8];
            for (int qq = 0; qq < 4; ++qq) {
                wv[qq] = weights2[t + qq * 256];
                xv[2 * qq] = x[(t + qq * 256) * 2];
                xv[2 * qq + 1] = x[(t + qq * 256) * 2 + 1];
            }
            for (int qq = 0; qq < 4; ++qq) {
                acc = k_fma(strata_ace_u32_as_f32((wv[qq] & 0xffffu) << 16), xv[2 * qq], acc);
                acc = k_fma(strata_ace_u32_as_f32(wv[qq] & 0xffff0000u), xv[2 * qq + 1], acc);
            }
        } else if (fast != 0 && n_in == 2560) {
            unsigned int wv[5];
            float xv[10];
            for (int qq = 0; qq < 5; ++qq) {
                wv[qq] = weights2[t + qq * 256];
                xv[2 * qq] = x[(t + qq * 256) * 2];
                xv[2 * qq + 1] = x[(t + qq * 256) * 2 + 1];
            }
            for (int qq = 0; qq < 5; ++qq) {
                acc = k_fma(strata_ace_u32_as_f32((wv[qq] & 0xffffu) << 16), xv[2 * qq], acc);
                acc = k_fma(strata_ace_u32_as_f32(wv[qq] & 0xffff0000u), xv[2 * qq + 1], acc);
            }
        } else {
            for (int pair = t; pair < n_in / 2; pair += 256) {
                const unsigned int weight = weights2[pair];
                acc = k_fma(strata_ace_u32_as_f32((weight & 0xffffu) << 16), x[pair * 2], acc);
                acc = k_fma(strata_ace_u32_as_f32(weight & 0xffff0000u), x[pair * 2 + 1], acc);
            }
        }
        acc = strata_ace_warp_sum_xor(acc);
        if ((t & 31) == 0) partials[t / 32] = acc;
        BARRIER();
        if (t < 32) acc = strata_ace_warp_sum_xor(partials[t]);
        if (t == 0) y[BID_X] = acc;
    }
)

/* ============================================================================
 * 9b: TQP-149 down_multi (Gyro-L pair trellis) + i8_put_record 直拷
 *
 * 容量策略：tq_lut_i8 码表 2048 项 (8192 hex chars) 以字符串字面量嵌入
 * ACE_KERNEL 源码内本地块。ACE 的 JIT helpers_len = 32768 + Σ(本地块源码+32)，
 * 本地块自动扩容设备库注入预算，避免 strata_ace_ext 溢出（emit 静默截断）。
 * 逗号约束：ACE_KERNEL 宏实参内花括号不保护顶层逗号，故码表用 hex 字符串
 * （预处理原子 token）而非初始化列表。
 * 依赖方向：本地块注入在设备库之前 → 不调用 strata_ace_dp4a/ld_u16 等库函数，
 * 全部内联（dp4a 字节循环、LE u16 位读）；仅用 k_* 前缀内建。
 * ============================================================================ */
ACE_KERNEL(ace_native_down_multi_tq,
    unsigned short strata_ace_tq_lut_at(int i) {
        const char* hx =
            "ecd627f276d3ed2ef8152e1f25eb1bdbed2730e3e41a2dd51ec70df8fef80b4f"
            "16bb16cfe9eb2415d155d8f541f8361e41f3cf1cf72dedee13f60906120813e7"
            "1dd92a07263aea05160ef2f2d3ccd0da430d35f61623d5f30b36e158fa0406ef"
            "e0f5fc273b14f91ef3fb0701ebe2ff0a0fbc240623030304d502320f27ec13da"
            "d206d80e13ca11eb04080d0f3a04cb19dd20d9e324ffed120803f20dede215eb"
            "1615f51c95fde80af208fa11fceedd190b180747fb12fcfbf4fe2a20f5fae0f8"
            "3a2913ddf2edd10301cbe322031efa6f07f5d3120b0311edf318d537d60c1019"
            "04141010df000c01ef0312ef25200fac38f823c01bd300fbf3e9f711ff19e8da"
            "21d80a04d2ddd1e1ebf7d3f5d20a3d1f1f1802f31b400c2af405e2d726fbf918"
            "2af601facc11f0dcfb0605e110db0310559c19d9d22d22fac041fb1f10d6ffeb"
            "2823680bdbe90beafce8e00c16f30123f3fd2eeef40c070d1b15f5e4ff382227"
            "fa4be7e62ad12010d9d40de7cff0d4e7091ef0a40f0900f709eaeaf8061430ff"
            "2f01d215f8f1f5e8b1ed0fd4360d22d00e1b470903d3261bff0edbdbf600060a"
            "fb4308e5da2fdddd1b391812272dcceef120e4efe60e0af4c60ad8ec0ff5d8ef"
            "16c82b371fe3f0c4154504fcf3dc020ae02106c2f21ad3eb221b0f12312e01f0"
            "ccfff1f4db13eb190ad1f51e041600fd1ff00318e3e3fbd3e510040fe5d4092b"
            "e728ecfdf2d0f6bb040c17ed34ed134dfee6faf3f4b528110006e208efe63511"
            "eeaf03d0ed000cf6fc1109dc052b0eb540fc3525f4d62f28063905eb03f0f3f9"
            "0af19be824df0ccb49afc70506d004f40b2305079b21e1250109520f0605fd03"
            "c2e1cdfbe3fbc82818d2014116f1bae101e52ff3fed72f582c31fefcf61388eb"
            "28c9fafecb03e1cf1ac52ce00bf6be11f0ec1e071bf2f41325f8390002ee15f9"
            "3ad217df04deecf824b9f8f3f229f310caf907e7f01bcef84aeae7f4f41c15d4"
            "03e7ede4fd0212d4bffe230de504f914c307fffe13fc0a28fd1dfa54e7f91802"
            "ef47f7e9e800d6f904e53409f300d806ddef3b9fcc2d0715eb000f3514fd2bf0"
            "08175ec1f737eee9b30d46f523e61bebf031fb0b22edfc000519eb023be130ed"
            "b9f9da4f1c09d81412dfd83cfc08ee24ec0d0cefde0d18f324f9f1040b071529"
            "c3142fc0fc192ccdd09029fbf1111b4fbeed31ead1e5f0d6cff4feec10406e2a"
            "faf9febdb9d70ef206e5f0150617f7d82310e414121dff02f71d269c1bfacc0e"
            "0a631f1b0f1f27da411bc21ae9f0c8c4fff2f420f036db0a13e5ebf4393004f0"
            "dbfe2ce4d6dbe0e3e91afd0fc8eaddd00be80ee4f82223ee3319ed1a090a234c"
            "decc00e7f2eae01118f7b05a03241bde190e0ef421e9fbe107fa2116f5112927"
            "3deafb301125fd091a1e07e31b0ae8f20eda0cee1ad00f1d14f2f4f70f061215"
            "02f1efe0e21512f202120cfe1be9edf43fbaef1e1eecf1fc21e416f6b3e5d1f7"
            "bfe7db101bf83202ed1e1a13f22510e4fbe6fb15ef110c17021c1e0f10ff5df0"
            "1b04ffdb0ec709efd5f7f6fde5edd5ff2633080021fe00e9f416edf1040101d6"
            "e5200cf1f60efbefb5cc31f131fc1ddf06a90c0df2f7f81a4604d6ed171efdcb"
            "fb1c0dfce5d1d50f26dd030be82bfeeaf9c5ab0b0707f1e810220720df1ed71d"
            "17e9e5060cfafd14f2efe1e60e08abfcf11cdef7f5c4db2423dafb17f50fdaf4"
            "381b0abff31207ebd2ef511800d90210fffa2df7f6edf30e0efa0ffedc2ceae8"
            "0723fca7d4d7311df3e60a0201f9c24ef4f01a26fa080e214aff22f00532e8e9"
            "e624fd16e7c12c09c3f506ed091cf52a022d2b171bf61ffd00d211e9b1dd1631"
            "ff2ebfc717eb3e0c2af820db07d60a3b1132ef08000f10f338b013eb1ff7e706"
            "12c60bc4deed48d4fbf3e5feeb2119ec38f4e51236bce6f2fbeaf7022fe71bcd"
            "12f7232b23f6f0cd0230de31f20b2dc706d903f8eefef407f50a17e6c7f203d9"
            "4134e3eb03091c47ea1ed921213514d1321430dfe80fed0709310ae629e5cdea"
            "a204d0d004f2cd242e0bf4f5f6f8f9fa16f828d61c17d7012bd9f4eef60c0bf7"
            "131317ef1fff24fc0302f8e3e102d725e229d0ec2b11b2f5092301ea11d13938"
            "21f7c9fd0119f0fef646fa23e50be2062f12f109e81f00f1ec0f26d311270404"
            "0afe43e9dc03c9f50b091e0a070b1835ed400b2ee20b100bdee608fb220019d5"
            "e8b4d745ee210e1302010d1dbe0a45cbffdec932e3fe4df20ff8e4f708251be6"
            "14dfb5c0efee011346ef65fc231e20e6e6fbf42d2fd114074b0de40ee2fca1f7"
            "493bfd2d00154add19f91104f3058111fff004dcca0a2706fd3df12d11f51111"
            "04d7f9e8f2d31beecf0c0c112501d5210b051c1c36e423c60f2ad6c615202009"
            "e409e6c6eb64b61c07f205f5ed0b2daa24f1f7eb210303fde6ddfbce33db3f25"
            "e1c43fee4c1fe31f26eefae4141927fdd4d3d3fcec2bd51403f6cf330d09f2e4"
            "c30e09fc10fa08e93716f2f41302000d2addf1f1ecec0c1fd5b916d928e00107"
            "52d8f0c935f10af22508e4f2dfd914351fe90e1516e13f40ea3acf17f9f7051b"
            "4cf91e2117185128e20d192420f51b29ef850d03d4f92cfa25d7090ff5254d07"
            "4201ff03ed142007e3dddfe0010f2ff63601d2f2e4260329c2bc0ec2fd0729bc"
            "023b1c0fbd051311fe21e9e115034b140011e8041a0c121738e9dac015e6fef4"
            "0a00e3f8f1e108e1f3bf08ff2db5f2ffd9e9f804040ac127098ed224180ffe15"
            "d61af698c302ebdb06e912fe0804ec3205e7bd18f71bf106c6affcfc0321dd1c"
            "14f43cf1c71c27870125d00fb926aa390a2028f604bd11f9dba43708fe00f123"
            "e9f502e8fe1159fe140921a7f102cc15d6fc1b2d23eb0528dd10ef05290f435d"
            "20f9de05edfa2a450120a8f0052ed6eaeb07d013b90ddd08b714142595cff810"
            "1dfe01ecd30d39eeaf0418f11d0505f91706040de01408ee20eee711041d127a"
            "fb0decf0d1e964e2090ea71e061045122be70de9101610ec0e0df82a26e5fdd1"
            "fb0212e1cae52b0c250b2aea260f412c140f051ffafb1a08f2160b13eccccea2"
            "cccceb16fa1a0a0ddaf1f5fce8ca4fe3b347c6610a08f60ff7f61d35ffe8e90d"
            "08f9203bef1930d8dcb9e00e0d01010ce8f719eed704120fee1cff2100eefcf9"
            "fc0ffbb75d0809f1e62feafc0e3a6cebf5dd0b1d2cf401fffe1b26cee6ef0aee"
            "ea2f16a5a72a33f9d8f2e6aa2f17f5c8ece70c1be9fb19e7fac9e59a18291401"
            "22f4e0fe0fe9f408d6e0110219eaead819c0fd0d771413572e1aeef8fb352205"
            "1dea2cfc09f5f43b1219ddfcea11f8ed0febe84e4719dff1fddde818323ade28"
            "34eaf118dd0be61ad507e92506d4d9d8e6f7e0dcea0eccf6fad91f05e538c21f"
            "c4fd02fc943251ccda1dd72c0f0e1916da032628390bfb5f33e631f80336dcfa"
            "bd20e4da2213201e0117ebd10e46fdf0c813100c290210e8100616e4f5ea0df0"
            "1dee0911f41a1ebd001ed1fe0b4008fd22d41d1e12e3e81c3c08000aff1d2424"
            "ef271417e417faece21c571f060edcf815e8e61758e307f4e1e9270cdaf6fe31"
            "e9020522080af6d01cf40ed70e24ed18693ec70f2517f83ee2eef916f4d9f813"
            "4827eff2d21af909031af43433cb17fbe7ffd020ff17d5315c2cca07defaeaf2"
            "2d061a112914cf01e9cfe1f00be1afd4fdf4efb9f7aef1131be4100819001af6"
            "34e1dcf2494908cd172d004722fce03627153543f920fadc2c03e2c9e213fbdf"
            "f9ef35fb1ddc04e30ef713cefeeee51d071b0da00e0b034efbf5cee6fcff03fa"
            "3fc414ef07def30a09f7f00ef733060c0813ea145b14faf1140dffb0d9cbeedd"
            "ef3b122bfdfed901ef13b9e9f71f17975407131b1de5f61a2b2beff50102d80b"
            "f70af4ccfd17fef6090c150a04ec0ce52512130cd8f804ee0ddc0612e6010603"
            "29f1cf4af4e222e1e2f4200102c2f80b11fc05f3fa28f51838d80c0830083bcb"
            "ff05f906060024b1ec091113001b02b7fec70eef09b9161a17ccbef4e7e31904"
            "e3e729f41c0c1b201af015fbedf60cd4fc0414b5e714e0490cebb49ee5e500f8"
            "c6dcdc00eeebff0806580af9ee15e52bff2309d316c4160ce834bed006dc29e2"
            "dbebc3f0fa0b08f7e4e90ffc20fb2efe06f6eafe1a1a2d6a3305030f0307f1e5"
            "07f0e22ecf28d8cfcad80de240150e101e30f902bd2ef9bf1808ee0dfee2d428"
            "eefce1bff9e12bed03e114ed1af4b7063c180e059612fbf73cf6fa000ce3e70b"
            "00ced5f0f303ae160f02ccf2234209e8ebeaefeac5e6f0f6f24e26001a02c337"
            "19fbe009063f002bf000071d0d31e02cda28f40dee0f24f3e8f0fd0b04cd04e9"
            "29fdf8fe54f7f6220bfce0f31fe128180b0e18ddf3231322fd05e9d40efe029e"
            "f7db1239f4f31d00fdf2fe26d517e400101be0efb8b21611f9250e00e9460625"
            "08110d122df1f9f5f6e607c6ec10c42d0fdefde02c24181942dd3321fcda06fc"
            "c7eefce40919defe2c3fc717fdc2eff00ff1f31415dceb0bd9de09e300280502"
            "def40719130322dde9e514e3ecc6fa0f0df5181c19e203c710f7d23e3f10f608"
            "ca42fb2a13e90cf31bd7173aecdff10fdafc12f413f0f9fce5f9eaeec5cc26f5"
            "b8f10412e4780106f8de1ed6f2403a4d151d5a521a30f6f2dd150e27f0f80d06"
            "181413f9f616dffcff0c163fb22e11001b00da07eed95fd5d8e6a9e5f4dfdbe5"
            "e2b8563bcb20392350ffcfc717dbe0ec17f9641cfdf60a0b1405a7c911e6ec24"
            "f72422080fe600f540d43f041f2b102e09dfee2a1120e916f1d9fc1b06f21604"
            "2b001f0ce310f9ea1bb64b3008d9ee090b25fed4ffe4fb09f705e200f7304421"
            "1609ecf213d74bc0e3423234f21e1e03fd121b06ea280a15e10410d9df02142e"
            "e2f612fbef17f9d6e6eb0d2d2efa0d19271dcffe1ed30c0b072803ea0eed1cf0"
            "d2c0edc0072e09f30808b3fe280a180d03ff1df610e2f7fbfefa23cbdeea1ecf"
            "c4d514f707b2050846e4cfd5dd12e0072f04f8001906e5cd26e235d0dc05210e"
            "cde205fd01f7e922df172d14db0df72740e40c15ddd6d817965210cb08ec19e5"
            "45fb302318f5e6e8000022f2d809f6f6020dd1fb2debf6e0e304d3afa312eed3"
            "0bde3cfbb838dbe002e3e4fcf6f40e1715ff0bece0d3f7183a0f120b0c04db16"
            "29ff20de2024a3da2221f2fa180be2e0ce051a18000802de1965e73e15f5fd23"
            "fa2de6d7320c32f407090bdb24e814e1cc39f7cc0ad6ce092edcc80123e4e609"
            "20ebe5f434fee9bbeed0e9defc25f80d06fef9121ef4ed05fc212a1b28e7eb12"
            "ea091e151bfd1726110905f7f5141ce2cdddf6d30034f91b1de7f427100135c5"
            "e9130cffc0dbdde3130a11f033d5e1191c233604c3eb1efb021552ec27f0131f"
            "e6e0fa39da1aebfa100406ca16d7141510ee080613fff7f9050bccba0fce1cfc"
            "fa0d02f519aff606ddc60104f501a4b7dbee130606f81c02c7231e1218212e0e"
            "221828eec9d2d20126e9e8fd1513e1fa05ff01dcfbfd070f420728c319fe2330"
            "0ac90ddfeb1c201321580fe00b10220b13c0d31d02fe16ede4021e2738fd27f9"
            "ee023ae6e433c0f9dd41ff131d192d4dee57d405f9e6ec3605faf4301fccfe29"
            "e3f278fa0dd1120d03260306d8fbd5e42905d8fec8e11ec2ddf62604deb01df2"
            "f6141c110735d50adc390bd9c6f9d8111601f6ef0a171acab122fcd70afadf1b"
            "f4ecefe3fceb342af0fa0cce1607f6031ae0daf9f80700e137defe1ff9d13cdb"
            "ba00ef0be13b1df900f3db34e7edd8633d0016fde9071014de24f1de17ff20f2"
;
        const char* p = hx + i * 4;
        unsigned int v = 0;
        for (int j = 0; j < 4; ++j) {
            char c = p[j];
            unsigned int d = (c >= '0' && c <= '9') ? (unsigned int)(c - '0')
                         : (c >= 'a' && c <= 'f') ? (unsigned int)(c - 'a' + 10) : 0u;
            v = (v << 4) | d;
        }
        return (unsigned short)v;
    }
    float strata_ace_tq_dot7(const unsigned char* row, const unsigned char* xq, int kbx, int iqs) {
        /* block_tqp7: {u16 d; u8 qs[56]} = 58B; K=7, NB=56, NW=8 */
        const unsigned char* b = row + (size_t)kbx * 58;
        const unsigned char* qs = b + 2;
        const int lane = iqs / 4;
        const int pidx = (7 - lane) * 7;
        /* 8-byte window → u64 */
        unsigned long long w = 0;
        for (int j = 0; j < 8; ++j) {
            const int idx0 = pidx + j;
            w |= ((unsigned long long)qs[idx0 < 56 ? idx0 : idx0 - 56]) << (8 * j);
        }
        /* 65th bit (i8 = pidx+8) for K=7 */
        const int i8 = pidx + 8;
        const unsigned int hi = (unsigned int)qs[i8 < 56 ? i8 : i8 - 56];
        /* 8 states: 16-bit fields at bit (7-i)*K */
        unsigned int s0 = 0;
        unsigned int s1 = 0;
        unsigned int s2 = 0;
        unsigned int s3 = 0;
        unsigned int s4 = 0;
        unsigned int s5 = 0;
        unsigned int s6 = 0;
        unsigned int s7 = 0;
        {
            const int sh0 = 49; /* (7-0)*7=49 */
            const unsigned int lo0 = (unsigned int)(w >> sh0);
            const unsigned int top0 = (sh0 > 48) ? (hi << (64 - sh0)) : 0u;
            s0 = (lo0 | top0) & 0xFFFFu;
        }
        {
            const int sh1 = 42; /* (7-1)*7=42 */
            const unsigned int lo1 = (unsigned int)(w >> sh1);
            const unsigned int top1 = (sh1 > 48) ? (hi << (64 - sh1)) : 0u;
            s1 = (lo1 | top1) & 0xFFFFu;
        }
        {
            const int sh2 = 35;
            const unsigned int lo2 = (unsigned int)(w >> sh2);
            const unsigned int top2 = (sh2 > 48) ? (hi << (64 - sh2)) : 0u;
            s2 = (lo2 | top2) & 0xFFFFu;
        }
        {
            const int sh3 = 28;
            const unsigned int lo3 = (unsigned int)(w >> sh3);
            const unsigned int top3 = (sh3 > 48) ? (hi << (64 - sh3)) : 0u;
            s3 = (lo3 | top3) & 0xFFFFu;
        }
        {
            const int sh4 = 21;
            const unsigned int lo4 = (unsigned int)(w >> sh4);
            const unsigned int top4 = (sh4 > 48) ? (hi << (64 - sh4)) : 0u;
            s4 = (lo4 | top4) & 0xFFFFu;
        }
        {
            const int sh5 = 14;
            const unsigned int lo5 = (unsigned int)(w >> sh5);
            const unsigned int top5 = (sh5 > 48) ? (hi << (64 - sh5)) : 0u;
            s5 = (lo5 | top5) & 0xFFFFu;
        }
        {
            const int sh6 = 7;
            const unsigned int lo6 = (unsigned int)(w >> sh6);
            const unsigned int top6 = (sh6 > 48) ? (hi << (64 - sh6)) : 0u;
            s6 = (lo6 | top6) & 0xFFFFu;
        }
        {
            const int sh7 = 0;
            const unsigned int lo7 = (unsigned int)(w >> sh7);
            const unsigned int top7 = (sh7 > 48) ? (hi << (64 - sh7)) : 0u;
            s7 = (lo7 | top7) & 0xFFFFu;
        }
        /* LUT decode: 4 ints (8 weights) */
        int q0 = 0;
        int q1 = 0;
        int q2 = 0;
        int q3 = 0;
        {
            const unsigned int x0 = (s0 & 0x7FFFu) * 0x9e3779b1u;
            const unsigned int x1 = (s1 & 0x7FFFu) * 0x9e3779b1u;
            q0 = (int)(strata_ace_tq_lut_at((int)(x0 >> 21)) | ((unsigned int)strata_ace_tq_lut_at((int)(x1 >> 21)) << 16));
        }
        {
            const unsigned int x0 = (s2 & 0x7FFFu) * 0x9e3779b1u;
            const unsigned int x1 = (s3 & 0x7FFFu) * 0x9e3779b1u;
            q1 = (int)(strata_ace_tq_lut_at((int)(x0 >> 21)) | ((unsigned int)strata_ace_tq_lut_at((int)(x1 >> 21)) << 16));
        }
        {
            const unsigned int x0 = (s4 & 0x7FFFu) * 0x9e3779b1u;
            const unsigned int x1 = (s5 & 0x7FFFu) * 0x9e3779b1u;
            q2 = (int)(strata_ace_tq_lut_at((int)(x0 >> 21)) | ((unsigned int)strata_ace_tq_lut_at((int)(x1 >> 21)) << 16));
        }
        {
            const unsigned int x0 = (s6 & 0x7FFFu) * 0x9e3779b1u;
            const unsigned int x1 = (s7 & 0x7FFFu) * 0x9e3779b1u;
            q3 = (int)(strata_ace_tq_lut_at((int)(x0 >> 21)) | ((unsigned int)strata_ace_tq_lut_at((int)(x1 >> 21)) << 16));
        }
        /* weight scale: LE u16 → f16 → f32 */
        const float d = k_f16_to_f32((unsigned short)((unsigned int)b[0] | ((unsigned int)b[1] << 8)));
        /* activation: block_q8_1 36B stride; l=iqs/4; b8 at (kbx*4 + l/2)*36 */
        const int l = iqs / 4;
        const unsigned char* b8 = xq + (size_t)(kbx * 4 + l / 2) * 36;
        /* qs at b8+4, int offset 4*(l&1) → byte offset 16*(l&1) */
        const unsigned char* qp = b8 + 4 + 16 * (l & 1);
        /* dp4a chain (inline, 4 pairs) */
        int sumi = 0;
        for (int ii = 0; ii < 4; ++ii) {
            const int a = (int)((unsigned int)qp[4*ii] | ((unsigned int)qp[4*ii+1] << 8)
                      | ((unsigned int)qp[4*ii+2] << 16) | ((unsigned int)qp[4*ii+3] << 24));
            const int bv = (ii == 0) ? q0 : (ii == 1) ? q1 : (ii == 2) ? q2 : q3;
            for (int j = 0; j < 4; ++j) {
                int va = (a >> (8 * j)) & 0xff;
                int vb = (bv >> (8 * j)) & 0xff;
                if (va >= 128) va -= 256;
                if (vb >= 128) vb -= 256;
                sumi += va * vb;
            }
        }
        /* activation scale */
        const float ds = k_f16_to_f32((unsigned short)((unsigned int)b8[0] | ((unsigned int)b8[1] << 8)));
        /* r.d * (ds * TQ_LUT_I8_SCALE) * (float)sumi — two independent multiplies, no FMA */
        return d * (ds * (3.984375f / 127.0f)) * (float)sumi;
    }
    void ace_native_down_multi_tq(strata_ace_dn_t m) {
        const int lane = LID & 31;
        const int warp = LID >> 5;
        const int r = BID_X * 8 + warp;
        const bool valid_r = r < m.L.n_embd;
        const size_t off = (size_t)m.L.down_off + (size_t)(valid_r ? r : 0) * (size_t)m.L.d_row;
        const int nb = (int)(m.L.n_ff / 128);   /* TQP: qk=128 */
        const int ipb = 8;                        /* Fmt<149>::ipb */
        const int step = 4;                       /* Fmt<149>::step */
        const size_t hstride = (size_t)(m.L.n_ff / 32) * 36;
        const int ng = *m.n_groups;
        if (!valid_r) return;
        for (int g = BID_Y; g < ng; g += GRID_Y) {
            const int e0 = m.grp_start[g];
            const int e1 = m.grp_start[g + 1];
            if (e0 >= e1) continue;
            const unsigned char* blob = (const unsigned char*)(size_t)m.grp_ptr[g];
            const unsigned char* wr = blob + off;
            for (int e = e0; e < e1; e += 4) {
                const int n = (e1 - e < 4) ? (e1 - e) : 4;
                for (int c = 0; c < n; ++c) {
                    const unsigned char* x = m.hq + (size_t)(e + c) * hstride;
                    float s = 0.0f;
                    for (int k = lane; k < nb * ipb; k += 32) {
                        const int kbx = k / ipb;
                        const int iqs = step * (k % ipb);
                        s += strata_ace_tq_dot7(wr, x, kbx, iqs);
                    }
                    s = strata_ace_warp_sum_xor(s);
                    if (lane == 0)
                        m.out[(size_t)m.ent_dst[e + c] * (size_t)m.L.n_embd + r] = s;
                }
            }
        }
    }
)
ACE_KERNEL(ace_i8_put_record,
    typedef struct { unsigned int w[128]; } strata_ace_i8rec_t;
    void ace_i8_put_record(strata_ace_i8rec_t a, unsigned int* dst, int nw) {
        for (int i = LID_X; i < nw; i += 128) dst[i] = a.w[i];
    }
)

/* bf16_f32_mmvf_multi_kernel<256,2,true,false>（native_bf16.cu:155）：NT=2 的
 * bf16 权重 × f32 激活多 token GEMV。每块一行输出、256 线程，2 个 token 并行。
 * 原生 8 参 ABI：(x, ldx, w, y, ldy, n_in, n_tok, fast)，ldx/ldy 为 int64_t 按值。
 * GRID_T=false → token0=0；EXACT_T=true → 2 token 无条件处理。
 * 三分支：Q4W((fast&4)&&n_in==2048) / 2560 展开(fast&&n_in==2560) / 通用循环。
 * CHK 诊断分支省略（不影响输出）。
 * 归约：per-token 32-lane XOR 树 → shared partials[2][32]（8 warp）→ 32-lane XOR 树。
 * grid=(n_out,1,1), block=(256,1,1)。 */
ACE_KERNEL(ace_bf16_mmvf_multi256_nt2,
    void ace_bf16_mmvf_multi256_nt2(const float* x, long long ldx,
                                     const unsigned short* w, float* y,
                                     long long ldy, int n_in, int n_tok, int fast) {
        (void)n_tok;  /* EXACT_T=true: 2 tokens always processed */
        const int t = LID_X;
        const unsigned int* weights2 = (const unsigned int*)(w + (long long)BID_X * n_in);
        ACE_SHARED(float, partials, 64);  /* partials[2][32] flattened */
        if (t < 32) { partials[t] = 0.0f; partials[32 + t] = 0.0f; }
        BARRIER();
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if ((fast & 4) != 0 && n_in == 2048) {
            unsigned int wv[4];
            float x0v[8];
            float x1v[8];
            for (int qq = 0; qq < 4; ++qq) {
                wv[qq] = weights2[t + qq * 256];
                x0v[2 * qq] = x[(t + qq * 256) * 2];
                x0v[2 * qq + 1] = x[(t + qq * 256) * 2 + 1];
                x1v[2 * qq] = x[ldx + (t + qq * 256) * 2];
                x1v[2 * qq + 1] = x[ldx + (t + qq * 256) * 2 + 1];
            }
            for (int qq = 0; qq < 4; ++qq) {
                float wf0 = strata_ace_u32_as_f32((wv[qq] & 0xffffu) << 16);
                float wf1 = strata_ace_u32_as_f32(wv[qq] & 0xffff0000u);
                acc0 = k_fma(wf0, x0v[2 * qq], acc0);
                acc0 = k_fma(wf1, x0v[2 * qq + 1], acc0);
                acc1 = k_fma(wf0, x1v[2 * qq], acc1);
                acc1 = k_fma(wf1, x1v[2 * qq + 1], acc1);
            }
        } else if (fast != 0 && n_in == 2560) {
            unsigned int wv[5];
            float x0v[10];
            float x1v[10];
            for (int qq = 0; qq < 5; ++qq) {
                wv[qq] = weights2[t + qq * 256];
                x0v[2 * qq] = x[(t + qq * 256) * 2];
                x0v[2 * qq + 1] = x[(t + qq * 256) * 2 + 1];
                x1v[2 * qq] = x[ldx + (t + qq * 256) * 2];
                x1v[2 * qq + 1] = x[ldx + (t + qq * 256) * 2 + 1];
            }
            for (int qq = 0; qq < 5; ++qq) {
                float wf0 = strata_ace_u32_as_f32((wv[qq] & 0xffffu) << 16);
                float wf1 = strata_ace_u32_as_f32(wv[qq] & 0xffff0000u);
                acc0 = k_fma(wf0, x0v[2 * qq], acc0);
                acc0 = k_fma(wf1, x0v[2 * qq + 1], acc0);
                acc1 = k_fma(wf0, x1v[2 * qq], acc1);
                acc1 = k_fma(wf1, x1v[2 * qq + 1], acc1);
            }
        } else {
            for (int pair = t; pair < n_in / 2; pair += 256) {
                const unsigned int weight = weights2[pair];
                float wf0 = strata_ace_u32_as_f32((weight & 0xffffu) << 16);
                float wf1 = strata_ace_u32_as_f32(weight & 0xffff0000u);
                acc0 = k_fma(wf0, x[pair * 2], acc0);
                acc0 = k_fma(wf1, x[pair * 2 + 1], acc0);
                acc1 = k_fma(wf0, x[ldx + pair * 2], acc1);
                acc1 = k_fma(wf1, x[ldx + pair * 2 + 1], acc1);
            }
        }
        /* per-token warp sum + block reduce */
        acc0 = strata_ace_warp_sum_xor(acc0);
        acc1 = strata_ace_warp_sum_xor(acc1);
        if ((t & 31) == 0) { partials[t / 32] = acc0; partials[32 + t / 32] = acc1; }
        BARRIER();
        if (t < 32) {
            acc0 = strata_ace_warp_sum_xor(partials[t]);
            acc1 = strata_ace_warp_sum_xor(partials[32 + t]);
        }
        if (t == 0) {
            y[BID_X] = acc0;
            y[ldy + BID_X] = acc1;
        }
    }
)

/* block_scores_kernel（qsa_select.cu:74）：QSA 块评分。每 warp 处理一个 block b，
 * grid=(ceil(reach/8), nq)、block=256（8 warp）。IDX_DIM=128、IDX_HEADS=4、R=4、
 * SCORE_WARPS=8、kStepCount=4（steps[qi*4+1]=n_kv、steps[qi*4+2]=n_bid）。
 * 每 head：4 元素点积 → 32-lane XOR 归约 → ReLU → 累加。
 * 尾块 b==n_bid 用 dead 键；n_kv%4!=0 时 +1e9。lane0 写出。 */
ACE_KERNEL(ace_block_scores,
    void ace_block_scores(const float* pooled, const float* dead, const float* q_idx,
                          const int* steps, long long max_blocks, float* out) {
        const long long qi = BID_Y;
        const int* st = steps + qi * 4;
        const long long n_kv = (long long)st[1];
        const long long n_bid = (long long)st[2];
        const long long b = (long long)BID_X * 8 + (LID_X >> 5);
        if (b > n_bid || b >= max_blocks) return;
        const int lane = LID_X & 31;
        const float* key = (b == n_bid) ? dead : pooled + b * 128;
        const float kx = key[lane * 4];
        const float ky = key[lane * 4 + 1];
        const float kz = key[lane * 4 + 2];
        const float kw = key[lane * 4 + 3];
        const float* q = q_idx + qi * 512 + lane * 4;
        float score = 0.0f;
        for (int h = 0; h < 4; ++h) {
            const float* qh = q + h * 128;
            float d = kx * qh[0] + ky * qh[1] + kz * qh[2] + kw * qh[3];
            d = strata_ace_warp_sum_xor(d);
            score += d > 0.0f ? d : 0.0f;
        }
        if (lane == 0) {
            if (b == n_bid && n_kv % 4 != 0) score += 1e9f;
            out[qi * max_blocks + b] = score;
        }
    }
)

/* block_scores_multi_kernel（qsa_select.cu:2664）：固定 grid 扫描全部 block，
 * 每个 (block, query) 与 block_scores_kernel 同序 4-head 点积 + XOR 归约 + ReLU。
 * native 9 参 ABI 经适配器展平为单个按值结构参数，规避 bool(1B) 与
 * QsaScoreRows(136B 按值) 的窄参 ABI 细节。grid=(256,1,1), block=256, shared=0。 */
ACE_KERNEL(ace_block_scores_multi,
    typedef struct {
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
    } strata_ace_bs_multi_t;
    void ace_block_scores_multi(strata_ace_bs_multi_t a) {
        const int nq = a.nq;
        const long long max_blocks = a.max_blocks;
        const int own = a.srow_n > 0;
        const int t = LID_X;
        ACE_SHARED(float, qs, 4096);
        ACE_SHARED(long long, s_nkv, 8);
        ACE_SHARED(long long, s_nbid, 8);
        if (!a.early_exit) {
            for (int i = t; i < nq * 512; i += 256) qs[i] = a.q_idx[i];
        }
        if (t < nq) {
            s_nkv[t] = (long long)a.steps[t * 4 + 1];
            s_nbid[t] = (long long)a.steps[t * 4 + 2];
        }
        BARRIER();
        long long top = 0;
        for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
        if (a.early_exit) {
            if ((long long)BID_X * 8 > top) return;
            for (int i = t; i < nq * 512; i += 256) qs[i] = a.q_idx[i];
            BARRIER();
        }
        const int lane = t & 31;
        const long long wstride = (long long)GRID_X * 8;
        for (long long b = (long long)BID_X * 8 + (t >> 5);
             b <= top && b < max_blocks; b += wstride) {
            for (int qi = 0; qi < nq; ++qi) {
                const long long n_bid = s_nbid[qi];
                if (b > n_bid) continue;
                const float* key;
                if (own) {
                    key = (b == n_bid) ? (a.row_dead[qi] + lane * 4)
                                       : (a.row_pooled[qi] + b * 128 + lane * 4);
                } else {
                    key = (b == n_bid) ? (a.dead + lane * 4)
                                       : (a.pooled + b * 128 + lane * 4);
                }
                const float kx = key[0];
                const float ky = key[1];
                const float kz = key[2];
                const float kw = key[3];
                const float* q = qs + qi * 512 + lane * 4;
                float score = 0.0f;
                for (int h = 0; h < 4; ++h) {
                    const float* qh = q + h * 128;
                    float d = kx * qh[0] + ky * qh[1] + kz * qh[2] + kw * qh[3];
                    d = strata_ace_warp_sum_xor(d);
                    score += d > 0.0f ? d : 0.0f;
                }
                if (lane == 0) {
                    if (b == n_bid && s_nkv[qi] % 4 != 0) score += 1e9f;
                    a.out[qi * max_blocks + b] = score;
                }
            }
        }
    }
)

/* block_topk_reg_kernel<33>（qsa_select.cu:1654）：QSA top-k 寄存器路径。
 * 每 query 一个 CTA（1024 线程 = 32 warp），每线程持有 PER=33 个 block 的保序 key，
 * 4 轮 8-bit radix select（每 warp 一份 256 bin 直方图，atomic_add 加权计数）得到
 * 第 width 大 cell 的阈值 thr，再按 thr 收集 >thr 与 =thr（平局取低索引）写出 ids。
 * 与原生逐位等价：order_key / warp 前缀和 / 直方图折合顺序 / 平局预算一致。
 * grid=(nq,1,1), block=(1024,1,1), shared_mem=0。 */
ACE_KERNEL(ace_block_topk_reg33,
    unsigned int strata_ace_order_key(float s) {
        const float v = s + 0.0f;
        if (!(v == v)) return 0u;
        union { unsigned int u; float f; } cvt;
        cvt.f = v;
        const unsigned int b = cvt.u;
        return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    }
    int strata_ace_block_excl_scan(int v, int* s_warp, int* total) {
        const int tid = LID_X;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        int x = v;
        for (int o = 1; o < 32; o <<= 1) {
            const int y = k_shuffle_up_w(x, o, 32);
            if (lane >= o) x += y;
        }
        if (lane == 31) s_warp[warp] = x;
        BARRIER();
        if (warp == 0) {
            int w = s_warp[lane];
            int z = w;
            for (int o = 1; o < 32; o <<= 1) {
                const int y = k_shuffle_up_w(z, o, 32);
                if (lane >= o) z += y;
            }
            s_warp[lane] = z - w;
            if (lane == 31) s_warp[32] = z;
        }
        BARRIER();
        const int r = s_warp[warp] + x - v;
        *total = s_warp[32];
        BARRIER();
        return r;
    }
    void ace_block_topk_reg33(const float* scores, const int* steps, long long max_blocks,
                              long long cap, int* ids) {
        (void)cap;
        ACE_SHARED(int, hist, 32 * 256);
        ACE_SHARED(int, s_warp, 33);
        ACE_SHARED(int, s_digit, 1);
        ACE_SHARED(int, s_above, 1);
        const long long qi = BID_X;
        const int* st = steps + qi * 4;
        const long long n_kv = (long long)st[1];
        const long long n_bid = (long long)st[2];
        const long long width = (long long)st[3];
        int* out = ids + qi * cap;
        const int t = LID_X;
        const int lane = t & 31;
        const int warp = t >> 5;
        if (n_kv <= width) {
            for (long long j = t; j < n_kv; j += 1024) out[j] = (int)j;
            return;
        }
        const float* sc = scores + qi * max_blocks;
        const long long nb = n_bid + 1;
        const long long per = (nb + 1024 - 1) / 1024;
        const long long b0 = (long long)t * per;
        const long long b1 = (b0 + per < nb) ? (b0 + per) : nb;
        unsigned int key[33];
        for (int j = 0; j < 33; ++j) key[j] = (b0 + j < b1) ? strata_ace_order_key(sc[b0 + j]) : 0u;
        unsigned int prefix = 0;
        int above = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = lane; i < 256; i += 32) hist[warp * 256 + i] = 0;
            BARRIER();
            const unsigned int hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
            for (int j = 0; j < 33; ++j) {
                const long long b = b0 + j;
                if (b >= b1) break;
                const int w = (b < n_bid) ? 4 : (int)(n_kv - n_bid * 4);
                if (w == 0) continue;
                if ((key[j] & hi_mask) == (prefix & hi_mask))
                    atomic_add(&hist[warp * 256 + ((key[j] >> shift) & 255)], w);
            }
            BARRIER();
            if (t < 256) {
                int s = 0;
                for (int w2 = 0; w2 < 32; ++w2) s += hist[w2 * 256 + t];
                hist[t] = s;
            }
            BARRIER();
            int v = 0;
            int x = 0;
            if (t < 256) {
                v = hist[0 * 256 + (255 - t)];
                x = v;
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = k_shuffle_up_w(x, o, 32);
                    if (lane >= o) x += y;
                }
                if (lane == 31) s_warp[warp] = x;
            }
            BARRIER();
            if (t < 256) {
                int inc = x;
                for (int w2 = 0; w2 < warp; ++w2) inc += s_warp[w2];
                const int before = above + inc - v;
                if (before < width && (above + inc >= width || t == 255)) {
                    s_digit[0] = 255 - t;
                    s_above[0] = before;
                }
            }
            BARRIER();
            prefix |= (unsigned int)s_digit[0] << shift;
            above = s_above[0];
            BARRIER();
        }
        const unsigned int thr = prefix;
        const long long eq_budget = width - above;
        int gt = 0;
        int eq = 0;
        for (int j = 0; j < 33; ++j) {
            const long long b = b0 + j;
            if (b >= b1) break;
            const int w = (b < n_bid) ? 4 : (int)(n_kv - n_bid * 4);
            if (w == 0) continue;
            if (key[j] > thr) gt += w;
            else if (key[j] == thr) eq += w;
        }
        int tot = 0;
        const int eq_before = strata_ace_block_excl_scan(eq, s_warp, &tot);
        long long my_eq = eq_budget - eq_before;
        if (my_eq < 0) my_eq = 0;
        if (my_eq > eq) my_eq = eq;
        const int sel = gt + (int)my_eq;
        long long wpos = strata_ace_block_excl_scan(sel, s_warp, &tot);
        long long eq_left = my_eq;
        for (int j = 0; j < 33; ++j) {
            const long long b = b0 + j;
            if (b >= b1) break;
            const int w = (b < n_bid) ? 4 : (int)(n_kv - n_bid * 4);
            if (w == 0) continue;
            if (key[j] > thr) {
                for (int c = 0; c < w; ++c) out[wpos++] = (int)(b * 4 + c);
            } else if (key[j] == thr) {
                for (int c = 0; c < w && eq_left > 0; ++c, --eq_left)
                    out[wpos++] = (int)(b * 4 + c);
            }
        }
    }
)

/* block_topk_kernel（qsa_select.cu:103）：QSA top-k 参照 radix select。
 * 每 query 一个 CTA（256 线程），全 CTA 共享一份 256-bin 直方图，4 轮 8-bit
 * radix 定出第 width 大 cell 的阈值 thr，再按 thr 收集 >thr 与 =thr（平局低索引优先）。
 * 与 block_topk_reg_kernel<33> 选择规则一致、ids 逐位相同。
 * grid=(nq,1,1), block=(256,1,1), shared_mem=0。 */
ACE_KERNEL(ace_block_topk,
    unsigned int strata_ace_topk_ref_order_key(float s) {
        const float v = s + 0.0f;
        if (!(v == v)) return 0u;
        union { unsigned int u; float f; } cvt;
        cvt.f = v;
        const unsigned int b = cvt.u;
        return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    }
    void ace_block_topk(const float* scores, const int* steps, long long max_blocks,
                        long long cap, int* ids) {
        ACE_SHARED(int, hist, 256);
        ACE_SHARED(int, s_a, 256);
        ACE_SHARED(int, s_b, 256);
        ACE_SHARED(int, s_digit, 1);
        ACE_SHARED(int, s_above, 1);
        const long long qi = BID_X;
        const int* st = steps + qi * 4;
        const long long n_kv = (long long)st[1];
        const long long n_bid = (long long)st[2];
        const long long width = (long long)st[3];
        int* out = ids + qi * cap;
        const int t = LID_X;
        if (n_kv <= width) {
            for (long long j = t; j < n_kv; j += 256) out[j] = (int)j;
            return;
        }
        const float* sc = scores + qi * max_blocks;
        const long long nb = n_bid + 1;
        const long long per = (nb + 256 - 1) / 256;
        const long long b0 = (long long)t * per;
        const long long b1 = (b0 + per < nb) ? (b0 + per) : nb;
        unsigned int prefix = 0;
        int above = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = t; i < 256; i += 256) hist[i] = 0;
            BARRIER();
            const unsigned int hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
            for (long long b = b0; b < b1; ++b) {
                const int w = (b < n_bid) ? 4 : (int)(n_kv - n_bid * 4);
                if (w == 0) continue;
                const unsigned int k = strata_ace_topk_ref_order_key(sc[b]);
                if ((k & hi_mask) == (prefix & hi_mask)) atomic_add(&hist[(k >> shift) & 255], w);
            }
            BARRIER();
            if (t == 0) {
                int cum = above;
                int d = 255;
                for (; d > 0; --d) {
                    if (cum + hist[d] >= width) break;
                    cum += hist[d];
                }
                s_digit[0] = d;
                s_above[0] = cum;
            }
            BARRIER();
            prefix |= (unsigned int)s_digit[0] << shift;
            above = s_above[0];
            BARRIER();
        }
        const unsigned int thr = prefix;
        const long long eq_budget = width - above;
        int gt = 0;
        int eq = 0;
        for (long long b = b0; b < b1; ++b) {
            const int w = (b < n_bid) ? 4 : (int)(n_kv - n_bid * 4);
            if (w == 0) continue;
            const unsigned int k = strata_ace_topk_ref_order_key(sc[b]);
            if (k > thr) gt += w;
            else if (k == thr) eq += w;
        }
        s_a[t] = gt;
        s_b[t] = eq;
        BARRIER();
        if (t == 0) {
            int ag = 0;
            int ae = 0;
            for (int i = 0; i < 256; ++i) {
                const int g = s_a[i];
                const int e = s_b[i];
                s_a[i] = ag;
                s_b[i] = ae;
                ag += g;
                ae += e;
            }
        }
        BARRIER();
        const long long eq_before = s_b[t];
        long long my_eq = eq_budget - eq_before;
        if (my_eq < 0) my_eq = 0;
        if (my_eq > eq) my_eq = eq;
        const int sel = gt + (int)my_eq;
        BARRIER();
        s_a[t] = sel;
        BARRIER();
        if (t == 0) {
            int a = 0;
            for (int i = 0; i < 256; ++i) {
                const int c = s_a[i];
                s_a[i] = a;
                a += c;
            }
        }
        BARRIER();
        long long wpos = s_a[t];
        long long eq_left = my_eq;
        for (long long b = b0; b < b1; ++b) {
            const int w = (b < n_bid) ? 4 : (int)(n_kv - n_bid * 4);
            if (w == 0) continue;
            const unsigned int k = strata_ace_topk_ref_order_key(sc[b]);
            if (k > thr) {
                for (int c = 0; c < w; ++c) out[wpos++] = (int)(b * 4 + c);
            } else if (k == thr) {
                for (int c = 0; c < w && eq_left > 0; ++c, --eq_left)
                    out[wpos++] = (int)(b * 4 + c);
            }
        }
    }
)

/* kv_append_q8_kernel<false/true>（kv_q8.cu:164）：--kv int8 生产路径的 KV 追加量化。
 * 一线程一个 64 值组的元素（block=64，grid=(kv_heads, head_dim/64, 2*N)），
 * 组内 warp XOR 归约 2 次 + shared 合并求 amax，软件 RNE f32→f16 存 scale，
 * 再按存储 scale 反解与 RNE 取整到 int8 ±127，写 VRAM 页与宿主镜像。
 * MULTI=false 与 MULTI=true 的差异只在 j=BID_Z>>1 与 stride，运行期直通可共用一核。
 * 14 参原生 ABI（含 64B KvHostPools 按值）经适配器展平为单个按值结构参数。 */
ACE_KERNEL(ace_kv_append_q8,
    typedef struct {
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
    } strata_ace_kv_append_q8_t;
    void ace_kv_append_q8(strata_ace_kv_append_q8_t a) {
        ACE_SHARED(float, warp_max, 2);
        const int j = BID_Z >> 1;
        const int* step = a.step + (size_t)j * a.step_stride;
        const float* kcur = a.kcur + (size_t)j * a.cur_stride;
        const float* vcur = a.vcur + (size_t)j * a.cur_stride;
        const long long pos = (long long)step[0];
        const int h = BID_X;
        const int g = BID_Y;
        const int t = LID_X;
        const int is_v = (BID_Z & 1) != 0;
        const int groups = a.head_dim / 64;
        const float x = (is_v ? vcur : kcur)[(size_t)h * a.head_dim + (size_t)g * 64 + t];
        float amax_w = fabsf(x);
        for (int o = 16; o > 0; o >>= 1) amax_w = fmaxf(amax_w, k_shuffle_xor_w(amax_w, o, 32));
        if ((t & 31) == 0) warp_max[t >> 5] = amax_w;
        BARRIER();
        const float amax = fmaxf(warp_max[0], warp_max[1]);
        const unsigned short sbits = strata_ace_f16_from_f32(amax / 127.0f);
        const float sf = strata_ace_f32_from_f16(sbits);
        int q = 0;
        if (sf > 0.0f) {
            q = (int)rintf(x / sf);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
        }
        const long long page = (long long)a.table[pos / a.page_size];
        if (page >= 0) {
            const long long row = (page * a.kv_heads + h) * a.page_size + (pos % a.page_size);
            (is_v ? a.v_q : a.k_q)[(size_t)row * a.head_dim + (size_t)g * 64 + t] = (signed char)q;
            if (t == 0) (is_v ? a.v_scale : a.k_scale)[(size_t)row * groups + g] = sbits;
        }
        signed char* hk_q = (signed char*)a.host[2];
        if (hk_q != 0) {
            const long long row = ((pos / a.page_size) * a.kv_heads + h) * a.page_size + (pos % a.page_size);
            (is_v ? (signed char*)a.host[3] : hk_q)[(size_t)row * a.head_dim + (size_t)g * 64 + t] = (signed char)q;
            if (t == 0)
                (is_v ? (unsigned short*)a.host[5] : (unsigned short*)a.host[4])[(size_t)row * groups + g] = sbits;
        }
    }
)

/* kv_gather_q8_kernel（kv_q8.cu:198）：--kv int8 的 attention gather 反量化。
 * 一线程 4 个连续元素，读 ids[id] 对应的 KV cell 与 64 值组的 fp16 scale，
 * (float)code * scale → 软件 RNE f16 写入 k_scratch / v_scratch。
 * grid=(ceil(total/256),1,1), block=256, shared_mem=0；fp8 分支由 filter 排除。 */
ACE_KERNEL(ace_kv_gather_q8,
    void ace_kv_gather_q8(const signed char* k_q, const signed char* v_q,
                          const unsigned short* k_scale, const unsigned short* v_scale,
                          const int* table, const int* ids, const int* step,
                          int kv_heads, int head_dim, int page_size,
                          unsigned short* k_scratch, unsigned short* v_scratch) {
        const long long n_ids = (long long)step[3];  /* kStepWidth */
        const int per = head_dim / 4;
        const long long total = n_ids * kv_heads * (long long)per;
        const long long i = (long long)BID_X * 256 + LID_X;
        if (i >= total) return;
        const long long id = i / (kv_heads * (long long)per);
        const int rem = (int)(i % (kv_heads * (long long)per));
        const int h = rem / per;
        const int q4 = rem - h * per;
        const int cell = ids[id];
        const long long page = (long long)table[cell / page_size];
        const long long row = (page * kv_heads + h) * page_size + (cell % page_size);
        const int d = q4 * 4;
        const int groups = head_dim / 64;
        const float ks = strata_ace_f32_from_f16(k_scale[(size_t)row * groups + d / 64]);
        const float vs = strata_ace_f32_from_f16(v_scale[(size_t)row * groups + d / 64]);
        const signed char* kc = k_q + (size_t)row * head_dim + d;
        const signed char* vc = v_q + (size_t)row * head_dim + d;
        const long long dst = (id * kv_heads + h) * (long long)per + q4;
        unsigned short* ko = k_scratch + dst * 4;
        unsigned short* vo = v_scratch + dst * 4;
        ko[0] = strata_ace_f16_from_f32((float)kc[0] * ks);
        ko[1] = strata_ace_f16_from_f32((float)kc[1] * ks);
        ko[2] = strata_ace_f16_from_f32((float)kc[2] * ks);
        ko[3] = strata_ace_f16_from_f32((float)kc[3] * ks);
        vo[0] = strata_ace_f16_from_f32((float)vc[0] * vs);
        vo[1] = strata_ace_f16_from_f32((float)vc[1] * vs);
        vo[2] = strata_ace_f16_from_f32((float)vc[2] * vs);
        vo[3] = strata_ace_f16_from_f32((float)vc[3] * vs);
    }
)

/* indexer_key_append_kernel（qsa.cu:187）：QSA 索引器键追加 + 块完成时的 pooling/RoPE。
 * 每块 128 线程（idx_dim=128）、grid=(1,1,1)、shared=idx_dim*8B；
 * 位置从 pos_dev 设备读取（图捕获安全），pos==0 写 dead/pooled[0] 备用键，
 * slot==r-1 时以 double 精度求块均值与 inv-rms，写出 pooled[b]、备用行 pooled[b+1]，
 * 并对完成行做 NEOX RoPE 旋转。filter 限定生产几何 idx_dim=128、r=4、n_rot=64。 */
ACE_KERNEL(ace_indexer_key_append,
    void ace_indexer_key_append(const float* raw, const int* pos_dev, int pos_base,
                                const float* w_k_norm, float eps, float* tail, float* dead,
                                float* pooled, int* block_pos, int idx_dim, int r, int n_rot,
                                const float* cos_tab, const float* sin_tab, const int* mtab) {
        ACE_SHARED(double, s_mean, 128);
        const int d = LID_X;
        const int pos = pos_dev[0];
        const int slot = pos % r;
        if (slot < r - 1) tail[(size_t)slot * idx_dim + d] = raw[d];
        if (pos == 0) {
            double p = (double)raw[d];
            double ss = 0.0;
            for (int i = 0; i < idx_dim; ++i) {
                const double v = (double)raw[i];
                ss += v * v;
            }
            const double inv = 1.0 / sqrt(ss / (double)idx_dim + (double)eps);
            float y = (float)(p * inv * (double)w_k_norm[d]);
            if (d < n_rot) y *= cos_tab[d % (n_rot / 2)];
            dead[d] = y;
            pooled[d] = y;
        }
        if (slot != r - 1) return;
        BARRIER();
        double m = 0.0;
        for (int j = 0; j < r - 1; ++j) m += (double)tail[(size_t)j * idx_dim + d];
        m += (double)raw[d];
        m = m / (double)r;
        s_mean[d] = m;
        BARRIER();
        double ss = 0.0;
        for (int i = 0; i < idx_dim; ++i) ss += s_mean[i] * s_mean[i];
        const double inv = 1.0 / sqrt(ss / (double)idx_dim + (double)eps);
        const int b = pos / r;
        pooled[(size_t)b * idx_dim + d] = (float)(m * inv * (double)w_k_norm[d]);
        pooled[(size_t)(b + 1) * idx_dim + d] = dead[d];
        if (d == 0) *block_pos = pos_base + b * r;
        BARRIER();
        const int half = n_rot / 2;
        if (d < half) {
            float* row = pooled + (size_t)b * idx_dim;
            const int rp = pos_base + b * r;
            const int mp = mtab ? mtab[(size_t)rp * 3 + (d % 3)] : rp;
            const size_t toff = (size_t)mp * half;
            const float a = row[d];
            const float bb = row[half + d];
            const float c = cos_tab[toff + d];
            const float s = sin_tab[toff + d];
            row[d] = a * c - bb * s;
            row[half + d] = a * s + bb * c;
        }
    }
)

/* dflash2 gemm_rows_kernel<4,1,8> / <4,4,4>：按值 Df2Segs 直通 ABI，块 128 */
ACE_KERNEL(ace_df2_gemm_rows_r1,
    void ace_df2_gemm_rows_r1(strata_ace_df2segs_t segs, const signed char* xq,
                              const float* xd, int n_in, int ncols) {
        strata_ace_df2_gemm_rows_body(segs, xq, xd, n_in, ncols, 1);
    }
)
ACE_KERNEL(ace_df2_gemm_rows_r4,
    void ace_df2_gemm_rows_r4(strata_ace_df2segs_t segs, const signed char* xq,
                              const float* xd, int n_in, int ncols) {
        strata_ace_df2_gemm_rows_body(segs, xq, xd, n_in, ncols, 4);
    }
)

/* dflash2 conv_quant_kernel：conv（无残差）后直接 planar 量化，块 256（8 warp，每 warp 一 32-block） */
ACE_KERNEL(ace_conv_quant,
    void ace_conv_quant(const float* x, const float* dyn, int dyn_stride,
                        const float* base, int H, int group,
                        signed char* xq, float* xd, int block_len) {
        const int blk = BID_X * 8 + (LID >> 5);
        const int b = BID_Y;
        const int lane = LID & 31;
        if (blk * 32 >= H) return;
        const int local_b = (block_len > 0) ? (b % block_len) : b;
        const int c = blk * 32 + lane;
        const int groups = H / group;
        const float b0 = base[c];
        const float b1 = (local_b > 0) ? base[H + c] : 0.0f;
        float acc = (b0 + dyn[(size_t) b * dyn_stride + c / group]) * x[(size_t) b * H + c];
        if (local_b > 0) {
            const float k1 = b1 + dyn[(size_t) b * dyn_stride + groups + c / group];
            acc = k_fma(k1, x[(size_t) (b - 1) * H + c], acc);
        }
        strata_ace_df2_quant_block(acc, blk, b, H, xq, xd);
    }
)

/* dflash2 conv_rms_quant_kernel：h += conv(x)，再对 h 做 RMS norm -> xn（可选）与 planar 量化，
 * 块 1024（32 warp，连续 warp id = warp + j*32，j=0..6，DF2_CONV_TILES=7）。 */
ACE_KERNEL(ace_conv_rms_quant,
    void ace_conv_rms_quant(const float* x, const float* dyn, int dyn_stride,
                            const float* base, float* h, const float* gamma,
                            float* xn, int H, int group, float eps,
                            signed char* xq, float* xd, int block_len) {
        const int b = BID_X;
        const int warp = LID >> 5;
        const int lane = LID & 31;
        const int local_b = (block_len > 0) ? (b % block_len) : b;
        const int groups = H / group;
        const int nb = H / 32;
        ACE_SHARED(float, red, 32);
        float v[7];
        float ss = 0.0f;
        for (int j = 0; j < 7; ++j) {
            const int blk = warp + j * 32;
            v[j] = 0.0f;
            if (blk < nb) {
                const int c = blk * 32 + lane;
                float acc = 0.0f;
                for (int o = 0; o < 2; ++o) {
                    if (local_b - o < 0) continue;
                    const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
                    acc = k_fma(k, x[(size_t) (b - o) * H + c], acc);
                }
                v[j] = h[(size_t) b * H + c] + acc;
                h[(size_t) b * H + c] = v[j];
                ss += v[j] * v[j];
            }
        }
        ss = strata_ace_warp_sum_xor(ss);
        if (lane == 0) red[warp] = ss;
        BARRIER();
        float tot = 0.0f;
        for (int w = 0; w < 32; ++w) tot += red[w];
        const float scale = krsqrt(tot / (float) H + eps);
        for (int j = 0; j < 7; ++j) {
            const int blk = warp + j * 32;
            if (blk < nb) {
                const int c = blk * 32 + lane;
                const float y = v[j] * scale * gamma[c];
                if (xn) xn[(size_t) b * H + c] = y;
                strata_ace_df2_quant_block(y, blk, b, H, xq, xd);
            }
        }
    }
)

/* ============================================================================
 * 9f：prefill 超连接族（gr_silu4_kernel / gr_mix_r_kernel / gr_write_norm_rs_kernel）
 * 原生 prefill/kernels.cu；q4_lite 编译几何 N=2048、HC=4、D=8192 烘入。
 * 仅实现 g_act_f16==0 的 bf16 激活镜像路径；prompt_f16 生效时网关回退原生。
 * ========================================================================== */
ACE_KERNEL(ace_gr_silu4,
    void ace_gr_silu4(strata_ace_gr_silu4_t a) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= a.n4) return;
        const long long b = i * 4;
        const float x0 = a.lo[b] / 4.0f;
        const float x1 = a.lo[b + 1] / 4.0f;
        const float x2 = a.lo[b + 2] / 4.0f;
        const float x3 = a.lo[b + 3] / 4.0f;
        const float v0 = x0 / (1.0f + strata_ace_exp_fast(-x0));
        const float v1 = x1 / (1.0f + strata_ace_exp_fast(-x1));
        const float v2 = x2 / (1.0f + strata_ace_exp_fast(-x2));
        const float v3 = x3 / (1.0f + strata_ace_exp_fast(-x3));
        const unsigned short h0 = a.act_f16 ? strata_ace_hf_sat(v0) : strata_ace_bf16_from_f32(v0);
        const unsigned short h1 = a.act_f16 ? strata_ace_hf_sat(v1) : strata_ace_bf16_from_f32(v1);
        const unsigned short h2 = a.act_f16 ? strata_ace_hf_sat(v2) : strata_ace_bf16_from_f32(v2);
        const unsigned short h3 = a.act_f16 ? strata_ace_hf_sat(v3) : strata_ace_bf16_from_f32(v3);
        a.lo16[i * 2] = (unsigned int)h0 | ((unsigned int)h1 << 16);
        a.lo16[i * 2 + 1] = (unsigned int)h2 | ((unsigned int)h3 << 16);
    }
)

ACE_KERNEL(ace_gr_mix_r,
    void ace_gr_mix_r(strata_ace_gr_mix_t a) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= a.Tn * 2048) return;
        const long long t = i / 2048;
        const long long d = i % 2048;
        float s = 0.0f;
        for (int c = 0; c < 4; ++c) {
            const long long j = t * 8192 + (long long)c * 2048 + d;
            const float x = (a.R[j] * a.rs[t * 4 + c]) * a.w[(long long)c * 2048 + d];
            s = k_fma(x, strata_ace_sigmoid(a.g[j]), s);
        }
        s /= 4.0f;
        if (a.mixed) a.mixed[i] = s;
        if (a.mixed16) {
            const unsigned short h = a.act_f16 ? strata_ace_hf_sat(s) : strata_ace_bf16_from_f32(s);
            a.mixed16[i] = h;
            if (a.mixed16_lo) a.mixed16_lo[i] = strata_ace_bf_lo(s, h);
        }
        if (a.mixed_h) a.mixed_h[i] = k_f32_to_f16(s);
    }
)

ACE_KERNEL(ace_gr_write_norm_rs,
    void ace_gr_write_norm_rs(strata_ace_gr_wnr_t a) {
        ACE_SHARED(float, sh, 32);
        const long long row = (long long)BID_X;
        const long long t = row / 4;
        const int c = (int)(row % 4);
        float* r = a.R + row * 2048;
        const long long xo = t * a.ldx + (long long)c * 2048;
        const float sc = 2.0f * strata_ace_sigmoid(a.inj[t * a.inj_ld + c] / 4.0f);
        float v[8];
        float ss = 0.0f;
        for (int k = 0; k < 8; ++k) {
            const int d = LID_X + 256 * k;
            const float x = k_fma(a.bo[t * 2048 + d], sc, r[d]);
            r[d] = x;
            v[k] = x;
            ss += x * x;
        }
        const int lane = LID_X & 31;
        const int warp = LID_X >> 5;
        const float wsum = strata_ace_warp_sum_xor(ss);
        BARRIER();
        if (lane == 0) sh[warp] = wsum;
        BARRIER();
        const int nw = BSIZE_X / 32;
        float tt = (LID_X < nw) ? sh[LID_X] : 0.0f;
        if (warp == 0) tt = strata_ace_warp_sum_xor(tt);
        if (LID_X == 0) sh[0] = tt;
        BARRIER();
        const float rs = krsqrt(sh[0] / 2048.0f + a.eps);
        if (LID_X == 0) a.rs_out[row] = rs;
        for (int k = 0; k < 8; ++k) {
            const int d = LID_X + 256 * k;
            const float y = v[k] * rs * a.w[(long long)c * 2048 + d];
            const unsigned short h = a.act_f16 ? strata_ace_hf_sat(y) : strata_ace_bf16_from_f32(y);
            const unsigned short o = a.f16img ? strata_ace_bf_to_hf_conv(h) : h;
            a.xn16[xo + d] = o;
            if (a.xn16_lo) a.xn16_lo[xo + d] = strata_ace_bf_lo(y, h);
        }
    }
)

ace_kernel_t strata_ace_get_gr_silu4(void) { return _ace_get_ace_gr_silu4(); }
ace_kernel_t strata_ace_get_gr_mix_r(void) { return _ace_get_ace_gr_mix_r(); }
ace_kernel_t strata_ace_get_gr_write_norm_rs(void) { return _ace_get_ace_gr_write_norm_rs(); }
/* ============================================================================
 * 9g：dflash2 q8_tile / swiglu_quant / quant_rows / rms_quant（DF2 平面量化族）
 * ========================================================================== */
ACE_KERNEL(ace_q8_tile,
    void ace_q8_tile(const unsigned char* blocks, signed char* qs, unsigned short* dpl,
                     int n_in, long long count) {
        const long long b = (long long)BID_X * BSIZE_X + LID_X;
        if (b >= count) return;
        const int nb = n_in / 32;
        const long long row = b / nb;
        const int blk = (int)(b % nb);
        const long long g = row / 8;
        const int r = (int)(row % 8);
        const int st = blk / 16;
        const int bi = blk % 16;
        const unsigned char* src = blocks + b * 34;
        const unsigned short dh = (unsigned short)src[0] | ((unsigned short)src[1] << 8);
        dpl[(g * 8 * nb) + (long long)st * 128 + r * 16 + bi] = dh;
        signed char* o = qs + g * 8 * n_in + (long long)st * 4096 + r * 512 + bi * 32;
        for (int i = 0; i < 32; ++i) o[i] = (signed char)src[2 + i];
    }
)

ACE_KERNEL(ace_df2_swiglu_quant,
    void ace_df2_swiglu_quant(const float* gate, const float* up, int I,
                              signed char* xq, float* xd) {
        const int blk = BID_X * 8 + (LID_X >> 5);
        const int b = BID_Y;
        const int lane = LID_X & 31;
        if (blk * 32 >= I) return;
        const long long i = (long long)b * I + blk * 32 + lane;
        const float g = gate[i];
        const float v = g / (1.0f + strata_ace_exp_fast(-g)) * up[i];
        strata_ace_df2_quant_block(v, blk, b, I, xq, xd);
    }
)

ACE_KERNEL(ace_df2_quant_rows,
    void ace_df2_quant_rows(const float* x, int K, signed char* xq, float* xd) {
        const int blk = BID_X * 8 + (LID_X >> 5);
        const int col = BID_Y;
        const int lane = LID_X & 31;
        if (blk * 32 >= K) return;
        const float v = x[(long long)col * K + blk * 32 + lane];
        strata_ace_df2_quant_block(v, blk, col, K, xq, xd);
    }
)

ACE_KERNEL(ace_df2_rms_quant,
    void ace_df2_rms_quant(const float* h, const float* gamma, float* xn,
                           int N, float eps, signed char* xq, float* xd) {
        ACE_SHARED(float, red, 8);
        const int col = BID_X;
        const int tid = LID_X;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        float ss = 0.0f;
        for (int i = tid; i < N; i += 256) {
            const float v = h[(long long)col * N + i];
            ss += v * v;
        }
        ss = strata_ace_warp_sum_xor(ss);
        if (lane == 0) red[warp] = ss;
        BARRIER();
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += red[w];
        const float scale = krsqrt(tot / (float)N + eps);
        for (int blk = warp; blk * 32 < N; blk += 8) {
            const int i = blk * 32 + lane;
            const float v = h[(long long)col * N + i] * scale * gamma[i];
            if (xn) xn[(long long)col * N + i] = v;
            strata_ace_df2_quant_block(v, blk, col, N, xq, xd);
        }
    }
)

/* ============================================================================
 * 9h：dflash2 KV/attention 主链（norm_rope_qk / kv_ring / attn_part / attn_merge<false>）
 *
 * norm_rope_qk_kernel: block 128 (HD)，grid (rows, q_heads+k_heads)；RMSNorm(32-lane
 *   XOR 归约) + rope 表旋转。kv_ring_kernel: 同上 K norm+rope 写入环形槽，V 直写。
 * attn_part_kernel: grid (groups*nsplit, 17)、block 128，每 chunk 128 keys、内部 32-key
 *   tile；S=QK^T 4x4 寄存器块、online softmax（4-lane 组）、O+=PV 4x8，写 part 的 130-float
 *   行 [m, l, O128]。attn_merge_kernel<false>: block 128，按 chunk 合并 part、归一化并
 *   quant_block 写 q8/q8_1 平面。仅 variant==0（默认）路径。
 * ========================================================================== */
ACE_KERNEL(ace_norm_rope_qk,
    void ace_norm_rope_qk(const float* q_, const float* k_, const float* gq, const float* gk,
                          const float* table, float* qo, float* ko, int q_heads, int k_heads, float eps) {
        ACE_SHARED(float, red, 4);
        ACE_SHARED(float, y, 128);
        const int r = BID_X;
        const int hh = BID_Y;
        const int d = LID_X;
        const int isq = hh < q_heads;
        const int h = isq ? hh : hh - q_heads;
        const int heads = isq ? q_heads : k_heads;
        const float* in = isq ? q_ : k_;
        const float* gamma = isq ? gq : gk;
        float* out = isq ? qo : ko;
        const float gval = gamma[d];
        const long long idx = ((long long)r * heads + h) * 128 + d;
        const float x = in[idx];
        float ss = x * x;
        ss = strata_ace_warp_sum_xor(ss);
        if ((d & 31) == 0) red[d >> 5] = ss;
        BARRIER();
        const float v = x * krsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + eps) * gval;
        y[d] = v;
        BARRIER();
        const int i = d & 63;
        const float c = table[(r * 2 + 0) * 64 + i];
        const float sn = table[(r * 2 + 1) * 64 + i];
        out[idx] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    }
)

ACE_KERNEL(ace_kv_ring,
    void ace_kv_ring(const float* kin_, const float* vin_, const float* gk, const int* pos_,
                     const float* table_, float* kring_, float* vring_, int slots, int heads, float eps,
                     long long* tag_, const int* epoch_ptr_) {
        ACE_SHARED(float, red, 4);
        ACE_SHARED(float, y, 128);
        const int r = BID_X;
        const int h = BID_Y;
        const int d = LID_X;
        const float gval = gk[d];
        const long long base = ((long long)r * heads + h) * 128 + d;
        const float x = kin_[base];
        float ss = x * x;
        ss = strata_ace_warp_sum_xor(ss);
        if ((d & 31) == 0) red[d >> 5] = ss;
        BARRIER();
        const float v = x * krsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + eps) * gval;
        y[d] = v;
        BARRIER();
        const int i = d & 63;
        const float c = table_[(r * 2 + 0) * 64 + i];
        const float sn = table_[(r * 2 + 1) * 64 + i];
        const int slot = pos_[r] % slots;
        const long long at = ((long long)h * slots + slot) * 128 + d;
        kring_[at] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
        vring_[at] = vin_[base];
        if (tag_ != nullptr && h == 0 && d == 0)
            tag_[slot] = ((long long)*epoch_ptr_ << 32) | (long long)pos_[r];
    }
)

ACE_KERNEL(ace_attn_merge,
    void ace_attn_merge(const float* part, const int* anchor_pos, int window,
                        signed char* xq, float* xd, int block_rows) {
        const int a = BID_X;
        const int per_group = block_rows * 4;
        const int qgroup = a / per_group;
        const int qi_g = a % per_group;
        const int row = qi_g >> 2;
        const int g = qi_g & 3;
        const int d = LID_X;
        const int nsplit = block_rows >> 3;
        const int pidx = (qgroup * nsplit + (row >> 3)) * 32 + ((row & 7) * 4 + g);
        const int s = *anchor_pos;
        const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
        const int nkeys = (s - lo) + block_rows;
        int nchunks = (nkeys + 127) / 128;
        if (nchunks > 17) nchunks = 17;
        float M = -__builtin_inff();
        for (int c = 0; c < nchunks; ++c) {
            const float mc = part[((long long)c * GRID_X + pidx) * 130];
            M = kmax(M, mc);
        }
        float L = 0.0f;
        float o = 0.0f;
        for (int c = 0; c < nchunks; ++c) {
            const float* p = part + ((long long)c * GRID_X + pidx) * 130;
            const float mc = p[0];
            const float w = (mc == -__builtin_inff()) ? 0.0f : strata_ace_exp_fast(mc - M);
            L = k_fma(p[1], w, L);
            o = k_fma(p[2 + d], w, o);
        }
        const int q_heads = GRID_X / block_rows;
        strata_ace_df2_quant_block(L > 0.0f ? o / L : 0.0f,
                                   (qgroup * 4 + g) * 4 + (d >> 5), row, q_heads * 128, xq, xd);
    }
)

/* ============================================================================
 * 9i：bf16 GEMV NT=8 / resident_plan / apply<false> / rms_rope_rows<false>
 *
 * ace_bf16_mmvf_multi256_nt8：bf16_f32_mmvf_multi_kernel<256,8,false,false>，
 *   每 block 256 线程处理一行权重、最多 8 个 token 激活；fast 路径与原生一致。
 * ace_resident_plan：resident_plan_kernel<128,false>，128 线程单块生成
 *   all-resident 专家计划（分组、起始偏移、指针与 token 映射）。
 * ace_apply_rope：native_rope.cu apply<false>，按行做双段 RoPE（32 对）。
 * ace_rms_rope_rows：prefill rms_rope_rows_kernel<false>，RMSNorm + 前 64 维
 *   RoPE；block_sum 顺序与原生一致（平方先舍入，再 32-lane XOR 归约）。
 * ========================================================================== */
ACE_KERNEL(ace_bf16_mmvf_multi256_nt8,
    void ace_bf16_mmvf_multi256_nt8(const float* x, long long ldx,
                                    const unsigned short* w, float* y,
                                    long long ldy, int n_in, int n_tok, int fast) {
        const int t = LID_X;
        const unsigned int* weights2 = (const unsigned int*)(w + (long long)BID_X * n_in);
        ACE_SHARED(float, partials, 256);
        if (t < 32) {
            for (int k = 0; k < 8; ++k) partials[k * 32 + t] = 0.0f;
        }
        BARRIER();
        float acc[8];
        for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
        if ((fast & 4) != 0 && n_in == 2048) {
            /* 展开顺序与原生相同：外层 qq，内层 k */
            for (int qq = 0; qq < 4; ++qq) {
                const unsigned int weight = weights2[t + qq * 256];
                const float w0 = strata_ace_u32_as_f32((weight & 0xffffu) << 16);
                const float w1 = strata_ace_u32_as_f32(weight & 0xffff0000u);
                for (int k = 0; k < 8; ++k) {
                    if (k < n_tok) {
                        const long long at = (long long)k * ldx + (t + qq * 256) * 2;
                        acc[k] = k_fma(w0, x[at], acc[k]);
                        acc[k] = k_fma(w1, x[at + 1], acc[k]);
                    }
                }
            }
        } else if (fast != 0 && n_in == 2560) {
            for (int qq = 0; qq < 5; ++qq) {
                const unsigned int weight = weights2[t + qq * 256];
                const float w0 = strata_ace_u32_as_f32((weight & 0xffffu) << 16);
                const float w1 = strata_ace_u32_as_f32(weight & 0xffff0000u);
                for (int k = 0; k < 8; ++k) {
                    if (k < n_tok) {
                        const long long at = (long long)k * ldx + (t + qq * 256) * 2;
                        acc[k] = k_fma(w0, x[at], acc[k]);
                        acc[k] = k_fma(w1, x[at + 1], acc[k]);
                    }
                }
            }
        } else {
            for (int pair = t; pair < n_in / 2; pair += 256) {
                const unsigned int weight = weights2[pair];
                const float w0 = strata_ace_u32_as_f32((weight & 0xffffu) << 16);
                const float w1 = strata_ace_u32_as_f32(weight & 0xffff0000u);
                for (int k = 0; k < 8; ++k) {
                    if (k < n_tok) {
                        const long long at = (long long)k * ldx + pair * 2;
                        acc[k] = k_fma(w0, x[at], acc[k]);
                        acc[k] = k_fma(w1, x[at + 1], acc[k]);
                    }
                }
            }
        }
        for (int k = 0; k < 8; ++k) {
            if (k < n_tok) acc[k] = strata_ace_warp_sum_xor(acc[k]);
        }
        if ((t & 31) == 0) {
            for (int k = 0; k < 8; ++k) {
                if (k < n_tok) partials[k * 32 + t / 32] = acc[k];
            }
        }
        BARRIER();
        if (t < 32) {
            for (int k = 0; k < 8; ++k) {
                if (k < n_tok) acc[k] = strata_ace_warp_sum_xor(partials[k * 32 + t]);
            }
        }
        if (t == 0) {
            for (int k = 0; k < 8; ++k) {
                if (k < n_tok) y[(long long)k * ldy + BID_X] = acc[k];
            }
        }
    }
)

ACE_KERNEL(ace_resident_plan,
    void ace_resident_plan(const int* ids, int n, int k, const int* res,
                           int n_expert, const unsigned char* cache_base,
                           const unsigned long long* slot_off, long long blob,
                           int* pl, long long capx, unsigned int* skip,
                           unsigned int ring, volatile unsigned int* plan_err) {
        ACE_SHARED(int, s_ids, 128);
        ACE_SHARED(int, s_excl, 128);
        ACE_SHARED(int, s_wsum, 4);
        ACE_SHARED(int, s_bad, 1);
        const int tid = LID_X;
        if (tid == 0) s_bad[0] = 0;
        BARRIER();
        int eid = -1;
        int slot = -1;
        if (tid < n) {
            eid = ids[tid];
            s_ids[tid] = eid;
            slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
            if (slot < 0) atomic_or(&s_bad[0], 1);
        }
        BARRIER();
        if (s_bad[0]) {
            if (tid == 0 && skip != nullptr) *skip = 0;
            if (tid == 0 && skip == nullptr) {
                pl[0] = 0; pl[1] = 0; pl[2] = 0;
                if (plan_err != nullptr) { *plan_err = 1; k_threadfence_system(); }
            }
            return;
        }
        int first_j = tid;
        int rank_in_group = 0;
        int count_same = 0;
        if (tid < n) {
            for (int j = 0; j < n; ++j) {
                if (s_ids[j] == eid) {
                    if (j < first_j) first_j = j;
                    if (j < tid) ++rank_in_group;
                    ++count_same;
                }
            }
        }
        const int is_first = (tid < n && first_j == tid && slot >= 0) ? 1 : 0;
        const int my_cnt = is_first ? count_same : 0;
        const int my_pack = (my_cnt << 16) | is_first;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        int pref = my_pack;
        for (int d = 1; d < 32; d <<= 1) {
            const int up = k_shuffle_up_w(pref, d, 32);
            if (lane >= d) pref += up;
        }
        s_excl[tid] = pref - my_pack;
        if (lane == 31) s_wsum[warp] = pref;
        BARRIER();
        int* counts = pl;
        int* start = pl + 4;
        int* dst = start + capx + 1;
        int* tok = dst + capx;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        unsigned long long* ptr = (unsigned long long*)(pl + ptr_off);
        int* start2 = pl + ptr_off + 4 * capx;
        if (is_first) {
            int tot = s_excl[tid];
            for (int w = 0; w < 4; ++w) {
                if (w < warp) tot += s_wsum[w];
            }
            const int grp_idx = tot & 0xffff;
            const int ent_start = tot >> 16;
            ptr[grp_idx] = (unsigned long long)(cache_base +
                (slot_off ? (size_t)slot_off[slot] : (size_t)slot * (size_t)blob));
            start[grp_idx] = ent_start;
        }
        if (tid < n) {
            const int fj_warp = first_j >> 5;
            int fj_tot = s_excl[first_j];
            for (int w = 0; w < 4; ++w) {
                if (w < fj_warp) fj_tot += s_wsum[w];
            }
            const int out_idx = (fj_tot >> 16) + rank_in_group;
            dst[out_idx] = tid;
            tok[out_idx] = tid / k;
        }
        if (tid == 0) {
            int groups = 0;
            int entries = 0;
            for (int w = 0; w < 4; ++w) {
                groups += (s_wsum[w] & 0xffff);
                entries += (s_wsum[w] >> 16);
            }
            const int final_entries = n;
            start[groups] = final_entries;
            start2[0] = final_entries;
            counts[0] = groups;
            counts[1] = final_entries;
            counts[2] = 0;
            if (skip != nullptr) {
                k_threadfence();
                *skip = ring;
            }
        }
    }
)

ACE_KERNEL(ace_apply_rope,
    void ace_apply_rope(const float* x, float* out, int rows, int width, int n_rot,
                        float theta_scale, float freq_scale, float corr_low, float corr_high,
                        float ext_factor, float mscale, const int* positions,
                        const int* mtab, strata_ace_ropetab_t rt) {
        (void)rt;
        const int row = BID_Y;
        const int pair = BID_X * BSIZE_X + LID_X;
        if (row >= rows || pair >= width / 2) return;
        const long long start = (long long)row * width;
        if (pair >= n_rot / 2) {
            if (x != out) {
                out[start + 2 * pair] = x[start + 2 * pair];
                out[start + 2 * pair + 1] = x[start + 2 * pair + 1];
            }
            return;
        }
        int posv = positions[row];
        if (mtab != nullptr) posv = mtab[(long long)posv * 3 + (pair % 3)];
        const float theta_extrap = (float)posv * kpow(theta_scale, (float)pair);
        const float theta_interp = freq_scale * theta_extrap;
        float theta = theta_interp;
        float mag = mscale;
        if (ext_factor != 0.0f) {
            const float span = corr_high - corr_low;
            const float denom = span > 0.001f ? span : 0.001f;
            const float yy = ((float)pair - corr_low) / denom;
            const float cc = yy < 0.0f ? 0.0f : (yy > 1.0f ? 1.0f : yy);
            const float mix = (1.0f - cc) * ext_factor;
            theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
            mag = mag * (1.0f + 0.1f * klog(1.0f / freq_scale));
        }
        const float cval = cosf(theta) * mag;
        const float sval = sinf(theta) * mag;
        const float a = x[start + pair];
        const float b = x[start + pair + n_rot / 2];
        out[start + pair] = a * cval - b * sval;
        out[start + pair + n_rot / 2] = a * sval + b * cval;
    }
)

ACE_KERNEL(ace_rms_rope_rows,
    void ace_rms_rope_rows(const float* in, long long in_ts, long long in_hs, float* out,
                           long long out_ts, const float* w, long long heads, long long dim,
                           float eps, long long pos0, float theta_scale, float freq_scale,
                           float corr_low, float corr_high, float ext_factor, float mscale,
                           const int* mtab, strata_ace_ropetab_t rt) {
        (void)rt;
        ACE_SHARED(float, sh, 32);
        ACE_SHARED(float, sv, 256);
        const long long row = BID_X;
        const long long t = row / heads;
        const long long h = row % heads;
        const int tid = LID_X;
        const float x = tid < dim ? in[t * in_ts + h * in_hs + tid] : 0.0f;
        float ss = x * x;
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
        asm volatile("" : "+v"(ss));
#elif defined(__CUDACC__)
        asm volatile("mov.f32 %0, %1;" : "=f"(ss) : "f"(ss));
#else
        ss = strata_ace_fmul_rn(x, x);
#endif
        const int lane = tid & 31;
        const int warp = tid >> 5;
        float red = strata_ace_warp_sum_xor(ss);
        BARRIER();
        if (lane == 0) sh[warp] = red;
        BARRIER();
        const int nw = (BSIZE_X + 31) >> 5;
        float tt = tid < nw ? sh[tid] : 0.0f;
        if (warp == 0) tt = strata_ace_warp_sum_xor(tt);
        if (tid == 0) sh[0] = tt;
        BARRIER();
        const float sum = sh[0];
        const float sc = krsqrt(sum / (float)dim + eps);
        if (tid < dim) sv[tid] = sc * x * w[tid];
        BARRIER();
        float* o = out + t * out_ts + h * dim;
        if (tid < 32) {
            const int pair = tid;
            int posv = (int)(pos0 + t);
            if (mtab != nullptr) posv = mtab[(long long)posv * 3 + (pair % 3)];
            const float theta_extrap = (float)posv * kpow(theta_scale, (float)pair);
            const float theta_interp = freq_scale * theta_extrap;
            float theta = theta_interp;
            float mag = mscale;
            if (ext_factor != 0.0f) {
                const float span = corr_high - corr_low;
                const float denom = span > 0.001f ? span : 0.001f;
                const float yy = ((float)pair - corr_low) / denom;
                const float cc = yy < 0.0f ? 0.0f : (yy > 1.0f ? 1.0f : yy);
                const float mix = (1.0f - cc) * ext_factor;
                theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
                mag = mag * (1.0f + 0.1f * klog(1.0f / freq_scale));
            }
            const float cval = cosf(theta) * mag;
            const float sval = sinf(theta) * mag;
            const float a = sv[pair];
            const float b = sv[pair + 32];
            o[pair] = a * cval - b * sval;
            o[pair + 32] = a * sval + b * cval;
        } else if (tid >= 64 && tid < dim) {
            o[tid] = sv[tid];
        }
    }
)

ace_kernel_t strata_ace_get_q8_tile(void) { return _ace_get_ace_q8_tile(); }
ace_kernel_t strata_ace_get_df2_swiglu_quant(void) { return _ace_get_ace_df2_swiglu_quant(); }
ace_kernel_t strata_ace_get_df2_quant_rows(void) { return _ace_get_ace_df2_quant_rows(); }
ace_kernel_t strata_ace_get_df2_rms_quant(void) { return _ace_get_ace_df2_rms_quant(); }
ace_kernel_t strata_ace_get_df2_gemm_rows_r1(void) { return _ace_get_ace_df2_gemm_rows_r1(); }
ace_kernel_t strata_ace_get_df2_gemm_rows_r4(void) { return _ace_get_ace_df2_gemm_rows_r4(); }
ace_kernel_t strata_ace_get_conv_quant(void) { return _ace_get_ace_conv_quant(); }
ace_kernel_t strata_ace_get_conv_rms_quant(void) { return _ace_get_ace_conv_rms_quant(); }
ace_kernel_t strata_ace_get_moe_combine_vec4(void) { return _ace_get_ace_moe_combine_vec4(); }
ace_kernel_t strata_ace_get_moe_combine4(void) { return _ace_get_ace_moe_combine4(); }
ace_kernel_t strata_ace_get_route_top8(void) { return _ace_get_ace_route_top8(); }
ace_kernel_t strata_ace_get_route_topk_w64(void) { return _ace_get_ace_route_topk_w64(); }
ace_kernel_t strata_ace_get_bf16_mmvf256(void) { return _ace_get_ace_bf16_mmvf256(); }
ace_kernel_t strata_ace_get_native_down_multi_tq(void) { return _ace_get_ace_native_down_multi_tq(); }
ace_kernel_t strata_ace_get_i8_put_record(void) { return _ace_get_ace_i8_put_record(); }
ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt2(void) { return _ace_get_ace_bf16_mmvf_multi256_nt2(); }
ace_kernel_t strata_ace_get_block_scores(void) { return _ace_get_ace_block_scores(); }
ace_kernel_t strata_ace_get_block_scores_multi(void) { return _ace_get_ace_block_scores_multi(); }
ace_kernel_t strata_ace_get_block_topk_reg33(void) { return _ace_get_ace_block_topk_reg33(); }
ace_kernel_t strata_ace_get_block_topk(void) { return _ace_get_ace_block_topk(); }
ace_kernel_t strata_ace_get_kv_append_q8(void) { return _ace_get_ace_kv_append_q8(); }
ace_kernel_t strata_ace_get_kv_gather_q8(void) { return _ace_get_ace_kv_gather_q8(); }
ace_kernel_t strata_ace_get_indexer_key_append(void) { return _ace_get_ace_indexer_key_append(); }

ACE_KERNEL(ace_attn_part,
    void ace_attn_part(const float* q, const float* kring, const float* vring,
                       const float* kblk, const float* vblk, const int* anchor_pos,
                       int ring_slots, int window, int kv_heads, int groups_per_kv,
                       float* part, int variant, const long long* tag,
                       const int* epoch_ptr, int causal, int block_rows, int q_heads) {
        ACE_SHARED(float, Qs, 32 * 132);
        ACE_SHARED(float, Ks, 32 * 132);
        ACE_SHARED(float, Ps, 32 * 36);
        ACE_SHARED(float, Sc, 32 * 33);
        ACE_SHARED(float, m_s, 32);
        ACE_SHARED(float, l_s, 32);
        ACE_SHARED(float, corr_s, 32);
        ACE_SHARED(unsigned char, kvalid, 32);
        const int gs = BID_X;
        const int chunk = BID_Y;
        const int tid = LID_X;
        const int nsplit = block_rows >> 3;
        const int qgroup = gs / nsplit;
        const int row_base = (gs % nsplit) * 8;
        const int kvh = qgroup / groups_per_kv;
        const int s = *anchor_pos;
        const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
        const int nctx = s - lo;
        const int nkeys = nctx + block_rows;
        const int k_begin = chunk * 128;
        const long long ep = tag != nullptr ? ((long long)*epoch_ptr << 32) : 0;
        float* pbase = part + (((long long)chunk * GRID_X + gs) * 32) * 130;
        if (k_begin >= nkeys) return;
        const float neg_inf = -__builtin_inff();
        const float scale = krsqrt(128.0f);
        for (int i = tid; i < 1024; i += 128) {
            const int a = i / 32;
            const int d4 = i % 32;
            const int row = row_base + (a >> 2);
            const int g = a & 3;
            const long long qo = ((long long)row * q_heads + qgroup * 4 + g) * 128 + d4 * 4;
            Qs[a * 132 + d4 * 4] = q[qo] * scale;
            Qs[a * 132 + d4 * 4 + 1] = q[qo + 1] * scale;
            Qs[a * 132 + d4 * 4 + 2] = q[qo + 2] * scale;
            Qs[a * 132 + d4 * 4 + 3] = q[qo + 3] * scale;
        }
        if (tid < 32) { m_s[tid] = neg_inf; l_s[tid] = 0.0f; }
        float O[4][8];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;
        const int qg_pv = tid >> 4;
        const int dg_pv = tid & 15;
        const int k_end = k_begin + 128 < nkeys ? k_begin + 128 : nkeys;
        float kreg[32];
        float vreg[32];
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128;
            const int t = i / 32;
            const int d4 = i % 32;
            const int k = k_begin + t;
            float v0 = 0.0f;
            float v1 = 0.0f;
            float v2 = 0.0f;
            float v3 = 0.0f;
            if (k < nctx) {
                const long long o = ((long long)kvh * ring_slots + (lo + k) % ring_slots) * 128 + d4 * 4;
                v0 = kring[o];
                v1 = kring[o + 1];
                v2 = kring[o + 2];
                v3 = kring[o + 3];
            } else if (k < nkeys) {
                const long long o = ((long long)(k - nctx) * kv_heads + kvh) * 128 + d4 * 4;
                v0 = kblk[o];
                v1 = kblk[o + 1];
                v2 = kblk[o + 2];
                v3 = kblk[o + 3];
            }
            kreg[u * 4] = v0;
            kreg[u * 4 + 1] = v1;
            kreg[u * 4 + 2] = v2;
            kreg[u * 4 + 3] = v3;
        }
        for (int k0 = k_begin; k0 < k_end; k0 += 32) {
            BARRIER();
            for (int u = 0; u < 8; ++u) {
                const int i = tid + u * 128;
                const int t = i / 32;
                const int d4 = i % 32;
                Ks[t * 132 + d4 * 4] = kreg[u * 4];
                Ks[t * 132 + d4 * 4 + 1] = kreg[u * 4 + 1];
                Ks[t * 132 + d4 * 4 + 2] = kreg[u * 4 + 2];
                Ks[t * 132 + d4 * 4 + 3] = kreg[u * 4 + 3];
            }
            if (tid < 32) {
                const int k = k0 + tid;
                unsigned char kv = 1;
                if (tag != nullptr && k < nctx && k < nkeys)
                    kv = (tag[(lo + k) % ring_slots] == (ep | (long long)(lo + k))) ? 1 : 0;
                kvalid[tid] = kv;
            }
            for (int u = 0; u < 8; ++u) {
                const int i = tid + u * 128;
                const int t = i / 32;
                const int d4 = i % 32;
                const int k = k0 + t;
                float v0 = 0.0f;
                float v1 = 0.0f;
                float v2 = 0.0f;
                float v3 = 0.0f;
                if (k < nctx) {
                    const long long o = ((long long)kvh * ring_slots + (lo + k) % ring_slots) * 128 + d4 * 4;
                    v0 = vring[o];
                    v1 = vring[o + 1];
                    v2 = vring[o + 2];
                    v3 = vring[o + 3];
                } else if (k < nkeys) {
                    const long long o = ((long long)(k - nctx) * kv_heads + kvh) * 128 + d4 * 4;
                    v0 = vblk[o];
                    v1 = vblk[o + 1];
                    v2 = vblk[o + 2];
                    v3 = vblk[o + 3];
                }
                vreg[u * 4] = v0;
                vreg[u * 4 + 1] = v1;
                vreg[u * 4 + 2] = v2;
                vreg[u * 4 + 3] = v3;
            }
            BARRIER();
            if (tid < 64) {
                const int qg = tid >> 3;
                const int kg = tid & 7;
                float acc[4][4];
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
                float qv[16];
                float kv[16];
                for (int d = 0; d < 128; d += 4) {
                    for (int i = 0; i < 4; ++i) {
                        qv[i * 4] = Qs[(qg * 4 + i) * 132 + d];
                        qv[i * 4 + 1] = Qs[(qg * 4 + i) * 132 + d + 1];
                        qv[i * 4 + 2] = Qs[(qg * 4 + i) * 132 + d + 2];
                        qv[i * 4 + 3] = Qs[(qg * 4 + i) * 132 + d + 3];
                    }
                    for (int j = 0; j < 4; ++j) {
                        kv[j * 4] = Ks[(kg * 4 + j) * 132 + d];
                        kv[j * 4 + 1] = Ks[(kg * 4 + j) * 132 + d + 1];
                        kv[j * 4 + 2] = Ks[(kg * 4 + j) * 132 + d + 2];
                        kv[j * 4 + 3] = Ks[(kg * 4 + j) * 132 + d + 3];
                    }
                    for (int i = 0; i < 4; ++i)
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] += qv[i * 4] * kv[j * 4] + qv[i * 4 + 1] * kv[j * 4 + 1] +
                                         qv[i * 4 + 2] * kv[j * 4 + 2] + qv[i * 4 + 3] * kv[j * 4 + 3];
                }
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 4; ++j) {
                        const int qi = qg * 4 + i;
                        const int t = kg * 4 + j;
                        const int k = k0 + t;
                        const int row = row_base + (qi >> 2);
                        int ok = k < nkeys;
                        if (ok && k < nctx)
                            ok = (lo + k) > (s + row - window) && kvalid[t] != 0;
                        else if (ok)
                            ok = !causal || (k - nctx) <= row;
                        Sc[qi * 33 + t] = ok ? acc[i][j] : neg_inf;
                    }
                }
            }
            BARRIER();
            {
                const int qi = tid >> 2;
                const int sub = tid & 3;
                float vv[8];
                float tmax = neg_inf;
                for (int u = 0; u < 8; ++u) {
                    vv[u] = Sc[qi * 33 + sub * 8 + u];
                    tmax = kmax(tmax, vv[u]);
                }
                tmax = kmax(tmax, strata_ace_shfl_xor32(tmax, 1));
                tmax = kmax(tmax, strata_ace_shfl_xor32(tmax, 2));
                const float m_old = m_s[qi];
                const float mn = kmax(m_old, tmax);
                const float corr = (m_old == neg_inf) ? 0.0f : strata_ace_exp_fast(m_old - mn);
                float psum = 0.0f;
                for (int u = 0; u < 8; ++u) {
                    const float p = vv[u] == neg_inf ? 0.0f : strata_ace_exp_fast(vv[u] - mn);
                    Ps[(sub * 8 + u) * 36 + qi] = p;
                    psum += p;
                }
                psum += strata_ace_shfl_xor32(psum, 1);
                psum += strata_ace_shfl_xor32(psum, 2);
                if (sub == 0) {
                    l_s[qi] = l_s[qi] * corr + psum;
                    m_s[qi] = mn;
                    corr_s[qi] = corr;
                }
            }
            BARRIER();
            for (int u = 0; u < 8; ++u) {
                const int i = tid + u * 128;
                const int t = i / 32;
                const int d4 = i % 32;
                Ks[t * 132 + d4 * 4] = vreg[u * 4];
                Ks[t * 132 + d4 * 4 + 1] = vreg[u * 4 + 1];
                Ks[t * 132 + d4 * 4 + 2] = vreg[u * 4 + 2];
                Ks[t * 132 + d4 * 4 + 3] = vreg[u * 4 + 3];
            }
            if (k0 + 32 < k_end) {
                const int knext = k0 + 32;
                for (int u = 0; u < 8; ++u) {
                    const int i = tid + u * 128;
                    const int t = i / 32;
                    const int d4 = i % 32;
                    const int k = knext + t;
                    float v0 = 0.0f;
                    float v1 = 0.0f;
                    float v2 = 0.0f;
                    float v3 = 0.0f;
                    if (k < nctx) {
                        const long long o = ((long long)kvh * ring_slots + (lo + k) % ring_slots) * 128 + d4 * 4;
                        v0 = kring[o];
                        v1 = kring[o + 1];
                        v2 = kring[o + 2];
                        v3 = kring[o + 3];
                    } else if (k < nkeys) {
                        const long long o = ((long long)(k - nctx) * kv_heads + kvh) * 128 + d4 * 4;
                        v0 = kblk[o];
                        v1 = kblk[o + 1];
                        v2 = kblk[o + 2];
                        v3 = kblk[o + 3];
                    }
                    kreg[u * 4] = v0;
                    kreg[u * 4 + 1] = v1;
                    kreg[u * 4 + 2] = v2;
                    kreg[u * 4 + 3] = v3;
                }
            }
            BARRIER();
            {
                const float cr0 = corr_s[qg_pv * 4];
                const float cr1 = corr_s[qg_pv * 4 + 1];
                const float cr2 = corr_s[qg_pv * 4 + 2];
                const float cr3 = corr_s[qg_pv * 4 + 3];
                float cr[4];
                cr[0] = cr0;
                cr[1] = cr1;
                cr[2] = cr2;
                cr[3] = cr3;
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
                for (int t = 0; t < 32; ++t) {
                    float pv[4];
                    float vv[8];
                    for (int i = 0; i < 4; ++i) pv[i] = Ps[t * 36 + qg_pv * 4 + i];
                    for (int j = 0; j < 8; ++j) vv[j] = Ks[t * 132 + dg_pv * 8 + j];
                    for (int i = 0; i < 4; ++i)
                        for (int j = 0; j < 8; ++j) O[i][j] = k_fma(pv[i], vv[j], O[i][j]);
                }
            }
        }
        BARRIER();
        if (tid < 32) {
            pbase[tid * 130] = m_s[tid];
            pbase[tid * 130 + 1] = l_s[tid];
        }
        for (int i = 0; i < 4; ++i) {
            float* o = pbase + (long long)(qg_pv * 4 + i) * 130 + 2 + dg_pv * 8;
            o[0] = O[i][0];
            o[1] = O[i][1];
            o[2] = O[i][2];
            o[3] = O[i][3];
            o[4] = O[i][4];
            o[5] = O[i][5];
            o[6] = O[i][6];
            o[7] = O[i][7];
        }
    }
)

/* ==========================================================================
 * 9j：mapped 拷贝 / rope 表 / dflash2 行工具 / logits 非有限 / iota / PLE 批
 *
 * 以下内核逐位复刻原生实现（纯搬运、整数索引或固定几何常量）：
 *   - copy_from_mapped / copy_i32_from_mapped：宿主映射内存到设备拷贝（float4/int32）；
 *   - rope_inv / rope_table_inv：dflash2 逆频率与旋转表（HD=128，64 线程/行）；
 *   - tap_rows / copy_rows_strided / copy_indexed / gather_rows<uint4>：行拷贝/汇聚；
 *   - wait_flag_ge：自旋等待旗标（仅 1 线程）；
 *   - logits_nonfinite：按 16 块检查每行 logits 指数全 1（NaN/Inf）；
 *   - iota：下标填充；
 *   - broadcast_streams / broadcast_batch / history_batch：PLE 批流广播与历史行更新
 *     （broadcast_batch / history_batch 烘入 q4_lite 几何 N=2048, H=4, D=8192, HISTORY=9，
 *     网关 filter 校验宿主 kCompiledGeometry 一致）。
 * ========================================================================== */
ACE_KERNEL(ace_copy_from_mapped,
    void ace_copy_from_mapped(float* dst, const volatile float* src, long long n4) {
        float* d = (float*)dst;
        const volatile float* s = (const volatile float*)src;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < n4;
             i += (long long)GRID_X * BSIZE_X) {
            const long long o = i * 4;
            const float v0 = s[o];
            const float v1 = s[o + 1];
            const float v2 = s[o + 2];
            const float v3 = s[o + 3];
            d[o] = v0; d[o + 1] = v1; d[o + 2] = v2; d[o + 3] = v3;
        }
    }
)

ACE_KERNEL(ace_copy_i32_from_mapped,
    void ace_copy_i32_from_mapped(int* dst, const volatile int* src, long long n) {
        int* d = (int*)dst;
        const volatile int* s = (const volatile int*)src;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < n;
             i += (long long)GRID_X * BSIZE_X)
            d[i] = s[i];
    }
)

ACE_KERNEL(ace_rope_inv,
    void ace_rope_inv(float theta, double* inv) {
        const int i = LID_X;
        inv[i] = pow((double)theta, -(double)(2 * i) / 128.0);
    }
)

ACE_KERNEL(ace_rope_table_inv,
    void ace_rope_table_inv(const int* pos, int rows, const double* inv_tab, float* table) {
        const int r = BID_X;
        const int i = LID_X;
        if (r >= rows) return;
        const double inv = inv_tab[i];
        double ang = (double)pos[r] * inv;
        const double two_pi = 6.283185307179586476925286766559;
        ang -= two_pi * rint(ang / two_pi);
        const float s = sinf((float)ang);
        const float c = cosf((float)ang);
        table[(r * 2 + 0) * 64 + i] = c;
        table[(r * 2 + 1) * 64 + i] = s;
    }
)

ACE_KERNEL(ace_tap_rows,
    void ace_tap_rows(const float* R, float* out, long long out_stride, long long n, int hc) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        const int r = BID_Y;
        if (i >= n) return;
        float s = 0.0f;
        for (int c = 0; c < hc; ++c) s += R[((unsigned long long)r * (unsigned long long)hc + (unsigned long long)c) * (unsigned long long)n + (unsigned long long)i];
        out[(unsigned long long)r * (unsigned long long)out_stride + (unsigned long long)i] = s / (float)hc;
    }
)

ACE_KERNEL(ace_copy_rows_strided,
    void ace_copy_rows_strided(float* dst, const float* src, long long rows, int w4, int src_w4) {
        float* d = (float*)dst;
        const float* s = (const float*)src;
        const long long total = rows * (long long)w4;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < total;
             i += (long long)GRID_X * BSIZE_X) {
            const long long r = i / (long long)w4;
            const long long c = i - r * (long long)w4;
            const long long so = (r * (long long)src_w4 + c) * 4;
            const long long doff = i * 4;
            d[doff] = s[so]; d[doff + 1] = s[so + 1];
            d[doff + 2] = s[so + 2]; d[doff + 3] = s[so + 3];
        }
    }
)

ACE_KERNEL(ace_copy_indexed,
    void ace_copy_indexed(float* dst, const float* src, long long stride, const int* index, long long n) {
        const int idx = *index;
        if (idx < 0) return;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < n;
             i += (long long)GRID_X * BSIZE_X)
            dst[i] = src[(unsigned long long)idx * (unsigned long long)stride + (unsigned long long)i];
    }
)

ACE_KERNEL(ace_gather_rows_u4,
    void ace_gather_rows_u4(const unsigned int* src, long long row_e, const int* ids,
                            long long n, unsigned int* dst) {
        const long long total = n * row_e;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < total;
             i += (long long)GRID_X * BSIZE_X) {
            const long long r = i / row_e;
            const long long o = i - r * row_e;
            const long long si = (long long)ids[r] * row_e + o;
            dst[i * 4] = src[si * 4];
            dst[i * 4 + 1] = src[si * 4 + 1];
            dst[i * 4 + 2] = src[si * 4 + 2];
            dst[i * 4 + 3] = src[si * 4 + 3];
        }
    }
)

ACE_KERNEL(ace_wait_flag_ge,
    void ace_wait_flag_ge(const volatile unsigned int* flag, unsigned int value) {
        while (*flag < value) {
        }
        k_threadfence_system();
    }
)

ACE_KERNEL(ace_logits_nonfinite,
    void ace_logits_nonfinite(const float* logits, int n, int per_block, unsigned int* flags) {
        ACE_SHARED(int, s_or, 1);
        const int row = BID_Y;
        const int b = BID_X;
        const float* l = logits + (unsigned long long)row * (unsigned long long)n;
        const int lo = b * per_block;
        const int hi_raw = lo + per_block;
        const int hi = hi_raw < n ? hi_raw : n;
        int bad = 0;
        for (int v = lo + LID_X; v < hi; v += BSIZE_X)
            bad |= ((strata_ace_f32_as_u32(l[v]) & 0x7f800000u) == 0x7f800000u) ? 1 : 0;
        if (LID_X == 0) s_or[0] = 0;
        BARRIER();
        if (bad) atomic_or(&s_or[0], 1);
        BARRIER();
        bad = s_or[0] != 0;
        if (LID_X == 0) flags[row * 16 + b] = bad ? 1u : 0u;
    }
)

ACE_KERNEL(ace_iota,
    void ace_iota(int* dst, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i < n) dst[i] = (int)i;
    }
)

ACE_KERNEL(ace_broadcast_streams,
    void ace_broadcast_streams(const float* x, float* R, long long n, int hc) {
        const int t = BID_Y;
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n * hc) return;
        R[(unsigned long long)t * (unsigned long long)n * (unsigned long long)hc + (unsigned long long)i] =
            x[(unsigned long long)t * (unsigned long long)n + (unsigned long long)(i % n)];
    }
)

ACE_KERNEL(ace_broadcast_batch,
    void ace_broadcast_batch(const float* value, const float* gate, float* gated, int Tlen) {
        const unsigned long long i = (unsigned long long)BID_X * (unsigned long long)BSIZE_X + (unsigned long long)LID_X;
        if (i >= (unsigned long long)Tlen * 8192ull) return;
        const unsigned long long t = i / 8192ull;
        const unsigned long long d = i % 8192ull;
        gated[i] = strata_ace_fmul_rn(value[t * 2048ull + d % 2048ull], gate[t * 4ull + d / 2048ull]);
    }
)

ACE_KERNEL(ace_history_batch,
    void ace_history_batch(float* history, const float* normalized, int Tlen) {
        const int c = BID_X * BSIZE_X + LID_X;
        if (c >= 8192) return;
        float h[9];
        for (int r = 0; r < 9; ++r) {
            const int p = Tlen - 9 + r;
            h[r] = p >= 0 ? normalized[(unsigned long long)p * 8192ull + (unsigned long long)c]
                          : history[(unsigned long long)c * 9ull + (unsigned long long)(Tlen + r)];
        }
        for (int r = 0; r < 9; ++r)
            history[(unsigned long long)c * 9ull + (unsigned long long)r] = h[r];
    }
)

/* ==========================================================================
 * 9k：prefill 超连接写/广播/行归约、to_bf16、QSA tail、i8 量化/分块、dflash2 walk
 *
 * 几何烘入与 9f 一致：N=2048、HC=4、D=8192（filter 校验宿主 kCompiledGeometry）。
 * gr_norm_rs / to_bf16 走 act16 的 bf16 路径（g_act_f16==0）；prompt_f16 生效时
 * filter 拒绝并回退原生。i8_quantize 的 block_q8_1 布局为 {float d; int8_t qs[32]}
 * （36B，ds 写入 FP32 位模式），与原生 i8_expert.cuh 一致。
 * ========================================================================== */
ACE_KERNEL(ace_gr_broadcast,
    void ace_gr_broadcast(const float* e, float* R, long long Tlen) {
        const long long i = (long long)GID_X;
        if (i >= Tlen * 8192ll) return;
        const long long t = i / 8192ll;
        const long long d = i % 2048ll;
        R[i] = e[t * 2048ll + d];
    }
)

ACE_KERNEL(ace_gr_write,
    void ace_gr_write(float* R, const float* bo, const float* inj, long long inj_ld, long long Tlen) {
        const long long i = (long long)GID_X;
        if (i >= Tlen * 8192ll) return;
        const long long t = i / 8192ll;
        const long long c = (i % 8192ll) / 2048ll;
        const long long d = i % 2048ll;
        R[i] = k_fma(bo[t * 2048ll + d],
                     2.0f * strata_ace_sigmoid(inj[t * inj_ld + c] / 4.0f), R[i]);
    }
)

ACE_KERNEL(ace_gr_norm_rs,
    void ace_gr_norm_rs(const float* R, const float* w, float eps, float* rs_out,
                        unsigned short* xn16, unsigned short* xn16_lo,
                        long long ldx, int f16img) {
        ACE_SHARED(float, sh, 32);
        const long long row = (long long)BID_X;
        const int c = (int)(row % 4);
        const float* r = R + row * 2048ll;
        const long long xo = (row / 4) * ldx + (long long)c * 2048ll;
        float ss = 0.0f;
        for (int d = LID_X; d < 2048; d += BSIZE_X) ss += r[d] * r[d];
        float v = strata_ace_warp_sum_xor(ss);
        BARRIER();
        if ((LID_X & 31) == 0) sh[LID_X >> 5] = v;
        BARRIER();
        float t = (LID_X < 8) ? sh[LID_X] : 0.0f;
        if ((LID_X >> 5) == 0) t = strata_ace_warp_sum_xor(t);
        if (LID_X == 0) sh[0] = t;
        BARRIER();
        const float rs = krsqrt(sh[0] / 2048.0f + eps);
        if (LID_X == 0) rs_out[row] = rs;
        for (int d = LID_X; d < 2048; d += BSIZE_X) {
            const float val = r[d] * rs * w[c * 2048 + d];
            const unsigned short h = strata_ace_bf16_from_f32(val);
            xn16[xo + d] = f16img ? strata_ace_bf_to_hf_conv(h) : h;
            if (xn16_lo) xn16_lo[xo + d] = strata_ace_bf_lo(val, h);
        }
    }
)

ACE_KERNEL(ace_to_bf16,
    void ace_to_bf16(const float* x, unsigned short* y, unsigned short* ylo, long long n) {
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < n;
             i += (long long)GRID_X * BSIZE_X) {
            const float val = x[i];
            const unsigned short h = strata_ace_bf16_from_f32(val);
            y[i] = h;
            if (ylo) ylo[i] = strata_ace_bf_lo(val, h);
        }
    }
)

ACE_KERNEL(ace_append_tail,
    void ace_append_tail(const float* raw, long long n, long long p0, float* tail) {
        const int s = BID_X;
        const int d = LID_X;
        if (d >= 128) return;
        const long long last = p0 + n - 1;
        const long long cell = last - ((last % 4) - s + 4) % 4;
        if (cell < p0) return;
        tail[s * 128 + d] = k_f16_to_f32(k_f32_to_f16(raw[(cell - p0) * 128 + d]));
    }
)

ACE_KERNEL(ace_i8_tiles,
    void ace_i8_tiles(const int* grp_start, const int* n_groups, int bm, int* tile_off) {
        ACE_SHARED(int, s, 256);
        const int ng = *n_groups;
        const int tid = LID_X;
        const int per = (ng + 255) / 256;
        const int g0 = (ng < tid * per) ? ng : (tid * per);
        const int g1 = (ng < g0 + per) ? ng : (g0 + per);
        int sum = 0;
        for (int g = g0; g < g1; ++g) sum += (grp_start[g + 1] - grp_start[g] + bm - 1) / bm;
        s[tid] = sum;
        BARRIER();
        for (int o = 1; o < 256; o <<= 1) {
            const int v = (tid >= o) ? s[tid - o] : 0;
            BARRIER();
            s[tid] += v;
            BARRIER();
        }
        int run = s[tid] - sum;
        for (int g = g0; g < g1; ++g) {
            tile_off[g] = run;
            run += (grp_start[g + 1] - grp_start[g] + bm - 1) / bm;
        }
        if (tid == 255) tile_off[ng] = s[255];
    }
)

ACE_KERNEL(ace_i8_quantize,
    void ace_i8_quantize(const float* x, unsigned char* y, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n) return;
        const float xi = x[i];
        float amax = kabs(xi);
        for (int o = 16; o > 0; o >>= 1)
            amax = kmax(amax, strata_ace_shfl_xor(amax, o));
        const float d_inv = 127.0f / amax;
        const long long ib = i / 32;
        const int iqs = (int)(i % 32);
        unsigned char* b = y + ib * 36;
        const int code = (amax == 0.0f) ? 0 : (int)roundf(xi * d_inv);
        b[4 + iqs] = (unsigned char)(signed char)code;
        if (iqs == 0) {
            union { float f; unsigned int u; } cv;
            cv.f = (amax == 0.0f) ? 0.0f : (1.0f / d_inv);
            b[0] = (unsigned char)(cv.u & 0xffu);
            b[1] = (unsigned char)((cv.u >> 8) & 0xffu);
            b[2] = (unsigned char)((cv.u >> 16) & 0xffu);
            b[3] = (unsigned char)((cv.u >> 24) & 0xffu);
        }
    }
)

ACE_KERNEL(ace_select_walk,
    void ace_select_walk(const float* pair_sc, const int* tok, int rows,
                         int* out_tok, float* out_prob) {
        if (LID_X != 0) return;
        int b = 0;
        for (int i = 0; i < rows; ++i) {
            const float* sc = pair_sc + b * 16;
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < 16; ++j)
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            float z = 0.0f;
            for (int j = 0; j < 16; ++j) z += strata_ace_exp_fast(sc[j] - bv);
            out_tok[i] = tok[i * 16 + bj];
            out_prob[i] = 1.0f / z;
            b = 1 + i * 16 + bj;
        }
    }
)

ace_kernel_t strata_ace_get_norm_rope_qk(void) { return _ace_get_ace_norm_rope_qk(); }
ace_kernel_t strata_ace_get_kv_ring(void) { return _ace_get_ace_kv_ring(); }
ace_kernel_t strata_ace_get_attn_merge(void) { return _ace_get_ace_attn_merge(); }
ace_kernel_t strata_ace_get_attn_part(void) { return _ace_get_ace_attn_part(); }

ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt8(void) { return _ace_get_ace_bf16_mmvf_multi256_nt8(); }
ace_kernel_t strata_ace_get_resident_plan(void) { return _ace_get_ace_resident_plan(); }
ace_kernel_t strata_ace_get_apply_rope(void) { return _ace_get_ace_apply_rope(); }
ace_kernel_t strata_ace_get_rms_rope_rows(void) { return _ace_get_ace_rms_rope_rows(); }

ace_kernel_t strata_ace_get_copy_from_mapped(void) { return _ace_get_ace_copy_from_mapped(); }
ace_kernel_t strata_ace_get_copy_i32_from_mapped(void) { return _ace_get_ace_copy_i32_from_mapped(); }
ace_kernel_t strata_ace_get_rope_inv(void) { return _ace_get_ace_rope_inv(); }
ace_kernel_t strata_ace_get_rope_table_inv(void) { return _ace_get_ace_rope_table_inv(); }
ace_kernel_t strata_ace_get_tap_rows(void) { return _ace_get_ace_tap_rows(); }
ace_kernel_t strata_ace_get_copy_rows_strided(void) { return _ace_get_ace_copy_rows_strided(); }
ace_kernel_t strata_ace_get_copy_indexed(void) { return _ace_get_ace_copy_indexed(); }
ace_kernel_t strata_ace_get_gather_rows_u4(void) { return _ace_get_ace_gather_rows_u4(); }
ace_kernel_t strata_ace_get_wait_flag_ge(void) { return _ace_get_ace_wait_flag_ge(); }
ace_kernel_t strata_ace_get_logits_nonfinite(void) { return _ace_get_ace_logits_nonfinite(); }
ace_kernel_t strata_ace_get_iota(void) { return _ace_get_ace_iota(); }
ace_kernel_t strata_ace_get_broadcast_streams(void) { return _ace_get_ace_broadcast_streams(); }
ace_kernel_t strata_ace_get_broadcast_batch(void) { return _ace_get_ace_broadcast_batch(); }
ace_kernel_t strata_ace_get_history_batch(void) { return _ace_get_ace_history_batch(); }

ace_kernel_t strata_ace_get_gr_broadcast(void) { return _ace_get_ace_gr_broadcast(); }
ace_kernel_t strata_ace_get_gr_write(void) { return _ace_get_ace_gr_write(); }
/* f16 变体存在后于本处定义，strata_ace_get_gr_norm_rs / strata_ace_get_to_bf16
 * 的按 prompt_f16 分流定义置于文件末尾 9m 段。 */
ace_kernel_t strata_ace_get_append_tail(void) { return _ace_get_ace_append_tail(); }
ace_kernel_t strata_ace_get_i8_tiles(void) { return _ace_get_ace_i8_tiles(); }
ace_kernel_t strata_ace_get_i8_quantize(void) { return _ace_get_ace_i8_quantize(); }
ace_kernel_t strata_ace_get_select_walk(void) { return _ace_get_ace_select_walk(); }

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
)

ACE_KERNEL(ace_dequant_flat_h16,
    void ace_dequant_flat_h16(int ty, const void* vx, unsigned short* y, const float* scale) {
        const long long i = (long long)BID_X;
        const int tid = LID_X;
        unsigned short* dst = y + i * 256;
        strata_ace_dequant_f16(ty, (const unsigned char*)vx, i, dst, tid);
        if (scale) {
            BARRIER();
            const float sc = strata_ace_u32_as_f32(strata_ace_ld_u32((const unsigned char*)scale));
            for (int k = 0; k < 8; ++k) {
                const int j = tid * 8 + k;
                dst[j] = (unsigned short)k_f32_to_f16(k_f16_to_f32(dst[j]) * sc);
            }
        }
    }
)

ACE_KERNEL(ace_dequant_gu_h16,
    void ace_dequant_gu_h16(int ty, const void* gate, const void* up, long long per_row,
                            unsigned short* y, const float* tail) {
        const long long i = (long long)BID_X;
        const int parity = BID_Y;
        const long long r = i / per_row;
        const long long c = i % per_row;
        unsigned short* dst = y + ((2 * r + parity) * per_row + c) * 256;
        strata_ace_dequant_f16(ty, (const unsigned char*)(parity ? up : gate), i, dst, LID_X);
        if (tail) {
            BARRIER();
            const float sc = strata_ace_u32_as_f32(strata_ace_ld_u32((const unsigned char*)tail + (parity ? 4u : 0u)));
            for (int k = 0; k < 8; ++k) {
                const int j = LID_X * 8 + k;
                dst[j] = (unsigned short)k_f32_to_f16(k_f16_to_f32(dst[j]) * sc);
            }
        }
    }
)

ace_kernel_t strata_ace_get_dequant_flat_h16(void) { return _ace_get_ace_dequant_flat_h16(); }
ace_kernel_t strata_ace_get_dequant_gu_h16(void) { return _ace_get_ace_dequant_gu_h16(); }

/* 9m：to_bf16 / gr_norm_rs 的 prompt_f16 路径（act16=hf_sat）+ q8p_repack +
 * conv_residual_batch + gdn_conv_commit_layers */
ACE_KERNEL(ace_to_bf16_f16,
    void ace_to_bf16_f16(const float* x, unsigned short* y, unsigned short* ylo, long long n) {
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < n;
             i += (long long)GRID_X * BSIZE_X) {
            const float val = x[i];
            const unsigned short h = strata_ace_hf_sat(val);
            y[i] = h;
            if (ylo) ylo[i] = strata_ace_bf_lo(val, h);
        }
    }
)

ACE_KERNEL(ace_gr_norm_rs_f16,
    void ace_gr_norm_rs_f16(const float* R, const float* w, float eps, float* rs_out,
                            unsigned short* xn16, unsigned short* xn16_lo,
                            long long ldx, int f16img) {
        ACE_SHARED(float, sh, 32);
        const long long row = (long long)BID_X;
        const int c = (int)(row % 4);
        const float* r = R + row * 2048ll;
        const long long xo = (row / 4) * ldx + (long long)c * 2048ll;
        float ss = 0.0f;
        for (int d = LID_X; d < 2048; d += BSIZE_X) ss += r[d] * r[d];
        float v = strata_ace_warp_sum_xor(ss);
        BARRIER();
        if ((LID_X & 31) == 0) sh[LID_X >> 5] = v;
        BARRIER();
        float t = (LID_X < 8) ? sh[LID_X] : 0.0f;
        if ((LID_X >> 5) == 0) t = strata_ace_warp_sum_xor(t);
        if (LID_X == 0) sh[0] = t;
        BARRIER();
        const float rs = krsqrt(sh[0] / 2048.0f + eps);
        if (LID_X == 0) rs_out[row] = rs;
        for (int d = LID_X; d < 2048; d += BSIZE_X) {
            const float val = r[d] * rs * w[c * 2048 + d];
            const unsigned short h = strata_ace_hf_sat(val);
            xn16[xo + d] = f16img ? strata_ace_bf_to_hf_conv(h) : h;
            if (xn16_lo) xn16_lo[xo + d] = strata_ace_bf_lo(val, h);
        }
    }
)

ACE_KERNEL(ace_q8p_repack,
    void ace_q8p_repack(const unsigned char* src, signed char* qs,
                        unsigned short* d, long long count) {
        const long long b = (long long)BID_X * BSIZE_X + LID_X;
        if (b >= count) return;
        const unsigned char* sb = src + b * 34;
        unsigned short* o = (unsigned short*)(qs + b * 32);
        for (int i = 0; i < 16; ++i) o[i] = strata_ace_ld_u16(sb + 2 + 2 * i);
        d[b] = strata_ace_ld_u16(sb);
    }
)

ACE_KERNEL(ace_conv_residual_batch,
    void ace_conv_residual_batch(const float* history, const float* normalized,
                                 const unsigned short* weights, float* hidden,
                                 const float* gated, int ntok) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= (long long)ntok * 8192) return;
        const int t = (int)(i / 8192);
        const int c = (int)(i % 8192);
        float sum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const int p = t - 9 + 3 * k;
            const float x = p >= 0 ? normalized[(long long)p * 8192 + c]
                                   : history[(long long)c * 9 + (9 + p)];
            const float wk = k_f16_to_f32(weights[(long long)c * 4 + k]);
            const float term = strata_ace_fmul_rn(x, wk);
            sum = k == 0 ? term : strata_ace_fadd_rn(sum, term);
        }
        const float activation = sum / (1.0f + strata_ace_exp_acc(-sum));
        hidden[i] = strata_ace_fadd_rn(hidden[i], strata_ace_fadd_rn(gated[i], activation));
    }
)

ACE_KERNEL(ace_gdn_conv_commit_layers,
    void ace_gdn_conv_commit_layers(float* hist0, long long hist_stride,
                                    const float* qkv0, long long qkv_stride,
                                    int C, const int* n_keep) {
        const int c = BID_X * BSIZE_X + LID_X;
        if (c >= C) return;
        const int n = *n_keep;
        if (n <= 0) return;
        float* hist = hist0 + (long long)BID_Y * hist_stride;
        const float* qkv = qkv0 + (long long)BID_Y * qkv_stride;
        float seq[3];
        for (int j = 0; j < 3; ++j) {
            const int src = n + j;
            seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t)(src - 3) * C + c];
        }
        hist[c * 3] = seq[0];
        hist[c * 3 + 1] = seq[1];
        hist[c * 3 + 2] = seq[2];
    }
)

/* 由 Strata 网关依据运行期 prompt_f16 开关选择 act16 的实现，零 ABI 改动。 */
int strata_ace_prefill_f16_active(void);

ace_kernel_t strata_ace_get_gr_norm_rs(void) {
    return strata_ace_prefill_f16_active() ? _ace_get_ace_gr_norm_rs_f16() : _ace_get_ace_gr_norm_rs();
}
ace_kernel_t strata_ace_get_to_bf16(void) {
    return strata_ace_prefill_f16_active() ? _ace_get_ace_to_bf16_f16() : _ace_get_ace_to_bf16();
}
ace_kernel_t strata_ace_get_to_bf16_f16(void) { return _ace_get_ace_to_bf16_f16(); }
ace_kernel_t strata_ace_get_gr_norm_rs_f16(void) { return _ace_get_ace_gr_norm_rs_f16(); }
ace_kernel_t strata_ace_get_q8p_repack(void) { return _ace_get_ace_q8p_repack(); }
ace_kernel_t strata_ace_get_conv_residual_batch(void) { return _ace_get_ace_conv_residual_batch(); }
ace_kernel_t strata_ace_get_gdn_conv_commit_layers(void) { return _ace_get_ace_gdn_conv_commit_layers(); }

/* 9n：dflash2 topk_part / topk_merge / select_pair<true>（Q4_0 码本）。
 * gfx906 原生 xmov 为 __shfl_xor_sync(...,32)，与 k_shuffle_xor_w(...,32) 等价。 */
ACE_KERNEL(ace_df2_topk_part,
    void ace_df2_topk_part(const float* logits, int n, float* cval, int* cidx) {
        ACE_SHARED(float, vals, 4096);
        ACE_SHARED(float, wv, 8);
        ACE_SHARED(int, wi, 8);
        ACE_SHARED(int, win, 1);
        const int row = BID_X;
        const int blk = BID_Y;
        const int tid = LID_X;
        const int cs = (n + 63) / 64;
        const int c0 = blk * cs;
        const int c1 = c0 + cs < n ? c0 + cs : n;
        const float neg_inf = strata_ace_u32_as_f32(0xff800000u);   /* -INFINITY：ACE JIT 无 math.h 宏 */
        float my_v = neg_inf;
        int my_i = 0x7fffffff;
        for (int i = tid; i < cs; i += 256) {
            const float lv = (c0 + i < c1) ? logits[(size_t)row * n + c0 + i] : neg_inf;
            vals[i] = lv;
            if (lv > my_v || (lv == my_v && i < my_i)) { my_v = lv; my_i = i; }
        }
        BARRIER();
        for (int k = 0; k < 16; ++k) {
            if (k > 0 && win[0] >= 0 && (win[0] & 255) == tid) {
                my_v = neg_inf;
                my_i = 0x7fffffff;
                for (int i = tid; i < cs; i += 256)
                    if (vals[i] > my_v || (vals[i] == my_v && i < my_i)) { my_v = vals[i]; my_i = i; }
            }
            float bv = my_v;
            int bi = my_i;
            for (int o = 16; o >= 1; o >>= 1) {
                const float ov = k_shuffle_xor_w(bv, o, 32);
                const int oi = (int)k_shuffle_xor_w(bi, o, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; }
            BARRIER();
            if (tid == 0) {
                float v = wv[0];
                int ix = wi[0];
                for (int w = 1; w < 8; ++w)
                    if (wv[w] > v || (wv[w] == v && wi[w] < ix)) { v = wv[w]; ix = wi[w]; }
                const size_t o = ((size_t)row * 64 + blk) * 16 + k;
                cval[o] = v;
                cidx[o] = v == neg_inf ? -1 : c0 + ix;
                win[0] = (v != neg_inf) ? ix : -1;
                if (v != neg_inf) vals[ix] = neg_inf;
            }
            BARRIER();
        }
    }
)

ACE_KERNEL(ace_df2_topk_merge,
    void ace_df2_topk_merge(const float* cval, const int* cidx, const int* idx_map,
                            float* val, int* tok) {
        ACE_SHARED(float, sv, 1024);
        ACE_SHARED(int, si, 1024);
        ACE_SHARED(float, wv, 8);
        ACE_SHARED(int, wi, 8);
        ACE_SHARED(int, wp, 8);
        ACE_SHARED(int, win_p, 1);
        const int row = BID_X;
        const int tid = LID_X;
        const float neg_inf = strata_ace_u32_as_f32(0xff800000u);   /* -INFINITY：ACE JIT 无 math.h 宏 */
        float my_v = neg_inf;
        int my_i = 0x7fffffff;
        int my_p = -1;
        for (int i = tid; i < 1024; i += 256) {
            const float lv = cval[(size_t)row * 1024 + i];
            const int li = cidx[(size_t)row * 1024 + i];
            sv[i] = lv;
            si[i] = li;
            if (li >= 0 && (lv > my_v || (lv == my_v && li < my_i))) {
                my_v = lv; my_i = li; my_p = i;
            }
        }
        BARRIER();
        for (int k = 0; k < 16; ++k) {
            if (k > 0 && win_p[0] >= 0 && (win_p[0] & 255) == tid) {
                my_v = neg_inf; my_i = 0x7fffffff; my_p = -1;
                for (int i = tid; i < 1024; i += 256)
                    if (si[i] >= 0 && (sv[i] > my_v || (sv[i] == my_v && si[i] < my_i))) {
                        my_v = sv[i]; my_i = si[i]; my_p = i;
                    }
            }
            float bv = my_v;
            int bi = my_i;
            int bp = my_p;
            for (int o = 16; o >= 1; o >>= 1) {
                const float ov = k_shuffle_xor_w(bv, o, 32);
                const int oi = (int)k_shuffle_xor_w(bi, o, 32);
                const int op = (int)k_shuffle_xor_w(bp, o, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
            }
            if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; wp[tid >> 5] = bp; }
            BARRIER();
            if (tid == 0) {
                float v = wv[0];
                int ix = wi[0];
                int p = wp[0];
                for (int w = 1; w < 8; ++w)
                    if (wv[w] > v || (wv[w] == v && wi[w] < ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
                val[(size_t)row * 16 + k] = v;
                tok[(size_t)row * 16 + k] = p >= 0 ? (idx_map ? idx_map[ix] : ix) : 0;
                win_p[0] = p;
                if (p >= 0) si[p] = -1;
            }
            BARRIER();
        }
    }
)

ACE_KERNEL(ace_df2_select_pair_q4,
    void ace_df2_select_pair_q4(const float* hp, const float* unary, const int* tok,
                                const unsigned short* pred_cb, const unsigned short* succ_cb,
                                int rank, const int* anchor_tok, float* pair_sc) {
        ACE_SHARED(float, vp, 256);
        const int b = BID_X;
        const int tid = LID_X;
        const int w = tid >> 5;
        const int lane = tid & 31;
        const int i = (b == 0) ? 0 : (1 + (b - 1) / 16);
        const int prev = (b == 0) ? *anchor_tok : tok[(i - 1) * 16 + ((b - 1) % 16)];
        const int rb = (rank / 32) * 18;
        const unsigned char* prow = (const unsigned char*)pred_cb + (size_t)prev * rb;
        const unsigned char* pblk = prow + (size_t)(tid >> 5) * 18;
        const float pd = k_f16_to_f32(strata_ace_ld_u16(pblk));
        const int pj = tid & 31;
        const int pbyte = pblk[2 + (pj & 15)];
        vp[tid] = (float)((pj < 16 ? (pbyte & 15) : (pbyte >> 4)) - 8) * pd * hp[(size_t)i * rank + tid];
        BARRIER();
        float out_s[2];
        for (int jj = 0; jj < 2; ++jj) {
            const int j = w * 2 + jj;
            const int t = tok[i * 16 + j];
            const unsigned char* srow = (const unsigned char*)succ_cb + (size_t)t * rb;
            float acc = 0.0f;
            for (int e = 0; e < 8; ++e) {
                const int idx = lane * 8 + e;
                const unsigned char* blk = srow + (size_t)(idx >> 5) * 18;
                const float d = k_f16_to_f32(strata_ace_ld_u16(blk));
                const int j0 = idx & 31;
                const int byte = blk[2 + (j0 & 15)];
                const float sv = (float)((j0 < 16 ? (byte & 15) : (byte >> 4)) - 8) * d;
                acc = k_fma(sv, vp[idx], acc);
            }
            acc = strata_ace_warp_sum_xor(acc);
            out_s[jj] = unary[i * 16 + j] + acc;
        }
        if (lane == 0) {
            pair_sc[(size_t)b * 16 + w * 2] = out_s[0];
            pair_sc[(size_t)b * 16 + w * 2 + 1] = out_s[1];
        }
    }
)

ace_kernel_t strata_ace_get_df2_topk_part(void) { return _ace_get_ace_df2_topk_part(); }
ace_kernel_t strata_ace_get_df2_topk_merge(void) { return _ace_get_ace_df2_topk_merge(); }
ace_kernel_t strata_ace_get_df2_select_pair_q4(void) { return _ace_get_ace_df2_select_pair_q4(); }

/* 9o：gr_norm_fast_kernel（STRATA_GR_FAST=1 的 latency-hidden norm 路径）。
 * 单 block 单 token，256 线程、float4 步长 1024，8 组 float4 覆盖 D=8192；
 * 4 路 ss 按 c=i/N 归集，warp_sum 后共享内存 part[8][4] 按 warp 升序求和，
 * rs = rsqrt(s/N + eps)，最后 xn = (r + bo_prev*gw) * w_norm * rs。
 * 与原生 gr_norm_fast_kernel（fused_gr.cu:2118）逐位一致，几何由 filter 校验。 */
ACE_KERNEL(ace_gr_norm_fast,
    void ace_gr_norm_fast(strata_ace_gr_t m) {
        const int tok = BID_X;
        const int t = LID;
        const int lane = t & 31;
        const int warp = t >> 5;
        const int N = m.N;
        const int HC = m.HC;
        const int D = N * HC;
        const int apply = m.apply[tok];
        float* xn = m.xn + (size_t)tok * D;
        ACE_SHARED(float, part, 32);   /* WARPS(8) * HC(4) */
        ACE_SHARED(float, s_rs_buf, 4);
        float gw[4];
        for (int c = 0; c < HC; ++c)
            gw[c] = apply ? 2.0f * strata_ace_sigmoid(m.inj_prev[tok][c] / (float)HC) : 0.0f;
        float rr[8][4];
        float gg[8][4];
        for (int k = 0; k < 8; ++k) {
            const int i = t * 4 + k * 1024;
            const float* Rp = m.R[tok] + i;
            const float* Wp = m.w_norm[tok] + i;
            rr[k][0] = Rp[0]; rr[k][1] = Rp[1]; rr[k][2] = Rp[2]; rr[k][3] = Rp[3];
            gg[k][0] = Wp[0]; gg[k][1] = Wp[1]; gg[k][2] = Wp[2]; gg[k][3] = Wp[3];
            if (apply) {
                const int c = i / N;
                const int d = i - c * N;
                const float* bp = m.bo_prev[tok] + d;
                rr[k][0] = k_fma(bp[0], gw[c], rr[k][0]);
                rr[k][1] = k_fma(bp[1], gw[c], rr[k][1]);
                rr[k][2] = k_fma(bp[2], gw[c], rr[k][2]);
                rr[k][3] = k_fma(bp[3], gw[c], rr[k][3]);
            }
        }
        float ss[4];
        for (int c = 0; c < HC; ++c) ss[c] = 0.0f;
        for (int k = 0; k < 8; ++k) {
            const int c = (t * 4 + k * 1024) / N;
            const float sq = rr[k][0] * rr[k][0] + rr[k][1] * rr[k][1] +
                             rr[k][2] * rr[k][2] + rr[k][3] * rr[k][3];
            for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
            rr[k][0] = rr[k][0] * gg[k][0];
            rr[k][1] = rr[k][1] * gg[k][1];
            rr[k][2] = rr[k][2] * gg[k][2];
            rr[k][3] = rr[k][3] * gg[k][3];
        }
        for (int c = 0; c < HC; ++c) {
            const float v = strata_ace_warp_sum_xor(ss[c]);
            if (lane == 0) part[warp * HC + c] = v;
        }
        BARRIER();
        if (t < HC) {
            float s = 0.0f;
            for (int w = 0; w < 8; ++w) s += part[w * HC + t];
            s_rs_buf[t] = krsqrt(s / (float)N + m.eps);
            m.rs[tok][t] = s_rs_buf[t];
        }
        BARRIER();
        for (int k = 0; k < 8; ++k) {
            const int i = t * 4 + k * 1024;
            const float sr = s_rs_buf[i / N];
            float* xp = xn + i;
            xp[0] = rr[k][0] * sr;
            xp[1] = rr[k][1] * sr;
            xp[2] = rr[k][2] * sr;
            xp[3] = rr[k][3] * sr;
        }
    }
)
ace_kernel_t strata_ace_get_gr_norm_fast(void) { return _ace_get_ace_gr_norm_fast(); }
