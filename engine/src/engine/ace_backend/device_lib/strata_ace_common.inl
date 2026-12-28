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
    /* 9f：prefill 超连接族打包参数（16 位激活统一为 FP16）。 */
    typedef struct {
        const float* lo;
        unsigned int* lo16;
        long long n4;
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
        long long ldx;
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
    /* 32 位打包的两个 16 位值：is_f16 非 0 原样返回 FP16 位型，为 0 时把 BF16 位型转成 FP16 位型。 */
    unsigned int strata_ace_cvt16x2_f16(unsigned int z, int is_f16) {
        if (is_f16) return z;
        float f0;
        float f1;
        k_bf16x2_to_f32(z, f0, f1);
        return (unsigned int) k_f32_to_f16(f0) | ((unsigned int) k_f32_to_f16(f1) << 16);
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
     * global load，单条 load_dword 取代 4 次字节拼装；其他后端保持逐字节安全读。
     * 不依赖编译器扩展 __builtin_memcpy，HIP 用 clang 内建，其余后端用可移植字节拼装。 */
    unsigned int strata_ace_ld_u32(const unsigned char* p) {
#if defined(__HIPCC__)
        unsigned int v;
        __builtin_memcpy(&v, p, 4);
        return v;
#else
        return (unsigned int)p[0] | ((unsigned int)p[1] << 8) |
               ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
#endif
    }
    void strata_ace_st_u32(unsigned char* p, unsigned int v) {
#if defined(__HIPCC__)
        __builtin_memcpy(p, &v, 4);
#else
        p[0] = (unsigned char)(v & 0xffu);
        p[1] = (unsigned char)((v >> 8) & 0xffu);
        p[2] = (unsigned char)((v >> 16) & 0xffu);
        p[3] = (unsigned char)((v >> 24) & 0xffu);
#endif
    }
    unsigned long long strata_ace_ld_u64(const unsigned char* p) {
#if defined(__HIPCC__)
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
    float strata_ace_inf(void) {
        return strata_ace_u32_as_f32(0x7f800000u);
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
#if defined(__HIPCC__)
        unsigned short v;
        __builtin_memcpy(&v, p, 2);
        return v;
#else
        return (unsigned short)((unsigned short)p[0] | ((unsigned short)p[1] << 8));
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
