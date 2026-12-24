/* src/backends/ace/ace_kernels.c - Strata 推理算子在 AgierCompute (ACE) 上的可移植实现。
 *
 * 每个算子都是普通 ACE_KERNEL，只使用公开原语，面向 CUDA/HIP/OpenCL/Vulkan/CPU 统一编译。
 * 与 Strata 原生内核使用完全一致的权重/激活 ABI（GGUF 量化块、Q8_1 激活、GDN state 布局），
 * 因而可在 Strata 的流与设备指针上零拷贝直接执行，并在同一批数据上做数值与性能 A/B。
 */
#include "ace.h"

/* 设备侧公共 helper：未对齐 32 位读（GGUF Q8_0 块的 qs 在 half d 之后、仅 2 字节对齐）、
 * 与 Strata 原生内核位级一致的快速指数 / warp XOR 归约、sigmoid。
 * 以 ACE_DEVICE_LIB 注入所有内核；GPU 条件分支在注入源码内由后端编译器求值。 */
ACE_DEVICE_LIB(strata_ace_common,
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
ACE_KERNEL(ace_rdna2_f16_to_f32,
    void ace_rdna2_f16_to_f32(const unsigned short* in, float* out, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i < n) out[i] = k_f16_to_f32(in[i]);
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
        output[i] = attn[i] / (1.0f + kexp(-raw));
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

/* broadcast_kernel (native_ple_postops.cu:71)：D=N*H=10240，N=2560 编译几何。 */
ACE_KERNEL(ace_broadcast,
    void ace_broadcast(const float* value, const float* gate, float* gated) {
        const int i = BID_X * BSIZE_X + LID_X;
        if (i < 10240) gated[i] = value[i % 2560] * gate[i / 2560];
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

/* swiglu_il_kernel (prefill/kernels.cu:3958)：FFC=640，SwiGLU 后饱和转 FP16。 */
ACE_KERNEL(ace_swiglu_il,
    void ace_swiglu_il(const float* gu, unsigned short* h16, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n * 640) return;
        const long long r = i / 640;
        const long long k = i % 640;
        const float g = gu[r * 1280 + 2 * k];
        const float u = gu[r * 1280 + 2 * k + 1];
        const float v = (g / (1.0f + strata_ace_exp_fast(-g))) * u;
        h16[i] = (unsigned short)k_f32_to_f16(kmin(kmax(v, -65504.0f), 65504.0f));
    }
)

/* native_swiglu_quantize_q8_1_kernel (native_mmvq.cu:233)：SwiGLU + 32-lane q8_1 量化。 */
ACE_KERNEL(ace_native_swiglu_quantize_q8_1,
    void ace_native_swiglu_quantize_q8_1(const float* gate, const float* up, unsigned char* y, int n_in) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n_in) return;
        const float gi = gate[i];
        const float xi = (gi / (1.0f + strata_ace_exp_fast(-gi))) * up[i];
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

ace_kernel_t strata_ace_get_gdn_step_norm_multi(void) { return _ace_get_ace_gdn_step_norm_multi(); }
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
ace_kernel_t strata_ace_get_native_swiglu_quantize_q8_1(void) { return _ace_get_ace_native_swiglu_quantize_q8_1(); }
