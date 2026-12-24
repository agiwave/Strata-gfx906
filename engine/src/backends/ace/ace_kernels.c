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
    float strata_ace_shfl_xor(float v, int m) {
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
        return __shfl_xor(v, m);
#elif defined(__CUDACC__)
        return __shfl_xor_sync(0xffffffffu, v, m);
#else
        return k_shuffle_xor(v, m);
#endif
    }
    float strata_ace_sigmoid(float x) {
        return 1.0f / (1.0f + strata_ace_exp_fast(-x));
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

ace_kernel_t strata_ace_get_gdn_step_norm_multi(void) { return _ace_get_ace_gdn_step_norm_multi(); }
ace_kernel_t strata_ace_get_mmvq_q8_0_q8_1(void) { return _ace_get_ace_mmvq_q8_0_q8_1(); }
