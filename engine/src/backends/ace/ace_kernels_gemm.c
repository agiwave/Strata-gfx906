/* src/backends/ace/ace_kernels_gemm.c - ACE 预填充 GEMM 内核（唯一版本，CPU/CUDA/HIP/Vulkan 后端共用）
 *
 * Y[nt, N] (fp32, 行步长 ldy) = X[nt, K] . W[N, K]^nt + beta * Y[nt, N]
 * X / W 为 16 位镜像（flags bit0: X 为 FP16，否则 BF16；bit1: W 为 FP16，否则 BF16）。
 * 分块 32x32，blockDim = (16, 16, 1)，共享内存缓存 32x16 的 X/W tile，K 每次前进 16。
 */
#include "ace.h"

ACE_KERNEL(ace_prefill_gemm,
    void ace_prefill_gemm(const unsigned short* x, const unsigned short* w, float* y,
                          long long ldx, long long ldy, long long nt, long long N, long long K,
                          float beta, int flags) {
        const int tx = LID_X;
        const int ty = LID_Y;
        const long long bn = (long long)BID_X * 32;
        const long long bt = (long long)BID_Y * 32;
        const int x_f16 = flags & 1;
        const int w_f16 = (flags >> 1) & 1;
        ACE_SHARED(float, sa, 32 * 16);
        ACE_SHARED(float, sb, 32 * 16);
        float acc00 = 0.0f;
        float acc01 = 0.0f;
        float acc10 = 0.0f;
        float acc11 = 0.0f;
        for (long long k0 = 0; k0 < K; k0 += 16) {
            /* 每个线程加载 A 与 B 各两个元素，覆盖 32x16 tile */
            for (int pass = 0; pass < 2; ++pass) {
                const int r = ty + pass * 16;
                const long long tr = bt + r;
                const int kk = tx;
                float av = 0.0f;
                if (tr < nt && (k0 + kk) < K && x != 0) {
                    const unsigned short h = x[tr * ldx + k0 + kk];
                    av = x_f16 ? k_f16_to_f32(h) : k_bf16_to_f32(h);
                }
                sa[r * 16 + kk] = av;
                const long long nr = bn + r;
                float bv = 0.0f;
                if (nr < N && (k0 + kk) < K && w != 0) {
                    const unsigned short h = w[nr * K + k0 + kk];
                    bv = w_f16 ? k_f16_to_f32(h) : k_bf16_to_f32(h);
                }
                sb[r * 16 + kk] = bv;
            }
            BARRIER();
            for (int kk = 0; kk < 16; ++kk) {
                const float a0 = sa[ty * 16 + kk];
                const float a1 = sa[(ty + 16) * 16 + kk];
                const float b0 = sb[tx * 16 + kk];
                const float b1 = sb[(tx + 16) * 16 + kk];
                acc00 = k_fma(a0, b0, acc00);
                acc01 = k_fma(a0, b1, acc01);
                acc10 = k_fma(a1, b0, acc10);
                acc11 = k_fma(a1, b1, acc11);
            }
            BARRIER();
        }
        const long long n0 = bn + tx;
        const long long n1 = bn + tx + 16;
        const long long t0 = bt + ty;
        const long long t1 = bt + ty + 16;
        if (t0 < nt) {
            if (n0 < N) {
                float* o = y + t0 * ldy + n0;
                *o = beta == 0.0f ? acc00 : k_fma(beta, *o, acc00);
            }
            if (n1 < N) {
                float* o = y + t0 * ldy + n1;
                *o = beta == 0.0f ? acc01 : k_fma(beta, *o, acc01);
            }
        }
        if (t1 < nt) {
            if (n0 < N) {
                float* o = y + t1 * ldy + n0;
                *o = beta == 0.0f ? acc10 : k_fma(beta, *o, acc10);
            }
            if (n1 < N) {
                float* o = y + t1 * ldy + n1;
                *o = beta == 0.0f ? acc11 : k_fma(beta, *o, acc11);
            }
        }
    }
)

ace_kernel_t strata_ace_get_ace_prefill_gemm(void) { return _ace_get_ace_prefill_gemm(); }
