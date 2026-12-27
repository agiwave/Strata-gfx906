/* src/backends/ace/ace_kernels_gemm.c - ACE 预填充 GEMM 内核（唯一版本，CPU/CUDA/HIP/Vulkan 后端共用）
 *
 * Y[nt, N] (fp32, 行步长 ldy) = X[nt, K] . W[N, K]^nt + beta * Y[nt, N]
 * X / W 为 16 位镜像（flags bit0: X 为 FP16，否则 BF16；bit1: W 为 FP16，否则 BF16）。
 *
 * 两个内核共用 64x64 分块和 (16,16,1) 线程块，每线程 4x4 输出：
 *  - ace_prefill_gemm: float 共享 tile（行距 17 去 bank 冲突）+ 标量 k_fma 通用路径，
 *    支持任意 K 尾块与 BF16/FP16 权重/激活组合；每个输出按 K 顺序标量 fma，位级不变。
 *  - ace_prefill_gemm_f16: 双 FP16 特化路径，直接把 16B 全局载入的打包 half2 写入
 *    共享内存（行距 9），用 k_f16x2_dot 做打包 f16 点积累加；共享占用仅 4.6 KB，
 *    且省去逐元素解包/广播写回，K 需为 16 的倍数（宿主按条件选择）。
 */
#include "ace.h"

ACE_KERNEL(ace_prefill_gemm,
    void ace_prefill_gemm(const unsigned short* x, const unsigned short* w, float* y,
                          long long ldx, long long ldy, long long nt, long long N, long long K,
                          float beta, int flags) {
        const int tx = LID_X;
        const int ty = LID_Y;
        const int lid = ty * 16 + tx;
        const long long bn = (long long)BID_X * 64;
        const long long bt = (long long)BID_Y * 64;
        const int x_f16 = flags & 1;
        const int w_f16 = (flags >> 1) & 1;
        ACE_SHARED(float, sa, 64 * 17);
        ACE_SHARED(float, sb, 64 * 17);
        float acc00 = 0.0f;
        float acc01 = 0.0f;
        float acc02 = 0.0f;
        float acc03 = 0.0f;
        float acc10 = 0.0f;
        float acc11 = 0.0f;
        float acc12 = 0.0f;
        float acc13 = 0.0f;
        float acc20 = 0.0f;
        float acc21 = 0.0f;
        float acc22 = 0.0f;
        float acc23 = 0.0f;
        float acc30 = 0.0f;
        float acc31 = 0.0f;
        float acc32 = 0.0f;
        float acc33 = 0.0f;
        const int is_w = lid >= 128 ? 1 : 0;
        const int li = lid & 127;
        const int row_off = li >> 1;
        const int col_off = (li & 1) * 8;
        const long long grow = (is_w ? bn : bt) + row_off;
        const long long glim = is_w ? N : nt;
        const long long ldx_use = is_w ? K : ldx;
        const unsigned short* src = is_w ? w : x;
        const int sbase = row_off * 17 + col_off;
        for (long long k0 = 0; k0 < K; k0 += 16) {
            float f0 = 0.0f;
            float f1 = 0.0f;
            float f2 = 0.0f;
            float f3 = 0.0f;
            float f4 = 0.0f;
            float f5 = 0.0f;
            float f6 = 0.0f;
            float f7 = 0.0f;
            if (grow < glim && src != 0) {
                const unsigned short* p = src + grow * ldx_use + k0 + col_off;
                if (k0 + 16 <= K) {
                    unsigned int v0;
                    unsigned int v1;
                    unsigned int v2;
                    unsigned int v3;
                    if ((((unsigned long long)p) & 3ULL) == 0ULL) {
                        k_vload4u(p, 0, v0, v1, v2, v3);
                    } else {
                        v0 = (unsigned int)p[0] | ((unsigned int)p[1] << 16);
                        v1 = (unsigned int)p[2] | ((unsigned int)p[3] << 16);
                        v2 = (unsigned int)p[4] | ((unsigned int)p[5] << 16);
                        v3 = (unsigned int)p[6] | ((unsigned int)p[7] << 16);
                    }
                    if (is_w ? w_f16 : x_f16) {
                        k_f16x2_to_f32(v0, f0, f1);
                        k_f16x2_to_f32(v1, f2, f3);
                        k_f16x2_to_f32(v2, f4, f5);
                        k_f16x2_to_f32(v3, f6, f7);
                    } else {
                        k_bf16x2_to_f32(v0, f0, f1);
                        k_bf16x2_to_f32(v1, f2, f3);
                        k_bf16x2_to_f32(v2, f4, f5);
                        k_bf16x2_to_f32(v3, f6, f7);
                    }
                } else if (is_w ? w_f16 : x_f16) {
                    if (k0 + col_off + 0 < K) f0 = k_f16_to_f32(p[0]);
                    if (k0 + col_off + 1 < K) f1 = k_f16_to_f32(p[1]);
                    if (k0 + col_off + 2 < K) f2 = k_f16_to_f32(p[2]);
                    if (k0 + col_off + 3 < K) f3 = k_f16_to_f32(p[3]);
                    if (k0 + col_off + 4 < K) f4 = k_f16_to_f32(p[4]);
                    if (k0 + col_off + 5 < K) f5 = k_f16_to_f32(p[5]);
                    if (k0 + col_off + 6 < K) f6 = k_f16_to_f32(p[6]);
                    if (k0 + col_off + 7 < K) f7 = k_f16_to_f32(p[7]);
                } else {
                    if (k0 + col_off + 0 < K) f0 = k_bf16_to_f32(p[0]);
                    if (k0 + col_off + 1 < K) f1 = k_bf16_to_f32(p[1]);
                    if (k0 + col_off + 2 < K) f2 = k_bf16_to_f32(p[2]);
                    if (k0 + col_off + 3 < K) f3 = k_bf16_to_f32(p[3]);
                    if (k0 + col_off + 4 < K) f4 = k_bf16_to_f32(p[4]);
                    if (k0 + col_off + 5 < K) f5 = k_bf16_to_f32(p[5]);
                    if (k0 + col_off + 6 < K) f6 = k_bf16_to_f32(p[6]);
                    if (k0 + col_off + 7 < K) f7 = k_bf16_to_f32(p[7]);
                }
            }
            if (is_w) {
                sb[sbase + 0] = f0;
                sb[sbase + 1] = f1;
                sb[sbase + 2] = f2;
                sb[sbase + 3] = f3;
                sb[sbase + 4] = f4;
                sb[sbase + 5] = f5;
                sb[sbase + 6] = f6;
                sb[sbase + 7] = f7;
            } else {
                sa[sbase + 0] = f0;
                sa[sbase + 1] = f1;
                sa[sbase + 2] = f2;
                sa[sbase + 3] = f3;
                sa[sbase + 4] = f4;
                sa[sbase + 5] = f5;
                sa[sbase + 6] = f6;
                sa[sbase + 7] = f7;
            }
            BARRIER();
            for (int kk = 0; kk < 16; ++kk) {
                const float a0 = sa[ty * 17 + kk];
                const float a1 = sa[(ty + 16) * 17 + kk];
                const float a2 = sa[(ty + 32) * 17 + kk];
                const float a3 = sa[(ty + 48) * 17 + kk];
                const float b0 = sb[tx * 17 + kk];
                const float b1 = sb[(tx + 16) * 17 + kk];
                const float b2 = sb[(tx + 32) * 17 + kk];
                const float b3 = sb[(tx + 48) * 17 + kk];
                acc00 = k_fma(a0, b0, acc00);
                acc01 = k_fma(a0, b1, acc01);
                acc02 = k_fma(a0, b2, acc02);
                acc03 = k_fma(a0, b3, acc03);
                acc10 = k_fma(a1, b0, acc10);
                acc11 = k_fma(a1, b1, acc11);
                acc12 = k_fma(a1, b2, acc12);
                acc13 = k_fma(a1, b3, acc13);
                acc20 = k_fma(a2, b0, acc20);
                acc21 = k_fma(a2, b1, acc21);
                acc22 = k_fma(a2, b2, acc22);
                acc23 = k_fma(a2, b3, acc23);
                acc30 = k_fma(a3, b0, acc30);
                acc31 = k_fma(a3, b1, acc31);
                acc32 = k_fma(a3, b2, acc32);
                acc33 = k_fma(a3, b3, acc33);
            }
            BARRIER();
        }
        const long long n0 = bn + tx;
        const long long n1 = bn + tx + 16;
        const long long n2 = bn + tx + 32;
        const long long n3 = bn + tx + 48;
        const long long t0 = bt + ty;
        const long long t1 = bt + ty + 16;
        const long long t2 = bt + ty + 32;
        const long long t3 = bt + ty + 48;
        if (t0 < nt) {
            if (n0 < N) { float* o = y + t0 * ldy + n0; *o = beta == 0.0f ? acc00 : k_fma(beta, *o, acc00); }
            if (n1 < N) { float* o = y + t0 * ldy + n1; *o = beta == 0.0f ? acc01 : k_fma(beta, *o, acc01); }
            if (n2 < N) { float* o = y + t0 * ldy + n2; *o = beta == 0.0f ? acc02 : k_fma(beta, *o, acc02); }
            if (n3 < N) { float* o = y + t0 * ldy + n3; *o = beta == 0.0f ? acc03 : k_fma(beta, *o, acc03); }
        }
        if (t1 < nt) {
            if (n0 < N) { float* o = y + t1 * ldy + n0; *o = beta == 0.0f ? acc10 : k_fma(beta, *o, acc10); }
            if (n1 < N) { float* o = y + t1 * ldy + n1; *o = beta == 0.0f ? acc11 : k_fma(beta, *o, acc11); }
            if (n2 < N) { float* o = y + t1 * ldy + n2; *o = beta == 0.0f ? acc12 : k_fma(beta, *o, acc12); }
            if (n3 < N) { float* o = y + t1 * ldy + n3; *o = beta == 0.0f ? acc13 : k_fma(beta, *o, acc13); }
        }
        if (t2 < nt) {
            if (n0 < N) { float* o = y + t2 * ldy + n0; *o = beta == 0.0f ? acc20 : k_fma(beta, *o, acc20); }
            if (n1 < N) { float* o = y + t2 * ldy + n1; *o = beta == 0.0f ? acc21 : k_fma(beta, *o, acc21); }
            if (n2 < N) { float* o = y + t2 * ldy + n2; *o = beta == 0.0f ? acc22 : k_fma(beta, *o, acc22); }
            if (n3 < N) { float* o = y + t2 * ldy + n3; *o = beta == 0.0f ? acc23 : k_fma(beta, *o, acc23); }
        }
        if (t3 < nt) {
            if (n0 < N) { float* o = y + t3 * ldy + n0; *o = beta == 0.0f ? acc30 : k_fma(beta, *o, acc30); }
            if (n1 < N) { float* o = y + t3 * ldy + n1; *o = beta == 0.0f ? acc31 : k_fma(beta, *o, acc31); }
            if (n2 < N) { float* o = y + t3 * ldy + n2; *o = beta == 0.0f ? acc32 : k_fma(beta, *o, acc32); }
            if (n3 < N) { float* o = y + t3 * ldy + n3; *o = beta == 0.0f ? acc33 : k_fma(beta, *o, acc33); }
        }
    }
)

ACE_KERNEL(ace_prefill_gemm_f16,
    void ace_prefill_gemm_f16(const unsigned short* x, const unsigned short* w, float* y,
                              long long ldx, long long ldy, long long nt, long long N, long long K,
                              float beta, int flags) {
        const int tx = LID_X;
        const int ty = LID_Y;
        const int lid = ty * 16 + tx;
        const long long bn = (long long)BID_X * 64;
        const long long bt = (long long)BID_Y * 64;
        ACE_SHARED(unsigned int, sha, 64 * 9);
        ACE_SHARED(unsigned int, shb, 64 * 9);
        float acc00 = 0.0f;
        float acc01 = 0.0f;
        float acc02 = 0.0f;
        float acc03 = 0.0f;
        float acc10 = 0.0f;
        float acc11 = 0.0f;
        float acc12 = 0.0f;
        float acc13 = 0.0f;
        float acc20 = 0.0f;
        float acc21 = 0.0f;
        float acc22 = 0.0f;
        float acc23 = 0.0f;
        float acc30 = 0.0f;
        float acc31 = 0.0f;
        float acc32 = 0.0f;
        float acc33 = 0.0f;
        const int is_w = lid >= 128 ? 1 : 0;
        const int li = lid & 127;
        const int row_off = li >> 1;
        const int col_off = (li & 1) * 8;
        const long long grow = (is_w ? bn : bt) + row_off;
        const long long glim = is_w ? N : nt;
        const long long ldx_use = is_w ? K : ldx;
        const unsigned short* src = is_w ? w : x;
        const int sbase4 = row_off * 9 + (li & 1) * 4;
        for (long long k0 = 0; k0 < K; k0 += 16) {
            unsigned int v0 = 0;
            unsigned int v1 = 0;
            unsigned int v2 = 0;
            unsigned int v3 = 0;
            if (grow < glim && src != 0) {
                const unsigned short* p = src + grow * ldx_use + k0 + col_off;
                if ((((unsigned long long)p) & 3ULL) == 0ULL) {
                    k_vload4u(p, 0, v0, v1, v2, v3);
                } else {
                    v0 = (unsigned int)p[0] | ((unsigned int)p[1] << 16);
                    v1 = (unsigned int)p[2] | ((unsigned int)p[3] << 16);
                    v2 = (unsigned int)p[4] | ((unsigned int)p[5] << 16);
                    v3 = (unsigned int)p[6] | ((unsigned int)p[7] << 16);
                }
            }
            if (is_w) {
                shb[sbase4 + 0] = v0;
                shb[sbase4 + 1] = v1;
                shb[sbase4 + 2] = v2;
                shb[sbase4 + 3] = v3;
            } else {
                sha[sbase4 + 0] = v0;
                sha[sbase4 + 1] = v1;
                sha[sbase4 + 2] = v2;
                sha[sbase4 + 3] = v3;
            }
            BARRIER();
            for (int pp = 0; pp < 8; ++pp) {
                const unsigned int a0 = sha[ty * 9 + pp];
                const unsigned int a1 = sha[(ty + 16) * 9 + pp];
                const unsigned int a2 = sha[(ty + 32) * 9 + pp];
                const unsigned int a3 = sha[(ty + 48) * 9 + pp];
                const unsigned int b0 = shb[tx * 9 + pp];
                const unsigned int b1 = shb[(tx + 16) * 9 + pp];
                const unsigned int b2 = shb[(tx + 32) * 9 + pp];
                const unsigned int b3 = shb[(tx + 48) * 9 + pp];
                acc00 = k_f16x2_dot(a0, b0, acc00);
                acc01 = k_f16x2_dot(a0, b1, acc01);
                acc02 = k_f16x2_dot(a0, b2, acc02);
                acc03 = k_f16x2_dot(a0, b3, acc03);
                acc10 = k_f16x2_dot(a1, b0, acc10);
                acc11 = k_f16x2_dot(a1, b1, acc11);
                acc12 = k_f16x2_dot(a1, b2, acc12);
                acc13 = k_f16x2_dot(a1, b3, acc13);
                acc20 = k_f16x2_dot(a2, b0, acc20);
                acc21 = k_f16x2_dot(a2, b1, acc21);
                acc22 = k_f16x2_dot(a2, b2, acc22);
                acc23 = k_f16x2_dot(a2, b3, acc23);
                acc30 = k_f16x2_dot(a3, b0, acc30);
                acc31 = k_f16x2_dot(a3, b1, acc31);
                acc32 = k_f16x2_dot(a3, b2, acc32);
                acc33 = k_f16x2_dot(a3, b3, acc33);
            }
            BARRIER();
        }
        const long long n0 = bn + tx;
        const long long n1 = bn + tx + 16;
        const long long n2 = bn + tx + 32;
        const long long n3 = bn + tx + 48;
        const long long t0 = bt + ty;
        const long long t1 = bt + ty + 16;
        const long long t2 = bt + ty + 32;
        const long long t3 = bt + ty + 48;
        if (t0 < nt) {
            if (n0 < N) { float* o = y + t0 * ldy + n0; *o = beta == 0.0f ? acc00 : k_fma(beta, *o, acc00); }
            if (n1 < N) { float* o = y + t0 * ldy + n1; *o = beta == 0.0f ? acc01 : k_fma(beta, *o, acc01); }
            if (n2 < N) { float* o = y + t0 * ldy + n2; *o = beta == 0.0f ? acc02 : k_fma(beta, *o, acc02); }
            if (n3 < N) { float* o = y + t0 * ldy + n3; *o = beta == 0.0f ? acc03 : k_fma(beta, *o, acc03); }
        }
        if (t1 < nt) {
            if (n0 < N) { float* o = y + t1 * ldy + n0; *o = beta == 0.0f ? acc10 : k_fma(beta, *o, acc10); }
            if (n1 < N) { float* o = y + t1 * ldy + n1; *o = beta == 0.0f ? acc11 : k_fma(beta, *o, acc11); }
            if (n2 < N) { float* o = y + t1 * ldy + n2; *o = beta == 0.0f ? acc12 : k_fma(beta, *o, acc12); }
            if (n3 < N) { float* o = y + t1 * ldy + n3; *o = beta == 0.0f ? acc13 : k_fma(beta, *o, acc13); }
        }
        if (t2 < nt) {
            if (n0 < N) { float* o = y + t2 * ldy + n0; *o = beta == 0.0f ? acc20 : k_fma(beta, *o, acc20); }
            if (n1 < N) { float* o = y + t2 * ldy + n1; *o = beta == 0.0f ? acc21 : k_fma(beta, *o, acc21); }
            if (n2 < N) { float* o = y + t2 * ldy + n2; *o = beta == 0.0f ? acc22 : k_fma(beta, *o, acc22); }
            if (n3 < N) { float* o = y + t2 * ldy + n3; *o = beta == 0.0f ? acc23 : k_fma(beta, *o, acc23); }
        }
        if (t3 < nt) {
            if (n0 < N) { float* o = y + t3 * ldy + n0; *o = beta == 0.0f ? acc30 : k_fma(beta, *o, acc30); }
            if (n1 < N) { float* o = y + t3 * ldy + n1; *o = beta == 0.0f ? acc31 : k_fma(beta, *o, acc31); }
            if (n2 < N) { float* o = y + t3 * ldy + n2; *o = beta == 0.0f ? acc32 : k_fma(beta, *o, acc32); }
            if (n3 < N) { float* o = y + t3 * ldy + n3; *o = beta == 0.0f ? acc33 : k_fma(beta, *o, acc33); }
        }
    }
)

/* BF16 -> FP16 转换：每个线程处理一个元素，FP16 图像供 ace_prefill_gemm_f16 使用。 */
ACE_KERNEL(ace_bf16_to_f16,
    void ace_bf16_to_f16(const unsigned short* in, unsigned short* out, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n) return;
        out[i] = k_f32_to_f16(k_bf16_to_f32(in[i]));
    }
)

ace_kernel_t strata_ace_get_ace_prefill_gemm(void) { return _ace_get_ace_prefill_gemm(); }
ace_kernel_t strata_ace_get_ace_prefill_gemm_f16(void) { return _ace_get_ace_prefill_gemm_f16(); }
ace_kernel_t strata_ace_get_ace_bf16_to_f16(void) { return _ace_get_ace_bf16_to_f16(); }
