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
        (void) flags;
        const int tx = LID_X;
        const int ty = LID_Y;
        const int lid = ty * 16 + tx;
        const long long bn = (long long)BID_X * 64;
        const long long bt = (long long)BID_Y * 128;
        const int LD = 36;
        ACE_SHARED(unsigned int, sha, 128 * 36);
        ACE_SHARED(unsigned int, shb, 64 * 36);
        const int warp = lid >> 5;
        const int lane = lid & 31;
        const int wm = warp >> 1;
        const int wn = warp & 1;
        float d0[16];
        float d1[16];
        for (int q = 0; q < 16; ++q) { d0[q] = 0.0f; d1[q] = 0.0f; }
        const int arow = lid >> 1;
        const int asub = (lid & 1) * 16;
        const long long grow_a = bt + arow;
        const int sbase_a = arow * LD + asub;
        const int brow = lid >> 2;
        const int bsub = (lid & 3) * 8;
        const long long grow_b = bn + brow;
        const int sbase_b = brow * LD + bsub;
        for (long long k0 = 0; k0 < K; k0 += 64) {
            if (k0 + 64 <= K) {
                unsigned int va0 = 0; unsigned int va1 = 0; unsigned int va2 = 0; unsigned int va3 = 0;
                unsigned int va4 = 0; unsigned int va5 = 0; unsigned int va6 = 0; unsigned int va7 = 0;
                unsigned int va8 = 0; unsigned int va9 = 0; unsigned int va10 = 0; unsigned int va11 = 0;
                unsigned int va12 = 0; unsigned int va13 = 0; unsigned int va14 = 0; unsigned int va15 = 0;
                if (grow_a < nt && x != 0) {
                    const unsigned short* p = x + grow_a * ldx + k0 + (lid & 1) * 32;
                    if ((((unsigned long long)p) & 15ULL) == 0ULL) {
                        const unsigned int* p4 = (const unsigned int*) p;
                        k_vload4u_a(p4, 0, va0, va1, va2, va3);
                        k_vload4u_a(p4, 1, va4, va5, va6, va7);
                        k_vload4u_a(p4, 2, va8, va9, va10, va11);
                        k_vload4u_a(p4, 3, va12, va13, va14, va15);
                    } else {
                        for (int j = 0; j < 16; ++j) {
                            const unsigned int z = (unsigned int) p[j * 2] | ((unsigned int) p[j * 2 + 1] << 16);
                            if (j == 0) va0 = z;
                            if (j == 1) va1 = z;
                            if (j == 2) va2 = z;
                            if (j == 3) va3 = z;
                            if (j == 4) va4 = z;
                            if (j == 5) va5 = z;
                            if (j == 6) va6 = z;
                            if (j == 7) va7 = z;
                            if (j == 8) va8 = z;
                            if (j == 9) va9 = z;
                            if (j == 10) va10 = z;
                            if (j == 11) va11 = z;
                            if (j == 12) va12 = z;
                            if (j == 13) va13 = z;
                            if (j == 14) va14 = z;
                            if (j == 15) va15 = z;
                        }
                    }
                }
                unsigned int* da = sha + sbase_a;
                k_vstore4u_a(da, 0, va0, va1, va2, va3);
                k_vstore4u_a(da, 1, va4, va5, va6, va7);
                k_vstore4u_a(da, 2, va8, va9, va10, va11);
                k_vstore4u_a(da, 3, va12, va13, va14, va15);
                unsigned int vb0 = 0; unsigned int vb1 = 0; unsigned int vb2 = 0; unsigned int vb3 = 0;
                unsigned int vb4 = 0; unsigned int vb5 = 0; unsigned int vb6 = 0; unsigned int vb7 = 0;
                if (grow_b < N && w != 0) {
                    const unsigned short* p = w + grow_b * K + k0 + (lid & 3) * 16;
                    if ((((unsigned long long)p) & 15ULL) == 0ULL) {
                        const unsigned int* p4 = (const unsigned int*) p;
                        k_vload4u_a(p4, 0, vb0, vb1, vb2, vb3);
                        k_vload4u_a(p4, 1, vb4, vb5, vb6, vb7);
                    } else {
                        for (int j = 0; j < 8; ++j) {
                            const unsigned int z = (unsigned int) p[j * 2] | ((unsigned int) p[j * 2 + 1] << 16);
                            if (j == 0) vb0 = z;
                            if (j == 1) vb1 = z;
                            if (j == 2) vb2 = z;
                            if (j == 3) vb3 = z;
                            if (j == 4) vb4 = z;
                            if (j == 5) vb5 = z;
                            if (j == 6) vb6 = z;
                            if (j == 7) vb7 = z;
                        }
                    }
                }
                unsigned int* db = shb + sbase_b;
                k_vstore4u_a(db, 0, vb0, vb1, vb2, vb3);
                k_vstore4u_a(db, 1, vb4, vb5, vb6, vb7);
            } else {
                for (int j = 0; j < 16; ++j) {
                    unsigned int z = 0;
                    const long long col = k0 + (lid & 1) * 32 + (long long) j * 2;
                    if (grow_a < nt && x != 0) {
                        const unsigned short* p = x + grow_a * ldx + col;
                        if (col + 1 < K) z = (unsigned int) p[0] | ((unsigned int) p[1] << 16);
                        else if (col < K) z = (unsigned int) p[0];
                    }
                    sha[sbase_a + j] = z;
                }
                for (int j = 0; j < 8; ++j) {
                    unsigned int z = 0;
                    const long long col = k0 + (lid & 3) * 16 + (long long) j * 2;
                    if (grow_b < N && w != 0) {
                        const unsigned short* p = w + grow_b * K + col;
                        if (col + 1 < K) z = (unsigned int) p[0] | ((unsigned int) p[1] << 16);
                        else if (col < K) z = (unsigned int) p[0];
                    }
                    shb[sbase_b + j] = z;
                }
            }
            BARRIER();
            for (int kk = 0; kk < 4; ++kk) {
                const unsigned int* bp = &shb[wn * 32 * LD + kk * 8];
                k_mma_f16_16x32x16(d0, &sha[(wm * 32) * LD + kk * 8], LD, bp, LD);
                k_mma_f16_16x32x16(d1, &sha[(wm * 32 + 16) * LD + kk * 8], LD, bp, LD);
            }
            BARRIER();
        }
        const long long r00 = bt + wm * 32 + (lane >> 2);
        const long long r01 = r00 + 8;
        const long long r10 = r00 + 16;
        const long long r11 = r00 + 24;
        const long long cbase = bn + wn * 32 + (lane & 3) * 2;
        for (int j = 0; j < 4; ++j) {
            const long long c0 = cbase + j * 8;
            const long long c1 = c0 + 1;
            const float a00 = d0[j * 4 + 0];
            const float a01 = d0[j * 4 + 1];
            const float a10 = d0[j * 4 + 2];
            const float a11 = d0[j * 4 + 3];
            if (r00 < nt) {
                if (c0 < N) { float* o = y + r00 * ldy + c0; *o = beta == 0.0f ? a00 : k_fma(beta, *o, a00); }
                if (c1 < N) { float* o = y + r00 * ldy + c1; *o = beta == 0.0f ? a01 : k_fma(beta, *o, a01); }
            }
            if (r01 < nt) {
                if (c0 < N) { float* o = y + r01 * ldy + c0; *o = beta == 0.0f ? a10 : k_fma(beta, *o, a10); }
                if (c1 < N) { float* o = y + r01 * ldy + c1; *o = beta == 0.0f ? a11 : k_fma(beta, *o, a11); }
            }
            const float b00 = d1[j * 4 + 0];
            const float b01 = d1[j * 4 + 1];
            const float b10 = d1[j * 4 + 2];
            const float b11 = d1[j * 4 + 3];
            if (r10 < nt) {
                if (c0 < N) { float* o = y + r10 * ldy + c0; *o = beta == 0.0f ? b00 : k_fma(beta, *o, b00); }
                if (c1 < N) { float* o = y + r10 * ldy + c1; *o = beta == 0.0f ? b01 : k_fma(beta, *o, b01); }
            }
            if (r11 < nt) {
                if (c0 < N) { float* o = y + r11 * ldy + c0; *o = beta == 0.0f ? b10 : k_fma(beta, *o, b10); }
                if (c1 < N) { float* o = y + r11 * ldy + c1; *o = beta == 0.0f ? b11 : k_fma(beta, *o, b11); }
            }
        }
    }
)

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
