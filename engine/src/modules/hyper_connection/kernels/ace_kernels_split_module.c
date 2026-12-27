/* 由混合 ACE_KERNEL 编译单元按模块拆分：模块私有 ACE 内核与 getter。 */
#include "ace.h"
#include <math.h>
extern "C" int strata_ace_prefill_f16_active(void);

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
        ACE_SHARED(float, part, 8);
        ACE_SHARED(float, s_rs_buf, 1);
        float* xn = m.xn + (size_t)tok * D;
        const float* Rp = m.R[tok];
        const float* Wp = m.w_norm[tok];
        const float* Bp = m.bo_prev[tok];
        float* Rsp = m.rs[tok];
        const int apply = m.apply[tok];
        const float gw = apply ? 2.0f * strata_ace_sigmoid(m.inj_prev[tok][c] / (float)HC) : 0.0f;
        const int KS = 3;
        int k0 = (c * N - 4 * t + 256 * 4 - 1) / (256 * 4);
        if (k0 < 0) k0 = 0;
        const int bo_off = (c * N) / 4;
        float rr[3][4];
        float gg[3][4];
        int ok[3];
        ACE_LOOP_UNROLL
        for (int j = 0; j < KS; ++j) {
            const int i = t * 4 + (k0 + j) * 256 * 4;
            ok[j] = i < (c + 1) * N;
            if (ok[j]) {
                const int i4 = t + (k0 + j) * 256;
                k_vload4f_a(Rp, i4, rr[j][0], rr[j][1], rr[j][2], rr[j][3]);
                k_vload4f_a(Wp, i4, gg[j][0], gg[j][1], gg[j][2], gg[j][3]);
                if (apply) {
                    float b0;
                    float b1;
                    float b2;
                    float b3;
                    k_vload4f_a(Bp, i4 - bo_off, b0, b1, b2, b3);
                    rr[j][0] = k_fma(b0, gw, rr[j][0]);
                    rr[j][1] = k_fma(b1, gw, rr[j][1]);
                    rr[j][2] = k_fma(b2, gw, rr[j][2]);
                    rr[j][3] = k_fma(b3, gw, rr[j][3]);
                }
            }
        }
        float ss = 0.0f;
        ACE_LOOP_UNROLL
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
            Rsp[c] = s_rs_buf[0];
        }
        BARRIER();
        const float rs = s_rs_buf[0];
        ACE_LOOP_UNROLL
        for (int j = 0; j < KS; ++j) {
            if (ok[j]) {
                k_vstore4f_a(xn, t + (k0 + j) * 256,
                             rr[j][0] * rs, rr[j][1] * rs, rr[j][2] * rs, rr[j][3] * rs);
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
                const float* p = m.part + (size_t)k * GS_ROWS + r;
                if (GS_S == 4) {
                    ACE_LOOP_UNROLL
                    for (int sl = 0; sl < 4; ++sl) s += p[(size_t)sl * (8 * GS_ROWS)];
                } else if (GS_S == 5) {
                    ACE_LOOP_UNROLL
                    for (int sl = 0; sl < 5; ++sl) s += p[(size_t)sl * (8 * GS_ROWS)];
                } else {
                    for (int sl = 0; sl < GS_S; ++sl) s += p[(size_t)sl * (8 * GS_ROWS)];
                }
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
                const float* p = m.part + (size_t)k * GS_ROWS + LR + r;
                if (GS_S == 4) {
                    ACE_LOOP_UNROLL
                    for (int sl = 0; sl < 4; ++sl) s += p[(size_t)sl * (8 * GS_ROWS)];
                } else if (GS_S == 5) {
                    ACE_LOOP_UNROLL
                    for (int sl = 0; sl < 5; ++sl) s += p[(size_t)sl * (8 * GS_ROWS)];
                } else {
                    for (int sl = 0; sl < GS_S; ++sl) s += p[(size_t)sl * (8 * GS_ROWS)];
                }
                m.inject_out[k][r] = s;
            }
        }
        BARRIER();
        ACE_LOOP_UNROLL
        for (int p = 0; p < 2; ++p) {
            const int r = grp + 32 * p;
            const int c = r / 16;
            const int dd = r - c * 16;
            const int i = c * N + d0 + dd;
            const unsigned int* w4 = (const unsigned int*)(m.w_up + (size_t)i * LR);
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
            unsigned int wv[4][4];
            ACE_LOOP_UNROLL
            for (int q = 0; q < 4; ++q) {
                k_vload4u_a(w4, j + 8 * q, wv[q][0], wv[q][1], wv[q][2], wv[q][3]);
            }
            if (TM == 0) {
                /* LR=256（Qwen4 生产几何）：mm 循环不展开，避免 4 路 dot8 同时
                 * 活跃把 VGPR 推过 84（3 块/CU 阈值，18KB 共享内存下 128 块
                 * 单波完成；k 循环仍展开保留 ILP）。 */
                ACE_LOOP_UNROLL
                for (int k = 0; k < 8; ++k) {
                    if (k >= nt) break;
                    const float* l = slo + k * 512;
                    float pq[4];
                    ACE_LOOP_UNROLL_N(1)
                    for (int mm = 0; mm < 4; ++mm) {
                        pq[mm] = strata_ace_dot8_u4(wv[mm][0], wv[mm][1], wv[mm][2], wv[mm][3],
                                                    l + (j + 8 * mm) * 8);
                    }
                    const float sv = strata_ace_xor8((pq[0] + pq[2]) + (pq[1] + pq[3]));
                    if (j == k) mine = sv;
                }
            } else {
                /* LR=320/384/512：尾块按 mm 顺序在 k 内计算（表达式顺序与原生
                 * 一致），内层不展开以保持寄存器预算。 */
                ACE_LOOP_UNROLL_N(1)
                for (int k = 0; k < 8; ++k) {
                    if (k >= nt) break;
                    const float* l = slo + k * 512;
                    float pq[4];
                    ACE_LOOP_UNROLL_N(1)
                    for (int mm = 0; mm < 4; ++mm) {
                        pq[mm] = strata_ace_dot8_u4(wv[mm][0], wv[mm][1], wv[mm][2], wv[mm][3],
                                                    l + (j + 8 * mm) * 8);
                    }
                    ACE_LOOP_UNROLL_N(1)
                    for (int mm = 0; mm < 4; ++mm) {
                        if (mm < TM) {
                            unsigned int tw[4];
                            k_vload4u_a(w4, 32 + j + 8 * mm, tw[0], tw[1], tw[2], tw[3]);
                            pq[mm] += strata_ace_dot8_u4(tw[0], tw[1], tw[2], tw[3],
                                                         l + (32 + j + 8 * mm) * 8);
                        }
                    }
                    const float sv = strata_ace_xor8((pq[0] + pq[2]) + (pq[1] + pq[3]));
                    if (j == k) mine = sv;
                }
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
            const unsigned int* wrow4 = (const unsigned int*)wrow;
            ACE_LOOP_UNROLL
            for (int q = 0; q < 4; ++q) {
                k_vload4u_a(wrow4, sl * 256 + lane + 64 * q,
                            wv[q][0], wv[q][1], wv[q][2], wv[q][3]);
            }
        }
        if (k_wave_size() >= 64) {
            ACE_SHARED(float, tile, 2048);
            /* 每个 token 的 2048-float 分片由 block 内所有 row-wave 共享，
             * 逐 token 完成归约并直接写回 part，无需跨 token 累加数组。 */
            ACE_LOOP_UNROLL
            for (int k = 0; k < 8; ++k) {
                if (k >= nt) break;
                if (t < 512) {
                    const float* src = m.xn + (size_t)k * D + (size_t)sl * 2048 +
                                       (size_t)t * 4;
                    float v0;
                    float v1;
                    float v2;
                    float v3;
                    k_vload4f_a(src, 0, v0, v1, v2, v3);
                    const int j = t >> 1;
                    const int q = j >> 6;
                    const int lc = j & 63;
                    const int half = t & 1;
                    float* dst = tile + q * 512 + lc + (half * 4) * 64;
                    dst[0] = v0;
                    dst[64] = v1;
                    dst[128] = v2;
                    dst[192] = v3;
                }
                BARRIER();
                if (active) {
                    float acc = 0.0f;
                    ACE_LOOP_UNROLL
                    for (int q = 0; q < 4; ++q) {
                        acc += strata_ace_dot8_t_u4(wv[q][0], wv[q][1], wv[q][2], wv[q][3],
                                                    tile + q * 512 + lane);
                    }
                    float v = acc;
                    for (int off = 32; off > 0; off >>= 1) v += k_shuffle_xor_w(v, off, 64);
                    if (lane == 0) m.part[((size_t)sl * 8 + k) * GS_ROWS + row] = v;
                }
                BARRIER();
            }
            return;
        }
        /* 32-lane wave 后端（CUDA/OpenCL 验证用）：直接读全局激活并按 64-lane
         * XOR 树顺序折叠，结果与 wave64 分支逐位一致。 */
        float acc[8];
        for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
        if (active) {
            ACE_LOOP_UNROLL
            for (int q = 0; q < 4; ++q) {
                ACE_LOOP_UNROLL
                for (int k = 0; k < 8; ++k) {
                    if (k >= nt) continue;
                    const float* x = m.xn + (size_t)k * D + (size_t)sl * 2048 +
                                     (size_t)(lane + 64 * q) * 8;
                    acc[k] += strata_ace_dot8_u4(wv[q][0], wv[q][1], wv[q][2], wv[q][3], x);
                }
            }
        }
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

ACE_KERNEL(ace_gr_down_silu,
    void ace_gr_down_silu(float* lo, int count, float scale) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= (long long)count) return;
        const float x = k_fma(scale, lo[i], 0.0f);
        lo[i] = x / (1.0f + kexp(-x));
    }
)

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

ACE_KERNEL(ace_gr_down_multi,
    void ace_gr_down_multi(strata_ace_gr_t m) {
        const int t = LID;
        const int lane = t & 31;
        const int warp = t >> 5;
        const int nt = m.ntok;
        const int D = m.N * m.HC;
        const int DOWN_BLOCKS = m.LR / 8;
        const int inject_block = BID_X == DOWN_BLOCKS;
        const int row = inject_block ? warp : BID_X * 8 + warp;
        const int active = !(inject_block && (m.w_inject == 0 || warp >= m.HC));
        const unsigned short* wmat = inject_block ? m.w_inject : m.w_down;
        const size_t row0 = (size_t)(active ? row : 0) * (size_t)D;
        ACE_SHARED(float, tile, 8192);   /* [8][1024] = 32 KiB */
        float acc[8];
        for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
        for (int base = 0; base < D; base += 1024) {
            unsigned int wv[4][4];
            if (active) {
                for (int q = 0; q < 4; ++q) {
                    const unsigned int* p4 = (const unsigned int*)wmat +
                        (row0 + (size_t)base + (size_t)(lane + 32 * q) * 8) / 2;
                    wv[q][0] = p4[0]; wv[q][1] = p4[1]; wv[q][2] = p4[2]; wv[q][3] = p4[3];
                }
            }
            BARRIER();
            for (int i = t; i < nt * 1024; i += BSIZE) {
                const int k = i / 1024;
                const int off = i - k * 1024;
                tile[k * 1024 + off] = m.xn[(size_t)k * (size_t)D + (size_t)base + (size_t)off];
            }
            BARRIER();
            if (!active) continue;
            for (int q = 0; q < 4; ++q) {
                const int j = lane + 32 * q;
                for (int k = 0; k < 8; ++k) {
                    if (k >= nt) break;
                    acc[k] += strata_ace_dot8_u4(wv[q][0], wv[q][1], wv[q][2], wv[q][3],
                                                 tile + k * 1024 + j * 8);
                }
            }
        }
        if (!active) return;
        float s[8];
        for (int k = 0; k < 8; ++k)
            s[k] = k < nt ? strata_ace_warp_sum_xor(acc[k]) : 0.0f;   /* 全 32 lane 参与 XOR shuffle */
        for (int k = 0; k < 8; ++k) {
            if (k >= nt || lane != k) continue;
            if (inject_block) m.inject_out[k][row] = s[k];
            else {
                const float x = s[k] / (float)m.HC;
                m.lo[k][row] = x / (1.0f + strata_ace_exp_fast(-x));
            }
        }
    }
)

ACE_KERNEL(ace_gr_down_staged,
    void ace_gr_down_staged(strata_ace_gr_t m) {
        const int t = LID;
        const int lane = t & 31;
        const int warp = t >> 5;
        const int nt = m.exact_t ? m.max_t : m.ntok;
        const int k0 = m.exact_t ? BID_Y * m.max_t : 0;
        const int D = m.N * m.HC;
        const int DOWN_BLOCKS = m.LR / 8;
        const int inject_block = BID_X == DOWN_BLOCKS;
        const int row = inject_block ? warp : BID_X * 8 + warp;
        const int active = !(inject_block && (m.w_inject == 0 || warp >= m.HC));
        const unsigned short* wmat = inject_block ? m.w_inject : m.w_down;
        const size_t row0 = (size_t)(active ? row : 0) * (size_t)D;
        ACE_SHARED(float, tile, 8192);   /* [8][1024] = 32 KiB */
        float acc[8];
        for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
        for (int base = 0; base < D; base += 1024) {
            unsigned int wv[4][4];
            if (active) {
                for (int q = 0; q < 4; ++q) {
                    const unsigned int* p4 = (const unsigned int*)wmat +
                        (row0 + (size_t)base + (size_t)(lane + 32 * q) * 8) / 2;
                    wv[q][0] = p4[0]; wv[q][1] = p4[1]; wv[q][2] = p4[2]; wv[q][3] = p4[3];
                }
            }
            BARRIER();
            for (int i = t; i < nt * 1024; i += BSIZE) {
                const int k = i / 1024;
                const int off = i - k * 1024;
                tile[k * 1024 + off] = m.xn[(size_t)(k0 + k) * (size_t)D + (size_t)base + (size_t)off];
            }
            BARRIER();
            if (!active) continue;
            for (int q = 0; q < 4; ++q) {
                const int j = lane + 32 * q;
                for (int k = 0; k < 8; ++k) {
                    if (k >= nt) break;
                    acc[k] += strata_ace_dot8_u4(wv[q][0], wv[q][1], wv[q][2], wv[q][3],
                                                 tile + k * 1024 + j * 8);
                }
            }
        }
        if (!active) return;
        float s[8];
        for (int k = 0; k < 8; ++k)
            s[k] = k < nt ? strata_ace_warp_sum_xor(acc[k]) : 0.0f;   /* 全 32 lane 参与 XOR shuffle */
        for (int k = 0; k < 8; ++k) {
            if (k >= nt || lane != k) continue;
            if (inject_block) m.inject_out[k0 + k][row] = s[k];
            else {
                const float x = s[k] / (float)m.HC;
                m.lo[k0 + k][row] = x / (1.0f + strata_ace_exp_fast(-x));
            }
        }
    }
)

ACE_KERNEL(ace_gr_down_single,
    void ace_gr_down_single(strata_ace_gr_t m) {
        const int t = LID;
        const int lane = t & 31;
        const int warp = t >> 5;
        const int N = m.N;
        const int HC = m.HC;
        const int D = N * HC;
        const int apply = m.apply[0];
        const float* R = m.R[0];
        const float* bo_prev = m.bo_prev[0];
        const float* inj_prev = m.inj_prev[0];
        const float* w_norm = m.w_norm[0];
        float* lo = m.lo[0];
        float* rs = m.rs[0];
        float* inject_out = m.inject_out[0];
        ACE_SHARED(float, xn, 8192);
        ACE_SHARED(float, part, 32);
        ACE_SHARED(float, s_rs_buf, 4);
        float gw[4];
        for (int c = 0; c < HC; ++c)
            gw[c] = apply ? 2.0f * strata_ace_sigmoid(inj_prev[c] / (float)HC) : 0.0f;
        float ss[4];
        for (int c = 0; c < 4; ++c) ss[c] = 0.0f;
        for (int i = t * 4; i < D; i += BSIZE * 4) {
            const int c = i / N;
            const int d = i - c * N;
            float r0 = R[i];
            float r1 = R[i + 1];
            float r2 = R[i + 2];
            float r3 = R[i + 3];
            if (apply) {
                const float g0 = gw[c];
                r0 = k_fma(bo_prev[d], g0, r0);
                r1 = k_fma(bo_prev[d + 1], g0, r1);
                r2 = k_fma(bo_prev[d + 2], g0, r2);
                r3 = k_fma(bo_prev[d + 3], g0, r3);
            }
            const float sq = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
            for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
            xn[i] = r0 * w_norm[i];
            xn[i + 1] = r1 * w_norm[i + 1];
            xn[i + 2] = r2 * w_norm[i + 2];
            xn[i + 3] = r3 * w_norm[i + 3];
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
            if (BID_X == 0) rs[t] = s_rs_buf[t];
        }
        BARRIER();
        for (int i = t; i < D; i += BSIZE) xn[i] *= s_rs_buf[i / N];
        BARRIER();
        const int DOWN_BLOCKS = m.LR / 8;
        const int inject_block = BID_X == DOWN_BLOCKS;
        const int row = inject_block ? warp : BID_X * 8 + warp;
        if (inject_block && (m.w_inject == 0 || warp >= HC)) return;
        const unsigned short* wmat = inject_block ? m.w_inject : m.w_down;
        float acc = 0.0f;
        for (int j = lane; j < D / 8; j += 32) {
            const unsigned int* pw = (const unsigned int*)(wmat + (size_t)row * D + (size_t)j * 8);
            acc += strata_ace_dot8_u4(pw[0], pw[1], pw[2], pw[3], xn + j * 8);
        }
        acc = strata_ace_warp_sum_xor(acc);
        if (lane != 0) return;
        if (inject_block) {
            inject_out[row] = acc;
        } else {
            const float xx = acc / (float)HC;
            lo[row] = xx / (1.0f + strata_ace_exp_fast(-xx));
        }
    }
)

ACE_KERNEL(ace_gr_up_single,
    void ace_gr_up_single(strata_ace_gr_t m) {
        const int t = LID;
        const int lane = t & 31;
        const int warp = t >> 5;
        const int N = m.N;
        const int HC = m.HC;
        const int LR = m.LR;
        const int apply = m.apply[0];
        const float* R = m.R[0];
        float* R_out = m.R_out[0];
        const float* bo_prev = m.bo_prev[0];
        const float* inj_prev = m.inj_prev[0];
        const float* w_norm = m.w_norm[0];
        const float* lo_in = m.lo[0];
        const float* rs = m.rs[0];
        float* mixed = m.mixed[0];
        ACE_SHARED(float, lo, 512);
        ACE_SHARED(float, g, 128);
        const int d0 = BID_X * 32;
        for (int k = t; k < LR; k += BSIZE) lo[k] = lo_in[k];
        BARRIER();
        for (int r = warp; r < HC * 32; r += 8) {
            const int c = r / 32;
            const int dd = r - c * 32;
            const int i = c * N + d0 + dd;
            const unsigned int* pw = (const unsigned int*)(m.w_up + (size_t)i * LR + (size_t)lane * 8);
            float acc = strata_ace_dot8_u4(pw[0], pw[1], pw[2], pw[3], lo + lane * 8);
            if (lane < LR / 8 - 32) {
                const unsigned int* pw2 = (const unsigned int*)(m.w_up + (size_t)i * LR + (size_t)(32 + lane) * 8);
                acc += strata_ace_dot8_u4(pw2[0], pw2[1], pw2[2], pw2[3], lo + (32 + lane) * 8);
            }
            acc = strata_ace_warp_sum_xor(acc);
            if (lane == 0) {
                float rv = R[i];
                if (apply) {
                    rv = k_fma(bo_prev[d0 + dd], 2.0f * strata_ace_sigmoid(inj_prev[c] / (float)HC), rv);
                    R_out[i] = rv;
                }
                const float x = rv * w_norm[i] * rs[c];
                g[c * 32 + dd] = x * strata_ace_sigmoid(acc);
            }
        }
        BARRIER();
        if (t < 32) {
            float s = 0.0f;
            for (int c = 0; c < HC; ++c) s += g[c * 32 + t];
            mixed[d0 + t] = s / (float)HC;
        }
    }
)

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

ace_kernel_t strata_ace_get_gr_norm_split_fast(void) { return _ace_get_ace_gr_norm_split_fast(); }

ace_kernel_t strata_ace_get_gr_up_fast(void) { return _ace_get_ace_gr_up_fast(); }

ace_kernel_t strata_ace_get_gr_down_split(void) { return _ace_get_ace_gr_down_split(); }

ace_kernel_t strata_ace_get_gr_down_finish(void) { return _ace_get_ace_gr_down_finish(); }

ace_kernel_t strata_ace_get_gr_down_silu(void) { return _ace_get_ace_gr_down_silu(); }

ace_kernel_t strata_ace_get_gr_pre_gated_fused(void) { return _ace_get_ace_gr_pre_gated_fused(); }

ace_kernel_t strata_ace_get_gr_pre_gated_plain(void) { return _ace_get_ace_gr_pre_gated_plain(); }

ace_kernel_t strata_ace_get_gr_post_multi(void) { return _ace_get_ace_gr_post_multi(); }

ace_kernel_t strata_ace_get_gr_silu4(void) { return _ace_get_ace_gr_silu4(); }

ace_kernel_t strata_ace_get_gr_mix_r(void) { return _ace_get_ace_gr_mix_r(); }

ace_kernel_t strata_ace_get_gr_write_norm_rs(void) { return _ace_get_ace_gr_write_norm_rs(); }

ace_kernel_t strata_ace_get_gr_broadcast(void) { return _ace_get_ace_gr_broadcast(); }

ace_kernel_t strata_ace_get_gr_write(void) { return _ace_get_ace_gr_write(); }

ace_kernel_t strata_ace_get_gr_norm_rs(void) {
    return strata_ace_prefill_f16_active() ? _ace_get_ace_gr_norm_rs_f16() : _ace_get_ace_gr_norm_rs();
}

ace_kernel_t strata_ace_get_gr_norm_rs_f16(void) { return _ace_get_ace_gr_norm_rs_f16(); }

ace_kernel_t strata_ace_get_gr_norm_fast(void) { return _ace_get_ace_gr_norm_fast(); }

ace_kernel_t strata_ace_get_gr_down_multi(void) { return _ace_get_ace_gr_down_multi(); }

ace_kernel_t strata_ace_get_gr_down_staged(void) { return _ace_get_ace_gr_down_staged(); }

ace_kernel_t strata_ace_get_gr_down_single(void) { return _ace_get_ace_gr_down_single(); }

ace_kernel_t strata_ace_get_gr_up_single(void) { return _ace_get_ace_gr_up_single(); }

ace_kernel_t strata_ace_get_gr_rms_norm_w1024(void) { return _ace_get_ace_gr_rms_norm_w1024(); }

