/* 由混合 ACE_KERNEL 编译单元按模块拆分：模块私有 ACE 内核与 getter。 */
#include "ace.h"
#include <math.h>
int strata_ace_prefill_f16_active(void);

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

ACE_KERNEL(ace_add_streams_broadcast,
    void ace_add_streams_broadcast(const float* h, const float* e, float* R, long long n, int hc) {
        const int t = BID_Y;
        const long long i = (long long) BID_X * 256 + LID_X;
        if (i >= n * hc) return;
        R[(size_t) t * n * hc + i] = h[(size_t) t * n * hc + i] + e[(size_t) t * n + (i % n)];
    }
)

ace_kernel_t strata_ace_get_add_streams_broadcast(void) { return _ace_get_ace_add_streams_broadcast(); }

ace_kernel_t strata_ace_get_df2_gemm_rows_r1(void) { return _ace_get_ace_df2_gemm_rows_r1(); }

ace_kernel_t strata_ace_get_df2_gemm_rows_r4(void) { return _ace_get_ace_df2_gemm_rows_r4(); }

ace_kernel_t strata_ace_get_conv_quant(void) { return _ace_get_ace_conv_quant(); }

ace_kernel_t strata_ace_get_conv_rms_quant(void) { return _ace_get_ace_conv_rms_quant(); }

ace_kernel_t strata_ace_get_q8_tile(void) { return _ace_get_ace_q8_tile(); }

ace_kernel_t strata_ace_get_df2_swiglu_quant(void) { return _ace_get_ace_df2_swiglu_quant(); }

ace_kernel_t strata_ace_get_df2_quant_rows(void) { return _ace_get_ace_df2_quant_rows(); }

ace_kernel_t strata_ace_get_df2_rms_quant(void) { return _ace_get_ace_df2_rms_quant(); }

ace_kernel_t strata_ace_get_df2_topk_part(void) { return _ace_get_ace_df2_topk_part(); }

ace_kernel_t strata_ace_get_df2_topk_merge(void) { return _ace_get_ace_df2_topk_merge(); }

ace_kernel_t strata_ace_get_df2_select_pair_q4(void) { return _ace_get_ace_df2_select_pair_q4(); }

