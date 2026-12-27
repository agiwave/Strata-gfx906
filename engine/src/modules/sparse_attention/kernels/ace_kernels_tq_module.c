/* 由 ace_kernels_tq.c 按模块拆分：模块私有 ACE 内核与 getter。 */
#include "ace.h"
#include <math.h>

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

ACE_KERNEL(ace_block_topk_wide,
    unsigned int strata_ace_topk_wide_order_key(float s) {
        const unsigned int b = strata_ace_f32_bits(s);
        return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
    }
    void ace_block_topk_wide(const float* scores, const int* steps, long long max_blocks,
                             long long cap, int* ids) {
        const int TK_T = 1024;
        const int R = 4;
        ACE_SHARED(int, hist, 32 * 256);
        ACE_SHARED(int, s_gt, 32);
        ACE_SHARED(int, s_eq, 32);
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
            for (long long j = t; j < n_kv; j += TK_T) out[j] = (int)j;
            return;
        }
        const float* sc = scores + qi * max_blocks;
        const long long nb = n_bid + 1;
        const long long per = (nb + TK_T - 1) / TK_T;
        unsigned int prefix = 0;
        int above = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = lane; i < 256; i += 32) hist[warp * 256 + i] = 0;
            k_syncwarp();
            const unsigned int hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
            for (long long b = t; b < nb; b += TK_T) {
                const int w = b < n_bid ? R : (int)(n_kv - n_bid * R);
                if (w == 0) continue;
                const unsigned int k = strata_ace_topk_wide_order_key(sc[b]);
                if ((k & hi_mask) == (prefix & hi_mask))
                    atomic_add(&hist[warp * 256 + ((k >> shift) & 255)], w);
            }
            BARRIER();
            if (t < 256) {
                int sum = 0;
                for (int w2 = 0; w2 < 32; ++w2) sum += hist[w2 * 256 + t];
                hist[t] = sum;
            }
            BARRIER();
            if (t == 0) {
                int cum = above;
                int d = 255;
                for (; d > 0; --d) {
                    if (cum + hist[d] >= (int)width) break;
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
        const int eq_budget = (int)(width - above);
        const long long w0 = (long long)warp * 32 * per;
        int gt = 0;
        int eq = 0;
        for (long long b = w0 + lane; b < nb && b < w0 + 32 * per; b += 32) {
            const int w = b < n_bid ? R : (int)(n_kv - n_bid * R);
            if (w == 0) continue;
            const unsigned int k = strata_ace_topk_wide_order_key(sc[b]);
            if (k > thr) gt += w;
            else if (k == thr) eq += w;
        }
        for (int o = 16; o > 0; o >>= 1) {
            gt += (int)k_shuffle_xor_w(gt, o, 32);
            eq += (int)k_shuffle_xor_w(eq, o, 32);
        }
        if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
        BARRIER();
        if (t == 0) {
            int eb = 0;
            int sb = 0;
            for (int w2 = 0; w2 < 32; ++w2) {
                const int g2 = s_gt[w2];
                const int e2 = s_eq[w2];
                int take = eq_budget - eb;
                if (take < 0) take = 0;
                if (take > e2) take = e2;
                s_gt[w2] = sb;
                s_eq[w2] = eb;
                sb += g2 + take;
                eb += e2;
            }
        }
        BARRIER();
        int run_sel = s_gt[warp];
        int run_eq = s_eq[warp];
        for (long long r0 = w0; r0 < nb && r0 < w0 + 32 * per; r0 += 32) {
            const long long b = r0 + lane;
            const int w = b < nb ? (b < n_bid ? R : (int)(n_kv - n_bid * R)) : 0;
            const unsigned int k = w ? strata_ace_topk_wide_order_key(sc[b]) : 0u;
            const int my_gt = (w && k > thr) ? w : 0;
            const int my_eq = (w && k == thr) ? w : 0;
            int _any = ((my_gt | my_eq) != 0) ? 1 : 0;
            for (int _o = 16; _o > 0; _o >>= 1) _any |= (int)k_shuffle_xor_w(_any, _o, 32);
            if (!_any) continue;
            int pe = my_eq;
            for (int o = 1; o < 32; o <<= 1) {
                const int y = (int)k_shuffle_up_w(pe, o, 32);
                if (lane >= o) pe += y;
            }
            int left = eq_budget - (run_eq + pe - my_eq);
            if (left < 0) left = 0;
            const int take = (left > my_eq ? my_eq : left);
            const int my_sel = my_gt + take;
            int ps = my_sel;
            for (int o = 1; o < 32; o <<= 1) {
                const int y = (int)k_shuffle_up_w(ps, o, 32);
                if (lane >= o) ps += y;
            }
            int* dst = out + run_sel + ps - my_sel;
            for (int c = 0; c < my_sel; ++c) dst[c] = (int)(b * R + c);
            run_eq += (int)k_shuffle_w(pe, 31, 32);
            run_sel += (int)k_shuffle_w(ps, 31, 32);
        }
    }
)

ace_kernel_t strata_ace_get_block_scores(void) { return _ace_get_ace_block_scores(); }

ace_kernel_t strata_ace_get_block_scores_multi(void) { return _ace_get_ace_block_scores_multi(); }

ace_kernel_t strata_ace_get_block_topk_reg33(void) { return _ace_get_ace_block_topk_reg33(); }

ace_kernel_t strata_ace_get_block_topk(void) { return _ace_get_ace_block_topk(); }

ace_kernel_t strata_ace_get_block_topk_wide(void) { return _ace_get_ace_block_topk_wide(); }

