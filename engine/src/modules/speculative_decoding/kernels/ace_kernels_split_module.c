/* 由混合 ACE_KERNEL 编译单元按模块拆分：模块私有 ACE 内核与 getter。 */
#include "ace.h"
#include <math.h>
extern "C" int strata_ace_prefill_f16_active(void);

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

ACE_KERNEL(ace_window_ids,
    void ace_window_ids(int* steps, int window, int* ids, long long stride) {
        const int q = BID_Y;
        int* st = steps + (long long) q * 4;
        const int n_kv = st[1];
        int start = n_kv > window ? n_kv - window : 0;
        if (start > n_kv - 1) start = n_kv > 0 ? n_kv - 1 : 0;
        const int width = n_kv - start;
        const int stp = 8 * 256;
        for (int j = BID_X * 256 + LID_X; j < width; j += stp)
            ids[(long long) q * stride + j] = start + j;
        BARRIER();
        if (BID_X == 0 && LID_X == 0) st[3] = width;
    }
)

ACE_KERNEL(ace_window_ids_floor,
    void ace_window_ids_floor(int* steps, int window, int* ids, long long stride, const int* floor_cell) {
        const int q = BID_Y;
        int* st = steps + (long long) q * 4;
        const int n_kv = st[1];
        int start = n_kv > window ? n_kv - window : 0;
        const int floor = floor_cell[0];
        if (floor > start) start = floor;
        if (start > n_kv - 1) start = n_kv > 0 ? n_kv - 1 : 0;
        const int width = n_kv - start;
        const int stp = 8 * 256;
        for (int j = BID_X * 256 + LID_X; j < width; j += stp)
            ids[(long long) q * stride + j] = start + j;
        BARRIER();
        if (BID_X == 0 && LID_X == 0) st[3] = width;
    }
)

ACE_KERNEL(ace_window_ids_floors,
    void ace_window_ids_floors(int* steps, int window, int* ids, long long stride, const int* floor_cells) {
        const int q = BID_Y;
        int* st = steps + (long long) q * 4;
        const int n_kv = st[1];
        int start = n_kv > window ? n_kv - window : 0;
        const int floor = floor_cells[q];
        if (floor > start) start = floor;
        if (start > n_kv - 1) start = n_kv > 0 ? n_kv - 1 : 0;
        const int width = n_kv - start;
        const int stp = 8 * 256;
        for (int j = BID_X * 256 + LID_X; j < width; j += stp)
            ids[(long long) q * stride + j] = start + j;
        BARRIER();
        if (BID_X == 0 && LID_X == 0) st[3] = width;
    }
)

ACE_KERNEL(ace_dense_steps,
    void ace_dense_steps(const int* cells, int n, int* steps) {
        const int i = LID_X;
        if (i < n) {
            const int c = cells[i];
            steps[i * 4 + 0] = c;
            steps[i * 4 + 1] = c + 1;
            steps[i * 4 + 2] = (c + 1) / 4;
            steps[i * 4 + 3] = c + 1;
        }
    }
)

ACE_KERNEL(ace_row_top_prob,
    void ace_row_top_prob(const float* logits, int n_vocab, const int* ids, float* probs) {
        ACE_SHARED(float, part, 32);
        const int t = BID_X;
        const float* l = logits + (size_t) t * n_vocab;
        const float m = l[ids[t]];
        float s = 0.0f;
        for (int i = LID_X; i < n_vocab; i += BSIZE_X) s += strata_ace_exp_fast(l[i] - m);
        s = strata_ace_warp_sum_xor(s);
        if ((LID_X & 31) == 0) part[LID_X >> 5] = s;
        BARRIER();
        if (LID_X == 0) {
            float tot = 0.0f;
            for (int w = 0; w < BSIZE_X / 32; ++w) tot += part[w];
            probs[t] = 1.0f / tot;
        }
    }
)

ACE_KERNEL(ace_copy_row_to_first,
    void ace_copy_row_to_first(const int* row_dev, float* a, long long a_n, float* b, long long b_n,
                               float* c, long long c_n) {
        const long long row = row_dev[0];
        if (row == 0) return;
        const long long i0 = (long long) BID_X * BSIZE_X + LID_X;
        const long long st = (long long) GRID_X * BSIZE_X;
        for (long long i = i0; i < a_n; i += st) a[i] = a[row * a_n + i];
        for (long long i = i0; i < b_n; i += st) b[i] = b[row * b_n + i];
        for (long long i = i0; i < c_n; i += st) c[i] = c[row * c_n + i];
    }
)

ACE_KERNEL(ace_mtp_select,
    void ace_mtp_select(const float* R_src, long long stride, const int* ids, const int* row_dev,
                        float* R_dst, int* tok_dst, int* out, int j, const float* probs, float* out_p) {
        const long long row = row_dev[0];
        for (long long i = (long long) BID_X * BSIZE_X + LID_X; i < stride;
             i += (long long) GRID_X * BSIZE_X)
            R_dst[i] = R_src[(size_t) row * stride + i];
        BARRIER();
        if (BID_X == 0 && LID_X == 0) {
            const int tok = ids[row];
            tok_dst[0] = tok;
            if (probs != nullptr && out_p != nullptr) ((volatile float*) out_p)[j] = probs[row];
            k_threadfence_system();
            if (out != nullptr) ((volatile int*) out)[j] = tok;
        }
    }
)

ACE_KERNEL(ace_force_token,
    void ace_force_token(int* tok, const int* force, int j) {
        const int f = ((const volatile int*) force)[j];
        if (f >= 0) tok[0] = f;
    }
)

ACE_KERNEL(ace_map_ids,
    void ace_map_ids(int* ids, const int* table, int n) {
        const int i = LID_X;
        if (i < n) ids[i] = table[ids[i]];
    }
)

ACE_KERNEL(ace_ident_hits,
    void ace_ident_hits(const int* ids, int n, int* slot, int* dst, int* count) {
        const int i = LID_X;
        if (i < n) {
            slot[i] = ids[i];
            dst[i] = i;
        }
        if (i == 0) count[0] = n;
    }
)

ACE_KERNEL(ace_or_u32_rows,
    void ace_or_u32_rows(unsigned int* dst, const unsigned int* src, int n) {
        for (int i = BID_X * BSIZE_X + LID_X; i < n; i += GRID_X * BSIZE_X)
            dst[i] = dst[i] | src[i];
    }
)

ACE_KERNEL(ace_fetch_blobs,
    void ace_fetch_blobs(const unsigned long long* src, const int* n, unsigned char* dst,
                         long long per16, const unsigned long long* dst2) {
        const long long total = (long long)(*n) * per16;
        long long kd = -1;
        unsigned char* d = 0;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < total;
             i += (long long)GRID_X * BSIZE_X) {
            const long long k = i / per16;
            const long long off = i - k * per16;
            if (k != kd) {
                kd = k;
                d = (dst2 != 0 && dst2[k] != 0)
                        ? (unsigned char*)(unsigned long long)dst2[k]
                        : dst + k * (per16 * 16);
            }
            const unsigned char* s = (const unsigned char*)(unsigned long long)src[k] + off * 16;
            unsigned char* o = d + off * 16;
            for (int b = 0; b < 16; ++b) o[b] = s[b];
        }
    }
)

ACE_KERNEL(ace_res_patch,
    void ace_res_patch(int* table, const volatile int* pairs, int n) {
        for (int k = BID_X * BSIZE_X + LID_X; k < n; k += GRID_X * BSIZE_X)
            table[pairs[2 * k]] = pairs[2 * k + 1];
    }
)

ACE_KERNEL(ace_rebase_ptrs,
    void ace_rebase_ptrs(unsigned long long* ptr, const int* n, unsigned long long base,
                         long long bytes, const unsigned long long* dst2) {
        const int k = LID_X;
        if (k < *n)
            ptr[k] = (dst2 != 0 && dst2[k] != 0)
                         ? dst2[k]
                         : base + (unsigned long long)k * (unsigned long long)bytes;
    }
)

ACE_KERNEL(ace_gpu_stamp,
    void ace_gpu_stamp(unsigned long long* buf, int i) {
        buf[i] = k_clock_ns();
    }
)

ACE_KERNEL(ace_gpu_noop,
    void ace_gpu_noop() {
    }
)

ACE_KERNEL(ace_wait_flag_ge_stamped,
    void ace_wait_flag_ge_stamped(const volatile unsigned int* flag, unsigned int value,
                                  unsigned long long* t_in, unsigned long long* t_out) {
        if (t_in != 0) *t_in = k_clock_ns();
        while (*flag < value) {
        }
        k_threadfence_system();
        if (t_out != 0) *t_out = k_clock_ns();
    }
)

ace_kernel_t strata_ace_get_fetch_blobs(void) { return _ace_get_ace_fetch_blobs(); }
ace_kernel_t strata_ace_get_res_patch(void) { return _ace_get_ace_res_patch(); }
ace_kernel_t strata_ace_get_rebase_ptrs(void) { return _ace_get_ace_rebase_ptrs(); }

ace_kernel_t strata_ace_get_gpu_stamp(void) { return _ace_get_ace_gpu_stamp(); }
ace_kernel_t strata_ace_get_gpu_noop(void) { return _ace_get_ace_gpu_noop(); }
ace_kernel_t strata_ace_get_wait_flag_ge_stamped(void) { return _ace_get_ace_wait_flag_ge_stamped(); }

ace_kernel_t strata_ace_get_row_top_prob(void) { return _ace_get_ace_row_top_prob(); }
ace_kernel_t strata_ace_get_copy_row_to_first(void) { return _ace_get_ace_copy_row_to_first(); }
ace_kernel_t strata_ace_get_mtp_select(void) { return _ace_get_ace_mtp_select(); }
ace_kernel_t strata_ace_get_force_token(void) { return _ace_get_ace_force_token(); }
ace_kernel_t strata_ace_get_map_ids(void) { return _ace_get_ace_map_ids(); }
ace_kernel_t strata_ace_get_ident_hits(void) { return _ace_get_ace_ident_hits(); }
ace_kernel_t strata_ace_get_or_u32_rows(void) { return _ace_get_ace_or_u32_rows(); }
ace_kernel_t strata_ace_get_add_streams_broadcast(void) { return _ace_get_ace_add_streams_broadcast(); }
ace_kernel_t strata_ace_get_window_ids(void) { return _ace_get_ace_window_ids(); }
ace_kernel_t strata_ace_get_window_ids_floor(void) { return _ace_get_ace_window_ids_floor(); }
ace_kernel_t strata_ace_get_window_ids_floors(void) { return _ace_get_ace_window_ids_floors(); }
ace_kernel_t strata_ace_get_dense_steps(void) { return _ace_get_ace_dense_steps(); }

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

