/* 由混合 ACE_KERNEL 编译单元按模块拆分：模块私有 ACE 内核与 getter。 */
#include "ace.h"
#include <math.h>
int strata_ace_prefill_f16_active(void);

ACE_KERNEL(ace_to_bf16,
    void ace_to_bf16(const float* x, unsigned short* y, unsigned short* ylo, long long n) {
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < n;
             i += (long long)GRID_X * BSIZE_X) {
            const float val = x[i];
            const unsigned short h = strata_ace_bf16_from_f32(val);
            y[i] = h;
            if (ylo) ylo[i] = strata_ace_bf_lo(val, h);
        }
    }
)

ACE_KERNEL(ace_to_bf16_f16,
    void ace_to_bf16_f16(const float* x, unsigned short* y, unsigned short* ylo, long long n) {
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < n;
             i += (long long)GRID_X * BSIZE_X) {
            const float val = x[i];
            const unsigned short h = strata_ace_hf_sat(val);
            y[i] = h;
            if (ylo) ylo[i] = strata_ace_bf_lo(val, h);
        }
    }
)

ACE_KERNEL(ace_copy_from_mapped,
    void ace_copy_from_mapped(float* dst, const volatile float* src, long long n4) {
        float* d = (float*)dst;
        const volatile float* s = (const volatile float*)src;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < n4;
             i += (long long)GRID_X * BSIZE_X) {
            const long long o = i * 4;
            const float v0 = s[o];
            const float v1 = s[o + 1];
            const float v2 = s[o + 2];
            const float v3 = s[o + 3];
            d[o] = v0; d[o + 1] = v1; d[o + 2] = v2; d[o + 3] = v3;
        }
    }
)

ACE_KERNEL(ace_copy_i32_from_mapped,
    void ace_copy_i32_from_mapped(int* dst, const volatile int* src, long long n) {
        int* d = (int*)dst;
        const volatile int* s = (const volatile int*)src;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < n;
             i += (long long)GRID_X * BSIZE_X)
            d[i] = s[i];
    }
)

ACE_KERNEL(ace_copy_from_mapped_multi,
    typedef struct {
        void* dst;
        const void* src;
        long long words;
    } strata_ace_mapped_copy_t;

    typedef struct {
        strata_ace_mapped_copy_t c[8];
    } strata_ace_mapped_copies_t;

    void ace_copy_from_mapped_multi(strata_ace_mapped_copies_t a) {
        const strata_ace_mapped_copy_t c = a.c[BID_Y];
        const long long i0 = (long long)BID_X * BSIZE_X + LID_X;
        const long long st = (long long)GRID_X * BSIZE_X;
        if ((c.words & 3) == 0 && ((unsigned long long)c.dst & 15) == 0 &&
            ((unsigned long long)c.src & 15) == 0) {
            float* d = (float*)c.dst;
            const volatile float* s = (const volatile float*)c.src;
            for (long long i = i0; i < c.words / 4; i += st) {
                const long long o = i * 4;
                const float v0 = s[o];
                const float v1 = s[o + 1];
                const float v2 = s[o + 2];
                const float v3 = s[o + 3];
                d[o] = v0;
                d[o + 1] = v1;
                d[o + 2] = v2;
                d[o + 3] = v3;
            }
        } else {
            int* d = (int*)c.dst;
            const volatile int* s = (const volatile int*)c.src;
            for (long long i = i0; i < c.words; i += st) d[i] = s[i];
        }
    }
)

ACE_KERNEL(ace_rope_inv,
    void ace_rope_inv(float theta, double* inv) {
        const int i = LID_X;
        inv[i] = pow((double)theta, -(double)(2 * i) / 128.0);
    }
)

ACE_KERNEL(ace_rope_table_inv,
    void ace_rope_table_inv(const int* pos, int rows, const double* inv_tab, float* table) {
        const int r = BID_X;
        const int i = LID_X;
        if (r >= rows) return;
        const double inv = inv_tab[i];
        double ang = (double)pos[r] * inv;
        const double two_pi = 6.283185307179586476925286766559;
        ang -= two_pi * rint(ang / two_pi);
        const float s = sinf((float)ang);
        const float c = cosf((float)ang);
        table[(r * 2 + 0) * 64 + i] = c;
        table[(r * 2 + 1) * 64 + i] = s;
    }
)

ACE_KERNEL(ace_tap_rows,
    void ace_tap_rows(const float* R, float* out, long long out_stride, long long n, int hc) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        const int r = BID_Y;
        if (i >= n) return;
        float s = 0.0f;
        for (int c = 0; c < hc; ++c) s += R[((unsigned long long)r * (unsigned long long)hc + (unsigned long long)c) * (unsigned long long)n + (unsigned long long)i];
        out[(unsigned long long)r * (unsigned long long)out_stride + (unsigned long long)i] = s / (float)hc;
    }
)

ACE_KERNEL(ace_copy_rows_strided,
    void ace_copy_rows_strided(float* dst, const float* src, long long rows, int w4, int src_w4) {
        float* d = (float*)dst;
        const float* s = (const float*)src;
        const long long total = rows * (long long)w4;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < total;
             i += (long long)GRID_X * BSIZE_X) {
            const long long r = i / (long long)w4;
            const long long c = i - r * (long long)w4;
            const long long so = (r * (long long)src_w4 + c) * 4;
            const long long doff = i * 4;
            d[doff] = s[so]; d[doff + 1] = s[so + 1];
            d[doff + 2] = s[so + 2]; d[doff + 3] = s[so + 3];
        }
    }
)

ACE_KERNEL(ace_copy_indexed,
    void ace_copy_indexed(float* dst, const float* src, long long stride, const int* index, long long n) {
        const int idx = *index;
        if (idx < 0) return;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < n;
             i += (long long)GRID_X * BSIZE_X)
            dst[i] = src[(unsigned long long)idx * (unsigned long long)stride + (unsigned long long)i];
    }
)

ACE_KERNEL(ace_gather_rows_u4,
    void ace_gather_rows_u4(const unsigned int* src, long long row_e, const int* ids,
                            long long n, unsigned int* dst) {
        const long long total = n * row_e;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < total;
             i += (long long)GRID_X * BSIZE_X) {
            const long long r = i / row_e;
            const long long o = i - r * row_e;
            const long long si = (long long)ids[r] * row_e + o;
            dst[i * 4] = src[si * 4];
            dst[i * 4 + 1] = src[si * 4 + 1];
            dst[i * 4 + 2] = src[si * 4 + 2];
            dst[i * 4 + 3] = src[si * 4 + 3];
        }
    }
)

ACE_KERNEL(ace_wait_flag_ge,
    void ace_wait_flag_ge(const volatile unsigned int* flag, unsigned int value) {
        while (*flag < value) {
        }
        k_threadfence_system();
    }
)

ACE_KERNEL(ace_logits_nonfinite,
    void ace_logits_nonfinite(const float* logits, int n, int per_block, unsigned int* flags) {
        ACE_SHARED(int, s_or, 1);
        const int row = BID_Y;
        const int b = BID_X;
        const float* l = logits + (unsigned long long)row * (unsigned long long)n;
        const int lo = b * per_block;
        const int hi_raw = lo + per_block;
        const int hi = hi_raw < n ? hi_raw : n;
        int bad = 0;
        for (int v = lo + LID_X; v < hi; v += BSIZE_X)
            bad |= ((strata_ace_f32_as_u32(l[v]) & 0x7f800000u) == 0x7f800000u) ? 1 : 0;
        if (LID_X == 0) s_or[0] = 0;
        BARRIER();
        if (bad) atomic_or(&s_or[0], 1);
        BARRIER();
        bad = s_or[0] != 0;
        if (LID_X == 0) flags[row * 16 + b] = bad ? 1u : 0u;
    }
)

ACE_KERNEL(ace_iota,
    void ace_iota(int* dst, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i < n) dst[i] = (int)i;
    }
)

ACE_KERNEL(ace_broadcast_streams,
    void ace_broadcast_streams(const float* x, float* R, long long n, int hc) {
        const int t = BID_Y;
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n * hc) return;
        R[(unsigned long long)t * (unsigned long long)n * (unsigned long long)hc + (unsigned long long)i] =
            x[(unsigned long long)t * (unsigned long long)n + (unsigned long long)(i % n)];
    }
)

ACE_KERNEL(ace_broadcast_batch,
    void ace_broadcast_batch(const float* value, const float* gate, float* gated, int Tlen) {
        const unsigned long long i = (unsigned long long)BID_X * (unsigned long long)BSIZE_X + (unsigned long long)LID_X;
        if (i >= (unsigned long long)Tlen * 8192ull) return;
        const unsigned long long t = i / 8192ull;
        const unsigned long long d = i % 8192ull;
        gated[i] = strata_ace_fmul_rn(value[t * 2048ull + d % 2048ull], gate[t * 4ull + d / 2048ull]);
    }
)

ACE_KERNEL(ace_history_batch,
    void ace_history_batch(float* history, const float* normalized, int Tlen) {
        const int c = BID_X * BSIZE_X + LID_X;
        if (c >= 8192) return;
        float h[9];
        for (int r = 0; r < 9; ++r) {
            const int p = Tlen - 9 + r;
            h[r] = p >= 0 ? normalized[(unsigned long long)p * 8192ull + (unsigned long long)c]
                          : history[(unsigned long long)c * 9ull + (unsigned long long)(Tlen + r)];
        }
        for (int r = 0; r < 9; ++r)
            history[(unsigned long long)c * 9ull + (unsigned long long)r] = h[r];
    }
)

ACE_KERNEL(ace_append_tail,
    void ace_append_tail(const float* raw, long long n, long long p0, float* tail) {
        const int s = BID_X;
        const int d = LID_X;
        if (d >= 128) return;
        const long long last = p0 + n - 1;
        const long long cell = last - ((last % 4) - s + 4) % 4;
        if (cell < p0) return;
        tail[s * 128 + d] = k_f16_to_f32(k_f32_to_f16(raw[(cell - p0) * 128 + d]));
    }
)

ACE_KERNEL(ace_iota_pos,
    void ace_iota_pos(int* pos, int pos0, int rows) {
        const int i = BID_X * 256 + LID_X;
        if (i < rows) pos[i] = pos0 + i;
    }
)

ACE_KERNEL(ace_append,
    void ace_append(const float* raw, const int* pos_dev, int pos_stride, int n_steps,
                    int pos_base, const float* gamma, float epsilon, float* tail, float* dead,
                    float* pooled, int* block_pos, int max_cells, float theta_scale,
                    float freq_scale, float corr_low, float corr_high, float ext_factor,
                    float mscale, const int* mtab, strata_ace_ropetab_t rt) {
        (void)rt;
        const int D = 128;
        const int R = 4;
        const int ROT = 64;
        const int THREADS = 256;
        ACE_SHARED(float, values, 128);
        ACE_SHARED(float, partials, 32);
        const int d = LID_X;
        for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
            const int pos = pos_dev[(size_t)step_idx * (size_t)pos_stride];
            if (pos >= 0 && pos < max_cells) {
                const float* raw_step = raw + (size_t)step_idx * D;
                const int slot = pos % R;
                float incoming = 0.0f;
                if (d < D) {
                    incoming = strata_ace_f32_from_f16(strata_ace_f16_from_f32(raw_step[d]));
                    if (slot < R - 1) tail[(size_t)slot * D + d] = incoming;
                }
                if (pos == 0 || slot == R - 1) {
                    float mean = 0.0f;
                    if (d < D) {
                        float sum = (pos == 0) ? incoming : tail[d];
                        for (int j = 1; j < R; ++j)
                            sum = sum + ((pos == 0 || j == R - 1) ? incoming : tail[(size_t)j * D + d]);
                        mean = 0.25f * sum;
                    }
                    float square_sum = (d < D) ? (mean * mean) : 0.0f;
                    square_sum = strata_ace_warp_sum_xor(square_sum);
                    const int lane = d % 32;
                    if (lane == 0) partials[d / 32] = square_sum;
                    BARRIER();
                    square_sum = (lane < (THREADS / 32)) ? partials[lane] : 0.0f;
                    square_sum = strata_ace_warp_sum_xor(square_sum);
                    const float scale = krsqrt(square_sum / (float)D + epsilon);
                    if (d < D) values[d] = scale * mean * gamma[d];
                    BARRIER();
                    float y_out = 0.0f;
                    if (d < D) {
                        const int b = pos / R;
                        const int rope_pos = (pos == 0) ? 0 : (pos_base + R * b);
                        float y = values[d];
                        if (d < ROT) {
                            const int pair = d % (ROT / 2);
                            int mp = (pos == 0) ? 0 : (mtab ? mtab[(size_t)rope_pos * 3 + (pair % 3)] : rope_pos);
                            (void)mp;
                            float theta_extrap = (pos == 0) ? 0.0f : ((float)(mtab ? mtab[(size_t)rope_pos * 3 + (pair % 3)] : rope_pos) * powf(theta_scale, (float)pair));
                            const float theta_interp = freq_scale * theta_extrap;
                            float theta = theta_interp;
                            float mag = mscale;
                            if (ext_factor != 0.0f) {
                                const float span = corr_high - corr_low;
                                const float denom = (span > 0.001f) ? span : 0.001f;
                                float yy = ((float)pair - corr_low) / denom;
                                if (yy < 0.0f) yy = 0.0f; else if (yy > 1.0f) yy = 1.0f;
                                const float mix = (1.0f - yy) * ext_factor;
                                theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
                                mag = mag * (1.0f + 0.1f * klog(1.0f / freq_scale));
                            }
                            const float cval = cosf(theta) * mag;
                            const float sval = sinf(theta) * mag;
                            const float a = values[pair];
                            const float z = values[pair + ROT / 2];
                            y = (d < ROT / 2) ? (a * cval - z * sval) : (a * sval + z * cval);
                        }
                        y_out = y;
                        pooled[(size_t)b * D + d] = y;
                        if (pos == 0) dead[d] = y;
                        else {
                            const float dv = dead[d];
                            pooled[(size_t)(b + 1) * D + d] = dv;
                            (void)dv;
                        }
                        if (d == 0 && pos != 0) *block_pos = rope_pos;
                    }
                    (void)y_out;
                }
            }
            if (n_steps > 1) BARRIER();
        }
    }
)

ACE_KERNEL(ace_append_first,
    void ace_append_first(const float* raw, const float* gamma, float epsilon, float* dead,
                          float* pooled, float theta_scale, float freq_scale, float corr_low,
                          float corr_high, float ext_factor, float mscale, const int* mtab,
                          strata_ace_ropetab_t rt, signed char* pooled_q8, uint* pooled_q8_meta,
                          const int* page_table) {
        (void)rt; (void)pooled_q8; (void)pooled_q8_meta; (void)page_table;
        const int D = 128;
        const int R = 4;
        const int ROT = 64;
        const int THREADS = 256;
        ACE_SHARED(float, values, 128);
        ACE_SHARED(float, partials, 32);
        const int d = LID_X;
        float mean = 0.0f;
        if (d < D) {
            const float incoming = strata_ace_f32_from_f16(strata_ace_f16_from_f32(raw[d]));
            float sum = incoming;
            for (int j = 1; j < R; ++j) sum = sum + incoming;
            mean = 0.25f * sum;
        }
        float square_sum = (d < D) ? (mean * mean) : 0.0f;
        square_sum = strata_ace_warp_sum_xor(square_sum);
        const int lane = d % 32;
        if (lane == 0) partials[d / 32] = square_sum;
        BARRIER();
        square_sum = (lane < (THREADS / 32)) ? partials[lane] : 0.0f;
        square_sum = strata_ace_warp_sum_xor(square_sum);
        const float scale = krsqrt(square_sum / (float)D + epsilon);
        if (d < D) values[d] = scale * mean * gamma[d];
        BARRIER();
        float y_out = 0.0f;
        if (d < D) {
            float y = values[d];
            if (d < ROT) {
                const int pair = d % (ROT / 2);
                const int rp = 0;
                float theta_extrap = 0.0f * powf(theta_scale, (float)pair);
                (void)rp;
                const float theta_interp = freq_scale * theta_extrap;
                float theta = theta_interp;
                float mag = mscale;
                if (ext_factor != 0.0f) {
                    const float span = corr_high - corr_low;
                    const float denom = (span > 0.001f) ? span : 0.001f;
                    float yy = ((float)pair - corr_low) / denom;
                    if (yy < 0.0f) yy = 0.0f; else if (yy > 1.0f) yy = 1.0f;
                    const float mix = (1.0f - yy) * ext_factor;
                    theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
                    mag = mag * (1.0f + 0.1f * klog(1.0f / freq_scale));
                }
                const float cval = cosf(theta) * mag;
                const float sval = sinf(theta) * mag;
                const float a = values[pair];
                const float z = values[pair + ROT / 2];
                y = (d < ROT / 2) ? (a * cval - z * sval) : (a * sval + z * cval);
            }
            y_out = y;
            pooled[d] = y;
            dead[d] = y;
        }
        (void)y_out;
    }
)

ACE_KERNEL(ace_append_blocks,
    void ace_append_blocks(const float* raw, long long n, long long p0, int pos_base,
                           const float* gamma, float epsilon, const float* tail, const float* dead_in,
                           float* pooled, int* block_pos, long long first_block, long long last_block,
                           float theta_scale, float freq_scale, float corr_low, float corr_high,
                           float ext_factor, float mscale, const int* mtab, strata_ace_ropetab_t rt,
                           signed char* pooled_q8, uint* pooled_q8_meta, const int* page_table) {
        (void)rt; (void)pooled_q8; (void)pooled_q8_meta; (void)page_table; (void)dead_in;
        const int D = 128;
        const int R = 4;
        const int ROT = 64;
        const int THREADS = 256;
        ACE_SHARED(float, values, 128);
        ACE_SHARED(float, partials, 32);
        const long long b = first_block + BID_X;
        if (b > last_block) return;
        const int d = LID_X;
        float mean = 0.0f;
        if (d < D) {
            auto key = [&](int j) -> float {
                const long long cell = b * R + j;
                if (cell >= p0) {
                    const long long idx = (cell - p0) * D + d;
                    return strata_ace_f32_from_f16(strata_ace_f16_from_f32(raw[idx]));
                }
                return tail[(size_t)j * D + d];
            };
            float sum = key(0);
            for (int j = 1; j < R; ++j) sum = sum + key(j);
            mean = 0.25f * sum;
        }
        float square_sum = (d < D) ? (mean * mean) : 0.0f;
        square_sum = strata_ace_warp_sum_xor(square_sum);
        const int lane = d % 32;
        if (lane == 0) partials[d / 32] = square_sum;
        BARRIER();
        square_sum = (lane < (THREADS / 32)) ? partials[lane] : 0.0f;
        square_sum = strata_ace_warp_sum_xor(square_sum);
        const float scale = krsqrt(square_sum / (float)D + epsilon);
        if (d < D) values[d] = scale * mean * gamma[d];
        BARRIER();
        float y_out = 0.0f;
        float dead_val = 0.0f;
        if (d < D) {
            const int rope_pos = pos_base + R * (int)b;
            float y = values[d];
            if (d < ROT) {
                const int pair = d % (ROT / 2);
                float theta_extrap = (float)(mtab ? mtab[(size_t)rope_pos * 3 + (pair % 3)] : rope_pos) * powf(theta_scale, (float)pair);
                const float theta_interp = freq_scale * theta_extrap;
                float theta = theta_interp;
                float mag = mscale;
                if (ext_factor != 0.0f) {
                    const float span = corr_high - corr_low;
                    const float denom = (span > 0.001f) ? span : 0.001f;
                    float yy = ((float)pair - corr_low) / denom;
                    if (yy < 0.0f) yy = 0.0f; else if (yy > 1.0f) yy = 1.0f;
                    const float mix = (1.0f - yy) * ext_factor;
                    theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
                    mag = mag * (1.0f + 0.1f * klog(1.0f / freq_scale));
                }
                const float cval = cosf(theta) * mag;
                const float sval = sinf(theta) * mag;
                const float a = values[pair];
                const float z = values[pair + ROT / 2];
                y = (d < ROT / 2) ? (a * cval - z * sval) : (a * sval + z * cval);
            }
            y_out = y;
            pooled[(size_t)b * D + d] = y;
            if (b == last_block) {
                dead_val = dead_in[d];
                pooled[(size_t)(b + 1) * D + d] = dead_val;
                if (d == 0) *block_pos = rope_pos;
            }
        }
        (void)y_out; (void)dead_val;
    }
)

ACE_KERNEL(ace_append_layers,
    void ace_append_layers(strata_ace_append_layers_args_t a) {
        const float* raw0 = a.raw0;
        long long raw_stride = a.raw_stride;
        const int* pos_dev = a.pos_dev;
        int pos_stride = a.pos_stride;
        int n_steps = a.n_steps;
        int pos_base = a.pos_base;
        float epsilon = a.epsilon;
        int max_cells = a.max_cells;
        float theta_scale = a.theta_scale;
        float freq_scale = a.freq_scale;
        float corr_low = a.corr_low;
        float corr_high = a.corr_high;
        float ext_factor = a.ext_factor;
        float mscale = a.mscale;
        const int* mtab = a.mtab;
        (void)a.rt;
        const int D = 128;
        const int R = 4;
        const int ROT = 64;
        const int THREADS = 256;
        ACE_SHARED(float, values, 128);
        ACE_SHARED(float, partials, 32);
        const int i = BID_X;
        if (i >= 16) return;
        if (a.gamma[i] == 0) return;
        float* tail = a.tail[i];
        if (a.tail_src[i] != 0) {
            for (int j = LID_X; j < (R - 1) * D; j += (int)BSIZE_X * (int)BSIZE_Y * (int)BSIZE_Z)
                tail[j] = a.tail_src[i][j];
            BARRIER();
        }
        const float* raw = raw0 + (long long)i * raw_stride;
        const float* gamma = a.gamma[i];
        float* dead = a.dead[i];
        float* pooled = a.pooled[i];
        int* block_pos = a.block_pos[i];
        const int d = LID_X;
        for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
            const int pos = pos_dev[(size_t)step_idx * (size_t)pos_stride];
            if (pos >= 0 && pos < max_cells) {
                const float* raw_step = raw + (size_t)step_idx * D;
                const int slot = pos % R;
                float incoming = 0.0f;
                if (d < D) {
                    incoming = strata_ace_f32_from_f16(strata_ace_f16_from_f32(raw_step[d]));
                    if (slot < R - 1) tail[(size_t)slot * D + d] = incoming;
                }
                if (pos == 0 || slot == R - 1) {
                    float mean = 0.0f;
                    if (d < D) {
                        float sum = (pos == 0) ? incoming : tail[d];
                        for (int j = 1; j < R; ++j)
                            sum = sum + ((pos == 0 || j == R - 1) ? incoming : tail[(size_t)j * D + d]);
                        mean = 0.25f * sum;
                    }
                    float square_sum = (d < D) ? (mean * mean) : 0.0f;
                    square_sum = strata_ace_warp_sum_xor(square_sum);
                    const int lane = d % 32;
                    if (lane == 0) partials[d / 32] = square_sum;
                    BARRIER();
                    square_sum = (lane < (THREADS / 32)) ? partials[lane] : 0.0f;
                    square_sum = strata_ace_warp_sum_xor(square_sum);
                    const float scale = krsqrt(square_sum / (float)D + epsilon);
                    if (d < D) values[d] = scale * mean * gamma[d];
                    BARRIER();
                    if (d < D) {
                        const int b = pos / R;
                        const int rope_pos = (pos == 0) ? 0 : (pos_base + R * b);
                        float y = values[d];
                        if (d < ROT) {
                            const int pair = d % (ROT / 2);
                            float theta_extrap = (pos == 0) ? 0.0f : ((float)(mtab ? mtab[(size_t)rope_pos * 3 + (pair % 3)] : rope_pos) * powf(theta_scale, (float)pair));
                            const float theta_interp = freq_scale * theta_extrap;
                            float theta = theta_interp;
                            float mag = mscale;
                            if (ext_factor != 0.0f) {
                                const float span = corr_high - corr_low;
                                const float denom = (span > 0.001f) ? span : 0.001f;
                                float yy = ((float)pair - corr_low) / denom;
                                if (yy < 0.0f) yy = 0.0f; else if (yy > 1.0f) yy = 1.0f;
                                const float mix = (1.0f - yy) * ext_factor;
                                theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
                                mag = mag * (1.0f + 0.1f * klog(1.0f / freq_scale));
                            }
                            const float cval = cosf(theta) * mag;
                            const float sval = sinf(theta) * mag;
                            const float a = values[pair];
                            const float z = values[pair + ROT / 2];
                            y = (d < ROT / 2) ? (a * cval - z * sval) : (a * sval + z * cval);
                        }
                        pooled[(size_t)b * D + d] = y;
                        if (pos == 0) dead[d] = y;
                        else {
                            const float dv = dead[d];
                            pooled[(size_t)(b + 1) * D + d] = dv;
                            (void)dv;
                        }
                        if (d == 0 && pos != 0) *block_pos = rope_pos;
                    }
                }
            }
            if (n_steps > 1) BARRIER();
        }
    }
)

ace_kernel_t strata_ace_get_to_bf16(void) {
    return strata_ace_prefill_f16_active() ? _ace_get_ace_to_bf16_f16() : _ace_get_ace_to_bf16();
}

ace_kernel_t strata_ace_get_to_bf16_f16(void) { return _ace_get_ace_to_bf16_f16(); }

ace_kernel_t strata_ace_get_copy_from_mapped(void) { return _ace_get_ace_copy_from_mapped(); }

ace_kernel_t strata_ace_get_copy_i32_from_mapped(void) { return _ace_get_ace_copy_i32_from_mapped(); }

ace_kernel_t strata_ace_get_copy_from_mapped_multi(void) { return _ace_get_ace_copy_from_mapped_multi(); }

ace_kernel_t strata_ace_get_rope_inv(void) { return _ace_get_ace_rope_inv(); }

ace_kernel_t strata_ace_get_rope_table_inv(void) { return _ace_get_ace_rope_table_inv(); }

ace_kernel_t strata_ace_get_tap_rows(void) { return _ace_get_ace_tap_rows(); }

ace_kernel_t strata_ace_get_copy_rows_strided(void) { return _ace_get_ace_copy_rows_strided(); }

ace_kernel_t strata_ace_get_copy_indexed(void) { return _ace_get_ace_copy_indexed(); }

ace_kernel_t strata_ace_get_gather_rows_u4(void) { return _ace_get_ace_gather_rows_u4(); }

ace_kernel_t strata_ace_get_wait_flag_ge(void) { return _ace_get_ace_wait_flag_ge(); }

ace_kernel_t strata_ace_get_logits_nonfinite(void) { return _ace_get_ace_logits_nonfinite(); }

ace_kernel_t strata_ace_get_iota(void) { return _ace_get_ace_iota(); }

ace_kernel_t strata_ace_get_broadcast_streams(void) { return _ace_get_ace_broadcast_streams(); }

ace_kernel_t strata_ace_get_broadcast_batch(void) { return _ace_get_ace_broadcast_batch(); }

ace_kernel_t strata_ace_get_history_batch(void) { return _ace_get_ace_history_batch(); }

ace_kernel_t strata_ace_get_append_tail(void) { return _ace_get_ace_append_tail(); }

ace_kernel_t strata_ace_get_iota_pos(void) { return _ace_get_ace_iota_pos(); }

ace_kernel_t strata_ace_get_append(void) { return _ace_get_ace_append(); }

ace_kernel_t strata_ace_get_append_first(void) { return _ace_get_ace_append_first(); }

ace_kernel_t strata_ace_get_append_blocks(void) { return _ace_get_ace_append_blocks(); }

ace_kernel_t strata_ace_get_append_layers(void) { return _ace_get_ace_append_layers(); }

