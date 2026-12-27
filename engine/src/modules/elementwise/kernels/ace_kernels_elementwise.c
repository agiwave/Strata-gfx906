/* 共享计算模块 elementwise 的通用 ACE 内核：数据搬运、RoPE、广播与逐元素操作。 */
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

ace_kernel_t strata_ace_get_to_bf16_f16(void) { return _ace_get_ace_to_bf16_f16(); }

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

ace_kernel_t strata_ace_get_copy_from_mapped(void) { return _ace_get_ace_copy_from_mapped(); }

ACE_KERNEL(ace_copy_i32_from_mapped,
    void ace_copy_i32_from_mapped(int* dst, const volatile int* src, long long n) {
        int* d = (int*)dst;
        const volatile int* s = (const volatile int*)src;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < n;
             i += (long long)GRID_X * BSIZE_X)
            d[i] = s[i];
    }
)

ace_kernel_t strata_ace_get_copy_i32_from_mapped(void) { return _ace_get_ace_copy_i32_from_mapped(); }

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

ace_kernel_t strata_ace_get_copy_from_mapped_multi(void) { return _ace_get_ace_copy_from_mapped_multi(); }

ACE_KERNEL(ace_rope_inv,
    void ace_rope_inv(float theta, double* inv) {
        const int i = LID_X;
        inv[i] = pow((double)theta, -(double)(2 * i) / 128.0);
    }
)

ace_kernel_t strata_ace_get_rope_inv(void) { return _ace_get_ace_rope_inv(); }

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

ace_kernel_t strata_ace_get_rope_table_inv(void) { return _ace_get_ace_rope_table_inv(); }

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

ace_kernel_t strata_ace_get_tap_rows(void) { return _ace_get_ace_tap_rows(); }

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

ace_kernel_t strata_ace_get_copy_rows_strided(void) { return _ace_get_ace_copy_rows_strided(); }

ACE_KERNEL(ace_copy_indexed,
    void ace_copy_indexed(float* dst, const float* src, long long stride, const int* index, long long n) {
        const int idx = *index;
        if (idx < 0) return;
        for (long long i = (long long)BID_X * BSIZE_X + LID_X; i < n;
             i += (long long)GRID_X * BSIZE_X)
            dst[i] = src[(unsigned long long)idx * (unsigned long long)stride + (unsigned long long)i];
    }
)

ace_kernel_t strata_ace_get_copy_indexed(void) { return _ace_get_ace_copy_indexed(); }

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

ace_kernel_t strata_ace_get_gather_rows_u4(void) { return _ace_get_ace_gather_rows_u4(); }

ACE_KERNEL(ace_wait_flag_ge,
    void ace_wait_flag_ge(const volatile unsigned int* flag, unsigned int value) {
        while (*flag < value) {
        }
        k_threadfence_system();
    }
)

ace_kernel_t strata_ace_get_wait_flag_ge(void) { return _ace_get_ace_wait_flag_ge(); }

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

ace_kernel_t strata_ace_get_logits_nonfinite(void) { return _ace_get_ace_logits_nonfinite(); }

ACE_KERNEL(ace_iota,
    void ace_iota(int* dst, long long n) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i < n) dst[i] = (int)i;
    }
)

ace_kernel_t strata_ace_get_iota(void) { return _ace_get_ace_iota(); }

ACE_KERNEL(ace_broadcast_streams,
    void ace_broadcast_streams(const float* x, float* R, long long n, int hc) {
        const int t = BID_Y;
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= n * hc) return;
        R[(unsigned long long)t * (unsigned long long)n * (unsigned long long)hc + (unsigned long long)i] =
            x[(unsigned long long)t * (unsigned long long)n + (unsigned long long)(i % n)];
    }
)

ace_kernel_t strata_ace_get_broadcast_streams(void) { return _ace_get_ace_broadcast_streams(); }

ACE_KERNEL(ace_broadcast_batch,
    void ace_broadcast_batch(const float* value, const float* gate, float* gated, int Tlen) {
        const unsigned long long i = (unsigned long long)BID_X * (unsigned long long)BSIZE_X + (unsigned long long)LID_X;
        if (i >= (unsigned long long)Tlen * 8192ull) return;
        const unsigned long long t = i / 8192ull;
        const unsigned long long d = i % 8192ull;
        gated[i] = strata_ace_fmul_rn(value[t * 2048ull + d % 2048ull], gate[t * 4ull + d / 2048ull]);
    }
)

ace_kernel_t strata_ace_get_broadcast_batch(void) { return _ace_get_ace_broadcast_batch(); }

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

ace_kernel_t strata_ace_get_history_batch(void) { return _ace_get_ace_history_batch(); }

ACE_KERNEL(ace_iota_pos,
    void ace_iota_pos(int* pos, int pos0, int rows) {
        const int i = BID_X * 256 + LID_X;
        if (i < rows) pos[i] = pos0 + i;
    }
)

ace_kernel_t strata_ace_get_iota_pos(void) { return _ace_get_ace_iota_pos(); }

ace_kernel_t strata_ace_get_to_bf16(void) {
    return strata_ace_prefill_f16_active() ? _ace_get_ace_to_bf16_f16() : _ace_get_ace_to_bf16();
}
