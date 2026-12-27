/* 共享计算模块 elementwise 的通用 ACE 内核：数据搬运、RoPE、广播与逐元素操作。 */
#include "ace.h"
#include <math.h>
extern "C" int strata_ace_prefill_f16_active(void);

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

/* 跨设备/宿主交互原语：doorbell、映射缓冲拷贝与 peer 分组规划。
 * 全部为普通 C 语义，不依赖 CUDA/HIP 专有内建，可在各 ACE 后端统一执行。 */
ACE_KERNEL(ace_signal_done,
    void ace_signal_done(unsigned int* ptr, unsigned int val) {
        if (BID_X == 0 && LID_X == 0) {
            k_threadfence_system();
            *((volatile unsigned int*) ptr) = val;
            k_threadfence_system();
        }
    }
)

ace_kernel_t strata_ace_get_signal_done(void) { return _ace_get_ace_signal_done(); }

ACE_KERNEL(ace_doorbell_wait,
    void ace_doorbell_wait(const volatile unsigned int* flag, const volatile unsigned int* seq) {
        if (BID_X == 0 && LID_X == 0) {
            const unsigned int want = *seq;
            while (*flag != want) {
            }
            k_threadfence_system();
        }
    }
)

ace_kernel_t strata_ace_get_doorbell_wait(void) { return _ace_get_ace_doorbell_wait(); }

ACE_KERNEL(ace_doorbell_publish,
    void ace_doorbell_publish(const float* x, const int* ids, const float* w,
                              int n, int k, float* x_out, int* ids_out, float* w_out,
                              unsigned int* seq, int fence_after) {
        for (int i = LID_X; i < n; i += BSIZE_X) x_out[i] = x[i];
        if (LID_X < k) {
            ids_out[LID_X] = ids[LID_X];
            if (w_out != 0) w_out[LID_X] = w[LID_X];
        }
        k_threadfence_system();
        BARRIER();
        if (LID_X == 0) {
            *((volatile unsigned int*) seq) = *((volatile unsigned int*) seq) + 1u;
            if (fence_after) k_threadfence_system();
        }
    }
)

ace_kernel_t strata_ace_get_doorbell_publish(void) { return _ace_get_ace_doorbell_publish(); }

ACE_KERNEL(ace_doorbell_publish_value,
    void ace_doorbell_publish_value(const float* x, const int* ids, const float* w,
                                    int n, int k, float* x_out, int* ids_out, float* w_out,
                                    unsigned int* seq, unsigned int value) {
        for (int i = LID_X; i < n; i += BSIZE_X) x_out[i] = x[i];
        if (LID_X < k) {
            ids_out[LID_X] = ids[LID_X];
            w_out[LID_X] = w[LID_X];
        }
        k_threadfence_system();
        BARRIER();
        if (LID_X == 0) {
            k_threadfence_system();
            *((volatile unsigned int*) seq) = value;
            k_threadfence_system();
        }
    }
)

ace_kernel_t strata_ace_get_doorbell_publish_value(void) { return _ace_get_ace_doorbell_publish_value(); }

ACE_KERNEL(ace_doorbell_publish_res,
    void ace_doorbell_publish_res(const float* x, const int* ids, const int* d_res, int n_expert,
                                  int n, int k, float* x_out, int* ids_out, unsigned int* seq,
                                  int fence_after) {
        ACE_SHARED(int, s_any, 1);
        int any_miss = 0;
        if (LID_X == 0) s_any[0] = 0;
        BARRIER();
        if (LID_X < k) {
            const int id = ids[LID_X];
            ids_out[LID_X] = id;
            if (d_res == 0 || id < 0 || id >= n_expert || d_res[id] < 0) any_miss = 1;
        }
        if (any_miss) atomic_or(&s_any[0], 1);
        BARRIER();
        if (s_any[0]) {
            for (int i = LID_X; i < n; i += BSIZE_X) x_out[i] = x[i];
            k_threadfence_system();
        } else if (LID_X < k) {
            k_threadfence_system();
        }
        BARRIER();
        if (LID_X == 0) {
            *((volatile unsigned int*) seq) = *((volatile unsigned int*) seq) + 1u;
            if (fence_after) k_threadfence_system();
        }
    }
)

ace_kernel_t strata_ace_get_doorbell_publish_res(void) { return _ace_get_ace_doorbell_publish_res(); }

ACE_KERNEL(ace_doorbell_publish_skip,
    void ace_doorbell_publish_skip(const float* x, const int* ids, int n, int k,
                                   float* x_out, int* ids_out, unsigned int* seq,
                                   const unsigned int* skip, unsigned int ring, int fence_after) {
        const int skipped = (skip != 0 && *((const volatile unsigned int*) skip) == ring);
        if (!skipped) {
            if (LID_X < k) ids_out[LID_X] = ids[LID_X];
            for (int i = LID_X; i < n; i += BSIZE_X) x_out[i] = x[i];
            k_threadfence_system();
        }
        BARRIER();
        if (LID_X == 0) {
            *((volatile unsigned int*) seq) = ring;
            if (fence_after) k_threadfence_system();
        }
    }
)

ace_kernel_t strata_ace_get_doorbell_publish_skip(void) { return _ace_get_ace_doorbell_publish_skip(); }

ACE_KERNEL(ace_scatter_rows,
    void ace_scatter_rows(const float* src, float* dst, const int* rows, long long n, long long width) {
        const long long r = (long long) BID_X;
        if (r >= n) return;
        const float* s = src + r * width;
        float* d = dst + (long long) rows[r] * width;
        for (long long i = LID_X; i < width; i += BSIZE_X) d[i] = s[i];
    }
)

ace_kernel_t strata_ace_get_scatter_rows(void) { return _ace_get_ace_scatter_rows(); }

ACE_KERNEL(ace_scatter_rows_fixed,
    void ace_scatter_rows_fixed(const float* src, float* dst, const int* rows, const int* d_count,
                                long long n, long long width) {
        const long long r = (long long) BID_X;
        if (r >= n) return;
        const long long total_rows = d_count != 0 ? (long long) *d_count : n;
        if (r >= total_rows) return;
        const float* s = src + r * width;
        float* d = dst + (long long) rows[r] * width;
        for (long long i = LID_X; i < width; i += BSIZE_X) d[i] = s[i];
    }
)

ace_kernel_t strata_ace_get_scatter_rows_fixed(void) { return _ace_get_ace_scatter_rows_fixed(); }

ACE_KERNEL(ace_scatter_signal,
    void ace_scatter_signal(unsigned int* done_ptr, unsigned int done_val, int* blocks_finished,
                            unsigned int* flag_ptr, unsigned int flag_val) {
        if (BID_X == 0 && LID_X == 0) {
            k_threadfence_system();
            if (blocks_finished != 0) *blocks_finished = 0;
            if (flag_ptr != 0) *((volatile unsigned int*) flag_ptr) = flag_val;
            if (done_ptr != 0) *((volatile unsigned int*) done_ptr) = done_val;
            k_threadfence_system();
        }
    }
)

ace_kernel_t strata_ace_get_scatter_signal(void) { return _ace_get_ace_scatter_signal(); }

ACE_KERNEL(ace_copy_rows_from_mapped,
    void ace_copy_rows_from_mapped(float* dst, const float* src, long long width,
                                   const int* hit_rows, const int* count,
                                   const unsigned int* wait_flag, unsigned int wait_value) {
        ACE_SHARED(int, s_hit, 1);
        const int row = BID_X;
        if (LID_X == 0) {
            if (wait_flag != 0) {
                const volatile unsigned int* wf = (const volatile unsigned int*) wait_flag;
                while (*wf < wait_value) {
                }
                k_threadfence_system();
            }
            int h = 0;
            const int c = count != 0 ? *count : 0;
            for (int i = 0; i < c; ++i)
                if (hit_rows[i] == row) h = 1;
            s_hit[0] = h;
        }
        BARRIER();
        float* d = dst + (long long) row * width;
        if (s_hit[0]) {
            for (long long i = LID_X; i < width; i += BSIZE_X) d[i] = 0.0f;
        } else {
            const volatile float* sr = (const volatile float*) (src + (long long) row * width);
            for (long long i = LID_X; i < width; i += BSIZE_X) d[i] = sr[i];
        }
    }
)

ace_kernel_t strata_ace_get_copy_rows_from_mapped(void) { return _ace_get_ace_copy_rows_from_mapped(); }

ACE_KERNEL(ace_peer_plan,
    void ace_peer_plan(const int* ids, int n, int k, const int* res, int n_expert,
                       const unsigned char* cache_base, const unsigned long long* slot_off, long long blob,
                       unsigned long long* grp_ptr, int* grp_start, int* grp_count,
                       int* grp_dst, int* grp_tok, int* grp_out_row) {
        if (BID_X != 0 || LID_X != 0) return;
        ACE_SHARED(int, s_ids, 256);
        int groups = 0;
        int entries = 0;
        for (int i = 0; i < n && entries < 256; ++i) {
            const int eid = ids[i];
            const int slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
            if (slot < 0) continue;
            int g = -1;
            for (int j = 0; j < groups; ++j) {
                if (s_ids[j] == eid) {
                    g = j;
                    break;
                }
            }
            if (g < 0) {
                g = groups++;
                s_ids[g] = eid;
                const unsigned long long off =
                    slot_off != 0 ? (unsigned long long) slot_off[slot]
                                  : (unsigned long long) slot * (unsigned long long) blob;
                grp_ptr[g] = (unsigned long long) (cache_base + off);
                grp_start[g] = entries;
            }
            grp_dst[entries] = entries;
            grp_tok[entries] = i / k;
            grp_out_row[entries] = i;
            ++entries;
        }
        grp_start[groups] = entries;
        grp_count[0] = groups;
        grp_count[1] = entries;
        grp_count[2] = 0;
        grp_count[3] = 0;
    }
)

ace_kernel_t strata_ace_get_peer_plan(void) { return _ace_get_ace_peer_plan(); }
