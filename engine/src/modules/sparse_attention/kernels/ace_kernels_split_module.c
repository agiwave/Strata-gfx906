/* 由混合 ACE_KERNEL 编译单元按模块拆分：模块私有 ACE 内核与 getter。 */
#include "ace.h"
#include <math.h>
int strata_ace_prefill_f16_active(void);

ACE_KERNEL(ace_attn_part,
    void ace_attn_part(const float* q, const float* kring, const float* vring,
                       const float* kblk, const float* vblk, const int* anchor_pos,
                       int ring_slots, int window, int kv_heads, int groups_per_kv,
                       float* part, int variant, const long long* tag,
                       const int* epoch_ptr, int causal, int block_rows, int q_heads) {
        ACE_SHARED(float, Ks, 32 * 132);
        ACE_SHARED(float, Ps, 32 * 36);
        ACE_SHARED(float, Sc, 32 * 33);
        ACE_SHARED(float, m_s, 32);
        ACE_SHARED(float, l_s, 32);
        ACE_SHARED(float, corr_s, 32);
        ACE_SHARED(unsigned char, kvalid, 32);
        const int gs = BID_X;
        const int chunk = BID_Y;
        const int tid = LID_X;
        const int nsplit = block_rows >> 3;
        const int qgroup = gs / nsplit;
        const int row_base = (gs % nsplit) * 8;
        const int kvh = qgroup / groups_per_kv;
        const int s = *anchor_pos;
        const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
        const int nctx = s - lo;
        const int nkeys = nctx + block_rows;
        const int k_begin = chunk * 128;
        const long long ep = tag != nullptr ? ((long long)*epoch_ptr << 32) : 0;
        float* pbase = part + (((long long)chunk * GRID_X + gs) * 32) * 130;
        if (k_begin >= nkeys) return;
        const float neg_inf = -strata_ace_inf();
        const float scale = krsqrt(128.0f);
        if (tid < 32) { m_s[tid] = neg_inf; l_s[tid] = 0.0f; }
        float O[4][8];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;
        const int qg_pv = tid >> 4;
        const int dg_pv = tid & 15;
        const int k_end = k_begin + 128 < nkeys ? k_begin + 128 : nkeys;
        float kreg[32];
        float vreg[32];
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128;
            const int t = i / 32;
            const int d4 = i % 32;
            const int k = k_begin + t;
            float v0 = 0.0f;
            float v1 = 0.0f;
            float v2 = 0.0f;
            float v3 = 0.0f;
            if (k < nctx) {
                const long long o = ((long long)kvh * ring_slots + (lo + k) % ring_slots) * 128 + d4 * 4;
                v0 = kring[o];
                v1 = kring[o + 1];
                v2 = kring[o + 2];
                v3 = kring[o + 3];
            } else if (k < nkeys) {
                const long long o = ((long long)(k - nctx) * kv_heads + kvh) * 128 + d4 * 4;
                v0 = kblk[o];
                v1 = kblk[o + 1];
                v2 = kblk[o + 2];
                v3 = kblk[o + 3];
            }
            kreg[u * 4] = v0;
            kreg[u * 4 + 1] = v1;
            kreg[u * 4 + 2] = v2;
            kreg[u * 4 + 3] = v3;
        }
        for (int k0 = k_begin; k0 < k_end; k0 += 32) {
            BARRIER();
            for (int u = 0; u < 8; ++u) {
                const int i = tid + u * 128;
                const int t = i / 32;
                const int d4 = i % 32;
                Ks[t * 132 + d4 * 4] = kreg[u * 4];
                Ks[t * 132 + d4 * 4 + 1] = kreg[u * 4 + 1];
                Ks[t * 132 + d4 * 4 + 2] = kreg[u * 4 + 2];
                Ks[t * 132 + d4 * 4 + 3] = kreg[u * 4 + 3];
            }
            if (tid < 32) {
                const int k = k0 + tid;
                unsigned char kv = 1;
                if (tag != nullptr && k < nctx && k < nkeys)
                    kv = (tag[(lo + k) % ring_slots] == (ep | (long long)(lo + k))) ? 1 : 0;
                kvalid[tid] = kv;
            }
            for (int u = 0; u < 8; ++u) {
                const int i = tid + u * 128;
                const int t = i / 32;
                const int d4 = i % 32;
                const int k = k0 + t;
                float v0 = 0.0f;
                float v1 = 0.0f;
                float v2 = 0.0f;
                float v3 = 0.0f;
                if (k < nctx) {
                    const long long o = ((long long)kvh * ring_slots + (lo + k) % ring_slots) * 128 + d4 * 4;
                    v0 = vring[o];
                    v1 = vring[o + 1];
                    v2 = vring[o + 2];
                    v3 = vring[o + 3];
                } else if (k < nkeys) {
                    const long long o = ((long long)(k - nctx) * kv_heads + kvh) * 128 + d4 * 4;
                    v0 = vblk[o];
                    v1 = vblk[o + 1];
                    v2 = vblk[o + 2];
                    v3 = vblk[o + 3];
                }
                vreg[u * 4] = v0;
                vreg[u * 4 + 1] = v1;
                vreg[u * 4 + 2] = v2;
                vreg[u * 4 + 3] = v3;
            }
            BARRIER();
            if (tid < 64) {
                const int qg = tid >> 3;
                const int kg = tid & 7;
                float acc[4][4];
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
                float qv[16];
                float kv[16];
                const long long qrow_base = (long long)(row_base + qg) * q_heads + qgroup * 4;
                for (int d = 0; d < 128; d += 4) {
                    for (int i = 0; i < 4; ++i) {
                        const long long qo = (qrow_base + i) * 128 + d;
                        qv[i * 4] = q[qo] * scale;
                        qv[i * 4 + 1] = q[qo + 1] * scale;
                        qv[i * 4 + 2] = q[qo + 2] * scale;
                        qv[i * 4 + 3] = q[qo + 3] * scale;
                    }
                    for (int j = 0; j < 4; ++j) {
                        kv[j * 4] = Ks[(kg * 4 + j) * 132 + d];
                        kv[j * 4 + 1] = Ks[(kg * 4 + j) * 132 + d + 1];
                        kv[j * 4 + 2] = Ks[(kg * 4 + j) * 132 + d + 2];
                        kv[j * 4 + 3] = Ks[(kg * 4 + j) * 132 + d + 3];
                    }
                    for (int i = 0; i < 4; ++i)
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] += qv[i * 4] * kv[j * 4] + qv[i * 4 + 1] * kv[j * 4 + 1] +
                                         qv[i * 4 + 2] * kv[j * 4 + 2] + qv[i * 4 + 3] * kv[j * 4 + 3];
                }
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 4; ++j) {
                        const int qi = qg * 4 + i;
                        const int t = kg * 4 + j;
                        const int k = k0 + t;
                        const int row = row_base + (qi >> 2);
                        int ok = k < nkeys;
                        if (ok && k < nctx)
                            ok = (lo + k) > (s + row - window) && kvalid[t] != 0;
                        else if (ok)
                            ok = !causal || (k - nctx) <= row;
                        Sc[qi * 33 + t] = ok ? acc[i][j] : neg_inf;
                    }
                }
            }
            BARRIER();
            {
                const int qi = tid >> 2;
                const int sub = tid & 3;
                float vv[8];
                float tmax = neg_inf;
                for (int u = 0; u < 8; ++u) {
                    vv[u] = Sc[qi * 33 + sub * 8 + u];
                    tmax = kmax(tmax, vv[u]);
                }
                tmax = kmax(tmax, strata_ace_shfl_xor32(tmax, 1));
                tmax = kmax(tmax, strata_ace_shfl_xor32(tmax, 2));
                const float m_old = m_s[qi];
                const float mn = kmax(m_old, tmax);
                const float corr = (m_old == neg_inf) ? 0.0f : strata_ace_exp_fast(m_old - mn);
                float psum = 0.0f;
                for (int u = 0; u < 8; ++u) {
                    const float p = vv[u] == neg_inf ? 0.0f : strata_ace_exp_fast(vv[u] - mn);
                    Ps[(sub * 8 + u) * 36 + qi] = p;
                    psum += p;
                }
                psum += strata_ace_shfl_xor32(psum, 1);
                psum += strata_ace_shfl_xor32(psum, 2);
                if (sub == 0) {
                    l_s[qi] = l_s[qi] * corr + psum;
                    m_s[qi] = mn;
                    corr_s[qi] = corr;
                }
            }
            BARRIER();
            for (int u = 0; u < 8; ++u) {
                const int i = tid + u * 128;
                const int t = i / 32;
                const int d4 = i % 32;
                Ks[t * 132 + d4 * 4] = vreg[u * 4];
                Ks[t * 132 + d4 * 4 + 1] = vreg[u * 4 + 1];
                Ks[t * 132 + d4 * 4 + 2] = vreg[u * 4 + 2];
                Ks[t * 132 + d4 * 4 + 3] = vreg[u * 4 + 3];
            }
            if (k0 + 32 < k_end) {
                const int knext = k0 + 32;
                for (int u = 0; u < 8; ++u) {
                    const int i = tid + u * 128;
                    const int t = i / 32;
                    const int d4 = i % 32;
                    const int k = knext + t;
                    float v0 = 0.0f;
                    float v1 = 0.0f;
                    float v2 = 0.0f;
                    float v3 = 0.0f;
                    if (k < nctx) {
                        const long long o = ((long long)kvh * ring_slots + (lo + k) % ring_slots) * 128 + d4 * 4;
                        v0 = kring[o];
                        v1 = kring[o + 1];
                        v2 = kring[o + 2];
                        v3 = kring[o + 3];
                    } else if (k < nkeys) {
                        const long long o = ((long long)(k - nctx) * kv_heads + kvh) * 128 + d4 * 4;
                        v0 = kblk[o];
                        v1 = kblk[o + 1];
                        v2 = kblk[o + 2];
                        v3 = kblk[o + 3];
                    }
                    kreg[u * 4] = v0;
                    kreg[u * 4 + 1] = v1;
                    kreg[u * 4 + 2] = v2;
                    kreg[u * 4 + 3] = v3;
                }
            }
            BARRIER();
            {
                const float cr0 = corr_s[qg_pv * 4];
                const float cr1 = corr_s[qg_pv * 4 + 1];
                const float cr2 = corr_s[qg_pv * 4 + 2];
                const float cr3 = corr_s[qg_pv * 4 + 3];
                float cr[4];
                cr[0] = cr0;
                cr[1] = cr1;
                cr[2] = cr2;
                cr[3] = cr3;
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
                for (int t = 0; t < 32; ++t) {
                    float pv[4];
                    float vv[8];
                    for (int i = 0; i < 4; ++i) pv[i] = Ps[t * 36 + qg_pv * 4 + i];
                    for (int j = 0; j < 8; ++j) vv[j] = Ks[t * 132 + dg_pv * 8 + j];
                    for (int i = 0; i < 4; ++i)
                        for (int j = 0; j < 8; ++j) O[i][j] = k_fma(pv[i], vv[j], O[i][j]);
                }
            }
        }
        BARRIER();
        if (tid < 32) {
            pbase[tid * 130] = m_s[tid];
            pbase[tid * 130 + 1] = l_s[tid];
        }
        for (int i = 0; i < 4; ++i) {
            float* o = pbase + (long long)(qg_pv * 4 + i) * 130 + 2 + dg_pv * 8;
            o[0] = O[i][0];
            o[1] = O[i][1];
            o[2] = O[i][2];
            o[3] = O[i][3];
            o[4] = O[i][4];
            o[5] = O[i][5];
            o[6] = O[i][6];
            o[7] = O[i][7];
        }
    }
)

ACE_KERNEL(ace_qsa_norm256,
    void ace_qsa_norm256(const float* input, const float* gamma, float* output,
                         int n_cols, float eps) {
        const int tid = LID_X;
        const long long row_offset = (long long)BID_X * n_cols;
        input += row_offset;
        output += row_offset;
        float partial = 0.0f;
        for (int col = tid; col < n_cols; col += 256) {
            const float x = input[col];
            partial += x * x;
        }
        ACE_SHARED(float, sums, 32);
        partial = strata_ace_warp_sum_xor(partial);
        const int lane = tid % 32;
        if (lane == 0) sums[tid / 32] = partial;
        BARRIER();
        partial = lane < 8 ? sums[lane] : 0.0f;
        partial = strata_ace_warp_sum_xor(partial);
        const float mean = partial / n_cols;
        const float scale = krsqrt(mean + eps);
        for (int col = tid; col < n_cols; col += 256) output[col] = scale * input[col] * gamma[col];
    }
)

ACE_KERNEL(ace_qsa_norm_grouped256,
    void ace_qsa_norm_grouped256(const float* input, const float* gamma, float* output,
                                 int n_cols, int groups, float eps) {
        const int tid = LID_X;
        const long long row_offset = (long long)BID_X * n_cols;
        input += row_offset;
        output += row_offset;
        gamma += (long long)(BID_X % groups) * n_cols;
        float partial = 0.0f;
        for (int col = tid; col < n_cols; col += 256) {
            const float x = input[col];
            partial += x * x;
        }
        ACE_SHARED(float, sums, 32);
        partial = strata_ace_warp_sum_xor(partial);
        const int lane = tid % 32;
        if (lane == 0) sums[tid / 32] = partial;
        BARRIER();
        partial = lane < 8 ? sums[lane] : 0.0f;
        partial = strata_ace_warp_sum_xor(partial);
        const float mean = partial / n_cols;
        const float scale = krsqrt(mean + eps);
        for (int col = tid; col < n_cols; col += 256)
            output[col] = scale * input[col] * gamma[col];
    }
)

ACE_KERNEL(ace_kv_append_q8,
    typedef struct {
        signed char* k_q;
        signed char* v_q;
        unsigned short* k_scale;
        unsigned short* v_scale;
        const int* table;
        const int* step;
        const float* kcur;
        const float* vcur;
        int kv_heads;
        int head_dim;
        int page_size;
        const void* host[8];
        int step_stride;
        int cur_stride;
    } strata_ace_kv_append_q8_t;
    void ace_kv_append_q8(strata_ace_kv_append_q8_t a) {
        ACE_SHARED(float, warp_max, 2);
        const int j = BID_Z >> 1;
        const int* step = a.step + (size_t)j * a.step_stride;
        const float* kcur = a.kcur + (size_t)j * a.cur_stride;
        const float* vcur = a.vcur + (size_t)j * a.cur_stride;
        const long long pos = (long long)step[0];
        const int h = BID_X;
        const int g = BID_Y;
        const int t = LID_X;
        const int is_v = (BID_Z & 1) != 0;
        const int groups = a.head_dim / 64;
        const float x = (is_v ? vcur : kcur)[(size_t)h * a.head_dim + (size_t)g * 64 + t];
        float amax_w = fabsf(x);
        for (int o = 16; o > 0; o >>= 1) amax_w = fmaxf(amax_w, k_shuffle_xor_w(amax_w, o, 32));
        if ((t & 31) == 0) warp_max[t >> 5] = amax_w;
        BARRIER();
        const float amax = fmaxf(warp_max[0], warp_max[1]);
        const unsigned short sbits = strata_ace_f16_from_f32(amax / 127.0f);
        const float sf = strata_ace_f32_from_f16(sbits);
        int q = 0;
        if (sf > 0.0f) {
            q = (int)rintf(x / sf);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
        }
        const long long page = (long long)a.table[pos / a.page_size];
        if (page >= 0) {
            const long long row = (page * a.kv_heads + h) * a.page_size + (pos % a.page_size);
            (is_v ? a.v_q : a.k_q)[(size_t)row * a.head_dim + (size_t)g * 64 + t] = (signed char)q;
            if (t == 0) (is_v ? a.v_scale : a.k_scale)[(size_t)row * groups + g] = sbits;
        }
        signed char* hk_q = (signed char*)a.host[2];
        if (hk_q != 0) {
            const long long row = ((pos / a.page_size) * a.kv_heads + h) * a.page_size + (pos % a.page_size);
            (is_v ? (signed char*)a.host[3] : hk_q)[(size_t)row * a.head_dim + (size_t)g * 64 + t] = (signed char)q;
            if (t == 0)
                (is_v ? (unsigned short*)a.host[5] : (unsigned short*)a.host[4])[(size_t)row * groups + g] = sbits;
        }
    }
)

ACE_KERNEL(ace_kv_gather_q8,
    void ace_kv_gather_q8(const signed char* k_q, const signed char* v_q,
                          const unsigned short* k_scale, const unsigned short* v_scale,
                          const int* table, const int* ids, const int* step,
                          int kv_heads, int head_dim, int page_size,
                          unsigned short* k_scratch, unsigned short* v_scratch) {
        const long long n_ids = (long long)step[3];  /* kStepWidth */
        const int per = head_dim / 4;
        const long long total = n_ids * kv_heads * (long long)per;
        const long long i = (long long)BID_X * 256 + LID_X;
        if (i >= total) return;
        const long long id = i / (kv_heads * (long long)per);
        const int rem = (int)(i % (kv_heads * (long long)per));
        const int h = rem / per;
        const int q4 = rem - h * per;
        const int cell = ids[id];
        const long long page = (long long)table[cell / page_size];
        const long long row = (page * kv_heads + h) * page_size + (cell % page_size);
        const int d = q4 * 4;
        const int groups = head_dim / 64;
        const float ks = strata_ace_f32_from_f16(k_scale[(size_t)row * groups + d / 64]);
        const float vs = strata_ace_f32_from_f16(v_scale[(size_t)row * groups + d / 64]);
        const signed char* kc = k_q + (size_t)row * head_dim + d;
        const signed char* vc = v_q + (size_t)row * head_dim + d;
        const long long dst = (id * kv_heads + h) * (long long)per + q4;
        unsigned short* ko = k_scratch + dst * 4;
        unsigned short* vo = v_scratch + dst * 4;
        ko[0] = strata_ace_f16_from_f32((float)kc[0] * ks);
        ko[1] = strata_ace_f16_from_f32((float)kc[1] * ks);
        ko[2] = strata_ace_f16_from_f32((float)kc[2] * ks);
        ko[3] = strata_ace_f16_from_f32((float)kc[3] * ks);
        vo[0] = strata_ace_f16_from_f32((float)vc[0] * vs);
        vo[1] = strata_ace_f16_from_f32((float)vc[1] * vs);
        vo[2] = strata_ace_f16_from_f32((float)vc[2] * vs);
        vo[3] = strata_ace_f16_from_f32((float)vc[3] * vs);
    }
)

ACE_KERNEL(ace_indexer_key_append,
    void ace_indexer_key_append(const float* raw, const int* pos_dev, int pos_base,
                                const float* w_k_norm, float eps, float* tail, float* dead,
                                float* pooled, int* block_pos, int idx_dim, int r, int n_rot,
                                const float* cos_tab, const float* sin_tab, const int* mtab) {
        ACE_SHARED(double, s_mean, 128);
        const int d = LID_X;
        const int pos = pos_dev[0];
        const int slot = pos % r;
        if (slot < r - 1) tail[(size_t)slot * idx_dim + d] = raw[d];
        if (pos == 0) {
            double p = (double)raw[d];
            double ss = 0.0;
            for (int i = 0; i < idx_dim; ++i) {
                const double v = (double)raw[i];
                ss += v * v;
            }
            const double inv = 1.0 / sqrt(ss / (double)idx_dim + (double)eps);
            float y = (float)(p * inv * (double)w_k_norm[d]);
            if (d < n_rot) y *= cos_tab[d % (n_rot / 2)];
            dead[d] = y;
            pooled[d] = y;
        }
        if (slot != r - 1) return;
        BARRIER();
        double m = 0.0;
        for (int j = 0; j < r - 1; ++j) m += (double)tail[(size_t)j * idx_dim + d];
        m += (double)raw[d];
        m = m / (double)r;
        s_mean[d] = m;
        BARRIER();
        double ss = 0.0;
        for (int i = 0; i < idx_dim; ++i) ss += s_mean[i] * s_mean[i];
        const double inv = 1.0 / sqrt(ss / (double)idx_dim + (double)eps);
        const int b = pos / r;
        pooled[(size_t)b * idx_dim + d] = (float)(m * inv * (double)w_k_norm[d]);
        pooled[(size_t)(b + 1) * idx_dim + d] = dead[d];
        if (d == 0) *block_pos = pos_base + b * r;
        BARRIER();
        const int half = n_rot / 2;
        if (d < half) {
            float* row = pooled + (size_t)b * idx_dim;
            const int rp = pos_base + b * r;
            const int mp = mtab ? mtab[(size_t)rp * 3 + (d % 3)] : rp;
            const size_t toff = (size_t)mp * half;
            const float a = row[d];
            const float bb = row[half + d];
            const float c = cos_tab[toff + d];
            const float s = sin_tab[toff + d];
            row[d] = a * c - bb * s;
            row[half + d] = a * s + bb * c;
        }
    }
)

ACE_KERNEL(ace_norm_rope_qk,
    void ace_norm_rope_qk(const float* q_, const float* k_, const float* gq, const float* gk,
                          const float* table, float* qo, float* ko, int q_heads, int k_heads, float eps) {
        ACE_SHARED(float, red, 4);
        ACE_SHARED(float, y, 128);
        const int r = BID_X;
        const int hh = BID_Y;
        const int d = LID_X;
        const int isq = hh < q_heads;
        const int h = isq ? hh : hh - q_heads;
        const int heads = isq ? q_heads : k_heads;
        const float* in = isq ? q_ : k_;
        const float* gamma = isq ? gq : gk;
        float* out = isq ? qo : ko;
        const float gval = gamma[d];
        const long long idx = ((long long)r * heads + h) * 128 + d;
        const float x = in[idx];
        float ss = x * x;
        ss = strata_ace_warp_sum_xor(ss);
        if ((d & 31) == 0) red[d >> 5] = ss;
        BARRIER();
        const float v = x * krsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + eps) * gval;
        y[d] = v;
        BARRIER();
        const int i = d & 63;
        const float c = table[(r * 2 + 0) * 64 + i];
        const float sn = table[(r * 2 + 1) * 64 + i];
        out[idx] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    }
)

ACE_KERNEL(ace_kv_ring,
    void ace_kv_ring(const float* kin_, const float* vin_, const float* gk, const int* pos_,
                     const float* table_, float* kring_, float* vring_, int slots, int heads, float eps,
                     long long* tag_, const int* epoch_ptr_) {
        ACE_SHARED(float, red, 4);
        ACE_SHARED(float, y, 128);
        const int r = BID_X;
        const int h = BID_Y;
        const int d = LID_X;
        const float gval = gk[d];
        const long long base = ((long long)r * heads + h) * 128 + d;
        const float x = kin_[base];
        float ss = x * x;
        ss = strata_ace_warp_sum_xor(ss);
        if ((d & 31) == 0) red[d >> 5] = ss;
        BARRIER();
        const float v = x * krsqrt((red[0] + red[1] + red[2] + red[3]) / 128.0f + eps) * gval;
        y[d] = v;
        BARRIER();
        const int i = d & 63;
        const float c = table_[(r * 2 + 0) * 64 + i];
        const float sn = table_[(r * 2 + 1) * 64 + i];
        const int slot = pos_[r] % slots;
        const long long at = ((long long)h * slots + slot) * 128 + d;
        kring_[at] = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
        vring_[at] = vin_[base];
        if (tag_ != nullptr && h == 0 && d == 0)
            tag_[slot] = ((long long)*epoch_ptr_ << 32) | (long long)pos_[r];
    }
)

ACE_KERNEL(ace_attn_merge,
    void ace_attn_merge(const float* part, const int* anchor_pos, int window,
                        signed char* xq, float* xd, int block_rows) {
        const int a = BID_X;
        const int per_group = block_rows * 4;
        const int qgroup = a / per_group;
        const int qi_g = a % per_group;
        const int row = qi_g >> 2;
        const int g = qi_g & 3;
        const int d = LID_X;
        const int nsplit = block_rows >> 3;
        const int pidx = (qgroup * nsplit + (row >> 3)) * 32 + ((row & 7) * 4 + g);
        const int s = *anchor_pos;
        const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
        const int nkeys = (s - lo) + block_rows;
        int nchunks = (nkeys + 127) / 128;
        if (nchunks > 17) nchunks = 17;
        float M = -strata_ace_inf();
        for (int c = 0; c < nchunks; ++c) {
            const float mc = part[((long long)c * GRID_X + pidx) * 130];
            M = kmax(M, mc);
        }
        float L = 0.0f;
        float o = 0.0f;
        for (int c = 0; c < nchunks; ++c) {
            const float* p = part + ((long long)c * GRID_X + pidx) * 130;
            const float mc = p[0];
            const float w = (mc == -strata_ace_inf()) ? 0.0f : strata_ace_exp_fast(mc - M);
            L = k_fma(p[1], w, L);
            o = k_fma(p[2 + d], w, o);
        }
        const int q_heads = GRID_X / block_rows;
        strata_ace_df2_quant_block(L > 0.0f ? o / L : 0.0f,
                                   (qgroup * 4 + g) * 4 + (d >> 5), row, q_heads * 128, xq, xd);
    }
)

ACE_KERNEL(ace_qsa_kv_append16,
    typedef struct {
        unsigned short* k_pool;
        unsigned short* v_pool;
        const int* table;
        const int* step;
        const int* steps;
        const float* kcur;
        const float* vcur;
        int kv_heads;
        int head_dim;
        int page_size;
        const unsigned short* host_k_pool;
        const unsigned short* host_v_pool;
        int step_stride;
        int cur_stride;
        int storage;
    } strata_ace_kv_append16_t;
    unsigned short ace_kv_store16(float v, int storage) {
        if (storage == 2) {
            union { float f; unsigned int u; } c;
            c.f = v;
            return (unsigned short)((c.u + 0x7fffu + ((c.u >> 16) & 1u)) >> 16);
        }
        return (unsigned short)k_f32_to_f16(v);
    }
    void ace_qsa_kv_append16(strata_ace_kv_append16_t a) {
        const long long pos = (long long)a.step[0];
        const int i = BID_X * BSIZE_X + LID_X;
        if (i >= a.kv_heads * a.head_dim) return;
        const int h = i / a.head_dim;
        const int d = i - h * a.head_dim;
        const long long page = (long long)a.table[pos / a.page_size];
        if (page >= 0) {
            const long long row = (page * a.kv_heads + h) * a.page_size + (pos % a.page_size);
            a.k_pool[row * a.head_dim + d] = ace_kv_store16(a.kcur[i], a.storage);
            a.v_pool[row * a.head_dim + d] = ace_kv_store16(a.vcur[i], a.storage);
        }
        if (a.host_k_pool != 0) {
            const long long row = ((pos / a.page_size) * a.kv_heads + h) * a.page_size + (pos % a.page_size);
            ((unsigned short*)a.host_k_pool)[row * a.head_dim + d] = ace_kv_store16(a.kcur[i], a.storage);
            ((unsigned short*)a.host_v_pool)[row * a.head_dim + d] = ace_kv_store16(a.vcur[i], a.storage);
        }
    }
)

ACE_KERNEL(ace_qsa_kv_append_steps16,
    typedef struct {
        unsigned short* k_pool;
        unsigned short* v_pool;
        const int* table;
        const int* step;
        const int* steps;
        const float* kcur;
        const float* vcur;
        int kv_heads;
        int head_dim;
        int page_size;
        const unsigned short* host_k_pool;
        const unsigned short* host_v_pool;
        int step_stride;
        int cur_stride;
        int storage;
    } strata_ace_kv_append_steps16_t;
    unsigned short ace_kv_store16s(float v, int storage) {
        if (storage == 2) {
            union { float f; unsigned int u; } c;
            c.f = v;
            return (unsigned short)((c.u + 0x7fffu + ((c.u >> 16) & 1u)) >> 16);
        }
        return (unsigned short)k_f32_to_f16(v);
    }
    void ace_qsa_kv_append_steps16(strata_ace_kv_append_steps16_t a) {
        const int tok = BID_Y;
        const long long pos = (long long)a.steps[(size_t)tok * a.step_stride];
        const int i = BID_X * BSIZE_X + LID_X;
        if (i >= a.kv_heads * a.head_dim) return;
        const long long page = (long long)a.table[pos / a.page_size];
        if (page < 0 && a.host_k_pool == 0) return;
        const int h = i / a.head_dim;
        const int d = i - h * a.head_dim;
        const int ci = tok * a.cur_stride + i;
        const unsigned short kh = ace_kv_store16s(a.kcur[ci], a.storage);
        const unsigned short vh = ace_kv_store16s(a.vcur[ci], a.storage);
        if (page >= 0) {
            const long long row = (page * a.kv_heads + h) * a.page_size + (pos % a.page_size);
            a.k_pool[row * a.head_dim + d] = kh;
            a.v_pool[row * a.head_dim + d] = vh;
        }
        if (a.host_k_pool != 0) {
            const long long row = ((pos / a.page_size) * a.kv_heads + h) * a.page_size + (pos % a.page_size);
            ((unsigned short*)a.host_k_pool)[row * a.head_dim + d] = kh;
            ((unsigned short*)a.host_v_pool)[row * a.head_dim + d] = vh;
        }
    }
)

ACE_KERNEL(ace_qsa_attn_chunk_f16,
    typedef struct {
        const float* q;
        const unsigned short* k_pool;
        const unsigned short* v_pool;
        const int* page_table;
        const int* ids;
        const int* step;
        int n_kv_heads;
        int page_size;
        float scale;
        float* part_acc;
        float* part_m;
        float* part_l;
        int n_chunks;
        int cap;
        long long scratch_stride;
        int storage;
    } strata_ace_qsa_attn_chunk_t;
    void ace_qsa_attn_chunk_f16(strata_ace_qsa_attn_chunk_t a) {
        float* q = (float*)a.q;
        const int* ids = a.ids;
        const int* step = a.step;
        float* part_acc = a.part_acc;
        float* part_m = a.part_m;
        float* part_l = a.part_l;
        q += (size_t)BID_Z * (size_t)(a.n_kv_heads * 8) * 256;
        ids += (size_t)BID_Z * (size_t)a.cap;
        step += (size_t)BID_Z * 4;
        part_acc += (size_t)BID_Z * (size_t)a.scratch_stride;
        part_m += (size_t)BID_Z * (size_t)a.scratch_stride;
        part_l += (size_t)BID_Z * (size_t)a.scratch_stride;
        ACE_SHARED(float, sq, 8 * 256);
        ACE_SHARED(float, sp, 8 * 64);
        ACE_SHARED(long long, srow, 64);
        const int n_ids = step[3];
        const int chunk = BID_X;
        const int kvh = BID_Y;
        const int t = LID_X;
        const int lane = t & 31;
        const int warp = t >> 5;
        const int c0 = chunk * 64;
        const int n_here = (64 < n_ids - c0) ? 64 : (n_ids - c0);
        const int slot = kvh * a.n_chunks + chunk;
        if (n_here <= 0) {
            if (t < 8) {
                part_m[slot * 8 + t] = strata_ace_u32_as_f32(0xff7fffffu);
                part_l[slot * 8 + t] = 0.0f;
            }
            return;
        }
        for (int i = t; i < 8 * 256; i += 256) {
            const int d = i % 256;
            sq[(i / 256) * 256 + d] = q[(size_t)(kvh * 8) * 256 + i];
        }
        if (t < 64) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = (long long)a.page_table[cell / a.page_size];
                if (page >= 0)
                    r = (page * a.n_kv_heads + kvh) * a.page_size + (cell % a.page_size);
            }
            srow[t] = r;
        }
        BARRIER();
        for (int c = warp; c < 64; c += 8) {
            if (c >= n_here || srow[c] < 0) {
                if (lane < 8) sp[lane * 64 + c] = strata_ace_u32_as_f32(0xff7fffffu);
                continue;
            }
            float k8[8];
            const unsigned short* base = a.k_pool + srow[c] * 256 + lane * 8;
            for (int j = 0; j < 8; ++j) {
                const unsigned short b = base[j];
                if (a.storage == 2)
                    k8[j] = strata_ace_u32_as_f32((unsigned int)b << 16);
                else
                    k8[j] = k_f16_to_f32(b);
            }
            for (int h = 0; h < 8; ++h) {
                const float* qp = &sq[h * 256 + lane * 8];
                float s = k8[0] * qp[0] + k8[1] * qp[1] + k8[2] * qp[2] + k8[3] * qp[3] +
                          k8[4] * qp[4] + k8[5] * qp[5] + k8[6] * qp[6] + k8[7] * qp[7];
                s = strata_ace_warp_sum_xor(s);
                if (lane == 0) sp[h * 64 + c] = s * a.scale;
            }
        }
        BARRIER();
        for (int h = warp; h < 8; h += 8) {
            const float va = sp[h * 64 + lane];
            const float vb = sp[h * 64 + lane + 32];
            float vmax = fmaxf(va, vb);
            for (int o = 16; o > 0; o >>= 1)
                vmax = fmaxf(vmax, strata_ace_shfl_xor(vmax, o));
            const float ea = (lane < n_here && srow[lane] >= 0) ? strata_ace_exp_fast(va - vmax) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? strata_ace_exp_fast(vb - vmax) : 0.0f;
            sp[h * 64 + lane] = ea;
            sp[h * 64 + lane + 32] = eb;
            const float l = strata_ace_warp_sum_xor(ea + eb);
            if (lane == 0) {
                part_m[slot * 8 + h] = vmax;
                part_l[slot * 8 + h] = l;
            }
        }
        BARRIER();
        float acc[12];
        for (int h = 0; h < 8; ++h) acc[h] = 0.0f;
        for (int c = 0; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            const unsigned short b = a.v_pool[srow[c] * 256 + t];
            float v;
            if (a.storage == 2)
                v = strata_ace_u32_as_f32((unsigned int)b << 16);
            else
                v = k_f16_to_f32(b);
            for (int h = 0; h < 8; ++h)
                acc[h] = k_fma(sp[h * 64 + c], v, acc[h]);
        }
        for (int h = 0; h < 8; ++h)
            part_acc[((size_t)slot * 8 + h) * 256 + t] = acc[h];
    }
)

ACE_KERNEL(ace_qsa_attn_chunk_q8,
    typedef struct {
        const float* q;
        const int* page_table;
        const signed char* k_q;
        const signed char* v_q;
        const unsigned short* k_scale;
        const unsigned short* v_scale;
        const int* ids;
        const int* step;
        int n_kv_heads;
        int page_size;
        float scale;
        float* part_acc;
        float* part_m;
        float* part_l;
        int n_chunks;
        int cap;
        long long scratch_stride;
    } strata_ace_qsa_attn_chunk_q8_t;
    float strata_ace_reduce12(const float* part, int lane) {
        float r8[8];
        for (int i = 0; i < 8; ++i) {
            const int hi = (lane & 16) != 0;
            r8[i] = (hi ? part[i + 8] : part[i]) + strata_ace_shfl_xor(hi ? part[i] : part[i + 8], 16);
        }
        float r4[4];
        for (int i = 0; i < 4; ++i) {
            const int hi = (lane & 8) != 0;
            r4[i] = (hi ? r8[i + 4] : r8[i]) + strata_ace_shfl_xor(hi ? r8[i] : r8[i + 4], 8);
        }
        float r2[2];
        for (int i = 0; i < 2; ++i) {
            const int hi = (lane & 4) != 0;
            r2[i] = (hi ? r4[i + 2] : r4[i]) + strata_ace_shfl_xor(hi ? r4[i] : r4[i + 2], 4);
        }
        const int hi2 = (lane & 2) != 0;
        const float r1 = (hi2 ? r2[1] : r2[0]) + strata_ace_shfl_xor(hi2 ? r2[0] : r2[1], 2);
        return r1 + strata_ace_shfl_xor(r1, 1);
    }
    void ace_qsa_attn_chunk_q8(strata_ace_qsa_attn_chunk_q8_t a) {
        const float* q = a.q;
        const int* ids = a.ids;
        const int* step = a.step;
        float* part_acc = a.part_acc;
        float* part_m = a.part_m;
        float* part_l = a.part_l;
        q += (size_t)BID_Z * (size_t)(a.n_kv_heads * 8) * 256;
        ids += (size_t)BID_Z * (size_t)a.cap;
        step += (size_t)BID_Z * 4;
        part_acc += (size_t)BID_Z * (size_t)a.scratch_stride;
        part_m += (size_t)BID_Z * (size_t)a.scratch_stride;
        part_l += (size_t)BID_Z * (size_t)a.scratch_stride;
        ACE_SHARED(float, sq, 8 * 256);
        ACE_SHARED(float, sp, 8 * 64);
        ACE_SHARED(long long, srow, 64);
        const int n_ids = step[3];
        const int chunk = BID_X;
        const int kvh = BID_Y;
        const int t = LID_X;
        const int lane = t & 31;
        const int warp = t >> 5;
        const int c0 = chunk * 64;
        const int n_here = (64 < n_ids - c0) ? 64 : (n_ids - c0);
        const int slot = kvh * a.n_chunks + chunk;
        if (n_here <= 0) {
            if (t < 8) {
                part_m[slot * 8 + t] = strata_ace_u32_as_f32(0xff7fffffu);
                part_l[slot * 8 + t] = 0.0f;
            }
            return;
        }
        for (int i = t; i < 8 * 256; i += 256) {
            const int d = i % 256;
            const int sd = d ^ ((d >> 3) & 4);
            sq[(i / 256) * 256 + sd] = q[(size_t)(kvh * 8) * 256 + i];
        }
        if (t < 64) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = (long long)a.page_table[cell / a.page_size];
                if (page >= 0)
                    r = (page * a.n_kv_heads + kvh) * a.page_size + (cell % a.page_size);
            }
            srow[t] = r;
        }
        BARRIER();
        for (int c = warp; c < 64; c += 8) {
            if (c >= n_here || srow[c] < 0) {
                if (lane < 8) sp[lane * 64 + c] = strata_ace_u32_as_f32(0xff7fffffu);
                continue;
            }
            float k8[8];
            {
                const unsigned char* codes = (const unsigned char*)(a.k_q + srow[c] * 256 + lane * 8);
                const unsigned int raw0 = strata_ace_ld_u32(codes);
                const unsigned int raw1 = strata_ace_ld_u32(codes + 4);
                const unsigned short sbits = a.k_scale[srow[c] * 4 + (lane * 8) / 64];
                const float sc = k_f16_to_f32(sbits);
                for (int j = 0; j < 8; ++j) {
                    const unsigned int raw = (j < 4) ? raw0 : raw1;
                    const int code = (int)((raw >> (8 * (j & 3))) & 0xffu);
                    k8[j] = (float)(code >= 128 ? code - 256 : code) * sc;
                }
            }
            float part[16];
            const int qflip = lane & 4;
            for (int h = 0; h < 8; ++h) {
                const float* qp = &sq[h * 256 + lane * 8];
                float q0;
                float q1;
                float q2;
                float q3;
                float q4;
                float q5;
                float q6;
                float q7;
                k_vload4f_a(qp, qflip >> 2, q0, q1, q2, q3);
                k_vload4f_a(qp, (qflip ^ 4) >> 2, q4, q5, q6, q7);
                part[h] = k8[0] * q0 + k8[1] * q1 + k8[2] * q2 + k8[3] * q3 +
                          k8[4] * q4 + k8[5] * q5 + k8[6] * q6 + k8[7] * q7;
            }
            for (int h = 8; h < 16; ++h) part[h] = 0.0f;
            const float score = strata_ace_reduce12(part, lane);
            const int head = ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
            if ((lane & 1) == 0 && head < 8) sp[head * 64 + c] = score * a.scale;
        }
        BARRIER();
        for (int h = warp; h < 8; h += 8) {
            const float va = sp[h * 64 + lane];
            const float vb = sp[h * 64 + lane + 32];
            float vmax = fmaxf(va, vb);
            for (int o = 16; o > 0; o >>= 1)
                vmax = fmaxf(vmax, strata_ace_shfl_xor(vmax, o));
            const float ea = (lane < n_here && srow[lane] >= 0) ? strata_ace_exp_fast(va - vmax) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? strata_ace_exp_fast(vb - vmax) : 0.0f;
            sp[h * 64 + lane] = ea;
            sp[h * 64 + lane + 32] = eb;
            const float l = strata_ace_warp_sum_xor(ea + eb);
            if (lane == 0) {
                part_m[slot * 8 + h] = vmax;
                part_l[slot * 8 + h] = l;
            }
        }
        BARRIER();
        float acc[8];
        for (int h = 0; h < 8; ++h) acc[h] = 0.0f;
        for (int c = 0; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            const float sc = k_f16_to_f32(a.v_scale[srow[c] * 4 + t / 64]);
            const float v = (float)((int)a.v_q[srow[c] * 256 + t]) * sc;
            for (int h = 0; h < 8; ++h)
                acc[h] = k_fma(sp[h * 64 + c], v, acc[h]);
        }
        for (int h = 0; h < 8; ++h)
            part_acc[((size_t)slot * 8 + h) * 256 + t] = acc[h];
    }
)

ACE_KERNEL(ace_qsa_attn_merge,
    void ace_qsa_attn_merge(const float* part_acc_, const float* part_m_, const float* part_l_,
                            int n_chunks, float* attn_, long long scratch_stride) {
        const float* part_acc = part_acc_;
        const float* part_m = part_m_;
        const float* part_l = part_l_;
        float* attn = attn_;
        part_acc += (size_t)BID_Y * (size_t)scratch_stride;
        part_m += (size_t)BID_Y * (size_t)scratch_stride;
        part_l += (size_t)BID_Y * (size_t)scratch_stride;
        attn += (size_t)BID_Y * (size_t)GRID_X * 256;
        const int h = BID_X;
        const int kvh = h / 8;
        const int hl = h - kvh * 8;
        const int d = LID_X;
        float M = strata_ace_u32_as_f32(0xff7fffffu);
        for (int c = 0; c < n_chunks; ++c) {
            const float mv = part_m[(kvh * n_chunks + c) * 8 + hl];
            M = fmaxf(M, mv);
        }
        float L = 0.0f;
        float acc = 0.0f;
        for (int c = 0; c < n_chunks; ++c) {
            const int slot = kvh * n_chunks + c;
            const float mv = part_m[slot * 8 + hl];
            if (mv == strata_ace_u32_as_f32(0xff7fffffu)) continue;
            const float w = strata_ace_exp_fast(mv - M);
            L = k_fma(part_l[slot * 8 + hl], w, L);
            acc = k_fma(part_acc[((size_t)slot * 8 + hl) * 256 + d], w, acc);
        }
        attn[(size_t)h * 256 + d] = L > 0.0f ? acc / L : 0.0f;
    }
)

ACE_KERNEL(ace_kv_resolve,
    typedef struct {
        int* page_table;
        int* slot_block;
        int* slot_stamp;
        int* slot_ref;
        int* ctl;
        int* miss_block;
        int* miss_slot;
        long long n_blocks;
        long long n_slots;
        const int* ids;
        const int* steps;
        int n_q;
        int cap;
        int page_size;
    } strata_ace_kv_resolve_t;
    int strata_ace_kv_block_scan(int v, int* warp_sums, int* total) {
        const int lane = LID_X & 31;
        const int w = LID_X >> 5;
        int x = v;
        for (int o = 1; o < 32; o <<= 1) {
            const int y = (int)k_shuffle_up_w(x, o, 32);
            if (lane >= o) x += y;
        }
        if (lane == 31) warp_sums[w] = x;
        BARRIER();
        if (w == 0) {
            int t = warp_sums[lane];
            for (int o = 1; o < 32; o <<= 1) {
                const int y = (int)k_shuffle_up_w(t, o, 32);
                if (lane >= o) t += y;
            }
            warp_sums[lane] = t;
        }
        BARRIER();
        *total = warp_sums[31];
        const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
        BARRIER();
        return excl;
    }
    void ace_kv_resolve(strata_ace_kv_resolve_t m) {
        ACE_SHARED(int, s_nmiss, 1);
        ACE_SHARED(int, s_lookups, 1);
        ACE_SHARED(int, s_cut, 1);
        ACE_SHARED(int, warp_sums, 32);
        const int epoch = m.ctl[0] + 1;
        if (LID_X == 0) { s_nmiss[0] = 0; s_lookups[0] = 0; }
        BARRIER();
        int lookups = 0;
        for (int q = 0; q < m.n_q; ++q) {
            const int width = m.steps[q * 4 + 3];
            const int* qi = m.ids + (long long)q * m.cap;
            for (int i = LID_X; i < width; i += 1024) {
                const int b = qi[i] / m.page_size;
                if (b < 0 || b >= (int)m.n_blocks) continue;
                if (i > 0 && qi[i - 1] / m.page_size == b) continue;
                ++lookups;
                const int sl = m.page_table[b];
                if (sl >= 0) {
                    m.slot_stamp[sl] = epoch;
                    m.slot_ref[sl] = 1;
                } else if (sl == -1 && atomic_cas(&m.page_table[b], -1, -2) == -1) {
                    const int idx = atomic_add(&s_nmiss[0], 1);
                    if (idx < (int)m.n_slots) m.miss_block[idx] = b;
                    else m.page_table[b] = -1;
                }
            }
        }
        if (lookups > 0) atomic_add(&s_lookups[0], lookups);
        BARRIER();
        const int need = s_nmiss[0];
        const int n = (int)m.n_slots;
        const int cap_need = need < n ? need : n;
        int hand = m.ctl[1];
        int got = 0;
        for (int scanned = 0; got < cap_need && scanned < 3 * n; scanned += 1024) {
            const int j = (int)(((long long)hand + LID_X) % n);
            const int mine = m.slot_stamp[j] == epoch;
            const int cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
            int total = 0;
            const int rank = strata_ace_kv_block_scan(cand ? 1 : 0, warp_sums, &total);
            const int want = cap_need - got;
            if (LID_X == 0) s_cut[0] = 1024;
            BARRIER();
            if (cand && rank == want - 1) s_cut[0] = LID_X + 1;
            BARRIER();
            const int cut = s_cut[0];
            if (cand && rank < want) {
                m.miss_slot[got + rank] = j;
                m.slot_stamp[j] = epoch;
            } else if (LID_X < cut && !mine) {
                m.slot_ref[j] = 0;
            }
            got += total < want ? total : want;
            hand = (int)(((long long)hand + cut) % n);
            BARRIER();
        }
        const int placed = got < cap_need ? got : cap_need;
        for (int k = LID_X; k < cap_need; k += 1024) {
            const int b = m.miss_block[k];
            if (k >= placed) { m.page_table[b] = -1; continue; }
            const int sl = m.miss_slot[k];
            const int old = m.slot_block[sl];
            if (old >= 0) m.page_table[old] = -1;
            m.slot_block[sl] = b;
            m.slot_stamp[sl] = epoch;
            m.slot_ref[sl] = 1;
            m.page_table[b] = sl;
        }
        if (LID_X == 0) {
            m.ctl[0] = epoch;
            m.ctl[1] = hand;
            m.ctl[2] = placed;
            if (placed < need) m.ctl[3] += 1;
            unsigned long long* c = (unsigned long long*)(m.ctl + 4);
            c[0] += (unsigned long long)placed;
            c[1] += (unsigned long long)s_lookups[0];
            c[2] += 1ull;
        }
    }
)

ACE_KERNEL(ace_kv_copy,
    typedef struct {
        int* ctl;
        int* miss_block;
        int* miss_slot;
        const unsigned char* src[4];
        unsigned char* dst[4];
        int len[4];
        int n;
    } strata_ace_kv_copy_t;
    void ace_kv_copy(strata_ace_kv_copy_t a) {
        const int need = a.ctl[2];
        for (int k = BID_X; k < need; k += 96) {
            const long long b = a.miss_block[k];
            const long long sl = a.miss_slot[k];
            for (int r = 0; r < a.n; ++r) {
                const unsigned long long* src = (const unsigned long long*)(a.src[r] + b * a.len[r]);
                unsigned long long* dst = (unsigned long long*)(a.dst[r] + sl * a.len[r]);
                const int cnt = (a.len[r] / 16) * 2;
                for (int i = LID_X; i < cnt; i += 128) dst[i] = src[i];
            }
        }
    }
)

ACE_KERNEL(ace_kv_reset,
    typedef struct {
        int* page_table;
        int* slot_block;
        int* slot_stamp;
        int* slot_ref;
        int* ctl;
        long long n_blocks;
        long long n_slots;
    } strata_ace_kv_reset_t;
    void ace_kv_reset(strata_ace_kv_reset_t a) {
        const long long i0 = (long long)BID_X * 256 + LID_X;
        const long long st = (long long)128 * 256;
        for (long long i = i0; i < a.n_blocks; i += st) a.page_table[i] = -1;
        for (long long i = i0; i < a.n_slots; i += st) {
            a.slot_block[i] = -1;
            a.slot_stamp[i] = -1;
            a.slot_ref[i] = 0;
        }
        if (i0 < 16) a.ctl[i0] = 0;
    }
)

ACE_KERNEL(ace_ring_table,
    void ace_ring_table(int* table, long long n_blocks, long long n_slots) {
        if (n_slots <= 0) return;
        const long long i0 = (long long) BID_X * 256 + LID_X;
        const long long st = (long long) 64 * 256;
        for (long long i = i0; i < n_blocks; i += st)
            table[i] = (int) (i % n_slots);
    }
)

ACE_KERNEL(ace_prefill_kv_append,
    void ace_prefill_kv_append(strata_ace_prefill_kv_append_args_t a) {
        const float* K = a.K;
        const float* V = a.V;
        long long pos0 = a.pos0;
        const int* table = a.table;
        long long page_size = a.page_size;
        unsigned short* k_pool = a.k_pool;
        unsigned short* v_pool = a.v_pool;
        signed char* k_q = a.k_q;
        signed char* v_q = a.v_q;
        unsigned short* k_scale = a.k_scale;
        unsigned short* v_scale = a.v_scale;
        unsigned short* host_k_pool = a.host_k_pool;
        unsigned short* host_v_pool = a.host_v_pool;
        signed char* host_k_q = a.host_k_q;
        signed char* host_v_q = a.host_v_q;
        unsigned short* host_k_scale = a.host_k_scale;
        unsigned short* host_v_scale = a.host_v_scale;
        unsigned short* stage_k_pool = a.stage_k_pool;
        unsigned short* stage_v_pool = a.stage_v_pool;
        signed char* stage_k_q = a.stage_k_q;
        signed char* stage_v_q = a.stage_v_q;
        unsigned short* stage_k_scale = a.stage_k_scale;
        unsigned short* stage_v_scale = a.stage_v_scale;
        long long ld_kv = a.ld_kv;
        int storage = a.storage;
        const long long t = BID_X;
        const int kvh = BID_Y;
        const int g = BID_Z >> 1;
        const int is_v = BID_Z & 1;
        const int d = g * 64 + LID_X;
        const float x = (is_v ? V : K)[t * ld_kv + (long long)kvh * 256 + d];
        const long long pos = pos0 + t;
        const long long page = table[pos / page_size];
        const long long row = (page * 2 + kvh) * page_size + (pos % page_size);
        const long long row_id = ((pos / page_size) * 2 + kvh) * page_size + (pos % page_size);
        if (k_pool != 0) {
            unsigned short h;
            if (storage == 2) {
                const unsigned int u = (unsigned int)__float_as_uint(x);
                h = (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
            } else {
                h = __half_as_ushort(__float2half_rn(x));
            }
            if (page >= 0) (is_v ? v_pool : k_pool)[row * 256 + d] = h;
            if (host_k_pool != 0) (is_v ? host_v_pool : host_k_pool)[row_id * 256 + d] = h;
            if (stage_k_pool != 0) (is_v ? stage_v_pool : stage_k_pool)[row_id * 256 + d] = h;
            return;
        }
        float amax = fabsf(x);
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, k_shuffle_xor(amax, o));
        ACE_SHARED(float, wm, 2);
        if ((LID_X & 31) == 0) wm[LID_X >> 5] = amax;
        BARRIER();
        amax = fmaxf(wm[0], wm[1]);
        const float denom = 127.0f;
        const unsigned short sb = __half_as_ushort(__float2half_rn(amax / denom));
        const float sf = __half2float(__ushort_as_half(sb));
        int q = 0;
        if (sf > 0.0f) { q = (int)__float2int_rn(x / sf); q = q < -127 ? -127 : (q > 127 ? 127 : q); }
        if (page >= 0) {
            (is_v ? v_q : k_q)[row * 256 + d] = (signed char)q;
            if (LID_X == 0) (is_v ? v_scale : k_scale)[row * 4 + g] = sb;
        }
        if (host_k_q != 0) {
            (is_v ? host_v_q : host_k_q)[row_id * 256 + d] = (signed char)q;
            if (LID_X == 0) (is_v ? host_v_scale : host_k_scale)[row_id * 4 + g] = sb;
        }
        if (stage_k_q != 0) {
            (is_v ? stage_v_q : stage_k_q)[row_id * 256 + d] = (signed char)q;
            if (LID_X == 0) (is_v ? stage_v_scale : stage_k_scale)[row_id * 4 + g] = sb;
        }
    }
)

ace_kernel_t strata_ace_get_attn_part(void) { return _ace_get_ace_attn_part(); }

ace_kernel_t strata_ace_get_qsa_norm256(void) { return _ace_get_ace_qsa_norm256(); }

ace_kernel_t strata_ace_get_kv_append_q8(void) { return _ace_get_ace_kv_append_q8(); }

ace_kernel_t strata_ace_get_kv_gather_q8(void) { return _ace_get_ace_kv_gather_q8(); }

ace_kernel_t strata_ace_get_indexer_key_append(void) { return _ace_get_ace_indexer_key_append(); }

ace_kernel_t strata_ace_get_norm_rope_qk(void) { return _ace_get_ace_norm_rope_qk(); }

ace_kernel_t strata_ace_get_kv_ring(void) { return _ace_get_ace_kv_ring(); }

ace_kernel_t strata_ace_get_attn_merge(void) { return _ace_get_ace_attn_merge(); }

ace_kernel_t strata_ace_get_qsa_kv_append16(void) { return _ace_get_ace_qsa_kv_append16(); }

ace_kernel_t strata_ace_get_qsa_kv_append_steps16(void) { return _ace_get_ace_qsa_kv_append_steps16(); }

ace_kernel_t strata_ace_get_qsa_attn_chunk_f16(void) { return _ace_get_ace_qsa_attn_chunk_f16(); }

ace_kernel_t strata_ace_get_qsa_attn_chunk_q8(void) { return _ace_get_ace_qsa_attn_chunk_q8(); }

ace_kernel_t strata_ace_get_qsa_attn_merge(void) { return _ace_get_ace_qsa_attn_merge(); }

ace_kernel_t strata_ace_get_kv_resolve(void) { return _ace_get_ace_kv_resolve(); }

ace_kernel_t strata_ace_get_kv_copy(void) { return _ace_get_ace_kv_copy(); }

ace_kernel_t strata_ace_get_kv_reset(void) { return _ace_get_ace_kv_reset(); }

ace_kernel_t strata_ace_get_qsa_norm_grouped256(void) { return _ace_get_ace_qsa_norm_grouped256(); }

ace_kernel_t strata_ace_get_ring_table(void) { return _ace_get_ace_ring_table(); }

ace_kernel_t strata_ace_get_prefill_kv_append(void) { return _ace_get_ace_prefill_kv_append(); }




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

ace_kernel_t strata_ace_get_append_tail(void) { return _ace_get_ace_append_tail(); }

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

ace_kernel_t strata_ace_get_append(void) { return _ace_get_ace_append(); }

ACE_KERNEL(ace_append_first,
    void ace_append_first(const float* raw, const float* gamma, float epsilon, float* dead,
                          float* pooled, float theta_scale, float freq_scale, float corr_low,
                          float corr_high, float ext_factor, float mscale, const int* mtab,
                          strata_ace_ropetab_t rt, signed char* pooled_q8, unsigned int* pooled_q8_meta,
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

ace_kernel_t strata_ace_get_append_first(void) { return _ace_get_ace_append_first(); }

ACE_KERNEL(ace_append_blocks,
    void ace_append_blocks(const float* raw, long long n, long long p0, int pos_base,
                           const float* gamma, float epsilon, const float* tail, const float* dead_in,
                           float* pooled, int* block_pos, long long first_block, long long last_block,
                           float theta_scale, float freq_scale, float corr_low, float corr_high,
                           float ext_factor, float mscale, const int* mtab, strata_ace_ropetab_t rt,
                           signed char* pooled_q8, unsigned int* pooled_q8_meta, const int* page_table) {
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

ace_kernel_t strata_ace_get_append_blocks(void) { return _ace_get_ace_append_blocks(); }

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

ace_kernel_t strata_ace_get_append_layers(void) { return _ace_get_ace_append_layers(); }

