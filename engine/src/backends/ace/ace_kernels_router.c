/* router_top10(softmax/top-k/renormalize) 的 ACE 实现。
 * 语义与原生 router_top10_wave_kernel 一致：每个 token 一个 64 线程块，
 * p = softmax(全部专家)（double 求和，升序），稳定 top-k（同值取小索引），
 * 权重和下限 clamp 2^-14 后归一化。全程用共享内存 + BARRIER，便于 ACE 各后端统一执行。 */
#include "ace.h"
#include <math.h>

ACE_KERNEL(ace_router_top10_wave,
    void ace_router_top10_wave(const float* logits, int n_tokens, int n_expert, int k,
                               int* ids, float* weights) {
        ACE_SHARED(double, s_ex, 512);
        ACE_SHARED(double, s_sum, 1);
        ACE_SHARED(float, s_bv, 64);
        ACE_SHARED(int, s_bi, 64);
        ACE_SHARED(float, s_best_v, 1);
        ACE_SHARED(int, s_best_i, 1);
        const int t = BID_X;
        if (t >= n_tokens) return;
        const int lane = LID_X;
        if (lane >= 64) return;
        const int rw_per = 8;
        const float* l = logits + (size_t) t * (size_t) n_expert;
        float lv[8];
        float mx = strata_ace_u32_as_f32(0xff800000u);
        for (int j = 0; j < rw_per; ++j) {
            const int e = lane + 64 * j;
            lv[j] = e < n_expert ? l[(size_t) e] : strata_ace_u32_as_f32(0xff800000u);
            if (lv[j] > mx) mx = lv[j];
        }
        s_bv[lane] = mx;
        BARRIER();
        if (lane == 0) {
            float m = s_bv[0];
            for (int i = 1; i < 64; ++i) if (s_bv[i] > m) m = s_bv[i];
            s_best_v[0] = m;
        }
        BARRIER();
        mx = s_best_v[0];
        for (int j = 0; j < rw_per; ++j) {
            const int e = lane + 64 * j;
            if (e < n_expert) s_ex[e] = exp((double) lv[j] - (double) mx);
        }
        BARRIER();
        if (lane == 0) {
            double sum = 0.0;
            for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
            s_sum[0] = sum;
        }
        BARRIER();
        const float inv = (float) (1.0 / s_sum[0]);
        float p[8];
        for (int j = 0; j < rw_per; ++j) {
            const int e = lane + 64 * j;
            p[j] = e < n_expert ? (float) (s_ex[e] * inv) : strata_ace_u32_as_f32(0xff800000u);
        }
        unsigned int taken = 0;
        for (int i = 0; i < k; ++i) {
            float bv = strata_ace_u32_as_f32(0xff800000u);
            int bi = n_expert;
            for (int j = 0; j < rw_per; ++j) {
                const int e = lane + 64 * j;
                if (e >= n_expert || ((taken >> j) & 1u)) continue;
                if (p[j] > bv || (p[j] == bv && e < bi)) { bv = p[j]; bi = e; }
            }
            s_bv[lane] = bv;
            s_bi[lane] = bi;
            BARRIER();
            if (lane == 0) {
                float wv = s_bv[0];
                int wi = s_bi[0];
                for (int q = 1; q < 64; ++q) {
                    const float ov = s_bv[q];
                    const int oi = s_bi[q];
                    if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
                }
                s_best_v[0] = wv;
                s_best_i[0] = wi;
            }
            BARRIER();
            const float w = s_best_v[0];
            const int idx = s_best_i[0];
            if (idx >= n_expert) break;
            if ((idx & 63) == lane) taken |= 1u << (idx >> 6);
            if (lane == 0) {
                ids[(size_t) t * (size_t) k + (size_t) i] = idx;
                weights[(size_t) t * (size_t) k + (size_t) i] = w;
            }
            BARRIER();
        }
        if (lane == 0) {
            double s = 0.0;
            for (int i = 0; i < k; ++i) s += (double) weights[(size_t) t * (size_t) k + (size_t) i];
            const double sc = s > 6.103515625e-05 ? s : 6.103515625e-05;
            for (int i = 0; i < k; ++i)
                weights[(size_t) t * (size_t) k + (size_t) i] =
                    (float) ((double) weights[(size_t) t * (size_t) k + (size_t) i] / sc);
        }
    }
)

ace_kernel_t strata_ace_get_ace_router_top10_wave(void) { return _ace_get_ace_router_top10_wave(); }
