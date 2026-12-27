/* 由混合 ACE_KERNEL 编译单元按模块拆分：模块私有 ACE 内核与 getter。 */
#include "ace.h"
#include <math.h>
extern "C" int strata_ace_prefill_f16_active(void);

ACE_KERNEL(ace_prefill_gdn_conv_hist,
    typedef struct {
        float* hist;
        const float* qkv;
        long long nT;
        long long qkv_ld;
        int C;
    } strata_ace_pconv_hist_t;
    void ace_prefill_gdn_conv_hist(strata_ace_pconv_hist_t a) {
        const int c = BID_X * 128 + LID_X;
        if (c >= a.C) return;
        long long t0 = a.nT - 3;
        long long t1 = a.nT - 2;
        long long t2 = a.nT - 1;
        const float v0 = t0 >= 0 ? a.qkv[t0 * a.qkv_ld + c] : a.hist[c * 3 + (int)(t0 + 3)];
        const float v1 = t1 >= 0 ? a.qkv[t1 * a.qkv_ld + c] : a.hist[c * 3 + (int)(t1 + 3)];
        const float v2 = t2 >= 0 ? a.qkv[t2 * a.qkv_ld + c] : a.hist[c * 3 + (int)(t2 + 3)];
        a.hist[c * 3] = v0;
        a.hist[c * 3 + 1] = v1;
        a.hist[c * 3 + 2] = v2;
    }
)

ACE_KERNEL(ace_prefill_gdn_conv_l2,
    typedef struct {
        const float* hist;
        const float* qkv;
        const float* w;
        float* h;
        long long nT;
        float eps;
        int C;
        int HK;
    } strata_ace_pconv_l2_t;
    void ace_prefill_gdn_conv_l2(strata_ace_pconv_l2_t a) {
        ACE_SHARED(float, part, 16 * 4);
        const int c = BID_X * 128 + LID_X;
        if (c >= a.C) return;
        const long long t0 = (long long)BID_Y * 64;
        if (t0 >= a.nT) return;
        const long long t1 = (t0 + 64 < a.nT) ? t0 + 64 : a.nT;
        const float w0 = a.w[c * 4];
        const float w1 = a.w[c * 4 + 1];
        const float w2 = a.w[c * 4 + 2];
        const float w3 = a.w[c * 4 + 3];
        float v0 = (t0 - 3 >= 0) ? a.qkv[(t0 - 3) * a.C + c] : a.hist[c * 3 + (int)(t0)];
        float v1 = (t0 - 2 >= 0) ? a.qkv[(t0 - 2) * a.C + c] : a.hist[c * 3 + (int)(t0 + 1)];
        float v2 = (t0 - 1 >= 0) ? a.qkv[(t0 - 1) * a.C + c] : a.hist[c * 3 + (int)(t0 + 2)];
        for (long long t = t0; t < t1; ++t) {
            const float x = a.qkv[t * a.C + c];
            const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
            a.h[t * a.C + c] = s / (1.0f + strata_ace_exp_fast(-s));
            v0 = v1;
            v1 = v2;
            v2 = x;
        }
        if (BID_X >= 2 * a.HK) return;
        const int lane = LID_X & 31;
        const int warp = LID_X >> 5;
        for (long long tb = t0; tb < t1; tb += 16) {
            const int n = (int)((t1 - tb < 16) ? (t1 - tb) : 16);
            for (int j = 0; j < n; ++j) {
                const float v = a.h[(tb + j) * a.C + c];
                const float vv = strata_ace_fmul_rn(v, v);
                const float vp = strata_ace_shfl_xor(vv, 16);
                float sq = strata_ace_fmadd_rn(v, v, vp);
                for (int o = 8; o > 0; o >>= 1)
                    sq = strata_ace_fadd_rn(sq, strata_ace_shfl_xor(sq, o));
                if (lane == 0) part[j * 4 + warp] = sq;
            }
            BARRIER();
            for (int j = 0; j < n; ++j) {
                const float ss = part[j * 4] + part[j * 4 + 1] + part[j * 4 + 2] + part[j * 4 + 3];
                a.h[(tb + j) * a.C + c] = a.h[(tb + j) * a.C + c] * krsqrt(ss + a.eps);
            }
            BARRIER();
        }
    }
)

ace_kernel_t strata_ace_get_prefill_gdn_conv_hist(void) { return _ace_get_ace_prefill_gdn_conv_hist(); }

ace_kernel_t strata_ace_get_prefill_gdn_conv_l2(void) { return _ace_get_ace_prefill_gdn_conv_l2(); }

