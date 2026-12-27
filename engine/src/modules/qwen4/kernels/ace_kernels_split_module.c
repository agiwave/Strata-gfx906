/* 由混合 ACE_KERNEL 编译单元按模块拆分：模块私有 ACE 内核与 getter。 */
#include "ace.h"
#include <math.h>
extern "C" int strata_ace_prefill_f16_active(void);

ACE_KERNEL(ace_apply_rope,
    void ace_apply_rope(const float* x, float* out, int rows, int width, int n_rot,
                        float theta_scale, float freq_scale, float corr_low, float corr_high,
                        float ext_factor, float mscale, const int* positions,
                        const int* mtab, strata_ace_ropetab_t rt) {
        (void)rt;
        const int row = BID_Y;
        const int pair = BID_X * BSIZE_X + LID_X;
        if (row >= rows || pair >= width / 2) return;
        const long long start = (long long)row * width;
        if (pair >= n_rot / 2) {
            if (x != out) {
                out[start + 2 * pair] = x[start + 2 * pair];
                out[start + 2 * pair + 1] = x[start + 2 * pair + 1];
            }
            return;
        }
        int posv = positions[row];
        if (mtab != nullptr) posv = mtab[(long long)posv * 3 + (pair % 3)];
        const float theta_extrap = (float)posv * kpow(theta_scale, (float)pair);
        const float theta_interp = freq_scale * theta_extrap;
        float theta = theta_interp;
        float mag = mscale;
        if (ext_factor != 0.0f) {
            const float span = corr_high - corr_low;
            const float denom = span > 0.001f ? span : 0.001f;
            const float yy = ((float)pair - corr_low) / denom;
            const float cc = yy < 0.0f ? 0.0f : (yy > 1.0f ? 1.0f : yy);
            const float mix = (1.0f - cc) * ext_factor;
            theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
            mag = mag * (1.0f + 0.1f * klog(1.0f / freq_scale));
        }
        const float cval = cosf(theta) * mag;
        const float sval = sinf(theta) * mag;
        const float a = x[start + pair];
        const float b = x[start + pair + n_rot / 2];
        out[start + pair] = a * cval - b * sval;
        out[start + pair + n_rot / 2] = a * sval + b * cval;
    }
)

ACE_KERNEL(ace_rms_rope_rows,
    void ace_rms_rope_rows(const float* in, long long in_ts, long long in_hs, float* out,
                           long long out_ts, const float* w, long long heads, long long dim,
                           float eps, long long pos0, float theta_scale, float freq_scale,
                           float corr_low, float corr_high, float ext_factor, float mscale,
                           const int* mtab, strata_ace_ropetab_t rt) {
        (void)rt;
        ACE_SHARED(float, sh, 32);
        ACE_SHARED(float, sv, 256);
        const long long row = BID_X;
        const long long t = row / heads;
        const long long h = row % heads;
        const int tid = LID_X;
        const float x = tid < dim ? in[t * in_ts + h * in_hs + tid] : 0.0f;
        float ss = x * x;
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
        asm volatile("" : "+v"(ss));
#elif defined(__CUDACC__)
        asm volatile("mov.f32 %0, %1;" : "=f"(ss) : "f"(ss));
#else
        ss = strata_ace_fmul_rn(x, x);
#endif
        const int lane = tid & 31;
        const int warp = tid >> 5;
        float red = strata_ace_warp_sum_xor(ss);
        BARRIER();
        if (lane == 0) sh[warp] = red;
        BARRIER();
        const int nw = (BSIZE_X + 31) >> 5;
        float tt = tid < nw ? sh[tid] : 0.0f;
        if (warp == 0) tt = strata_ace_warp_sum_xor(tt);
        if (tid == 0) sh[0] = tt;
        BARRIER();
        const float sum = sh[0];
        const float sc = krsqrt(sum / (float)dim + eps);
        if (tid < dim) sv[tid] = sc * x * w[tid];
        BARRIER();
        float* o = out + t * out_ts + h * dim;
        if (tid < 32) {
            const int pair = tid;
            int posv = (int)(pos0 + t);
            if (mtab != nullptr) posv = mtab[(long long)posv * 3 + (pair % 3)];
            const float theta_extrap = (float)posv * kpow(theta_scale, (float)pair);
            const float theta_interp = freq_scale * theta_extrap;
            float theta = theta_interp;
            float mag = mscale;
            if (ext_factor != 0.0f) {
                const float span = corr_high - corr_low;
                const float denom = span > 0.001f ? span : 0.001f;
                const float yy = ((float)pair - corr_low) / denom;
                const float cc = yy < 0.0f ? 0.0f : (yy > 1.0f ? 1.0f : yy);
                const float mix = (1.0f - cc) * ext_factor;
                theta = theta_interp * (1.0f - mix) + theta_extrap * mix;
                mag = mag * (1.0f + 0.1f * klog(1.0f / freq_scale));
            }
            const float cval = cosf(theta) * mag;
            const float sval = sinf(theta) * mag;
            const float a = sv[pair];
            const float b = sv[pair + 32];
            o[pair] = a * cval - b * sval;
            o[pair + 32] = a * sval + b * cval;
        } else if (tid >= 64 && tid < dim) {
            o[tid] = sv[tid];
        }
    }
)

ACE_KERNEL(ace_select_walk,
    void ace_select_walk(const float* pair_sc, const int* tok, int rows,
                         int* out_tok, float* out_prob) {
        if (LID_X != 0) return;
        int b = 0;
        for (int i = 0; i < rows; ++i) {
            const float* sc = pair_sc + b * 16;
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < 16; ++j)
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            float z = 0.0f;
            for (int j = 0; j < 16; ++j) z += strata_ace_exp_fast(sc[j] - bv);
            out_tok[i] = tok[i * 16 + bj];
            out_prob[i] = 1.0f / z;
            b = 1 + i * 16 + bj;
        }
    }
)

ACE_KERNEL(ace_conv_residual_batch,
    void ace_conv_residual_batch(const float* history, const float* normalized,
                                 const unsigned short* weights, float* hidden,
                                 const float* gated, int ntok) {
        const long long i = (long long)BID_X * BSIZE_X + LID_X;
        if (i >= (long long)ntok * 8192) return;
        const int t = (int)(i / 8192);
        const int c = (int)(i % 8192);
        float sum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const int p = t - 9 + 3 * k;
            const float x = p >= 0 ? normalized[(long long)p * 8192 + c]
                                   : history[(long long)c * 9 + (9 + p)];
            const float wk = k_f16_to_f32(weights[(long long)c * 4 + k]);
            const float term = strata_ace_fmul_rn(x, wk);
            sum = k == 0 ? term : strata_ace_fadd_rn(sum, term);
        }
        const float activation = sum / (1.0f + strata_ace_exp_acc(-sum));
        hidden[i] = strata_ace_fadd_rn(hidden[i], strata_ace_fadd_rn(gated[i], activation));
    }
)

ace_kernel_t strata_ace_get_apply_rope(void) { return _ace_get_ace_apply_rope(); }

ace_kernel_t strata_ace_get_rms_rope_rows(void) { return _ace_get_ace_rms_rope_rows(); }

ace_kernel_t strata_ace_get_select_walk(void) { return _ace_get_ace_select_walk(); }

ace_kernel_t strata_ace_get_conv_residual_batch(void) { return _ace_get_ace_conv_residual_batch(); }

