/* 由 ace_kernels_tq.c 按模块拆分：模块私有 ACE 内核与 getter。 */
#include "ace.h"
#include <math.h>

ACE_KERNEL(ace_bf16_mmvf_multi256_nt2,
    void ace_bf16_mmvf_multi256_nt2(const float* x, long long ldx,
                                     const unsigned short* w, float* y,
                                     long long ldy, int n_in, int n_tok, int fast) {
        (void)n_tok;  /* EXACT_T=true: 2 tokens always processed */
        const int t = LID_X;
        const unsigned int* weights2 = (const unsigned int*)(w + (long long)BID_X * n_in);
        ACE_SHARED(float, partials, 64);  /* partials[2][32] flattened */
        if (t < 32) { partials[t] = 0.0f; partials[32 + t] = 0.0f; }
        BARRIER();
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if ((fast & 4) != 0 && n_in == 2048) {
            unsigned int wv[4];
            float x0v[8];
            float x1v[8];
            for (int qq = 0; qq < 4; ++qq) {
                wv[qq] = weights2[t + qq * 256];
                x0v[2 * qq] = x[(t + qq * 256) * 2];
                x0v[2 * qq + 1] = x[(t + qq * 256) * 2 + 1];
                x1v[2 * qq] = x[ldx + (t + qq * 256) * 2];
                x1v[2 * qq + 1] = x[ldx + (t + qq * 256) * 2 + 1];
            }
            for (int qq = 0; qq < 4; ++qq) {
                float wf0 = strata_ace_u32_as_f32((wv[qq] & 0xffffu) << 16);
                float wf1 = strata_ace_u32_as_f32(wv[qq] & 0xffff0000u);
                acc0 = k_fma(wf0, x0v[2 * qq], acc0);
                acc0 = k_fma(wf1, x0v[2 * qq + 1], acc0);
                acc1 = k_fma(wf0, x1v[2 * qq], acc1);
                acc1 = k_fma(wf1, x1v[2 * qq + 1], acc1);
            }
        } else if (fast != 0 && n_in == 2560) {
            unsigned int wv[5];
            float x0v[10];
            float x1v[10];
            for (int qq = 0; qq < 5; ++qq) {
                wv[qq] = weights2[t + qq * 256];
                x0v[2 * qq] = x[(t + qq * 256) * 2];
                x0v[2 * qq + 1] = x[(t + qq * 256) * 2 + 1];
                x1v[2 * qq] = x[ldx + (t + qq * 256) * 2];
                x1v[2 * qq + 1] = x[ldx + (t + qq * 256) * 2 + 1];
            }
            for (int qq = 0; qq < 5; ++qq) {
                float wf0 = strata_ace_u32_as_f32((wv[qq] & 0xffffu) << 16);
                float wf1 = strata_ace_u32_as_f32(wv[qq] & 0xffff0000u);
                acc0 = k_fma(wf0, x0v[2 * qq], acc0);
                acc0 = k_fma(wf1, x0v[2 * qq + 1], acc0);
                acc1 = k_fma(wf0, x1v[2 * qq], acc1);
                acc1 = k_fma(wf1, x1v[2 * qq + 1], acc1);
            }
        } else {
            for (int pair = t; pair < n_in / 2; pair += 256) {
                const unsigned int weight = weights2[pair];
                float wf0 = strata_ace_u32_as_f32((weight & 0xffffu) << 16);
                float wf1 = strata_ace_u32_as_f32(weight & 0xffff0000u);
                acc0 = k_fma(wf0, x[pair * 2], acc0);
                acc0 = k_fma(wf1, x[pair * 2 + 1], acc0);
                acc1 = k_fma(wf0, x[ldx + pair * 2], acc1);
                acc1 = k_fma(wf1, x[ldx + pair * 2 + 1], acc1);
            }
        }
        /* per-token warp sum + block reduce */
        acc0 = strata_ace_warp_sum_xor(acc0);
        acc1 = strata_ace_warp_sum_xor(acc1);
        if ((t & 31) == 0) { partials[t / 32] = acc0; partials[32 + t / 32] = acc1; }
        BARRIER();
        if (t < 32) {
            acc0 = strata_ace_warp_sum_xor(partials[t]);
            acc1 = strata_ace_warp_sum_xor(partials[32 + t]);
        }
        if (t == 0) {
            y[BID_X] = acc0;
            y[ldy + BID_X] = acc1;
        }
    }
)

#define DEF_BF16_MMVF_MULTI(NT) \
ACE_KERNEL(ace_bf16_mmvf_multi256_nt##NT, \
    void ace_bf16_mmvf_multi256_nt##NT(const float* x, long long ldx, \
                                     const unsigned short* w, float* y, \
                                     long long ldy, int n_in, int n_tok, int fast) { \
        (void)n_tok; \
        const int t = LID_X; \
        const unsigned int* weights2 = (const unsigned int*)(w + (long long)BID_X * n_in); \
        ACE_SHARED(float, partials, 256); \
        if (t < 32) { for (int k = 0; k < NT; ++k) partials[k * 32 + t] = 0.0f; } \
        BARRIER(); \
        float acc[NT]; \
        for (int k = 0; k < NT; ++k) acc[k] = 0.0f; \
        if ((fast & 4) != 0 && n_in == 2048) { \
            for (int qq = 0; qq < 4; ++qq) { \
                const unsigned int weight = weights2[t + qq * 256]; \
                const float w0 = strata_ace_u32_as_f32((weight & 0xffffu) << 16); \
                const float w1 = strata_ace_u32_as_f32(weight & 0xffff0000u); \
                for (int k = 0; k < NT; ++k) { \
                    const float* xk = x + (size_t)k * (size_t)ldx; \
                    acc[k] = k_fma(w0, xk[(t + qq * 256) * 2], acc[k]); \
                    acc[k] = k_fma(w1, xk[(t + qq * 256) * 2 + 1], acc[k]); \
                } \
            } \
        } else if (fast != 0 && n_in == 2560) { \
            for (int qq = 0; qq < 5; ++qq) { \
                const unsigned int weight = weights2[t + qq * 256]; \
                const float w0 = strata_ace_u32_as_f32((weight & 0xffffu) << 16); \
                const float w1 = strata_ace_u32_as_f32(weight & 0xffff0000u); \
                for (int k = 0; k < NT; ++k) { \
                    const float* xk = x + (size_t)k * (size_t)ldx; \
                    acc[k] = k_fma(w0, xk[(t + qq * 256) * 2], acc[k]); \
                    acc[k] = k_fma(w1, xk[(t + qq * 256) * 2 + 1], acc[k]); \
                } \
            } \
        } else { \
            for (int pair = t; pair < n_in / 2; pair += 256) { \
                const unsigned int weight = weights2[pair]; \
                const float w0 = strata_ace_u32_as_f32((weight & 0xffffu) << 16); \
                const float w1 = strata_ace_u32_as_f32(weight & 0xffff0000u); \
                for (int k = 0; k < NT; ++k) { \
                    const float* xk = x + (size_t)k * (size_t)ldx; \
                    acc[k] = k_fma(w0, xk[pair * 2], acc[k]); \
                    acc[k] = k_fma(w1, xk[pair * 2 + 1], acc[k]); \
                } \
            } \
        } \
        for (int k = 0; k < NT; ++k) acc[k] = strata_ace_warp_sum_xor(acc[k]); \
        if ((t & 31) == 0) { for (int k = 0; k < NT; ++k) partials[k * 32 + t / 32] = acc[k]; } \
        BARRIER(); \
        if (t < 32) { for (int k = 0; k < NT; ++k) acc[k] = strata_ace_warp_sum_xor(partials[k * 32 + t]); } \
        if (t == 0) { for (int k = 0; k < NT; ++k) y[(size_t)k * (size_t)ldy + BID_X] = acc[k]; } \
    } \
)
DEF_BF16_MMVF_MULTI(3)
DEF_BF16_MMVF_MULTI(4)
DEF_BF16_MMVF_MULTI(5)
DEF_BF16_MMVF_MULTI(6)
#undef DEF_BF16_MMVF_MULTI

ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt2(void) { return _ace_get_ace_bf16_mmvf_multi256_nt2(); }

ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt3(void) { return _ace_get_ace_bf16_mmvf_multi256_nt3(); }

ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt4(void) { return _ace_get_ace_bf16_mmvf_multi256_nt4(); }

ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt5(void) { return _ace_get_ace_bf16_mmvf_multi256_nt5(); }

ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt6(void) { return _ace_get_ace_bf16_mmvf_multi256_nt6(); }

