/* 由混合 ACE_KERNEL 编译单元按模块拆分：模块私有 ACE 内核与 getter。 */
#include "ace.h"
#include <math.h>
extern "C" int strata_ace_prefill_f16_active(void);

ACE_KERNEL(ace_bf16_mmvf_multi256_nt8,
    void ace_bf16_mmvf_multi256_nt8(const float* x, long long ldx,
                                    const unsigned short* w, float* y,
                                    long long ldy, int n_in, int n_tok, int fast) {
        const int t = LID_X;
        const unsigned int* weights2 = (const unsigned int*)(w + (long long)BID_X * n_in);
        ACE_SHARED(float, partials, 256);
        if (t < 32) {
            for (int k = 0; k < 8; ++k) partials[k * 32 + t] = 0.0f;
        }
        BARRIER();
        float acc[8];
        for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
        if ((fast & 4) != 0 && n_in == 2048) {
            /* 展开顺序与原生相同：外层 qq，内层 k */
            for (int qq = 0; qq < 4; ++qq) {
                const unsigned int weight = weights2[t + qq * 256];
                const float w0 = strata_ace_u32_as_f32((weight & 0xffffu) << 16);
                const float w1 = strata_ace_u32_as_f32(weight & 0xffff0000u);
                for (int k = 0; k < 8; ++k) {
                    if (k < n_tok) {
                        const long long at = (long long)k * ldx + (t + qq * 256) * 2;
                        acc[k] = k_fma(w0, x[at], acc[k]);
                        acc[k] = k_fma(w1, x[at + 1], acc[k]);
                    }
                }
            }
        } else if (fast != 0 && n_in == 2560) {
            for (int qq = 0; qq < 5; ++qq) {
                const unsigned int weight = weights2[t + qq * 256];
                const float w0 = strata_ace_u32_as_f32((weight & 0xffffu) << 16);
                const float w1 = strata_ace_u32_as_f32(weight & 0xffff0000u);
                for (int k = 0; k < 8; ++k) {
                    if (k < n_tok) {
                        const long long at = (long long)k * ldx + (t + qq * 256) * 2;
                        acc[k] = k_fma(w0, x[at], acc[k]);
                        acc[k] = k_fma(w1, x[at + 1], acc[k]);
                    }
                }
            }
        } else {
            for (int pair = t; pair < n_in / 2; pair += 256) {
                const unsigned int weight = weights2[pair];
                const float w0 = strata_ace_u32_as_f32((weight & 0xffffu) << 16);
                const float w1 = strata_ace_u32_as_f32(weight & 0xffff0000u);
                for (int k = 0; k < 8; ++k) {
                    if (k < n_tok) {
                        const long long at = (long long)k * ldx + pair * 2;
                        acc[k] = k_fma(w0, x[at], acc[k]);
                        acc[k] = k_fma(w1, x[at + 1], acc[k]);
                    }
                }
            }
        }
        for (int k = 0; k < 8; ++k) {
            if (k < n_tok) acc[k] = strata_ace_warp_sum_xor(acc[k]);
        }
        if ((t & 31) == 0) {
            for (int k = 0; k < 8; ++k) {
                if (k < n_tok) partials[k * 32 + t / 32] = acc[k];
            }
        }
        BARRIER();
        if (t < 32) {
            for (int k = 0; k < 8; ++k) {
                if (k < n_tok) acc[k] = strata_ace_warp_sum_xor(partials[k * 32 + t]);
            }
        }
        if (t == 0) {
            for (int k = 0; k < 8; ++k) {
                if (k < n_tok) y[(long long)k * ldy + BID_X] = acc[k];
            }
        }
    }
)

ACE_KERNEL(ace_bf16_mmvf256,
    void ace_bf16_mmvf256(const float* x, const unsigned short* w, float* y,
                          int n_in, int fast, int n_out) {
        if ((int)BID_X >= n_out) return;
        const int t = LID_X;
        const unsigned int* weights2 = (const unsigned int*)(w + (long long)BID_X * n_in);
        ACE_SHARED(float, partials, 32);
        if (t < 32) partials[t] = 0.0f;
        BARRIER();
        float acc = 0.0f;
        if ((fast & 4) != 0 && n_in == 2048) {
            unsigned int wv[4];
            float xv[8];
            for (int qq = 0; qq < 4; ++qq) {
                wv[qq] = weights2[t + qq * 256];
                xv[2 * qq] = x[(t + qq * 256) * 2];
                xv[2 * qq + 1] = x[(t + qq * 256) * 2 + 1];
            }
            for (int qq = 0; qq < 4; ++qq) {
                acc = k_fma(strata_ace_u32_as_f32((wv[qq] & 0xffffu) << 16), xv[2 * qq], acc);
                acc = k_fma(strata_ace_u32_as_f32(wv[qq] & 0xffff0000u), xv[2 * qq + 1], acc);
            }
        } else if (fast != 0 && n_in == 2560) {
            unsigned int wv[5];
            float xv[10];
            for (int qq = 0; qq < 5; ++qq) {
                wv[qq] = weights2[t + qq * 256];
                xv[2 * qq] = x[(t + qq * 256) * 2];
                xv[2 * qq + 1] = x[(t + qq * 256) * 2 + 1];
            }
            for (int qq = 0; qq < 5; ++qq) {
                acc = k_fma(strata_ace_u32_as_f32((wv[qq] & 0xffffu) << 16), xv[2 * qq], acc);
                acc = k_fma(strata_ace_u32_as_f32(wv[qq] & 0xffff0000u), xv[2 * qq + 1], acc);
            }
        } else {
            for (int pair = t; pair < n_in / 2; pair += 256) {
                const unsigned int weight = weights2[pair];
                acc = k_fma(strata_ace_u32_as_f32((weight & 0xffffu) << 16), x[pair * 2], acc);
                acc = k_fma(strata_ace_u32_as_f32(weight & 0xffff0000u), x[pair * 2 + 1], acc);
            }
        }
        acc = strata_ace_warp_sum_xor(acc);
        if ((t & 31) == 0) partials[t / 32] = acc;
        BARRIER();
        if (t < 32) acc = strata_ace_warp_sum_xor(partials[t]);
        if (t == 0) y[BID_X] = acc;
    }
)

ace_kernel_t strata_ace_get_bf16_mmvf_multi256_nt8(void) { return _ace_get_ace_bf16_mmvf_multi256_nt8(); }

ace_kernel_t strata_ace_get_bf16_mmvf256(void) { return _ace_get_ace_bf16_mmvf256(); }

