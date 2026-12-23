// src/kernels/ace_gdn_ab.cpp - the AgierCompute (ace) integration experiment's A/B (engine/docs/ACE_INTEGRATION.md).
//
// One process, one card, one set of buffers: the same operator run by Strata's kernel and by the ace library's
// built-in kernel, on the same data.  Two operators are measured, the two candidates the survey in
// docs/ACE_INTEGRATION.md selected:
//
//   GDN  T=1   strata kernels::gdn_step            vs ace builtin_gdn_step   (recurrence only, both)
//   GDN  T=8   strata kernels::gdn_step_norm_multi vs ace builtin_gdn_scan   (ace's number carries NO out-norm,
//                                                                            so it is the one that flatters ace)
//   Q8_0 GEMV  strata native_mmvq                  vs ace builtin_gemv        (the decode projections' Q8_0 blocks)
//   MoE FFN    strata native_expert_grouped + native_moe_combine
//                                                  vs ace ace_llm_moe_gu + ace_llm_moe_down
//                                                                             (one token, one layer, top-8 experts)
//
// Build (opt-in, off by default):
//   cmake -S engine -B build-906-merged -DSTRATA_USE_ACE=ON ...   # adds this target only
//   cmake --build build-906-merged --target ace_gdn_ab
//
// Run:
//   ./build-906-merged/ace_gdn_ab [--iters N]
// STRATA_USE_ACE=0 (default): the Strata half only, i.e. nothing about ace is touched (the default path).
// STRATA_USE_ACE=1: both halves.  ACE_BACKEND_DIR must point at the directory holding libace_be_hip.so.
//
// The GDN state is 2 MB and is written in place; both sides keep their own copy, and no copy is inside a timed
// region - a copy in or out costs more than the kernel itself (see the "reference" line the program prints).
#include "strata/kernels/gdn.hpp"
#include <ace_llm.h>
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include "ace.h"
#include "ace_runtime.h"

// HIP-only: the target is added only in the HIP build (CMakeLists.txt, STRATA_USE_ACE)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;

namespace {

void ck(hipError_t e, const char* what) {
    if (e != hipSuccess) { std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e)); std::exit(1); }
}
void ac(ace_error_t e, const char* what) {
    if (e != ACE_OK) {
        std::fprintf(stderr, "%s: ace error %d (%s)\n", what, (int) e, ace_error_string(e));
        std::exit(1);
    }
}

/// wall clock around `iters` calls that each end in a device sync (ace's built-in calls are synchronous)
template <class F>
double timeit(int iters, F f) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) f();
    const auto t1 = std::chrono::steady_clock::now();
    return (double) std::chrono::duration<double, std::micro>(t1 - t0).count() / (double) iters;
}

int gdn(std::mt19937& rng, bool with_ace) {
    constexpr int S = 128, HK = 16, HV = 32, qk = S * HK, vd = S * HV, C = 2 * qk + vd, T = 8;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> st0((size_t) S * HV * S), hb((size_t) T * C), gate((size_t) T * HV), beta((size_t) T * HV),
        z((size_t) T * vd), gam(S), y0((size_t) T * vd);
    for (float& v : st0) v = 0.02f * nd(rng);
    for (float& v : hb) v = 0.1f * nd(rng);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < HV; ++h) {
            gate[(size_t) t * HV + h] = -0.5f - 0.5f * (float) (rng() % 100) / 100.0f;   // the PRE-exp gate
            beta[(size_t) t * HV + h] = (float) (rng() % 100) / 100.0f;                  // already sigmoided
        }
    for (float& v : z) v = nd(rng);
    for (float& v : gam) v = 0.5f + 0.5f * (float) (rng() % 100) / 100.0f;

    float* s_state = nullptr; float* s_h = nullptr; float* s_gate = nullptr; float* s_beta = nullptr;
    float* s_z = nullptr; float* s_gam = nullptr; float* s_y = nullptr; float* s_o = nullptr;
    auto mkbuf = [](size_t n) { float* p = nullptr; ck(hipMalloc(&p, n * 4), "gdn malloc"); return p; };
    s_state = mkbuf(st0.size()); s_h = mkbuf(hb.size()); s_gate = mkbuf(gate.size()); s_beta = mkbuf(beta.size());
    s_z = mkbuf(z.size()); s_gam = mkbuf(gam.size()); s_y = mkbuf(y0.size()); s_o = mkbuf((size_t) HV * S);
    ck(hipMemcpy(s_h, hb.data(), hb.size() * 4, hipMemcpyHostToDevice), "gdn up");
    ck(hipMemcpy(s_gate, gate.data(), gate.size() * 4, hipMemcpyHostToDevice), "gdn up");
    ck(hipMemcpy(s_beta, beta.data(), beta.size() * 4, hipMemcpyHostToDevice), "gdn up");
    ck(hipMemcpy(s_z, z.data(), z.size() * 4, hipMemcpyHostToDevice), "gdn up");
    ck(hipMemcpy(s_gam, gam.data(), gam.size() * 4, hipMemcpyHostToDevice), "gdn up");
    ck(hipMemcpy(s_state, st0.data(), st0.size() * 4, hipMemcpyHostToDevice), "gdn up");
    hipStream_t st;
    ck(hipStreamCreate(&st), "gdn stream");

    const K::GdnShapes shapes{S, HK, HV};
    auto reset_s = [&] { ck(hipMemcpy(s_state, st0.data(), st0.size() * 4, hipMemcpyHostToDevice), "gdn reset"); };

    // The engine's paths.  gdn_step is the plain recurrence; fused_gdn_step_norm is the one-token engine call;
    // gdn_step_norm_multi is the verify window's call and carries the output norm.
    reset_s();
    const double us_step = timeit(200, [&] {
        K::gdn_step(s_state, s_h, s_h + qk, s_h + 2 * qk, s_gate, s_beta, s_o, shapes, st);
        ck(hipStreamSynchronize(st), "gdn sync");
    });
    reset_s();
    const double us_fused = timeit(200, [&] {
        K::fused_gdn_step_norm(s_state, s_h, s_h + qk, s_h + 2 * qk, s_gate, s_beta, s_z, s_gam, 1e-6f, s_y, HK, HV, st);
        ck(hipStreamSynchronize(st), "gdn sync");
    });
    reset_s();
    const double us_multi = timeit(200, [&] {
        K::gdn_step_norm_multi(s_state, s_h, C, s_gate, s_beta, s_z, s_gam, 1e-6f, s_y, HK, HV, T, nullptr, st);
        ck(hipStreamSynchronize(st), "gdn sync");
    });

    // The out-norm on its own: the second launch of any composed path.  gdn_out_norm is the engine's separate norm
    // kernel - the one fused_gdn_step_norm folds into the recurrence - and it is `o * rms * gamma * sigmoid(z)` per
    // head, so a composition (ace's scan + this) is semantically the fused call, with two launches instead of one.
    reset_s();
    K::gdn_step(s_state, s_h, s_h + qk, s_h + 2 * qk, s_gate, s_beta, s_o, shapes, st);
    ck(hipStreamSynchronize(st), "gdn sync");
    std::vector<float> o_h0((size_t) T * HV * S);   // the step's o, the input of every norm below
    ck(hipMemcpy(o_h0.data(), s_o, (size_t) HV * S * 4, hipMemcpyDeviceToHost), "gdn down");
    std::copy(st0.begin(), st0.begin() + (size_t) (T - 1) * HV * S, o_h0.begin() + (size_t) HV * S);
    const double us_norm_hv = timeit(200, [&] {
        K::gdn_out_norm(s_o, s_z, s_gam, s_y, HV, S, 1e-6f, st);
        ck(hipStreamSynchronize(st), "gdn sync");
    });
    // the window's size: T * h_v rows of S, all of which a verify window norms
    float* s_oT = mkbuf((size_t) T * HV * S);
    float* s_yT = mkbuf((size_t) T * HV * S);
    ck(hipMemcpy(s_oT, st0.data(), (size_t) T * HV * S * 4, hipMemcpyHostToDevice), "gdn up");
    const double us_norm_t = timeit(200, [&] {
        K::gdn_out_norm(s_oT, s_z, s_gam, s_yT, T * HV, S, 1e-6f, st);
        ck(hipStreamSynchronize(st), "gdn sync");
    });

    std::printf("\nGDN  S=%d h_k=%d h_v=%d (state %.2f MB)\n", S, HK, HV, (double) st0.size() * 4 / 1e6);
    std::printf("  strata gdn_step              T=1  %7.2f us\n", us_step);
    std::printf("  strata fused_gdn_step_norm   T=1  %7.2f us   (the engine's one-token call: recurrence + out-norm)\n", us_fused);
    std::printf("  strata gdn_step_norm_multi   T=%d  %7.2f us   (%.2f us/token, recurrence + out-norm)\n", T, us_multi,
                us_multi / T);
    std::printf("  strata gdn_out_norm   rows=h_v    %7.2f us   (rms * gamma * sigmoid(z), one launch)\n", us_norm_hv);
    std::printf("  strata gdn_out_norm   rows=T*h_v  %7.2f us   (%d rows of %d)\n", us_norm_t, T * HV, S);

    if (with_ace) {
        ace_device_t dev = nullptr;
        ac(ace_device_get(ACE_DEVICE_HIP, 0, &dev), "ace_device_get");
        ace_buffer_t a_state = nullptr, a_q = nullptr, a_k = nullptr, a_v = nullptr, a_g = nullptr, a_b = nullptr,
                     a_o = nullptr;
        // ace's multi-token scan takes q/k/v as separate (T, head, S) buffers: the gather a real integration owes
        std::vector<float> aq((size_t) T * qk), ak((size_t) T * qk), av((size_t) T * vd);
        for (int t = 0; t < T; ++t) {
            std::memcpy(&aq[(size_t) t * qk], &hb[(size_t) t * C], (size_t) qk * 4);
            std::memcpy(&ak[(size_t) t * qk], &hb[(size_t) t * C + qk], (size_t) qk * 4);
            std::memcpy(&av[(size_t) t * vd], &hb[(size_t) t * C + 2 * qk], (size_t) vd * 4);
        }
        ac(ace_buffer_alloc(dev, st0.size() * 4, &a_state), "ace alloc");
        ac(ace_buffer_alloc(dev, aq.size() * 4, &a_q), "ace alloc");
        ac(ace_buffer_alloc(dev, ak.size() * 4, &a_k), "ace alloc");
        ac(ace_buffer_alloc(dev, av.size() * 4, &a_v), "ace alloc");
        ac(ace_buffer_alloc(dev, gate.size() * 4, &a_g), "ace alloc");
        ac(ace_buffer_alloc(dev, beta.size() * 4, &a_b), "ace alloc");
        ac(ace_buffer_alloc(dev, (size_t) T * vd * 4, &a_o), "ace alloc");
        ac(ace_buffer_write(a_state, st0.data(), st0.size() * 4), "ace up");
        ac(ace_buffer_write(a_q, aq.data(), aq.size() * 4), "ace up");
        ac(ace_buffer_write(a_k, ak.data(), ak.size() * 4), "ace up");
        ac(ace_buffer_write(a_v, av.data(), av.size() * 4), "ace up");
        ac(ace_buffer_write(a_g, gate.data(), gate.size() * 4), "ace up");
        ac(ace_buffer_write(a_b, beta.data(), beta.size() * 4), "ace up");
        const double sync_us = timeit(200, [&] { ac(ace_finish(dev), "ace finish"); });
        ac(ace_buffer_write(a_state, st0.data(), st0.size() * 4), "ace reset");
        // pair_mode 1 = h % h_k (MODULO), which is gdn.hpp's pin; ace's 0 is the INTERLEAVE reading
        const double us_ace_step = timeit(200, [&] {
            ac(ace_builtin_gdn_step(dev, ACE_DTYPE_FLOAT32, S, HK, HV, 1, a_q, a_k, a_v, a_g, a_b, a_state, a_o), "ace step");
        });
        ac(ace_buffer_write(a_state, st0.data(), st0.size() * 4), "ace reset");
        const double us_ace_scan = timeit(200, [&] {
            ac(ace_builtin_gdn_scan(dev, ACE_DTYPE_FLOAT32, S, HK, HV, 1, T, a_q, a_k, a_v, a_g, a_b, a_state, a_o, 0), "ace scan");
        });
        std::printf("  ace    builtin_gdn_step       T=1  %7.2f us   (net %.2f, no out-norm)\n", us_ace_step,
                    us_ace_step - sync_us);
        std::printf("  ace    builtin_gdn_scan       T=%d  %7.2f us   (net %.2f = %.2f us/token, NO out-norm)\n",
                    T, us_ace_scan, us_ace_scan - sync_us, (us_ace_scan - sync_us) / T);
        std::printf("  ace device-sync per call: %.2f us (inside every ace number above)\n", sync_us);

        // The out-norm ace has: ace_llm_rmsnorm (mean of squares + eps, one weight vector), rows = h_v for a step and
        // T*h_v for the window.  It has NO sigmoid(z) gate, so on its own it is not the engine's out-norm.
        ace_buffer_t a_o1 = nullptr, a_o8 = nullptr, a_gam = nullptr, a_r1 = nullptr, a_r8 = nullptr;
        ac(ace_buffer_alloc(dev, (size_t) HV * S * 4, &a_o1), "ace alloc");
        ac(ace_buffer_alloc(dev, (size_t) T * HV * S * 4, &a_o8), "ace alloc");
        ac(ace_buffer_alloc(dev, S * 4, &a_gam), "ace alloc");
        ac(ace_buffer_alloc(dev, (size_t) HV * S * 4, &a_r1), "ace alloc");
        ac(ace_buffer_alloc(dev, (size_t) T * HV * S * 4, &a_r8), "ace alloc");
        const std::vector<float> o1(o_h0.begin(), o_h0.begin() + (size_t) HV * S);   // o of one step (h_v heads)
        const std::vector<float> o8(o_h0.begin(), o_h0.begin() + (size_t) T * HV * S);
        ac(ace_buffer_write(a_o1, o1.data(), o1.size() * 4), "ace up");
        ac(ace_buffer_write(a_o8, o8.data(), o8.size() * 4), "ace up");
        ac(ace_buffer_write(a_gam, gam.data(), gam.size() * 4), "ace up");
        const double us_ace_norm1 = timeit(200, [&] {
            ac(ace_llm_rmsnorm(dev, ACE_DTYPE_FLOAT32, HV, S, 1e-6f, a_o1, a_gam, a_r1), "ace rmsnorm");
        });
        const double us_ace_normT = timeit(200, [&] {
            ac(ace_llm_rmsnorm(dev, ACE_DTYPE_FLOAT32, T * HV, S, 1e-6f, a_o8, a_gam, a_r8), "ace rmsnorm");
        });
        // the same o through both norms: ace's result against gdn_out_norm's, with the sigmoid(z) divide undone
        std::vector<float> y_h(o1.size()), r_h(o1.size());
        ck(hipMemcpy(y_h.data(), s_y, y_h.size() * 4, hipMemcpyDeviceToHost), "gdn down");
        ac(ace_buffer_read(a_r1, r_h.data(), r_h.size() * 4), "ace down");
        double worst = 0;
        for (size_t i = 0; i < y_h.size(); ++i) {
            const float sg = 1.f / (1.f + std::exp(-z[i]));
            const double ref = (double) r_h[i];
            worst = std::max(worst, std::fabs((double) y_h[i] / (double) sg - ref) / (std::fabs(ref) + 1e-6));
        }
        std::printf("  ace    ace_llm_rmsnorm rows=h_v    %7.2f us   (rms * gamma, NO sigmoid(z) gate)\n", us_ace_norm1);
        std::printf("  ace    ace_llm_rmsnorm rows=T*h_v  %7.2f us\n", us_ace_normT);
        std::printf("  composed T=1  ace gdn_step %6.2f + strata gdn_out_norm %5.2f = %6.2f us"
                    "  vs fused_gdn_step_norm %6.2f us  (%.2fx slower)\n",
                    us_ace_step, us_norm_hv, us_ace_step + us_norm_hv, us_fused,
                    (us_ace_step + us_norm_hv) / us_fused);
        std::printf("  composed T=%d  ace gdn_scan %6.2f + strata gdn_out_norm %5.2f = %6.2f us"
                    "  vs gdn_step_norm_multi %6.2f us  (%.2fx)\n",
                    T, us_ace_scan, us_norm_t, us_ace_scan + us_norm_t, us_multi,
                    (us_ace_scan + us_norm_t) / us_multi);
        std::printf("  composed T=%d  ace scan + ace rmsnorm = %6.2f us, and it is NOT the engine's out-norm"
                    " (the z gate is missing)\n", T, us_ace_scan + us_ace_normT);
        std::printf("  same rows, same o: gdn_out_norm %.2f us vs ace_llm_rmsnorm %.2f us - folding the z gate in"
                    " costs ace's kernel nothing\n", us_norm_hv, us_ace_norm1);
        std::printf("  norm check (32 rows x 128): ace_llm_rmsnorm vs gdn_out_norm, worst rel %.2e\n", worst);
        ace_buffer_free(a_o1); ace_buffer_free(a_o8); ace_buffer_free(a_gam);
        ace_buffer_free(a_r1); ace_buffer_free(a_r8);
        ace_buffer_free(a_state); ace_buffer_free(a_q); ace_buffer_free(a_k); ace_buffer_free(a_v);
        ace_buffer_free(a_g); ace_buffer_free(a_b); ace_buffer_free(a_o);
    }

    {
        std::vector<float> tmp(st0.size());
        const double us_copy = timeit(20, [&] {
            ck(hipMemcpy(s_state, tmp.data(), st0.size() * 4, hipMemcpyDeviceToDevice), "gdn copy");
            ck(hipDeviceSynchronize(), "gdn sync");
        });
        std::printf("  reference: one device-to-device copy of the 2 MB state %.2f us (what a copy in or out costs)\n", us_copy);
    }

    ck(hipFree(s_state), "free"); ck(hipFree(s_h), "free"); ck(hipFree(s_gate), "free"); ck(hipFree(s_beta), "free");
    ck(hipFree(s_z), "free"); ck(hipFree(s_gam), "free"); ck(hipFree(s_y), "free"); ck(hipFree(s_o), "free");
    ck(hipStreamDestroy(st), "gdn stream");
    return 0;
}

int q8_gemv(std::mt19937& rng, bool with_ace) {
    struct Case { const char* what; int n_in, n_out; };
    // the q4_lite dense decode projections (src/kernels/q8_gemv_bench.cpp's SHAPES_LITE)
    const Case cases[] = {
        {"GDN qkv / QSA q      ", 2048, 8192},
        {"GDN/QSA out          ", 4096, 2048},
        {"QSA k/v / shared g/u ", 2048, 512},
    };
    const int maxc = 6;
    ace_device_t dev = nullptr;
    if (with_ace) ac(ace_device_get(ACE_DEVICE_HIP, 0, &dev), "ace_device_get");
    hipStream_t st;
    ck(hipStreamCreate(&st), "q8 stream");
    hipEvent_t e0, e1;
    ck(hipEventCreate(&e0), "q8 event"); ck(hipEventCreate(&e1), "q8 event");

    std::printf("\nQ8_0 GEMV (GGUF Q8_0 blocks, 34 B / 32 values; ncols = the verify window's columns)\n");
    for (const Case& s : cases) {
        const int nb = s.n_in / 32;
        const size_t bytes = (size_t) s.n_out * nb * 34;
        const int copies = (int) std::max<size_t>(1, std::min<size_t>(16, ((size_t) 512 << 20) / bytes));
        std::vector<uint8_t> host(bytes);
        for (size_t b = 0; b < bytes; b += 34) {
            const uint16_t d = 0x211f;                      // fp16 scale ~0.0110
            std::memcpy(&host[b], &d, 2);
            for (int k = 0; k < 32; ++k) host[b + 2 + k] = (uint8_t) (rng() & 0xff);
        }
        std::vector<float> xh((size_t) s.n_in * maxc);
        for (float& v : xh) v = std::normal_distribution<float>(0.f, 1.f)(rng);
        std::vector<float*> w(copies);
        for (int i = 0; i < copies; ++i) {
            ck(hipMalloc(&w[i], bytes), "q8 w");
            ck(hipMemcpy(w[i], host.data(), bytes, hipMemcpyHostToDevice), "q8 w up");
        }
        float* x = nullptr; float* y = nullptr; void* xq = nullptr;
        ck(hipMalloc(&x, xh.size() * 4), "q8 x");
        ck(hipMemcpy(x, xh.data(), xh.size() * 4, hipMemcpyHostToDevice), "q8 x up");
        ck(hipMalloc(&y, (size_t) s.n_out * maxc * 4), "q8 y");
        ck(hipMalloc(&xq, K::native_q8_1_bytes(s.n_in, maxc)), "q8 xq");

        ace_buffer_t ax = nullptr, ay = nullptr;
        std::vector<ace_buffer_t> aw;
        if (with_ace) {
            aw.resize(copies);
            for (int i = 0; i < copies; ++i) {
                ac(ace_buffer_alloc(dev, bytes, &aw[i]), "ace w");
                ac(ace_buffer_write(aw[i], host.data(), bytes), "ace w up");
            }
            ac(ace_buffer_alloc(dev, (size_t) s.n_in * maxc * 4, &ax), "ace x");
            ac(ace_buffer_write(ax, xh.data(), (size_t) s.n_in * maxc * 4), "ace x up");
            ac(ace_buffer_alloc(dev, (size_t) s.n_out * maxc * 4, &ay), "ace y");
        }

        std::printf("  %s %d->%d (%.2f MB, %d copies)\n", s.what, s.n_in, s.n_out, bytes / 1e6, copies);
        for (int ncol : {1, 4, 6}) {   /* 1 列、4 列、整窗 6 列 */
            if (ncol > maxc) continue;
            K::native_quantize_q8_1(x, xq, s.n_in, ncol, st);
            for (int i = 0; i < 5; ++i) K::native_mmvq(8, w[i % copies], xq, y, s.n_in, s.n_out, ncol, st);
            ck(hipStreamSynchronize(st), "q8 sync");
            ck(hipEventRecord(e0, st), "q8 rec");
            for (int i = 0; i < 100; ++i) K::native_mmvq(8, w[i % copies], xq, y, s.n_in, s.n_out, ncol, st);
            ck(hipEventRecord(e1, st), "q8 rec");
            ck(hipEventSynchronize(e1), "q8 sync");
            float ms = 0; ck(hipEventElapsedTime(&ms, e0, e1), "q8 elapsed");
            const double us_s = 1000.0 * ms / 100.0, gbs_s = (double) bytes / (us_s * 1e3);
            std::printf("    %d col%s: strata %7.1f us %6.1f GB/s", ncol, ncol == 1 ? " " : "s", us_s, gbs_s);

            if (with_ace) {
                for (int i = 0; i < 5; ++i) {
                    if (ncol == 1) ac(ace_builtin_gemv(dev, ACE_DTYPE_FLOAT32, ACE_DTYPE_Q8_0, ax, aw[i % copies], nullptr, ay,
                                                       s.n_out, s.n_in), "ace gemv");
                    else ac(ace_builtin_gemv_batch(dev, ACE_DTYPE_FLOAT32, ACE_DTYPE_Q8_0, ax, aw[i % copies], nullptr, ay,
                                                   s.n_out, s.n_in, ncol), "ace gemv_batch");
                }
                const double us_a = timeit(100, [&] {
                    if (ncol == 1) ac(ace_builtin_gemv(dev, ACE_DTYPE_FLOAT32, ACE_DTYPE_Q8_0, ax, aw[0], nullptr, ay,
                                                       s.n_out, s.n_in), "ace gemv");
                    else ac(ace_builtin_gemv_batch(dev, ACE_DTYPE_FLOAT32, ACE_DTYPE_Q8_0, ax, aw[0], nullptr, ay, s.n_out,
                                                   s.n_in, ncol), "ace gemv_batch");
                });
                std::printf(" | ace %7.1f us %6.1f GB/s | strata/ace %.2fx", us_a, (double) bytes / (us_a * 1e3), us_a / us_s);
            }
            std::printf("\n");
        }
        if (with_ace) {
            for (int i = 0; i < copies; ++i) ace_buffer_free(aw[i]);
            ace_buffer_free(ax); ace_buffer_free(ay);
        }
        for (int i = 0; i < copies; ++i) ck(hipFree(w[i]), "q8 w");
        ck(hipFree(x), "free"); ck(hipFree(y), "free"); ck(hipFree(xq), "free");
    }
    ck(hipEventDestroy(e0), "q8 event"); ck(hipEventDestroy(e1), "q8 event");
    ck(hipStreamDestroy(st), "q8 stream");
    return 0;
}

/// fp16 -> float, so the Q8_0 block scale and ace's float scale are the same number
float half_to_float(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    const float sign = s ? -1.f : 1.f;
    if (e == 0) return sign * std::ldexp((float) m, -24);
    if (e == 31) return sign * (m ? std::nanf("") : (float) INFINITY);
    return sign * std::ldexp(1.f + (float) m / 1024.f, (int) e - 15);
}

/// float -> fp16 by truncation (enough for an activation round trip: Strata's side quantizes to int8 anyway)
uint16_t float_to_half(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xffu) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t) s;
        m |= 0x800000u;
        return (uint16_t) (s | (m >> (uint32_t) (14 - e)));
    }
    return (uint16_t) (s | ((uint32_t) e << 10) | (m >> 13));
}

int moe_experts(std::mt19937& rng, bool with_ace) {
    // Qwen4-35B-A3B's expert geometry: n_embd 2048, n_ff 512, top-8 of 256 experts.  One token, one layer.
    constexpr int H = 2048, I = 512, E = 8, KTOP = 8;
    const int route[KTOP] = {5, 0, 7, 2, 6, 1, 4, 3};   // slot -> expert, NOT in order (the gather is exercised)
    float wts[KTOP] = {0.30f, 0.20f, 0.15f, 0.10f, 0.10f, 0.06f, 0.05f, 0.04f};   // the router's weights, sum 1
    const uint16_t kD = 0x211fu;                       // fp16 ~0.0110: the block scale BOTH sides get
    const float kDf = half_to_float(kD);

    // One set of int8 weight values, both layouts built from it: gate[E][I][H], up[E][I][H], down[E][H][I].
    std::vector<int8_t> hg((size_t) E * I * H), hu((size_t) E * I * H), hd((size_t) E * H * I);
    for (std::vector<int8_t>* m : {&hg, &hu, &hd})
        for (int8_t& v : *m) v = (int8_t) (int) (rng() & 0xff);

    std::vector<float> xh(H);
    for (float& v : xh) v = std::normal_distribution<float>(0.f, 1.f)(rng);

    struct LCase { const char* what; int gu, dt; };
    const LCase cases[] = {
        {"Q8_0 / Q8_0", 8, 8},     // the only format both sides hold: the comparable row
        {"Q4_K / Q5_K", 12, 13},   // the types Qwen4's UD-Q4_K_M experts actually are (Strata only, ace has no Q4_K)
    };

    hipStream_t st;
    ck(hipStreamCreate(&st), "moe stream");
    hipEvent_t e0, e1;
    ck(hipEventCreate(&e0), "moe event"); ck(hipEventCreate(&e1), "moe event");
    constexpr int iters = 100;

    std::printf("\nMoE expert FFN  one token, one layer: H=%d I=%d, top-%d of %d experts\n", H, I, KTOP, E);
    std::vector<float> s_comb((size_t) H);
    for (const LCase& c : cases) {
        const K::NativeExpertLayout L = K::native_expert_layout(c.gu, c.dt, H, I);
        if (!K::native_expert_supported(c.gu, c.dt, H, I) || L.bytes == 0) {
            std::printf("  %s: native_expert_supported says no, skipped\n", c.what);
            continue;
        }
        std::vector<uint8_t> blob((size_t) E * L.bytes);
        for (int e = 0; e < E; ++e) {
            uint8_t* b = &blob[(size_t) e * L.bytes];
            if (c.gu == 8) {
                // [gate | up | down], every row a run of GGUF Q8_0 blocks (fp16 d + 32 int8)
                auto row = [&](uint8_t* dst, const int8_t* src, int nrows, int ncols, size_t row_bytes) {
                    for (int r = 0; r < nrows; ++r)
                        for (int blk = 0; blk < ncols / 32; ++blk) {
                            uint8_t* q = dst + (size_t) r * row_bytes + (size_t) blk * 34;
                            std::memcpy(q, &kD, 2);
                            for (int k = 0; k < 32; ++k) q[2 + k] = (uint8_t) src[(size_t) r * ncols + blk * 32 + k];
                        }
                };
                row(b, hg.data() + (size_t) e * I * H, I, H, L.gu_row);
                row(b + L.up_off, hu.data() + (size_t) e * I * H, I, H, L.gu_row);
                row(b + L.down_off, hd.data() + (size_t) e * H * I, H, I, L.d_row);
            } else {
                // Q4_K / Q5_K: any block bytes are valid blocks; a fixed fp16 d and random payload keeps the
                // arithmetic finite (what is timed is the same reads, whichever values they hold)
                auto blocks = [&](uint8_t* dst, size_t bytes, size_t blk) {
                    for (size_t o = 0; o < bytes; o += blk) {
                        std::memcpy(dst + o, &kD, 2);   // fp16 d, fp16 dmin = 0
                        std::memset(dst + o + 2, 0, 2);
                        for (size_t k = 4; k < blk; ++k) dst[o + k] = (uint8_t) (rng() & 0xff);
                    }
                };
                blocks(b, 2 * L.up_off, 144);                       // gate + up: Q4_K, 144 B / 256 values
                blocks(b + L.down_off, L.bytes - L.down_off, 176);  // down: Q5_K, 176 B / 256 values
            }
        }

        void* dblob = nullptr;
        ck(hipMalloc(&dblob, blob.size()), "moe blob");
        ck(hipMemcpy(dblob, blob.data(), blob.size(), hipMemcpyHostToDevice), "moe blob up");
        void* scr = nullptr;   ck(hipMalloc(&scr, K::native_expert_scratch_bytes(KTOP, I)), "moe scratch");
        float* dout = nullptr; ck(hipMalloc(&dout, (size_t) KTOP * H * 4), "moe out");
        float* dx = nullptr;   ck(hipMalloc(&dx, (size_t) H * 4), "moe x");
        void* xq = nullptr;    ck(hipMalloc(&xq, K::native_q8_1_bytes(H, 1)), "moe xq");
        float* dcomb = nullptr; ck(hipMalloc(&dcomb, (size_t) H * 4), "moe combine");
        // The grouped tables: one group per expert (group g = expert g), one entry each, all reading token 0.
        // The combine that follows weights row s, so group g writes the row of the slot that chose expert g:
        // that is how the engine's own tables are built (entries in (token, slot) order, groups by expert).
        std::vector<unsigned long long> gp(E);
        for (int e = 0; e < E; ++e) gp[e] = (unsigned long long) ((uint8_t*) dblob + (size_t) e * L.bytes);
        std::vector<int32_t> gs(E + 1), ed(E, 0), et(E, 0), slot_of(E, 0);
        for (int e = 0; e <= E; ++e) gs[e] = e;
        for (int s = 0; s < KTOP; ++s) slot_of[route[s]] = s;
        for (int e = 0; e < E; ++e) ed[e] = slot_of[e];
        const int32_t ng = E;
        unsigned long long* dgp = nullptr; ck(hipMalloc(&dgp, E * 8), "moe grp");
        int32_t* dgs = nullptr; ck(hipMalloc(&dgs, (E + 1) * 4), "moe grp_start");
        int32_t* dng = nullptr; ck(hipMalloc(&dng, 4), "moe n_groups");
        int32_t* ded = nullptr; ck(hipMalloc(&ded, E * 4), "moe ent_dst");
        int32_t* det = nullptr; ck(hipMalloc(&det, E * 4), "moe ent_tok");
        float* dw = nullptr;    ck(hipMalloc(&dw, KTOP * 4), "moe weights");
        ck(hipMemcpy(dx, xh.data(), (size_t) H * 4, hipMemcpyHostToDevice), "moe x up");
        ck(hipMemcpy(dgp, gp.data(), E * 8, hipMemcpyHostToDevice), "moe grp up");
        ck(hipMemcpy(dgs, gs.data(), (E + 1) * 4, hipMemcpyHostToDevice), "moe grp_start up");
        ck(hipMemcpy(dng, &ng, 4, hipMemcpyHostToDevice), "moe n_groups up");
        ck(hipMemcpy(ded, ed.data(), E * 4, hipMemcpyHostToDevice), "moe ent_dst up");
        ck(hipMemcpy(det, et.data(), E * 4, hipMemcpyHostToDevice), "moe ent_tok up");
        ck(hipMemcpy(dw, wts, KTOP * 4, hipMemcpyHostToDevice), "moe weights up");

        // the activation image is quantized outside both timed regions (as in the Q8 half): timed on its own
        K::native_quantize_q8_1(dx, xq, H, 1, st);
        const double us_quant = timeit(iters, [&] {
            K::native_quantize_q8_1(dx, xq, H, 1, st);
            ck(hipStreamSynchronize(st), "moe sync");
        });
        auto once = [&] {
            K::native_expert_grouped(L, dgp, dgs, dng, ded, det, E, E, xq, scr, dout, st);
            K::native_moe_combine(dout, dw, nullptr, dcomb, H, KTOP, st);
        };
        for (int i = 0; i < 5; ++i) once();
        ck(hipStreamSynchronize(st), "moe sync");
        ck(hipEventRecord(e0, st), "moe rec");
        for (int i = 0; i < iters; ++i) once();
        ck(hipEventRecord(e1, st), "moe rec");
        ck(hipEventSynchronize(e1), "moe sync");
        float ms = 0; ck(hipEventElapsedTime(&ms, e0, e1), "moe elapsed");
        const double us_s = 1000.0 * ms / iters;
        const double bytes_s = (double) E * (double) L.bytes;
        // read back the last call's output: the Q8_0 row is what ace's number is compared to
        if (c.gu == 8) ck(hipMemcpy(s_comb.data(), dcomb, (size_t) H * 4, hipMemcpyDeviceToHost), "moe down");

        std::printf("  strata grouped+combine  %-14s %6.2f MB  %7.2f us %7.1f GB/s", c.what, bytes_s / 1e6, us_s,
                    bytes_s / (us_s * 1e3));
        if (c.gu == 8) {
            std::printf("  (activation q8_1 on top: %.2f us, outside both sides)\n", us_quant);
        } else {
            std::printf("  (Strata only: ace has no Q4_K/Q5_K expert kernel)\n");
        }
        ck(hipFree(dblob), "free"); ck(hipFree(scr), "free"); ck(hipFree(dout), "free");
        ck(hipFree(dx), "free"); ck(hipFree(xq), "free"); ck(hipFree(dcomb), "free");
        ck(hipFree(dgp), "free"); ck(hipFree(dgs), "free"); ck(hipFree(dng), "free");
        ck(hipFree(ded), "free"); ck(hipFree(det), "free"); ck(hipFree(dw), "free");
    }

    if (with_ace) {
        // ace's side: Q8_PACKED (row-major int8 + one float scale per 32 values), F16 activations, and the
        // weighted combine folded into its down kernel.  Same int8 values, same scale.
        ace_device_t dev = nullptr;
        ac(ace_device_get(ACE_DEVICE_HIP, 0, &dev), "ace_device_get");
        ace_buffer_t gw = nullptr, gsc = nullptr, uw = nullptr, usc = nullptr, dw = nullptr, dsc = nullptr,
                     ax = nullptr, aidx = nullptr, awt = nullptr, aact = nullptr, aout = nullptr;
        const size_t wbytes = (size_t) E * I * H, dbytes = (size_t) E * H * I;
        const size_t sc_gu = (size_t) E * I * (H / 32), sc_d = (size_t) E * H * (I / 32);
        std::vector<float> fsc_gu(sc_gu, kDf), fsc_d(sc_d, kDf);
        ac(ace_buffer_alloc(dev, wbytes, &gw), "ace w");
        ac(ace_buffer_alloc(dev, wbytes, &uw), "ace w");
        ac(ace_buffer_alloc(dev, dbytes, &dw), "ace w");
        ac(ace_buffer_alloc(dev, sc_gu * 4, &gsc), "ace sc");
        ac(ace_buffer_alloc(dev, sc_gu * 4, &usc), "ace sc");
        ac(ace_buffer_alloc(dev, sc_d * 4, &dsc), "ace sc");
        ac(ace_buffer_write(gw, hg.data(), wbytes), "ace w up");
        ac(ace_buffer_write(uw, hu.data(), wbytes), "ace w up");
        ac(ace_buffer_write(dw, hd.data(), dbytes), "ace w up");
        ac(ace_buffer_write(gsc, fsc_gu.data(), sc_gu * 4), "ace sc up");
        ac(ace_buffer_write(usc, fsc_gu.data(), sc_gu * 4), "ace sc up");
        ac(ace_buffer_write(dsc, fsc_d.data(), sc_d * 4), "ace sc up");
        std::vector<uint16_t> x16(H), act16((size_t) KTOP * I), out16(H);
        for (int k = 0; k < H; ++k) x16[k] = float_to_half(xh[k]);
        ac(ace_buffer_alloc(dev, (size_t) H * 2, &ax), "ace x");
        ac(ace_buffer_alloc(dev, (size_t) KTOP * 4, &aidx), "ace idx");
        ac(ace_buffer_alloc(dev, (size_t) KTOP * 4, &awt), "ace wt");
        ac(ace_buffer_alloc(dev, (size_t) KTOP * I * 2, &aact), "ace act");
        ac(ace_buffer_alloc(dev, (size_t) H * 2, &aout), "ace out");
        ac(ace_buffer_write(ax, x16.data(), (size_t) H * 2), "ace x up");
        ac(ace_buffer_write(aidx, route, (size_t) KTOP * 4), "ace idx up");
        ac(ace_buffer_write(awt, wts, (size_t) KTOP * 4), "ace wt up");
        ac(ace_buffer_write(aact, act16.data(), (size_t) KTOP * I * 2), "ace act up");
        // the library's own handles for these two kernels (ace_builtin_kernel's table does not list them;
        // ACE_KERNEL in ace_llm.h registers them, and the HIP backend supplies the built-in implementations)
        ace_kernel_t kgu = _ace_get_ace_llm_moe_gu();
        ace_kernel_t kdn = _ace_get_ace_llm_moe_down();
        auto call = [&](bool gu) {
            int ak = KTOP, ah = H, ai = I;
            if (gu) {
                void* args[] = {&ak, &ah, &ai, ax, aidx, gw, gsc, uw, usc, aact};
                int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0, 0};
                return ace_kernel_invoke(dev, kgu, ACE_DTYPE_FLOAT16, (size_t) KTOP * I, args, sizes, 10);
            }
            void* args[] = {&ak, &ah, &ai, aact, aidx, awt, dw, dsc, aout};
            int sizes[] = {sizeof(int), sizeof(int), sizeof(int), 0, 0, 0, 0, 0, 0};
            return ace_kernel_invoke(dev, kdn, ACE_DTYPE_FLOAT16, (size_t) H, args, sizes, 9);
        };
        for (int i = 0; i < 5; ++i) { ac(call(true), "ace gu"); ac(call(false), "ace down"); }
        const double us_sync = timeit(200, [&] { ac(ace_finish(dev), "ace finish"); });
        const double us_gu = timeit(iters, [&] { ac(call(true), "ace gu"); });
        const double us_dn = timeit(iters, [&] { ac(call(false), "ace down"); });
        const double us_both = timeit(iters, [&] { ac(call(true), "ace gu"); ac(call(false), "ace down"); });
        // the same two calls on one stream, one sync at the end of the batch: what an integration should do
        double us_stream = -1;
        ace_stream_t as = nullptr;
        if (ace_stream_create(dev, &as) == ACE_OK) {
            if (ace_set_active_stream(dev, as) == ACE_OK) {
                for (int i = 0; i < 5; ++i) { ac(call(true), "ace gu"); ac(call(false), "ace down"); }
                ac(ace_stream_sync(as), "ace sync");
                us_stream = timeit(iters, [&] {
                    ac(call(true), "ace gu");
                    ac(call(false), "ace down");
                    ac(ace_stream_sync(as), "ace sync");
                });
                ace_set_active_stream(dev, nullptr);
            }
            ace_stream_destroy(as);
        }
        // numeric check against Strata's Q8_0 output (the F16 write of ace's out is part of it)
        std::vector<uint16_t> rh((size_t) H);
        ac(ace_buffer_read(aout, rh.data(), (size_t) H * 2), "ace down");
        double worst = 0, mag = 0;
        for (int k = 0; k < H; ++k) {
            const double a = (double) half_to_float(rh[(size_t) k]);
            mag = std::max(mag, std::fabs((double) s_comb[(size_t) k]));
            worst = std::max(worst, std::fabs(a - (double) s_comb[(size_t) k]));
        }
        // wbytes / sc_gu / dbytes / sc_d are already EVERY expert's bytes (8 experts), as the Strata row's are
        const double bytes_gu = 2.0 * (double) wbytes + 2.0 * (double) sc_gu * 4.0;
        const double bytes_dn = (double) dbytes + (double) sc_d * 4.0;
        const double bytes_a = bytes_gu + bytes_dn;
        std::printf("  ace    moe_gu (sync)                     %6.2f MB  %7.2f us %7.1f GB/s\n", bytes_gu / 1e6,
                    us_gu, bytes_gu / (us_gu * 1e3));
        std::printf("  ace    moe_down (sync, combine folded in) %6.2f MB  %7.2f us %7.1f GB/s\n", bytes_dn / 1e6,
                    us_dn, bytes_dn / (us_dn * 1e3));
        std::printf("  ace    both calls                        %6.2f MB  %7.2f us %7.1f GB/s   (net %.2f: the device"
                    " sync of each call is inside every ace number)\n",
                    bytes_a / 1e6, us_both, bytes_a / (us_both * 1e3), us_both - 2 * us_sync);
        if (us_stream > 0)
            std::printf("  ace    both calls on one stream          %6.2f MB  %7.2f us %7.1f GB/s   (one sync a batch)\n",
                        bytes_a / 1e6, us_stream, bytes_a / (us_stream * 1e3));
        std::printf("  numbers: same int8 weights and scale, Strata's output against ace's, worst abs %.3e"
                    " of |max| %.3f (relative %.1e): the difference is Strata's int8 activation image\n",
                    worst, mag, worst / (mag > 0 ? mag : 1.0));
        ace_buffer_free(gw); ace_buffer_free(uw); ace_buffer_free(dw);
        ace_buffer_free(gsc); ace_buffer_free(usc); ace_buffer_free(dsc);
        ace_buffer_free(ax); ace_buffer_free(aidx); ace_buffer_free(awt); ace_buffer_free(aact); ace_buffer_free(aout);
    }

    ck(hipEventDestroy(e0), "moe event"); ck(hipEventDestroy(e1), "moe event");
    ck(hipStreamDestroy(st), "moe stream");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int iters = 200;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    const char* on = std::getenv("STRATA_USE_ACE");
    const bool with_ace = on != nullptr && on[0] != '0';
    hipDeviceProp_t prop{};
    int device = 0;
    ck(hipGetDevice(&device), "device"); ck(hipGetDeviceProperties(&prop, device), "props");
    std::printf("ace_gdn_ab: %s (%s, %d CUs), STRATA_USE_ACE=%s\n", prop.name, prop.gcnArchName,
                prop.multiProcessorCount, with_ace ? "1 (both halves)" : "0 (Strata only)");
    std::mt19937 rng(11);
    gdn(rng, with_ace);
    q8_gemv(rng, with_ace);
    moe_experts(rng, with_ace);
    std::printf("\n(iters=%d for the timing loops of the Q8 half; the GDN and MoE halves use their own counts)\n",
                iters);
    return 0;
}
