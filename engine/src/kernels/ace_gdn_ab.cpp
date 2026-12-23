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
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include "ace.h"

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
    std::printf("\n(iters=%d for the timing loops of the Q8 half; the GDN half uses 200)\n", iters);
    return 0;
}
