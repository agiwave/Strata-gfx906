// src/blocks/projection.cpp - 见 include/strata/blocks/projection.hpp。
#include "strata/blocks/projection.hpp"

#include "strata/core/per_device_scratch.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/platform/runtime.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace strata::blocks {
namespace {

// STRATA_COLD_TRACE=1 (diagnostic): the wall time of the first 80 dense projections of the process, each
// synchronized, to show which first calls pay a one-time cost.
struct ColdTrace {
    bool on = false;
    int n = 0;
    std::chrono::steady_clock::time_point t0;
    ColdTrace() {
        const char* e = std::getenv("STRATA_COLD_TRACE");
        on = e != nullptr && e[0] == '1';
    }
    bool begin() {
        if (!on || n >= 80) return false;
        strata::rt::device_sync();
        t0 = std::chrono::steady_clock::now();
        return true;
    }
    void end(const char* what, const std::string& name, int64_t T, int64_t N, int64_t K) {
        strata::rt::device_sync();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++n;
        std::fprintf(stderr, "strata cold-trace: #%d %s %s T=%lld N=%lld K=%lld %.2f ms\n", n, what, name.c_str(),
                     (long long) T, (long long) N, (long long) K, ms);
    }
};
ColdTrace g_cold;

}  // namespace

bool native_proj(strata::prefill::Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T,
                 const std::string& name, std::string& err, int64_t ldy, int64_t ldx, const uint16_t* X_bf16) {
    if (!w->native_data) {
        err = "prefill: " + name + " has no native GGUF blocks (run with --native)";
        return false;
    }
    const bool ct = g_cold.begin();
    gm.native(X, w->native_type, w->native_data, Y, T, w->ne1, w->ne0, ldy, 0.0f, ldx, X_bf16);
    if (ct) g_cold.end("native", name, T, w->ne1, w->ne0);
    return true;
}

bool bf16_proj(strata::prefill::Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T,
               const std::string& name, std::string& err, int64_t ldy, const uint16_t* X_lo, int64_t ldx,
               void* stream, bool x_f16) {
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) {
        err = "prefill: " + name + " is not a resident BF16 tensor";
        return false;
    }
    const uint16_t* wb = (const uint16_t*) w->data;
    strata::core::PerDeviceScratch<uint16_t>::Lease hc_lease;
    if (w->q8_scale != nullptr) {
        // STRATA_HC_REQ8: the GEMM takes bf16, so the int8 codes are expanded into a per-device reused scratch
        int hc_dev = -1;
        if (strata::rt::get_device(&hc_dev) != strata::rt::Ok || hc_dev < 0) {
            (void) strata::rt::last_error();
            err = "prefill: the STRATA_HC_REQ8 device";
            return false;
        }
        static strata::core::PerDeviceScratch<uint16_t> s_hc_req8;
        hc_lease = s_hc_req8.ensure(
            hc_dev, w->elements, w->elements,
            [&] { (void) strata::rt::stream_sync((strata::rt::Stream) stream); },
            [](uint16_t* p) { (void) strata::rt::free(p); },
            [](uint16_t** p, int64_t elems) {
                if (strata::rt::malloc((void**) p, (size_t) elems * sizeof(uint16_t)) == strata::rt::Ok) return true;
                (void) strata::rt::last_error();
                return false;
            });
        if (hc_lease.ptr == nullptr) {
            err = "prefill: the STRATA_HC_REQ8 scratch";
            return false;
        }
        strata::kernels::hc_q8_to_bf16(w->data, w->q8_scale, hc_lease.ptr, (long long) w->elements, stream);
        wb = hc_lease.ptr;
    }
    const bool ct = g_cold.begin();
    const bool transient_w = (w->hc_q8 != nullptr || w->q8_scale != nullptr);
    gm.set_bf16_nocache(transient_w);
    gm.bf16(X, wb, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, 0.0f, ldx, x_f16);
    if (ct) g_cold.end("bf16", name, T, w->ne1, w->ne0);
    if (X_lo) gm.bf16(X_lo, wb, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, 1.0f);
    if (transient_w) gm.set_bf16_nocache(false);
    return true;
}

}  // namespace strata::blocks
