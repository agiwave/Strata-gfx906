// Legacy gfx1151 P1A F16 prompt-expert kernels (strata::prefill::fused::p1a).
//
// Device-specialized kernels removed; no live caller remains (fused::p1a_wanted() is false).  The format-pair helper
// keeps its pure table so any caller inspecting formats gets the original answer; launchers refuse if called.

#include "moe_p1a.hpp"
#include "strata/quant/types.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

[[noreturn]] void refuse_p1a(const char* entry) {
    std::fprintf(stderr, "strata: %s is unavailable: P1A prompt kernels were removed (ACE backend handles experts)\n", entry);
    std::fflush(stderr);
    std::exit(1);
}

}  // namespace

namespace strata::prefill::fused::p1a {

bool takes(int gu_type, int d_type, bool l2) {
    const int q4_k = (int) strata::quant::Type::Q4_K, q5_1 = (int) strata::quant::Type::Q5_1;
    if (gu_type == q4_k && d_type == q5_1) return true;
    return l2 && (gu_type == q4_k || gu_type == (int) strata::quant::Type::Q5_K) &&
           (d_type == q5_1 || d_type == (int) strata::quant::Type::Q8_0);
}

void gate_up(const Batch&, const NativeGeom&, const int32_t*, const int2*, const int32_t*, int64_t,
             const void*, const int32_t*, void*, strata::rt::Stream) {
    refuse_p1a("fused::p1a::gate_up");
}

void down(const Batch&, const NativeGeom&, const int32_t*, const int2*, const int32_t*, int64_t,
          const void*, void*, strata::rt::Stream) {
    refuse_p1a("fused::p1a::down");
}

}  // namespace strata::prefill::fused::p1a
