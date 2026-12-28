// Legacy gfx11 F16 K-quant prompt-expert kernels (strata::prefill::fused::f16kq).
//
// gfx11 WMMA kernels removed; no live caller remains.  Pure format-coverage predicates are kept unchanged.

#include "moe_f16_kq.hpp"
#include "strata/quant/types.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

[[noreturn]] void refuse_f16kq(const char* entry) {
    std::fprintf(stderr, "strata: %s is unavailable: gfx11 F16 K-quant prompt kernels were removed (ACE backend handles experts)\n",
                 entry);
    std::fflush(stderr);
    std::exit(1);
}

}  // namespace

namespace strata::prefill::fused::f16kq {

bool covers(int gu_type) { return gu_type == (int) strata::quant::Type::Q4_K || gu_type == (int) strata::quant::Type::Q5_K; }
bool covers_down(int d_type) { return d_type == (int) strata::quant::Type::Q5_1; }

void gate_up(const Batch&, const NativeGeom&, const int32_t*, const int2*, const int32_t*, int64_t,
             int, int64_t, const uint8_t*, const int32_t*, uint8_t*, strata::rt::Stream) {
    refuse_f16kq("fused::f16kq::gate_up");
}

void down(const Batch&, const NativeGeom&, const int32_t*, const int2*, const int32_t*, int64_t, int,
          int64_t, const uint8_t*, float*, strata::rt::Stream, bool) {
    refuse_f16kq("fused::f16kq::down");
}

}  // namespace strata::prefill::fused::f16kq
