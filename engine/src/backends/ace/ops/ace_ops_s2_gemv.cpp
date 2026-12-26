// src/kernels/cuda/s2_gemv.cu - P2.S2: the S2 GEMV, one thread per output row.
//
// Naive per the phase rule: dequantize on the fly, FP32 accumulation inside the row, no shared memory, no
// vector loads, no __ldg hints.  Phase 3 changes this file; the parity test is what says whether a change is
// still right.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/s2_gemv.hpp"
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int QK = 64;



}  // namespace

void s2_gemv(const uint16_t* x, const uint8_t* codes, const float* scales, float* y, int64_t n_in,
             int64_t n_out) {
    if (n_in <= 0 || n_out <= 0) return;
    if (n_in % QK != 0) {
        std::fprintf(stderr, "s2_gemv: n_in %lld is not a multiple of %d\n", (long long) n_in, QK);
        std::exit(1);
    }
    const int threads = 128;
    const long long blocks = (n_out + threads - 1) / threads;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s2_gemv_kernel"), ::strata::rt::to_dim3(((unsigned) blocks)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(nullptr), x, codes, scales, y, n_in, n_out);
    const strata::rt::Error e = strata::rt::device_sync();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "s2_gemv: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
}

}  // namespace strata::kernels
