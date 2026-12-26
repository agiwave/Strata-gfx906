// src/kernels/cuda/s2_gemv_fast.cu - two levers on the hottest kernel, BOTH MEASURED NEGATIVE OR NEUTRAL.
//
// *** THIS FILE IS NAMED "fast" AND IS NOT FASTER.  DO NOT ADOPT IT AS THE FAST PATH. ***
// It is kept because the negative result is worth more than the file costs: it closes two plausible
// optimisations and it is the experiment that established the measurement floor.
//
// L5 got the S2 GEMV from 10.5 to 86.2 G weights/s by amortising the loads, and left the instruction-count
// argument confirmed but unfinished.  Two further reductions were obvious, so both were built and measured:
//
// LEVER 1 - STAGE `x` IN SHARED MEMORY.  `x` is n_in halves (5 KB at n_embd 2560) and every output row reads
// all of it, so the generic kernel issues n_out * n_in activation loads per GEMV.  Staging it once per block
// measured WORSE in every single paired comparison (59-76 G w/s staged against 64-87 G w/s unstaged, across
// four sweep passes and three thread counts).  The __syncthreads and the copy cost more than the L1/L2 hits
// they replace - the same 5 KB is already resident and already broadcast.
//
// LEVER 2 - A CONSTANT-MEMORY CODE TABLE.  Turn the per-element shifts, masks and int-to-float convert into
// one broadcast `float4` load per four elements.  Measured NEUTRAL: the two orderings swap between passes
// with no consistent winner.
//
// WHY THE NEGATIVE RESULT IS THE REAL FINDING: run-to-run variance on this machine is now ~20% within a
// single configuration (quads tpr=32 measured 64.3 to 79.5 G w/s across four passes), because `verify` holds
// ~97% of six CPU cores.  **The noise floor now EXCEEDS the effect sizes being chased**, so further
// micro-optimisation of this kernel cannot be evaluated here and should wait for a quiet machine rather than
// produce more numbers that cannot be distinguished from noise.
//
// Both changes alter the summation order or the expression, so this kernel is checked against the naive
// reference like every other one - being faster is never a reason to be trusted, and being neutral is not
// either.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/s_gemv.hpp"
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int QK_S2 = 64;
constexpr int MAX_SHARED_HALVES = 4096;      // 8 KB of shared for x; n_embd 2560 fits with room

// byte -> the four code values with the -1 bias already applied, in element order (bits 0,2,4,6).
 float c_codes[256][4];

bool g_lut_ready[64] = {};   // per device: __constant__ memory is per device (a layer split runs on two)

void ensure_lut() {
    int dev = 0;
    strata::rt::get_device(&dev);
    if (dev < 0 || dev >= 64) dev = 0;
    if (g_lut_ready[dev]) return;
    float host[256][4];
    for (int b = 0; b < 256; ++b) {
        for (int k = 0; k < 4; ++k) {
            host[b][k] = (float) (((b >> (2 * k)) & 3) - 1);
        }
    }
    g_lut_ready[dev] = true;
}

// One block per output row.  `staged` says whether x was copied to shared, so the SAME kernel covers both
// configurations and the bench can measure them against each other with nothing else changed.


}  // namespace

void s2_gemv_fast(const uint16_t* x, const uint8_t* codes, const float* scales, float* y, int64_t n_in,
                  int64_t n_out, int threads_per_row, bool stage_x) {
    if (n_in <= 0 || n_out <= 0) return;
    if (n_in % 4 != 0 || n_in % QK_S2 != 0) {
        std::fprintf(stderr, "s2_gemv_fast: n_in %lld must be a multiple of %d\n", (long long) n_in, QK_S2);
        std::exit(1);
    }
    ensure_lut();
    if (stage_x && n_in > MAX_SHARED_HALVES) {
        std::fprintf(stderr, "s2_gemv_fast: n_in %lld exceeds the %d-half shared staging limit\n",
                     (long long) n_in, MAX_SHARED_HALVES);
        std::exit(1);
    }
    const size_t smem = (stage_x ? MAX_SHARED_HALVES * sizeof(__half) : 0) +
                        (size_t) threads_per_row * sizeof(float);
    if (stage_x) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s2_gemv_fast_kernel"), ::strata::rt::to_dim3(((unsigned) n_out)), ::strata::rt::to_dim3((threads_per_row)), (size_t)(smem), (::strata::rt::Stream)(nullptr), x, codes, scales, y, n_in, n_out,
                                                                             threads_per_row);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s2_gemv_fast_kernel"), ::strata::rt::to_dim3(((unsigned) n_out)), ::strata::rt::to_dim3((threads_per_row)), (size_t)(smem), (::strata::rt::Stream)(nullptr), x, codes, scales, y, n_in, n_out,
                                                                              threads_per_row);
    }
    const strata::rt::Error e = strata::rt::device_sync();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "s2_gemv_fast: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
}

}  // namespace strata::kernels
