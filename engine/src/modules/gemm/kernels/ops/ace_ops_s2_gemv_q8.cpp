// src/kernels/cuda/s2_gemv_q8.cu - the S2 GEMV that consumes Q8_0 ACTIVATIONS, as ggml does.
//
// THE GAP THIS CLOSES (round 186).  `ggml_mul_mat` converts src1 - the ACTIVATION - to the weight's
// `vec_dot_type` before the dot product, and for Q2_0 that is Q8_0.  The CUDA kernels built in rounds 166-177
// take FP16 activations instead, while the CPU expert path (`bench/micro/cpu_s2.cpp`) already quantizes to int8
// and uses `vpdpbusd`.  Left that way the two paths compute different numbers for different experts of the SAME
// token, and the measured size of the difference is the activation contract itself: 0.9498% relative, against
// P2.S2's 1e-3 tolerance for FP16 paths.
//
// This is the CORRECTNESS version, not the fast one.  It dequantizes each activation (`xq * dx`) inside the
// loop and does the same float arithmetic as `s2_gemv_quads`; the speed win available here is `__dp4a`, which
// turns four int8 MACs into one instruction, and that belongs to Phase 3 once the numerics are settled.  The
// phase's rule is the simplest correct kernel first, and a dp4a version whose numerics are wrong would be
// indistinguishable from a fast one.
//
// Layout: activations are (n_in/32) ggml Q8_0 blocks, 34 bytes each - `fp16 d` then `int8 qs[32]` - produced by
// `strata::kernels::quantize_q8_0`.  A quad of four elements lies inside one 32-element block, so the block
// scale is constant across it and is loaded once.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int QK_S2 = 64;



}  // namespace

void s2_gemv_q8(const uint8_t* act, const uint8_t* codes, const float* scales, float* y, int64_t n_in,
                int64_t n_out, int threads_per_row, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    if (n_in % QK8_0 != 0 || n_in % QK_S2 != 0) {
        std::fprintf(stderr, "s2_gemv_q8: n_in %lld must be a multiple of %d\n", (long long) n_in, QK_S2);
        std::exit(1);
    }
    const size_t smem = (size_t) threads_per_row * sizeof(float);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s2_gemv_q8_kernel"), ::strata::rt::to_dim3(((unsigned) n_out)), ::strata::rt::to_dim3((threads_per_row)), (size_t)(smem), (::strata::rt::Stream)((strata::rt::Stream) stream), act, codes, scales, y,
                                                                                         n_in, n_out,
                                                                                         threads_per_row);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "s2_gemv_q8 launch: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    if (stream == nullptr) strata::rt::device_sync();
}

}  // namespace strata::kernels
