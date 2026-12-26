// src/kernels/cuda/quantize_act.cu - P2.S2: quantize an activation the way ggml converts src1.
//
// WHY THIS EXISTS AT ALL.  `ggml_mul_mat` converts the ACTIVATION (src1) to the weight's `vec_dot_type`
// before the dot product - the rule established over rounds 119-136 and written into `ref/quant.py` as
// `apply_src1`.  The CPU expert path already honours it (`bench/micro/cpu_s2.cpp` quantizes to int8 and uses
// `vpdpbusd`), and its P0.T2 parity passes at 1.461e-06.  The GPU kernels added in rounds 166-177 take FP16
// activations instead.  **Left that way, the two paths would compute different numbers for different experts
// of the SAME token** - not a tolerance question, an inconsistency inside one forward pass.
//
// Q2_0 IS THE CASE THAT MATTERS: the routed experts are all Q2_0, `Q2_0 -> Q8_0`, and that is 31.64 GiB of the
// 38 GiB pack.  Q8_K (for the K-quants and IQ4_XS) is the other half of the table and is not here yet.
//
// THE THREE SUBTLETIES, each of which was paid for once already and is transcribed rather than recalled:
//
//   1. `d32 = amax / 127.0f` is computed in FP32, and the QUANTIZED INTEGERS divide by **d32**, not by the
//      fp16-rounded value that gets stored.  Conflating the two shifts every quant near a rounding boundary -
//      measured against ggml's own bytes, 18 of 80 blocks differed, and because Q2_0 experts convert to Q8_0
//      the error landed in all 48 MoE blocks and made the end-to-end KL WORSE.
//   2. The reference divides in FLOAT64 (`blk.astype(np.float64) / float(np.float32(d32))`) and rounds with
//      `rint` - half to even.  This kernel therefore divides in double too: an FP32 division followed by
//      `rintf` differs from the reference wherever the f32 quotient rounds across a .5 boundary.
//   3. The DEQUANTIZED value is `q * d16`, the fp16 scale, not `q * d32`.  The block stores fp16 and that is
//      what a reader multiplies by.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {


// THE fp16 CONVERSION LIVES IN `strata/kernels/f16_bits.hpp`, and this file used to carry its own copy.
//
// Round 198 found the private copy wrong in a way no fixture here could see: it tested `if (exp >= 31)` to
// detect an out-of-range exponent, which conflates an f32 INF/NAN (raw exponent 255) with a FINITE value too
// large for fp16.  Every finite overflow - 1e30, 65536, 1e45 - came back as a NaN instead of saturating to
// inf, and this file's fixture is O(1) throughout, so it passed.  A numpy-generated oracle caught it on its
// first run.  Three copies of a converter whose failure mode is silent wrong bits was two copies too many.




/// **THE HIT PATH'S QUANTIZER, AND IT EXISTS TO REPRODUCE `act_quant_q8_1` EXACTLY (R4.2h, round 331).**
///
/// The engine computes every routed expert twice.  MISSES go through `cpu/expert.cpp:138 act_quant_q8_1`
/// into the VNNI kernel; HITS went through `quantize_q8_0` above.  **Those are not the same quantization**,
/// and round 330 measured the difference with both real implementations linked
/// (`bench/micro/act_quant_parity.cu`):
///
///     int8 activations differing : 0 of 2560                       <- this rule's ties are measure-zero
///     chunks whose SCALE differs : 80 of 80, max rel 4.761e-04     <- 2^-11: fp32 vs the block's fp16
///
/// The scale is the difference that matters: `ActQ::scale` is `float` and the CPU kernel multiplies by it
/// (`expert.cpp:92`), while `row_dot_s2_q8` read `f16_at(xb)` out of the `block_q8_0`.  So this variant
/// writes the SAME 34-byte blocks (the kernel's indexing is unchanged) **and** a parallel fp32 scale array
/// carrying `d32` unrounded.
///
/// It also adopts the CPU's ROUNDING RULE - multiply by the reciprocal, round half AWAY FROM ZERO - rather
/// than this file's `rint`.  That is deliberate and it is the opposite of the direction the comment above
/// argues for.  `quantize_q8_0` was tuned to match **ggml's Q8_0 bytes**, which is right for the pack and for
/// `moe_hit_parity`.  This function's job is different: it must match **this engine's own CPU reference**,
/// because a hit and a miss for the same expert on the same layer have to produce the same number.  The CPU
/// path is the reference - C1 passes on it - so the hit path is brought to it, not the reverse.


// A warp a block, lane i on value i: the block's |max| is a max over the same values (0 for none above it, as the
// serial scan from 0 through fmaxf), so every byte is the per-thread loop's.




// ===================== Q8_K =====================
//
// `block_q8_K` = { float d ; int8_t qs[256] ; int16_t bsums[16] } = 292 bytes, no padding
// (`static_assert` in ggml-common.h).  QK_K = 256.

constexpr int Q8K_BYTES = 292;

// `nearest_int_dev` and the per-block quantizers live in `quantize_act_dev.cuh` (shared with the fused
// kernels); the comment that used to justify this copy is there.





// ===================== fused silu(gate) * up + quantize =====================
//
// ONE kernel where two ran: `swiglu_kernel` wrote the products and the quantizer read them back.  The
// products land in `gate_out` exactly as the standalone kernels stored them and the blocks are the same
// bytes the standalone quantizers produced - the quantizer bodies (`quantize_act_dev.cuh`) run verbatim over
// the shared products.  The swilu is PARALLEL (one lane per element): the first version ran 32 exp calls
// serially per thread and measured SLOWER than the two kernels it replaced (M=8: +22.9%).
//
// `SwiluKind` selects the expression because the engine really has three (see `swiglu.cuh`); each is the
// verbatim expression of the standalone kernel that this replaces.



// One WARP per 32-element block of pairs: lane j computes pair j (parallel exp), the products stage through
// shared memory, then the quantizer body runs on them exactly as `quantize_q8_0_kernel` did.


// The same for the Q8_K contract (the shared expert's down projection): one warp per 256-element block,
// lane j taking pairs j, j+32, ... so the 256 exp calls spread over the warp.


template <int KIND>
void swilu_quantize_q8_0_launch(const float* gate, const float* up, float* gate_out, int64_t n, uint8_t* blocks,
                                float* scales, void* stream) {
    const long long nb = n / QK8_0;
    const int threads = 128;                                 // 4 warps = 4 blocks of 32 pairs
    const unsigned grid = (unsigned) ((nb + 3) / 4);
    if (scales != nullptr)
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("swilu_quantize_q8_0_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), gate, up, gate_out, blocks, scales, nb);
    else
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("swilu_quantize_q8_0_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), gate, up, gate_out, blocks, nullptr, nb);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "swilu_quantize_q8_0 launch: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    if (stream == nullptr) strata::rt::device_sync();
}

// ===================== every activation image of x in ONE pass =====================
//
// The layer start quantized `x` with two or three kernels (Q8_0, Q8_K, bf16) - three reads of the same
// buffer and three launches, per layer.  One kernel here produces whichever images the caller asks for;
// every image's bytes are what its standalone kernel produced (the per-block math is shared, and each block
// reads the same `x` values).  Null pointers skip that image.


}  // namespace

void swilu_quantize_q8_0(const float* gate, const float* up, float* gate_out, int64_t n, int swilu_kind,
                         uint8_t* blocks, void* stream) {
    if (n <= 0) return;
    if (n % QK8_0 != 0) {
        std::fprintf(stderr, "swilu_quantize_q8_0: n %lld is not a multiple of %d\n", (long long) n, QK8_0);
        std::exit(1);
    }
    switch (swilu_kind) {
        case 0: swilu_quantize_q8_0_launch<0>(gate, up, gate_out, n, blocks, nullptr, stream); break;
        case 1: swilu_quantize_q8_0_launch<1>(gate, up, gate_out, n, blocks, nullptr, stream); break;
        default: swilu_quantize_q8_0_launch<2>(gate, up, gate_out, n, blocks, nullptr, stream); break;
    }
}

void swilu_quantize_q8_0_scaled(const float* gate, const float* up, float* gate_out, int64_t n, int swilu_kind,
                                uint8_t* blocks, float* scales, void* stream) {
    if (n <= 0) return;
    if (n % QK8_0 != 0) {
        std::fprintf(stderr, "swilu_quantize_q8_0_scaled: n %lld is not a multiple of %d\n", (long long) n, QK8_0);
        std::exit(1);
    }
    if (scales == nullptr) {
        std::fprintf(stderr, "swilu_quantize_q8_0_scaled: scales is null\n");
        std::exit(1);
    }
    switch (swilu_kind) {
        case 0: swilu_quantize_q8_0_launch<0>(gate, up, gate_out, n, blocks, scales, stream); break;
        case 1: swilu_quantize_q8_0_launch<1>(gate, up, gate_out, n, blocks, scales, stream); break;
        default: swilu_quantize_q8_0_launch<2>(gate, up, gate_out, n, blocks, scales, stream); break;
    }
}

void swilu_quantize_q8_K(const float* gate, const float* up, float* gate_out, int64_t n, int swilu_kind,
                         uint8_t* blocks, void* stream) {
    if (n <= 0) return;
    if (n % QK_K != 0) {
        std::fprintf(stderr, "swilu_quantize_q8_K: n %lld is not a multiple of %d\n", (long long) n, QK_K);
        std::exit(1);
    }
    const long long nb = n / QK_K;
    const int threads = 64;                                  // 2 warps = 2 blocks of 256 pairs
    const unsigned grid = (unsigned) ((nb + 1) / 2);
    switch (swilu_kind) {
        case 0:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("swilu_quantize_q8_K_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), gate, up, gate_out, blocks, nb); break;
        case 1:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("swilu_quantize_q8_K_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), gate, up, gate_out, blocks, nb); break;
        default:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("swilu_quantize_q8_K_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), gate, up, gate_out, blocks, nb); break;
    }
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "swilu_quantize_q8_K launch: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    if (stream == nullptr) strata::rt::device_sync();
}

void quantize_q8_0(const float* x, uint8_t* blocks, int64_t n, void* stream) {
    if (n <= 0) return;
    if (n % QK8_0 != 0) {
        std::fprintf(stderr, "quantize_q8_0: n %lld is not a multiple of %d\n", (long long) n, QK8_0);
        std::exit(1);
    }
    const long long nb = n / QK8_0;
    const int threads = 128;
    const unsigned grid = (unsigned) ((nb + threads - 1) / threads);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("quantize_q8_0_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, blocks, nb);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "quantize_q8_0 launch: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    if (stream == nullptr) strata::rt::device_sync();
}

/// See `quantize_q8_0_scaled_kernel`.  Writes the same 34-byte `block_q8_0` layout as `quantize_q8_0`, plus
/// `scales[n/32]` carrying the fp32 `s` the CPU path used - so a hit can be computed with the CPU's
/// multiplier instead of the block's fp16 `d`.  `scales` must not be null.
void quantize_q8_0_scaled(const float* x, uint8_t* blocks, float* scales, int64_t n, void* stream) {
    if (n <= 0) return;
    if (n % QK8_0 != 0) {
        std::fprintf(stderr, "quantize_q8_0_scaled: n %lld is not a multiple of %d\n", (long long) n, QK8_0);
        std::exit(1);
    }
    if (scales == nullptr) {
        std::fprintf(stderr, "quantize_q8_0_scaled: scales is null\n");
        std::exit(1);
    }
    const long long nb = n / QK8_0;
    const int threads = 128;
    static const bool old_q80 = [] {
        const char* e = std::getenv("STRATA_OLD_Q80_SCALED");
        return e != nullptr && e[0] == '1';
    }();
    if (old_q80) {
        const unsigned grid = (unsigned) ((nb + threads - 1) / threads);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("quantize_q8_0_scaled_thread_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, blocks, scales, nb);
    } else {
        const unsigned grid = (unsigned) ((nb + threads / 32 - 1) / (threads / 32));   // a warp a block
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("quantize_q8_0_scaled_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, blocks, scales, nb);
    }
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "quantize_q8_0_scaled launch: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    if (stream == nullptr) strata::rt::device_sync();
}

void dequant_q8_0(const uint8_t* blocks, float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    const long long nb = n / QK8_0;
    const int threads = 128;
    const unsigned grid = (unsigned) ((nb + threads - 1) / threads);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_q8_0_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), blocks, x, nb);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "dequant_q8_0 launch: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    if (stream == nullptr) strata::rt::device_sync();
}

void quantize_q8_K(const float* x, uint8_t* blocks, int64_t n, void* stream) {
    if (n <= 0) return;
    if (n % QK_K != 0) {
        std::fprintf(stderr, "quantize_q8_K: n %lld is not a multiple of %d\n", (long long) n, QK_K);
        std::exit(1);
    }
    const long long nb = n / QK_K;
    const int threads = 64;                       // one block per thread, and a block is 256 elements
    const unsigned grid = (unsigned) ((nb + threads - 1) / threads);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("quantize_q8_K_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, blocks, nb);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "quantize_q8_K launch: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    if (stream == nullptr) strata::rt::device_sync();
}

void dequant_q8_K(const uint8_t* blocks, float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    const long long nb = n / QK_K;
    const int threads = 64;
    const unsigned grid = (unsigned) ((nb + threads - 1) / threads);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_q8_K_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), blocks, x, nb);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "dequant_q8_K launch: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    if (stream == nullptr) strata::rt::device_sync();
}

void quantize_act_images(const float* x, int64_t n, uint8_t* q8_0_blocks, uint8_t* q8_K_blocks,
                         uint16_t* bf16, void* stream) {
    if (n <= 0) return;
    if (q8_0_blocks == nullptr && q8_K_blocks == nullptr && bf16 == nullptr) return;
    if (n % 32 != 0 || (q8_K_blocks != nullptr && n % QK_K != 0)) {
        std::fprintf(stderr, "quantize_act_images: n %lld must be a multiple of %d (and %d for Q8_K)\n",
                     (long long) n, 32, QK_K);
        std::exit(1);
    }
    const long long nb = n / 32;
    const int threads = 128;
    const unsigned grid = (unsigned) ((nb + threads - 1) / threads);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("quantize_images_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, q8_0_blocks, q8_K_blocks, bf16, n);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "quantize_act_images launch: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    if (stream == nullptr) strata::rt::device_sync();
}

}  // namespace strata::kernels
