// src/kernels/cuda/s_gemv.cu - P2.S2: the S-family GEMV, one thread per output row.
//
// Naive per the phase rule: dequantize on the fly, FP32 accumulation inside the row, no shared memory, no
// vector loads.  The kernel is templated on the code WIDTH (a compile-time property of the unpacking loop) and
// takes the rest of the per-type attributes as run-time arguments, because the manifest supplies them per
// tensor and a 13-way switch inside the inner loop would be the naive-but-wrong kind of naive.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/s_gemv.hpp"
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

// `kvalues_iq4nl`: the non-linear codebook, verbatim from ggml-common.h / ggml-quants.c.
//
// **IT WAS IN `__constant__` FOR THE WRONG REASON, AND IT COST 2.12x.**  The old comment justified constant
// memory with "every thread reads it and it is the same 16 values for the whole launch".  That reasoning is
// exactly backwards: constant memory is fast when the access is UNIFORM - every lane reading the SAME address -
// and a NON-LINEAR codebook means every lane reads a DIFFERENT index, which is the pattern it handles worst.
//
// Measured on `attn_qkv` (IQ4_XS, 10240 x 2560), forcing the Affine codebook so that the memory traffic and the
// instruction count stay identical and only the table read is removed:
//
//     codebook probe: IQ4NL 0.2032 ms   Affine 0.0960 ms   ratio 2.12x
//
// `decode_tbl` below reads a SHARED copy instead: 16 bytes loaded once per block, then an index into shared
// memory that costs at most a four-way bank conflict.  The `__constant__` array stays as the source of it.
 signed char kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                       1,   13,   25,  38,  53,  69,  89,  113};



/// The same decode with the codebook in SHARED memory, which is what the hot kernels use - see the measurement
/// above.  A divergent read of a 16-entry table is the one access pattern constant memory is worst at.


// ---- Q8_K ACTIVATIONS ----------------------------------------------------------------------------------
//
// 292 bytes per 256 elements: `{ f32 d ; int8_t qs[256] ; int16_t bsums[16] }`.  `bsums` is not read - it
// exists for ggml's AVX2 dot product - but the STRIDE includes it, so a buffer from `quantize_q8_K` passes
// straight in.
//
// The block's `d` sits at a 4-byte-aligned offset from the buffer base as long as the base is aligned, which
// `cudaMalloc` guarantees.
constexpr int Q8K_BLOCK_BYTES = 292;
constexpr int Q8K_BLOCK_ELEMS = 256;



/// **THE Q8_0 ACTIVATION**, which is what the LEGACY block formats want: `block_q8_0` is `{fp16 d; int8 qs[32]}`,
/// 34 bytes per 32 elements, produced by `quantize_q8_0`.
///
/// THE ENGINE HAD NO GEMV FOR THIS, and it was the last activation-contract gap (LEDGER L54).  It was described
/// as "Q8_K is not implemented", which is not the situation: `ffn_down_shexp` is IQ4_NL/Q4_0/Q5_0/Q8_0 in EVERY
/// layer, whose `vec_dot_type` is Q8_0 - and its `n_in` is 640, which is not a multiple of 256, so **Q8_K is
/// STRUCTURALLY IMPOSSIBLE for it rather than merely absent**.  Every other legacy tensor in the pack is Q2_0,
/// whose attributes happen to be S2's, which is how the S2-only kernel covered them and the hole stayed hidden.
constexpr int Q8_0_BLOCK_BYTES = 34;
constexpr int Q8_0_BLOCK_ELEMS = 32;



/// The Q8_K path, with the SAME weight decode as `s_gemv_kernel` and a different activation loader.  The two
/// are separate kernels rather than one templated on the activation kind because the activation POINTER TYPE
/// differs (`uint16_t*` vs `uint8_t*`) and a templated pointer would need a cast at every call site - which is
/// where a wrong stride would hide.


/// One warp per output row, lanes striding the reduction axis: for a fixed `i` consecutive lanes read
/// consecutive activations, which is the coalescing that matters once the output width is small.
///
/// **`group_shift`, NOT `group_elems`, AND IT COSTS A DIVISION PER ELEMENT IF YOU GET IT WRONG.**  The
/// sibling fp16 kernel was given this treatment ("a 64-bit integer division on this hardware is a long
/// instruction sequence - one per element, in the hottest loop in the engine") and THIS one was not: it kept
/// `i / group_elems` with `group_elems` a RUNTIME value, once per element, in the kernel that carries most of
/// the model's weight bytes.  Every group size the format defines is a power of two, so the divisor is passed
/// as its logarithm and the division becomes a shift; the host refuses a non-power-of-two group rather than
/// computing a wrong index.
/// ONE KERNEL FOR BOTH QUANTIZED ACTIVATIONS, templated on which block format `x` holds.  A second copy with a
/// different loader would be a second thing to get wrong, and the only difference IS the loader - the weight
/// decode, the quad loop, the shared codebook and the reduction are identical.




}  // namespace

void s_gemv(const uint16_t* x, const uint8_t* codes, const float* scales, const float* offset, float* y,
            int64_t n_in, int64_t n_out, const SForm& form) {
    if (n_in <= 0 || n_out <= 0) return;
    if (form.group_elems <= 0 || n_in % form.group_elems != 0) {
        std::fprintf(stderr, "s_gemv: n_in %lld is not a multiple of group_elems %d\n", (long long) n_in,
                     form.group_elems);
        std::exit(1);
    }
    if (form.has_offset && offset == nullptr) {
        std::fprintf(stderr, "s_gemv: form says has_offset but offset is null\n");
        std::exit(1);
    }
    const int threads = 128;
    const long long blocks = (n_out + threads - 1) / threads;
    const int cb = (int) form.codebook;
    switch (form.code_bits) {
        case 2:
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s_gemv_kernel"), ::strata::rt::to_dim3(((unsigned) blocks)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(nullptr), x, codes, scales, offset, y, n_in, n_out,
                                                             form.code_bias, cb, form.group_elems,
                                                             form.has_offset ? 1 : 0);
            break;
        case 4:
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s_gemv_kernel"), ::strata::rt::to_dim3(((unsigned) blocks)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(nullptr), x, codes, scales, offset, y, n_in, n_out,
                                                             form.code_bias, cb, form.group_elems,
                                                             form.has_offset ? 1 : 0);
            break;
        case 8:
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s_gemv_kernel"), ::strata::rt::to_dim3(((unsigned) blocks)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(nullptr), x, codes, scales, offset, y, n_in, n_out,
                                                             form.code_bias, cb, form.group_elems,
                                                             form.has_offset ? 1 : 0);
            break;
        default:
            std::fprintf(stderr, "s_gemv: unsupported code_bits %d\n", form.code_bits);
            std::exit(1);
    }
    const strata::rt::Error e = strata::rt::device_sync();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "s_gemv: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
}

namespace {

// One BLOCK per output row, `threads_per_row` threads splitting it.  Parallelism becomes
// n_out * threads_per_row instead of n_out, which is the whole point: gate/up is [2560 x 640] and 640 threads
// cannot fill 48 SMs.
//
// The reduction is a fixed tree over shared memory rather than atomics, so the result is DETERMINISTIC for a
// given threads_per_row - a race would make the parity test flaky rather than wrong, which is the worst kind
// of failing test.
// NOTE ON `g = e >> group_shift`.  The group index was `e / group_elems` with `group_elems` a RUNTIME value,
// and a 64-bit integer division on this hardware is a long instruction sequence - one per element, in the
// hottest loop in the engine.  Every group size this format defines is a POWER OF TWO (16, 32, 64), so the
// divisor is passed as its logarithm and the division becomes a shift.  The host wrapper refuses a
// non-power-of-two group rather than silently computing a wrong index.


}  // namespace

static void s_gemv_split_impl(const uint16_t* x, const uint8_t* codes, const float* scales,
                               const float* offset, float* y, int64_t n_in, int64_t n_out, const SForm& form,
                               int threads_per_row, strata::rt::Stream stream, bool sync) {
    if (n_in <= 0 || n_out <= 0) return;
    if (threads_per_row < 1 || (threads_per_row & (threads_per_row - 1)) != 0 || threads_per_row > 1024) {
        std::fprintf(stderr, "s_gemv_split: threads_per_row must be a power of two in 1..1024, got %d\n",
                     threads_per_row);
        std::exit(1);
    }
    const int cb = (int) form.codebook;
    // Every group size this format defines is a power of two, which is what lets the per-element group index
    // be a shift.  Refuse anything else rather than compute a wrong index quietly.
    if (form.group_elems <= 0 || (form.group_elems & (form.group_elems - 1)) != 0) {
        std::fprintf(stderr, "s_gemv_split: group_elems must be a power of two, got %d\n", form.group_elems);
        std::exit(1);
    }
    // AND THE QUAD MUST FIT INSIDE ONE GROUP: four consecutive elements share a scale and the kernel reads
    // exactly one.  Every group size this format defines is 16, 32 or 64, so this cannot fire on a real pack.
    if (form.group_elems % 4 != 0) {
        std::fprintf(stderr, "s_gemv_split: group_elems %d is not a multiple of 4\n", form.group_elems);
        std::exit(1);
    }
    int group_shift = 0;
    while ((1 << group_shift) < form.group_elems) ++group_shift;
    const size_t smem = (size_t) threads_per_row * sizeof(float);
    const unsigned grid = (unsigned) n_out;
    switch (form.code_bits) {
        case 2:
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s_gemv_split_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((threads_per_row)), (size_t)(smem), (::strata::rt::Stream)(stream), x, codes, scales, offset, y, n_in, n_out, form.code_bias, cb, form.group_elems,
                group_shift, form.has_offset ? 1 : 0, threads_per_row);
            break;
        case 4:
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s_gemv_split_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((threads_per_row)), (size_t)(smem), (::strata::rt::Stream)(stream), x, codes, scales, offset, y, n_in, n_out, form.code_bias, cb, form.group_elems,
                group_shift, form.has_offset ? 1 : 0, threads_per_row);
            break;
        case 8:
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s_gemv_split_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((threads_per_row)), (size_t)(smem), (::strata::rt::Stream)(stream), x, codes, scales, offset, y, n_in, n_out, form.code_bias, cb, form.group_elems,
                group_shift, form.has_offset ? 1 : 0, threads_per_row);
            break;
        default:
            std::fprintf(stderr, "s_gemv_split: unsupported code_bits %d\n", form.code_bits);
            std::exit(1);
    }
    if (sync) {
        const strata::rt::Error e = strata::rt::device_sync();
        if (e != strata::rt::Ok) {
            std::fprintf(stderr, "s_gemv_split: %s\n", strata::rt::error_string(e));
            std::exit(1);
        }
    }
}

void s_gemv_split(const uint16_t* x, const uint8_t* codes, const float* scales, const float* offset,
                  float* y, int64_t n_in, int64_t n_out, const SForm& form, int threads_per_row) {
    s_gemv_split_impl(x, codes, scales, offset, y, n_in, n_out, form, threads_per_row, (strata::rt::Stream) 0, true);
}

void s_gemv_split_async(const uint16_t* x, const uint8_t* codes, const float* scales, const float* offset,
                        float* y, int64_t n_in, int64_t n_out, const SForm& form, int threads_per_row,
                        void* stream) {
    s_gemv_split_impl(x, codes, scales, offset, y, n_in, n_out, form, threads_per_row, (strata::rt::Stream) stream,
                      false);
}

// ---- the Q8_K entry points -----------------------------------------------------------------------------

namespace {

bool q8k_form_ok(const SForm& form, int64_t n_in, const char* who) {
    if (form.group_elems <= 0 || n_in % form.group_elems != 0) {
        std::fprintf(stderr, "%s: n_in %lld is not a multiple of group_elems %d\n", who, (long long) n_in,
                     form.group_elems);
        return false;
    }
    if (n_in % Q8K_BLOCK_ELEMS != 0) {
        // `quantize_q8_K` requires this too, and a partial block would read past the end of the activation.
        std::fprintf(stderr, "%s: n_in %lld is not a multiple of the Q8_K block %d\n", who, (long long) n_in,
                     Q8K_BLOCK_ELEMS);
        return false;
    }
    return true;
}

void finish(const char* who, void* stream) {
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "%s launch: %s\n", who, strata::rt::error_string(e));
        std::exit(1);
    }
    if (stream != nullptr) return;
    const strata::rt::Error s = strata::rt::device_sync();
    if (s != strata::rt::Ok) {
        std::fprintf(stderr, "%s: %s\n", who, strata::rt::error_string(s));
        std::exit(1);
    }
}

}  // namespace

void s_gemv_q8k(const uint8_t* x_q8k, const uint8_t* codes, const float* scales, const float* offset, float* y,
                int64_t n_in, int64_t n_out, const SForm& form, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    if (!q8k_form_ok(form, n_in, "s_gemv_q8k")) std::exit(1);
    const int threads = 128;
    const unsigned blocks = (unsigned) ((n_out + threads - 1) / threads);
    const int cb = (int) form.codebook;
    const int ho = form.has_offset ? 1 : 0;
    switch (form.code_bits) {
        case 4:
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s_gemv_q8k_kernel"), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x_q8k, codes, scales, offset, y, n_in, n_out, form.code_bias, cb, form.group_elems, ho);
            break;
        case 8:
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s_gemv_q8k_kernel"), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x_q8k, codes, scales, offset, y, n_in, n_out, form.code_bias, cb, form.group_elems, ho);
            break;
        default:
            // 2-bit S2 never has a Q8_K activation: its `vec_dot_type` is Q8_0.  Refusing is better than
            // running a kernel that would be numerically wrong in a way the caller cannot see.
            std::fprintf(stderr, "s_gemv_q8k: code_bits %d has no Q8_K contract "
                                 "(S2 uses Q8_0; see docs/activation-contract.md)\n", form.code_bits);
            std::exit(1);
    }
    finish("s_gemv_q8k", stream);
}

void s_gemv_q8k_split(const uint8_t* x_q8k, const uint8_t* codes, const float* scales, const float* offset,
                      float* y, int64_t n_in, int64_t n_out, const SForm& form, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    if (!q8k_form_ok(form, n_in, "s_gemv_q8k_split")) std::exit(1);
    // THE GROUP SIZE IS PASSED AS ITS LOGARITHM: see the note on the kernel.  A non-power-of-two group would
    // make the shift a WRONG INDEX rather than a slow one, so it is refused here.
    int group_shift = 0;
    while ((1 << group_shift) < form.group_elems) ++group_shift;
    if ((1 << group_shift) != form.group_elems) {
        std::fprintf(stderr, "s_gemv_q8k_split: group_elems %d is not a power of two\n", form.group_elems);
        std::exit(1);
    }
    // AND THE QUAD MUST FIT INSIDE ONE GROUP.  Four consecutive elements share a scale, so a group smaller
    // than four would need two of them and the kernel reads exactly one.  Every group size this format
    // defines is 16, 32 or 64, so this cannot fire on a real pack - it is here because a future one could.
    if (form.group_elems % 16 != 0) {
        std::fprintf(stderr, "s_gemv_q8k_split: group_elems %d is not a multiple of 16\n", form.group_elems);
        std::exit(1);
    }
    const int threads = 256;
    const int warps = threads / 32;
    const unsigned blocks = (unsigned) ((n_out + warps - 1) / warps);
    const int cb = (int) form.codebook;
    const int ho = form.has_offset ? 1 : 0;
    switch (form.code_bits) {
        case 4:
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s_gemv_q8_split_kernel"), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x_q8k, codes, scales, offset, y, n_in, n_out, form.code_bias, cb, group_shift, ho);
            break;
        case 8:
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s_gemv_q8_split_kernel"), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x_q8k, codes, scales, offset, y, n_in, n_out, form.code_bias, cb, group_shift, ho);
            break;
        default:
            std::fprintf(stderr, "s_gemv_q8k_split: code_bits %d has no Q8_K contract\n", form.code_bits);
            std::exit(1);
    }
    finish("s_gemv_q8k_split", stream);
}

void s_gemv_q8_0_split(const uint8_t* x_q8_0, const uint8_t* codes, const float* scales, const float* offset,
                       float* y, int64_t n_in, int64_t n_out, const SForm& form, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    // THE ACTIVATION IS `block_q8_0`, 32 elements per block, so `n_in` must be a multiple of 32 - which is a
    // WEAKER requirement than Q8_K's 256 and is exactly why this kernel has to exist: `ffn_down_shexp` has
    // n_in = 640, a multiple of 32 that is NOT a multiple of 256.
    if (n_in % Q8_0_BLOCK_ELEMS != 0) {
        std::fprintf(stderr, "s_gemv_q8_0_split: n_in %lld is not a multiple of %d\n", (long long) n_in,
                     Q8_0_BLOCK_ELEMS);
        std::exit(1);
    }
    // the same two checks `s_gemv_q8k_split` makes, for the same reasons - see the notes there
    if (form.group_elems <= 0 || (form.group_elems & (form.group_elems - 1)) != 0) {
        std::fprintf(stderr, "s_gemv_q8_0_split: group_elems must be a power of two, got %d\n",
                     form.group_elems);
        std::exit(1);
    }
    // SIXTEEN, NOT FOUR: a lane-iteration takes QE = 16 consecutive elements under ONE scale (see the kernel),
    // so a group of 4 or 8 would read the wrong scale for most of them.  The Q8_K launcher already said 16.
    if (form.group_elems % 16 != 0) {
        std::fprintf(stderr, "s_gemv_q8_0_split: group_elems %d is not a multiple of 16\n", form.group_elems);
        std::exit(1);
    }
    int group_shift = 0;
    while ((1 << group_shift) < form.group_elems) ++group_shift;

    const int threads = 256;
    const int warps = threads / 32;
    const unsigned blocks = (unsigned) ((n_out + warps - 1) / warps);
    const int cb = (int) form.codebook;
    const int ho = form.has_offset ? 1 : 0;
    switch (form.code_bits) {
        case 4:
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s_gemv_q8_split_kernel"), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x_q8_0, codes, scales, offset, y, n_in, n_out, form.code_bias, cb, group_shift, ho);
            break;
        case 8:
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s_gemv_q8_split_kernel"), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x_q8_0, codes, scales, offset, y, n_in, n_out, form.code_bias, cb, group_shift, ho);
            break;
        default:
            std::fprintf(stderr, "s_gemv_q8_0_split: code_bits %d has no Q8_0 contract\n", form.code_bits);
            std::exit(1);
    }
    finish("s_gemv_q8_0_split", stream);
}

}  // namespace strata::kernels
