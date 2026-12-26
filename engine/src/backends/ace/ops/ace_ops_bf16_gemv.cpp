// src/kernels/cuda/bf16_gemv.cu - the BF16 GEMV.  See the header for why it is not `s_gemv`.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/bf16_gemv.hpp"

#include "strata/kernels/bf16_bits.hpp"
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;

/// One thread per output row, walking it contiguously.  Kept as the naive reference the split version is
/// checked against, and used directly for the shapes where the output width is already large.


/// One WARP per output row, lanes striding the reduction axis.  For a fixed `i` consecutive lanes touch
/// consecutive addresses in this layout, so the load is coalesced - the property that took `gr_read` from
/// 262 ms/token to 8.9.


/// TPR lanes cooperate on ONE row's reduction: `threads_per_row` threads each take a strided slice and the
/// block reduces through shared memory.  Used when the output width is too small to fill the machine.


/// TWO weight matrices from one read of x - llama.cpp's `*_mul_mat_multi` shape.  One warp computes row `o`
/// of `w1` and row `o` of `w2` with two independent accumulators over the SAME lane-strided loop, so each
/// accumulator sees the addend sequence its standalone `bf16_gemv_warp_kernel` run gave it: bitwise equal
/// (checked by `bf16_gemv_pair_parity`).  Rows past a matrix's `n_out` skip that accumulator only.


inline void finish(void* stream, const char* what) {
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "%s launch: %s\n", what, strata::rt::error_string(e));
        std::exit(1);
    }
    if (stream != nullptr) return;
    const strata::rt::Error s = strata::rt::device_sync();
    if (s != strata::rt::Ok) {
        std::fprintf(stderr, "%s: %s\n", what, strata::rt::error_string(s));
        std::exit(1);
    }
}

}  // namespace

void bf16_gemv(const uint16_t* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    // **THIS USED TO ALWAYS USE THE NAIVE KERNEL, AND THE NAIVE KERNEL IS UNCOALESCED.**
    //
    // `bf16_gemv_naive_kernel` gives one THREAD per output row and walks the row contiguously, so at a fixed
    // `i` the 32 threads of a warp read `w[(o+k)*n_in + i]` - addresses `n_in * 2` bytes apart.  Every load in
    // the kernel's inner loop costs 32 transactions instead of 1.  The comment above that kernel claims it is
    // "used directly for the shapes where the output width is already large", but nothing ever made that
    // choice: this function called it unconditionally, at every shape.
    //
    // What that costs, from the nsys per-kernel table: **4.66 ms/token across 24 calls, 194 us each** - the
    // third largest kernel in the engine at the time, moving 1.19 GiB/token at ~210 GB/s where a plain read at
    // this geometry measures 641 GB/s (`bench/micro/p32_floor.cu`).
    //
    // `bf16_gemv_warp_kernel` exists, is checked against this one by `bf16_gemv_parity`, and is coalesced -
    // consecutive lanes touch consecutive addresses - which is the property `gr_read`'s comment records as
    // having taken it from 262 ms/token to 8.9.  The threshold below is where warp-per-row has enough rows to
    // fill the machine: 8 warps per block, so 64 rows is 8 blocks and 128 is 16, against 48 SMs.
    if (n_out >= 64) {
        const int warps = THREADS / 32;
        const unsigned grid = (unsigned) ((n_out + warps - 1) / warps);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_gemv_warp_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, w, y, n_in, n_out);
        finish(stream, "bf16_gemv(warp)");
        return;
    }
    // Below the threshold the warp kernel would leave most of the machine idle, and the naive one is at least
    // not wasting warps.  It is still uncoalesced, so this is the branch to revisit if a small-output caller
    // ever shows up hot in the profile.
    const unsigned grid = (unsigned) ((n_out + THREADS - 1) / THREADS);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_gemv_naive_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, w, y, n_in, n_out);
    finish(stream, "bf16_gemv");
}

void bf16_gemv_pair(const uint16_t* x, const uint16_t* w1, float* y1, int64_t n_out1, const uint16_t* w2,
                    float* y2, int64_t n_out2, int64_t n_in, void* stream) {
    if (n_in <= 0 || (n_out1 <= 0 && n_out2 <= 0)) return;
    // THE PAIR KERNEL IS THE WARP-PER-ROW ACCUMULATION on both sides, so it is bitwise what
    // `bf16_gemv` (n_out >= 64) and `bf16_gemv_split` at tpr 32 produced.  Callers whose standalone path
    // was the NAIVE kernel (a small `n_out` with the plain entry) must not use this.
    const int warps = THREADS / 32;
    const long long n_out = n_out1 > n_out2 ? n_out1 : n_out2;
    const unsigned grid = (unsigned) ((n_out + warps - 1) / warps);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_gemv_pair_warp_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, w1, y1, n_out1, w2, y2, n_out2, n_in);
    finish(stream, "bf16_gemv_pair");
}

void bf16_gemv_split(const uint16_t* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out,
                     int threads_per_row, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    // WARP-PER-ROW when the caller asks for 32, because that path needs no shared memory and no barrier - and
    // with 48 output rows it is the configuration that fills the machine.  A `tpr` that is not 32 and not a
    // power of two is refused rather than quietly rounded, because the tree reduction below needs one.
    if (threads_per_row == 32) {
        const int warps = THREADS / 32;
        const unsigned grid = (unsigned) ((n_out + warps - 1) / warps);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_gemv_warp_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, w, y, n_in, n_out);
        finish(stream, "bf16_gemv_split(warp)");
        return;
    }
    if (threads_per_row <= 0 || (threads_per_row & (threads_per_row - 1)) != 0) {
        std::fprintf(stderr, "bf16_gemv_split: threads_per_row %d must be a power of two (32 selects the "
                             "warp-per-row path)\n", threads_per_row);
        std::exit(1);
    }
    const unsigned grid = (unsigned) n_out;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_gemv_split_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((threads_per_row)), (size_t)((size_t) threads_per_row * sizeof(float)), (::strata::rt::Stream)((strata::rt::Stream) stream), x, w, y, n_in, n_out, threads_per_row);
    finish(stream, "bf16_gemv_split");
}

}  // namespace strata::kernels
