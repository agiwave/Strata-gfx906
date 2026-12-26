// src/kernels/cuda/router_top10.cu - P2.S2: the MoE router.
//
// P2.S2's spec: "BF16 GEMV, softmax / top-k / renormalize per docs/semantics.md; emits (expert_id, weight) x 10
// per token".  This is the softmax/top-k/renormalize half; the BF16 GEMV that produces the logits is a
// separate kernel and is NOT here.
//
// The semantics are transcribed from `ref/moe.py::router`, which is itself transcribed from llama-graph.cpp:
//
//     p   = softmax(logits)                       over ALL experts, not over the selected subset
//     ids = stable argsort(-p)[:k]                ties break by INDEX, ascending
//     w   = gather(p, ids)
//     s   = max(sum(w), 2**-14)                   ggml_clamp(..., 2**-14, INF)
//     return ids, w / s
//
// The two-step structure matters and is not cosmetic: computing softmax over the selected subset instead is
// mathematically identical (softmax is shift-invariant) but it moves the renormalisation, and the CLAMP is
// part of the renormalisation.  Reproducing the gather form is what makes the clamp land in the same place.
//
// WHY THIS IS NO LONGER "NAIVE BY DESIGN", AND WHAT THE OLD REASONING GOT WRONG.
//
// The first version was ONE THREAD PER TOKEN: k passes over the experts, each pass recomputing
// `exp((double) l[e] - mx)` for every expert.  Its comment justified that with
//
//     "5,120 operations per token against 2.36e9 weights of expert matvec - three orders of magnitude smaller
//      than the thing it feeds, so the simplest correct version is also fast enough"
//
// **That is a statement about OPERATION COUNT and it says nothing about TIME, because all 5,120 operations were
// on ONE THREAD while the matvec has thousands.**  Measured (round 218, stage-by-stage inside one block):
//
//     moe_layer   4.077 ms      router_top10   3.387 ms      bf16 gemv   0.270 ms
//
// 3.39 ms per layer x 48 layers = 163 ms of a 289 ms token - **56% of the whole forward pass, in a kernel that
// reads 2.6 MB.**  It was invisible in `router_top10_parity` because that test runs the kernel ONCE and checks
// the right ids, and invisible in every per-layer test for the same reason.
//
// WHAT IS PARALLELISED AND WHAT IS DELIBERATELY NOT:
//
//   * the MAX is a tree reduction of `fmaxf`, which is exact and order-independent - bit-identical to the
//     serial scan it replaces;
//   * the 512 EXPONENTIALS are computed ONCE each, in parallel.  The old kernel computed them ELEVEN TIMES
//     (once for the softmax, then again inside every one of the k passes).  This is where the 3.4 ms was;
//   * the DOUBLE SUM is still accumulated on ONE thread in ASCENDING order.  512 double adds is about a
//     microsecond and it keeps the accumulation order - and therefore the last bits - identical to the
//     reference-faithful serial version.  Parallelising it would be a free speedup and a silent change to the
//     values, and the exp was the cost, not this;
//   * the SELECTION is by RANK rather than by k repeated maxima:
//
//         rank(e) = #{ f : p[f] > p[e] }  +  #{ f < e : p[f] == p[e] }
//
//     which IS "stable descending argsort, ties by ascending index" - the same order the repeated-maximum loop
//     produced - computed in ONE parallel pass over the experts instead of k serial ones.  It is O(n^2)
//     comparisons and that is the right trade here: n = 512, every comparison is independent, and the old
//     version was O(k*n) with a serial `exp` inside.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/router_top10.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int RT_MAX_THREADS = 512;

/// Device shape for kernel launch sizing: ACE reports wave width and workgroup limits,
/// so the block is chosen from hardware rather than a fixed GPU family.
struct RouterDevShape {
    int wave = 32;
    int max_threads = 1024;
};
RouterDevShape router_dev_shape() {
    static thread_local RouterDevShape cache[16];
    static thread_local bool known[16] = {};
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok || dev < 0 || dev >= 16) {
        (void) strata::rt::last_error();
        return {};
    }
    if (!known[dev]) {
        strata::rt::DeviceProps p{};
        RouterDevShape d;
        if (strata::rt::get_device_properties(&p, dev) == strata::rt::Ok) {
            if (p.warpSize > 0) d.wave = p.warpSize;
            if (p.max_threads > 0) d.max_threads = (int) p.max_threads;
        } else {
            (void) strata::rt::last_error();
        }
        cache[dev] = d;
        known[dev] = true;
    }
    return cache[dev];
}

/// One BLOCK per token, so the reductions have somewhere to happen.  `n_tokens` is 1 in decode; the grid keeps
/// the batch case working without a second code path.



// AMD (wave64): the same routing in ONE wavefront per token.  The block-wide kernel above spends its time in
// barriers - 10 selection passes with two __syncthreads each over 8 logical warps - not in arithmetic (43 us per
// token on gfx906).  Here every lane holds up to RW_PER probabilities in registers and each pass is a 64-lane
// butterfly argmax: no LDS round trip, no block barrier.  Bit-identical to the kernel above: fmaxf trees are
// exact, the exponentials and the (float) products are the same expressions, the sum stays one serial ascending
// scan, and the argmax keeps the lowest index on a tie (a total order, so the butterfly's association is free).
constexpr int RW_PER = 8;   // n_expert <= 64 * 8


// ---- S6, AMD: the same router, BIT-IDENTICAL, without its serial parts. Measured on RDNA4 (gfx1201) the kernel
// above took 39 us per call in decode (16% of the GPU's decode time): the ascending double sum is 512 dependent FP64
// adds (~50 cycles each there), the ten selection passes are 20 block barriers, and the renormalisation re-reads its
// ten weights from global memory one by one.  Here:
//   * the sum's ONLY use is inv = (float) (1.0 / sum).  Every term is positive and the largest is exactly 1
//     (exp(0)), so the serial sum and any other summation order both lie within 2^-43 (relative) of the exact sum
//     (|serial - exact| <= 511u, |tree - exact| <= 21u, u = 2^-53).  1.0 / x and the float cast are monotone: when
//     the bracket [tree (1 - 2^-40), tree (1 + 2^-40)] maps to ONE float, that float is the serial sum's.  Otherwise
//     (about 1 row in 1000 in the parity test, or a non-finite sum) thread 0 runs the serial sum as before;
//   * the selection runs on wave 0 alone with the probabilities in registers (16 per lane): the largest p with the
//     lowest index on ties is unique, so the butterfly finds the same expert as the block reduction did;
//   * the renormalisation sums the ten weights in rank order from registers and divides them in parallel.
// Same expressions, same operands: the ids and weights are bitwise those of router_top10_kernel (hip_router_fast
// checks it on 65,536 rows with ties, near-ties, NaN rows and the forced serial path). STRATA_HIP_ROUTER_OLD=1: the
// kernel above.


void launch_generic(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights, void* stream,
                    int mode) {   // mode 0: router_top10_kernel, 1: the HIP fast kernel, 2: the fast kernel's serial path
    int threads = n_expert < RT_MAX_THREADS ? n_expert : RT_MAX_THREADS;
    threads = (threads + 31) & ~31;
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    const size_t smem = taken_bytes + (size_t) n_expert * sizeof(double) + (size_t) n_expert * sizeof(float);
    if (mode == 1) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("router_top10_fast_kernel"), ::strata::rt::to_dim3(((unsigned) n_tokens)), ::strata::rt::to_dim3((threads)), (size_t)(smem), (::strata::rt::Stream)((strata::rt::Stream) stream), logits, n_tokens, n_expert, k, ids, weights);
        return;
    }
    if (mode == 2) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("router_top10_fast_kernel"), ::strata::rt::to_dim3(((unsigned) n_tokens)), ::strata::rt::to_dim3((threads)), (size_t)(smem), (::strata::rt::Stream)((strata::rt::Stream) stream), logits, n_tokens, n_expert, k, ids, weights);
        return;
    }
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("router_top10_kernel"), ::strata::rt::to_dim3(((unsigned) n_tokens)), ::strata::rt::to_dim3((threads)), (size_t)(smem), (::strata::rt::Stream)((strata::rt::Stream) stream), logits, n_tokens, n_expert, k, ids, weights);
}

}  // namespace

bool router_top10_variant(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                          void* stream, int variant) {
    if (n_tokens <= 0 || n_expert <= 64 || n_expert > 512 || k <= 0 || k > 32) return false;
    if (variant < 0 || variant > 2) return false;
    launch_generic(logits, n_tokens, n_expert, k, ids, weights, stream, variant);
    return strata::rt::last_error() == strata::rt::Ok;
}

void router_top10(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                  void* stream) {
    {
        // gfx906 (wave64): the one-wavefront kernel below stays the default; the S6 kernel is wave32-shaped and only
        // runs here on request (STRATA_HIP_ROUTER_FAST=1) until it is measured on this card
        static const bool old = std::getenv("STRATA_HIP_ROUTER_FAST") == nullptr;
        if (!old && n_tokens > 0 && n_expert > 64 && n_expert <= 512 && k > 0 && k <= 32) {
            launch_generic(logits, n_tokens, n_expert, k, ids, weights, stream, 1);
            const strata::rt::Error e = strata::rt::last_error();
            if (e != strata::rt::Ok) {
                std::fprintf(stderr, "router_top10 launch: %s\n", strata::rt::error_string(e));
                std::exit(1);
            }
            if (stream == nullptr) {
                const strata::rt::Error s = strata::rt::device_sync();
                if (s != strata::rt::Ok) {
                    std::fprintf(stderr, "router_top10: %s\n", strata::rt::error_string(s));
                    std::exit(1);
                }
            }
            return;
        }
    }
    if (n_tokens <= 0 || n_expert <= 0 || k <= 0) return;
    if (k > 64) {
        std::fprintf(stderr, "router_top10: k %d exceeds the kernel's 64\n", k);
        std::exit(1);
    }
    if (n_expert > RT_MAX_THREADS * 64) {
        std::fprintf(stderr, "router_top10: n_expert %d is past the kernel's %d\n", n_expert,
                     RT_MAX_THREADS * 64);
        std::exit(1);
    }
    if (n_expert <= 64 * RW_PER && !std::getenv("STRATA_ROUTER_BLOCK")) {
        const RouterDevShape shape = router_dev_shape();
        const int wave = shape.wave > 0 ? shape.wave : 32;
        int rthreads = ((n_expert + wave - 1) / wave) * wave;
        if (rthreads < wave) rthreads = wave;
        if (rthreads > shape.max_threads) rthreads = shape.max_threads;
        if (rthreads > RT_MAX_THREADS) rthreads = RT_MAX_THREADS;
         ::strata::rt::launch_kernel(::strata_ace_desc_lookup("ace_router_top10_wave", ""), ::strata::rt::to_dim3(((unsigned) n_tokens)), ::strata::rt::to_dim3(((unsigned) rthreads)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), logits, n_tokens, n_expert, k,
                                                                                       ids, weights);
        const strata::rt::Error e = strata::rt::last_error();
        if (e != strata::rt::Ok) {
            std::fprintf(stderr, "router_top10 launch: %s\n", strata::rt::error_string(e));
            std::exit(1);
        }
        if (stream == nullptr && strata::rt::device_sync() != strata::rt::Ok) std::exit(1);
        return;
    }
    int threads = n_expert < RT_MAX_THREADS ? n_expert : RT_MAX_THREADS;
    threads = (threads + 31) & ~31;                  // at least one full warp, for the reductions
    // the selection's taken-mask, then n_expert doubles for the exponentials, then n_expert floats for the
    // probabilities.  The mask is first so the two aligned arrays need no offset parameter.
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    const size_t smem =
        taken_bytes + (size_t) n_expert * sizeof(double) + (size_t) n_expert * sizeof(float);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("router_top10_kernel"), ::strata::rt::to_dim3(((unsigned) n_tokens)), ::strata::rt::to_dim3((threads)), (size_t)(smem), (::strata::rt::Stream)((strata::rt::Stream) stream), logits, n_tokens, n_expert, k, ids, weights);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "router_top10 launch: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    if (stream == nullptr) {
        const strata::rt::Error s = strata::rt::device_sync();
        if (s != strata::rt::Ok) {
            std::fprintf(stderr, "router_top10: %s\n", strata::rt::error_string(s));
            std::exit(1);
        }
    }
}

}  // namespace strata::kernels
