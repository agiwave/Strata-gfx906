// src/kernels/cuda/gr.cu - P2.S2: the gated residual / hyper-connection, `gr_read` and `gr_write`.
//
// See include/strata/kernels/gr.hpp for the semantics, for why the weights are bf16, and for the history of
// this kernel's 134x-off-the-floor first version.  The short form: it was launched `<<<1, 256>>>` so that
// `xn`/`xq` fit in shared memory, which used ONE of 48 SMs and cost 262 ms/token.
//
// THE SHAPE OF THE FIX is that each projection is an ordinary GEMV and is now mapped the way the shapes want:
//
//     norm    hc blocks, one per residual stream            (each needs its own reduction)
//     down    ONE WARP PER OUTPUT ROW, lanes stride the 10240 reduction axis
//     gate    ONE WARP PER OUTPUT ROW, lanes stride the 320 reduction axis
//     mean    a flat elementwise pass over n_embd
//
// WARP-PER-ROW RATHER THAN THREAD-PER-ROW, and that is the whole difference.  A thread walking one row is
// coalesced with ITSELF and 32 transactions away from its warp neighbours: `w_down[k*hc_dim + i]` for fixed k
// is contiguous, but two threads on rows k and k+1 are hc_dim*2 bytes apart.  With the warp on one row, lanes
// i, i+1, i+2 touch consecutive addresses in EITHER orientation - which is why this version needs no
// transposed copies and takes both matrices exactly as the manifest stores them.
//
// Layouts are the MANIFEST's: `hc_attn_down.weight` is [10240, 320] with ne0 = hc*n_embd fast, so it holds
// `w_down[k][i]` with i contiguous - `ref/gr.py`'s (hc_lr, hc*n_embd) row-major.  `hc_attn_up.weight` is
// [320, 10240] so it holds `w_up[i][k]` with k contiguous - `ref/gr.py`'s (hc*n_embd, hc_lr) row-major.  Both
// index with no permutation at all.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/native_gr_postops.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
bool fp32_activations = false;
bool native_mmvf = false;

/// The bf16 conversions live in `strata/kernels/bf16_bits.hpp`, and this file used to carry its own copies.
/// Two files with a private copy of a conversion whose failure mode is silent wrong bits is one too many -
/// and the reason the shared header exists is that `bf16` and `fp16` are NOT two spellings of one idea, so a
/// routine written for one and reused for the other is wrong in a way that still produces numbers.
///
/// The local names are kept as thin wrappers so the body below is untouched by the swap.







/// silu and sigmoid exactly as `ref/gr.py` writes them - in FLOAT, not double.
///
/// This is the opposite of `shared_expert.cu`, which uses double, and the difference is not stylistic:
/// `ref/gr.py`'s arrays are float32, so `x / (1.0 + np.exp(-x))` evaluates in float32 under NEP 50, while
/// `ref/moe.py` works in float64.  Matching the reference's PRECISION is part of transcribing it.







/// The FP32 block-wide sum, for the reason the review's G5 states: this is a GeForce part and FP64 runs at a
/// small fraction of FP32, so a `double` reduction turns a bandwidth kernel into a latency kernel.
///
/// The scratch is taken as `double*` and reinterpreted as `float*` rather than changing the callers' shared
/// arrays, because `double scratch[8]` is 64 bytes and so is at least as large as the `float[8]` this needs -
/// the cast cannot overrun, and it keeps the change to one function instead of one per caller.


/// Block-wide sum in DOUBLE, broadcast to every thread.
///
/// Double because `ref/gr.py` reduces in float64 for the norm and the bottleneck, and because a block-wide
/// f32 sum of 2560 squares is a different number from the reference's; the shuffle tree here also reorders
/// the additions, so the only defence is enough precision that the order stops mattering.
///
/// The leading `__syncthreads()` is not decoration: the result is read straight out of `scratch[0]` by every
/// thread, and a later call reuses the same array.  Without a barrier on entry a fast thread can overwrite
/// `scratch[0]` before a slow one has read the previous result - a race that is invisible in most runs.


/// `hc` blocks, one per residual stream: per-stream RMSNorm, then the activated stream in both forms.
///
/// ggml_rms_norm reduces over ne[0], and ne[0] is n_embd, so the reduction is PER STREAM.  The `[n_embd, hc]`
/// gamma then scales each stream individually.
///
/// A per-thread accumulator is only a sum when the block is narrower than the row, which is why this is a
/// block reduction: with `n_embd` equal to the thread count every thread would hold exactly one element and
/// normalise by its own square.  That mistake is silent - it produces a plausible vector of the right shape -
/// and it is what `gr_parity`'s `mixed vs reference` caught at 2.0e+01 in round 196.


/// `lo = silu((bf16(xn) @ w_down.T) / hc)`, ONE BLOCK PER OUTPUT ROW with its warps splitting the reduction.


/// `gated[i] = xn[i] * sigmoid(bf16(lo) @ w_up.T)`, one warp per output row, lanes striding hc_lr.


/// `mixed[d] = mean over c of gated[c][d]`.  Flat elementwise: the mean is over the streams, which are
/// strided by n_embd, so no cross-thread reduction is needed at all.


/// Track F: `gr_gate_kernel` and `gr_mean_kernel` in one launch.  One block owns WARPS columns for every
/// stream; a warp computes one column's dot per stream (the same lane stride and warp_sumf as the old gate),
/// the per-stream values meet in shared, and the mean adds them in the same c order as the old kernel.


/// `inject[c] = bf16(xn) @ w_inject[c]`, one value per stream: ONE WARP PER STREAM, lanes striding hc_dim.
///
/// This mirrors `gr_down_kernel` rather than using a block-wide reduction.  `hc` is 4 at the real geometry,
/// so a block per stream would put 256 threads on a 10240-element dot and leave the reduction to do all the
/// work; a warp per stream is the same shape as the down projection and reuses its pattern exactly.  The
/// whole kernel is one block of `32*hc` threads, which is small - and it is a 4-value output, so it is.




}  // namespace

void gr_set_fp32_activations(bool enabled) { fp32_activations = enabled; }
void gr_set_native_mmvf(bool enabled) { native_mmvf = enabled; }
bool gr_native_mmvf_enabled() { return native_mmvf; }

size_t gr_workspace_init(const GrShapes& s, void* base, GrWorkspace& out) {
    const size_t hc_dim = (size_t) s.hc * (size_t) s.n_embd;
    // ONE table, indexed by the same `k` that assigns the pointers below.  The first version of this function
    // sized three locals named `xn`, `xq`, `lq` in a DIFFERENT order from the pointer assignments - `xq` got
    // hc_lr*2 while `lq` got hc_dim*4 - so for the real geometry xq was given 640 bytes where it needed
    // 20,480 and every region overlapped its neighbour.
    //
    // What that looked like is worth recording: `inject` came out ~20% wrong, and rewriting its reduction
    // from block-wide to warp-wide produced BYTE-IDENTICAL wrong answers.  Two different reductions agreeing
    // exactly is not a coincidence to investigate - it means the reduction is not where the bug is, and the
    // inputs are.  Chasing the reduction instead cost most of a round.
    const size_t sz[5] = {
        hc_dim * sizeof(float),                // 0: xn
        hc_dim * sizeof(uint16_t),             // 1: xq
        (size_t) s.hc_lr * sizeof(uint16_t),   // 2: lq
        hc_dim * sizeof(float),                // 3: gated
        (size_t) s.hc_lr * sizeof(float),        // 4: lo (FP32 activation experiment)
    };
    size_t al[5], bytes = 0;
    for (int k = 0; k < 5; ++k) {
        al[k] = (sz[k] + 15) & ~(size_t) 15;
        bytes += al[k];
    }
    out.bytes = bytes;
    if (base != nullptr) {
        unsigned char* p = (unsigned char*) base;
        void* ptr[5];
        for (int k = 0; k < 5; ++k) {
            ptr[k] = p;
            p += al[k];
        }
        out.xn = (float*) ptr[0];
        out.xq = (uint16_t*) ptr[1];
        out.lq = (uint16_t*) ptr[2];
        out.gated = (float*) ptr[3];
        out.lo = (float*) ptr[4];
    }
    return bytes;
}

void gr_read(const float* R, const float* w_norm, const uint16_t* w_down, const uint16_t* w_up,
             const uint16_t* w_inject, float eps, const GrShapes& s, const GrWorkspace& ws, float* mixed,
             float* inject, void* stream) {
    if (s.n_embd <= 0 || s.hc <= 0 || s.hc_lr <= 0) return;
    if (ws.xn == nullptr || ws.xq == nullptr || ws.lq == nullptr || ws.gated == nullptr || ws.lo == nullptr) {
        std::fprintf(stderr, "gr_read: GrWorkspace is not initialised (see gr_workspace_init)\n");
        std::exit(1);
    }
    if (ws.bytes < gr_workspace_bytes(s)) {
        std::fprintf(stderr, "gr_read: GrWorkspace is %zu bytes but this geometry needs %zu\n",
                     ws.bytes, gr_workspace_bytes(s));
        std::exit(1);
    }
    const int n_embd = (int) s.n_embd, hc = (int) s.hc, hc_lr = (int) s.hc_lr;
    const int hc_dim = (int) (s.hc * s.n_embd);
    strata::rt::Stream st = (strata::rt::Stream) stream;

    // One setting selects every projection in this call. Captured graphs retain these kernel variants.
    const bool use_native = native_mmvf;
    const bool use_fp32 = fp32_activations || use_native;
    const bool fused_gm = hc <= 4;   // gr_gate_mean_kernel's shared array holds hc <= 4 streams
    if (use_native) {
        if ((hc_dim & 1) != 0 || (hc_lr & 1) != 0)
            throw std::invalid_argument("gr_read native MMVF requires even hc*n_embd and hc_lr");
        native_gr_rms_norm_weighted(R, w_norm, ws.xn, n_embd, hc, eps, stream);
        bf16_gemv_fp32_mmvf(ws.xn, w_down, ws.lo, hc_dim, hc_lr, stream);
        native_gr_down_silu(ws.lo, hc_lr, hc, stream);
        bf16_gemv_fp32_mmvf(ws.lo, w_up, ws.gated, hc_lr, hc_dim, stream);
        // The existing null-injection contract identifies the final mixer.
        // Pinned qwen4exp uses fused HC pre for layers and the unfused graph for il=-1.
        native_gr_pre_gated(ws.xn, ws.gated, mixed, n_embd, hc, w_inject != nullptr, stream);
    } else if (use_fp32) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_norm_kernel"), ::strata::rt::to_dim3((hc)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), R, w_norm, eps, n_embd, ws.xn, ws.xq);
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_kernel_v1<float>), ::strata::rt::to_dim3((hc_lr + (w_inject != nullptr ? 1 : 0))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), ws.xn, w_down, hc_dim, hc_lr, hc, ws.lo, w_inject, inject, w_inject != nullptr);
        if (fused_gm)
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_gate_mean_kernel"), ::strata::rt::to_dim3(((n_embd + WARPS - 1) / WARPS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), ws.lo, w_up, ws.xn, hc_lr, n_embd, hc, mixed);
        else
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_gate_kernel"), ::strata::rt::to_dim3(((hc_dim + WARPS - 1) / WARPS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), ws.lo, w_up, ws.xn, hc_dim, hc_lr, ws.gated);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_norm_kernel"), ::strata::rt::to_dim3((hc)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), R, w_norm, eps, n_embd, ws.xn, ws.xq);
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_kernel_v1<uint16_t>), ::strata::rt::to_dim3((hc_lr + (w_inject != nullptr ? 1 : 0))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), ws.xq, w_down, hc_dim, hc_lr, hc, ws.lq, w_inject, inject, w_inject != nullptr);
        if (fused_gm)
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_gate_mean_kernel"), ::strata::rt::to_dim3(((n_embd + WARPS - 1) / WARPS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), ws.lq, w_up, ws.xn, hc_lr, n_embd, hc, mixed);
        else
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_gate_kernel"), ::strata::rt::to_dim3(((hc_dim + WARPS - 1) / WARPS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), ws.lq, w_up, ws.xn, hc_dim, hc_lr, ws.gated);
    }
    if (!use_native && !fused_gm)
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_mean_kernel"), ::strata::rt::to_dim3(((n_embd + THREADS - 1) / THREADS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), ws.gated, n_embd, hc, mixed);
    // Absent for the final mixer, and then nothing is written - computing an injection nobody reads would be
    // a claim, not a convenience.  The non-native calls compute it in the down grid's last block (Track F).
    if (w_inject != nullptr && use_native)
        bf16_gemv_fp32_mmvf(ws.xn, w_inject, inject, hc_dim, hc, stream);

    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "gr_read launch: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    if (stream == nullptr) {
        const strata::rt::Error se = strata::rt::device_sync();
        if (se != strata::rt::Ok) {
            std::fprintf(stderr, "gr_read: %s\n", strata::rt::error_string(se));
            std::exit(1);
        }
    }
}

static bool no_multi_gr() {
    static const bool off = [] {
        const char* v = std::getenv("STRATA_NO_MULTI_GR");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return off;
}

void gr_read_multi(const float* R, const float* w_norm, const uint16_t* w_down, const uint16_t* w_up,
                   const uint16_t* w_inject, float eps, const GrShapes& s, const GrWorkspace& ws,
                   float* xn_multi, float* lo_multi, float* gated_multi, float* mixed, float* inject,
                   int n_tok, void* stream) {
    if (n_tok <= 0 || s.n_embd <= 0 || s.hc <= 0 || s.hc_lr <= 0) return;
    if (!no_multi_gr() && native_mmvf && n_tok > 1 && xn_multi != nullptr && lo_multi != nullptr && gated_multi != nullptr) {
        const int n_embd = (int) s.n_embd, hc = (int) s.hc, hc_lr = (int) s.hc_lr;
        const int hc_dim = (int) (s.hc * s.n_embd);
        if ((hc_dim & 1) != 0 || (hc_lr & 1) != 0)
            throw std::invalid_argument("gr_read native MMVF requires even hc*n_embd and hc_lr");
        native_gr_rms_norm_weighted_multi(R, w_norm, xn_multi, n_embd, hc, n_tok, eps, stream);
        bf16_gemv_fp32_mmvf_multi(xn_multi, hc_dim, w_down, lo_multi, hc_lr, hc_dim, hc_lr, n_tok, stream);
        native_gr_down_silu(lo_multi, hc_lr * n_tok, hc, stream);
        bf16_gemv_fp32_mmvf_multi(lo_multi, hc_lr, w_up, gated_multi, hc_dim, hc_lr, hc_dim, n_tok, stream);
        native_gr_pre_gated_multi(xn_multi, gated_multi, mixed, n_embd, hc, n_tok, w_inject != nullptr, stream);
        if (w_inject != nullptr)
            bf16_gemv_fp32_mmvf_multi(xn_multi, hc_dim, w_inject, inject, hc, hc_dim, hc, n_tok, stream);
        const strata::rt::Error e = strata::rt::last_error();
        if (e != strata::rt::Ok) {
            std::fprintf(stderr, "gr_read_multi launch: %s\n", strata::rt::error_string(e));
            std::exit(1);
        }
        if (stream == nullptr) {
            const strata::rt::Error se = strata::rt::device_sync();
            if (se != strata::rt::Ok) {
                std::fprintf(stderr, "gr_read_multi: %s\n", strata::rt::error_string(se));
                std::exit(1);
            }
        }
        return;
    }
    const size_t hc_dim = (size_t) s.hc * (size_t) s.n_embd;
    for (int t = 0; t < n_tok; ++t) {
        gr_read(R + (size_t) t * hc_dim, w_norm, w_down, w_up, w_inject, eps, s, ws,
                mixed + (size_t) t * s.n_embd, inject ? inject + (size_t) t * s.hc : nullptr, stream);
    }
}

void gr_write(const float* R, const float* block_out, const float* inject, const GrShapes& s, float* R_out,
              void* stream) {
    if (s.n_embd <= 0 || s.hc <= 0) return;
    const long long n = (long long) s.hc * s.n_embd;
    const int blocks = (int) ((n + THREADS - 1) / THREADS);
    if (native_mmvf)
        native_gr_post(R, block_out, inject, R_out, (int) s.n_embd, (int) s.hc, stream);
    else
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_write_kernel_v0), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((THREADS)), (size_t)((size_t) s.hc * sizeof(float)), (::strata::rt::Stream)((strata::rt::Stream) stream), R, block_out, inject, (int) s.n_embd, (int) s.hc, R_out);
    if (stream == nullptr) {
        const strata::rt::Error e = strata::rt::device_sync();
        if (e != strata::rt::Ok) {
            std::fprintf(stderr, "gr_write: %s\n", strata::rt::error_string(e));
            std::exit(1);
        }
    }
}

void gr_write_multi(const float* R, const float* block_out, const float* inject, const GrShapes& s, float* R_out,
                    int n_tok, void* stream) {
    if (n_tok <= 0 || s.n_embd <= 0 || s.hc <= 0) return;
    if (!no_multi_gr() && native_mmvf && n_tok > 1) {
        native_gr_post_multi(R, block_out, inject, R_out, (int) s.n_embd, (int) s.hc, n_tok, stream);
        if (stream == nullptr) {
            const strata::rt::Error e = strata::rt::device_sync();
            if (e != strata::rt::Ok) {
                std::fprintf(stderr, "gr_write_multi: %s\n", strata::rt::error_string(e));
                std::exit(1);
            }
        }
        return;
    }
    const size_t hc_dim = (size_t) s.hc * (size_t) s.n_embd;
    for (int t = 0; t < n_tok; ++t) {
        gr_write(R + (size_t) t * hc_dim, block_out + (size_t) t * s.n_embd, inject + (size_t) t * s.hc, s,
                 R_out + (size_t) t * hc_dim, stream);
    }
}

}  // namespace strata::kernels
