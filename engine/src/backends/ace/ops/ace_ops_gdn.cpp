// src/kernels/cuda/gdn.cu - P2.S2: the gated delta-net's non-projection parts.
//
// See include/strata/kernels/gdn.hpp for the state layout (S, h_v, S) and for why the recurrence needs no
// barrier at all: every line of it touches only one (j, h) column, so one thread owns a column end to end.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int JTHREADS = 32;   ///< threads along j, the state's fast axis
/// Heads staged per block.  **THIS IS A LATENCY-HIDING KNOB, NOT A CAPACITY ONE, AND IT WAS SET WRONG.**
///
/// The kernel is one thread per `(h, j)` COLUMN of the state, so the thread count is fixed at
/// `S * h_v` = 128 * 48 = **6,144** no matter how the work is packed - and `MAX_H` decides only how many of
/// those columns share a block:
///
///     MAX_H = 8   grid = (S/32, h_v/8) = (4, 6)  =  24 blocks x 32 threads  ->  1 warp on 24 of 48 SMs
///     MAX_H = 1   grid = (S/32, h_v/1) = (4, 48) = 192 blocks x 32 threads  ->  4 warps on every SM
///
/// Each thread walks `i` in 0..S-1 TWICE per head with a strided global load each step, so it is entirely
/// latency-bound: a warp that issues one 128-byte transaction and then waits ~600 cycles needs other warps to
/// run meanwhile, and at 24 blocks there were none.  Measured 0.2800 ms per GDN block - 10 ms of a 71.5 ms
/// token, 14%, in a kernel touching 12.6 MB that a 643 GB/s card should do in 0.020 ms.
///
/// The arithmetic does not change at all: the same columns are computed by the same code, in different blocks.
constexpr int MAX_H = 1;       ///< heads staged in shared memory per block

/// ggml_compute_softplus_f32: log1p(exp(x)), with the large-x branch that avoids overflow.



/// One step of the recurrence.  One thread per (h, j) column of the state.
///
/// `ks`/`qs` stage `k[idx[h]]` and `q[idx[h]]` for the block's heads.  Within a warp h is constant and j
/// varies, so the staged row is read with a single broadcast - which is also why the GLOBAL loads of
/// `q`/`k` are done once per block into shared instead of once per thread.


/// `ggml_ssm_conv`: out[c] = sum_i inp[i][c] * kW[c*d_conv + i], inp = [conv_state | x], and the state slides.
/// One thread per channel; d_conv is 4, so the serial work per thread is a 4-tap dot and an unrolled shift.


/// `build_gdn_l2_norm`, one warp per row: x / sqrt(sum(x^2) + eps) over the last axis.
///
/// The sum is accumulated in DOUBLE, as `ref/gdn.py` does (`l2_norm(q.astype(np.float64), eps)`), because the
/// reference deliberately computes this one in float64 and then casts - so matching its precision is part of
/// transcribing it.


/// y = rms_norm(o, eps) * ssm_norm * sigmoid(z), one warp per head, norm over that head's S values.


}  // namespace

void gdn_step(float* state, const float* q, const float* k, const float* v, const float* gate,
              const float* beta, float* o, const GdnShapes& s, void* stream) {
    if (s.S <= 0 || s.h_k <= 0 || s.h_v <= 0) return;
    if (s.S > 128) {
        std::fprintf(stderr, "gdn_step: S = %lld exceeds the staged 128 (`ks`/`qs` are [8][128])\n",
                     (long long) s.S);
        std::exit(1);
    }
    const strata::rt::Dim3 grid((unsigned) ((s.S + JTHREADS - 1) / JTHREADS),
                    (unsigned) ((s.h_v + MAX_H - 1) / MAX_H));
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_step_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((JTHREADS)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, q, k, v, gate, beta, o, (int) s.S,
                                                                  (int) s.h_k, (int) s.h_v);
    if (stream == nullptr) {
        const strata::rt::Error e = strata::rt::device_sync();
        if (e != strata::rt::Ok) {
            std::fprintf(stderr, "gdn_step: %s\n", strata::rt::error_string(e));
            std::exit(1);
        }
    }
}

void gdn_conv_step(float* conv_state, const float* x, const float* kW, float* out, int64_t channels,
                   int64_t d_conv, void* stream) {
    if (channels <= 0 || d_conv < 1) return;
    const int blocks = (int) ((channels + 255) / 256);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_conv_kernel_v0), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), conv_state, x, kW, out, (int) channels,
                                                               (int) d_conv);
    if (stream == nullptr) {
        const strata::rt::Error e = strata::rt::device_sync();
        if (e != strata::rt::Ok) {
            std::fprintf(stderr, "gdn_conv_step: %s\n", strata::rt::error_string(e));
            std::exit(1);
        }
    }
}

void gdn_l2_norm(float* x, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if (cols > 1024) {
        std::fprintf(stderr, "gdn_l2_norm: cols = %lld exceeds the 1024-wide warp reduction\n", (long long) cols);
        std::exit(1);
    }
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_l2_kernel_v0), ::strata::rt::to_dim3(((unsigned) rows)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, (int) cols, eps);
    if (stream == nullptr) {
        const strata::rt::Error e = strata::rt::device_sync();
        if (e != strata::rt::Ok) {
            std::fprintf(stderr, "gdn_l2_norm: %s\n", strata::rt::error_string(e));
            std::exit(1);
        }
    }
}

/// `beta = sigmoid(beta)`, in place, over the `h_v` per-head scalars.
///
/// **THIS IS `build_layer_attn_linear` L889, AND LEAVING IT OUT WAS THE C1 BUG.**  The reference computes
/// `beta = ggml_sigmoid(ssm_beta @ cur)` and hands the RESULT to the delta net; `gdn_step_kernel` is documented
/// as `d[h,j] = (v[h,j] - sk[h,j]) * beta[h]` and applies no sigmoid of its own, so the layer glue owes it one.
/// The engine passed the raw pre-activation, which is unbounded and signed - the delta-net write strength then
/// stops being a fraction and the whole recurrence is wrong from layer 0.
///
/// **IT SURVIVED `gdn_parity` BECAUSE THAT TEST SUPPLIES ITS OWN `beta`.**  The kernel was always right; only
/// the glue between the projection and the kernel was wrong, and `ref/gdn.py` (`beta = sigmoid(wbeta @ x)`) and
/// `ref/model.py` (`beta = G.sigmoid(proj(...))`) both get it right - so the two transcriptions agreed with
/// each other and neither was ever compared against the C++ that actually runs.


void gdn_beta_gate(float* beta, int64_t h_v, void* stream) {
    if (beta == nullptr || h_v <= 0) return;
    const int n = (int) h_v;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_beta_gate_kernel"), ::strata::rt::to_dim3(((unsigned) ((n + 127) / 128))), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), beta, n);
    if (stream == nullptr) {
        const strata::rt::Error e = strata::rt::device_sync();
        if (e != strata::rt::Ok) {
            std::fprintf(stderr, "gdn_beta_gate: %s\n", strata::rt::error_string(e));
            std::exit(1);
        }
    }
}

void gdn_out_norm(const float* o, const float* z, const float* ssm_norm, float* y, int64_t h_v, int64_t S,
                  float eps, void* stream) {
    if (h_v <= 0 || S <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_out_norm_kernel"), ::strata::rt::to_dim3(((unsigned) h_v)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), o, z, ssm_norm, y, (int) S, eps);
    if (stream == nullptr) {
        const strata::rt::Error e = strata::rt::device_sync();
        if (e != strata::rt::Ok) {
            std::fprintf(stderr, "gdn_out_norm: %s\n", strata::rt::error_string(e));
            std::exit(1);
        }
    }
}

}  // namespace strata::kernels
