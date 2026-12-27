#include "strata/core/bw_dense_defaults.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/wide_lfuse_16.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/kqp_parallel.hpp"
#if __has_include("strata/core/kqp_cuda.hpp")
#include "strata/core/kqp_cuda.hpp"
#define STRATA_NATIVE_BF16_HAS_KQP_CUDA 1
#else
#define STRATA_NATIVE_BF16_HAS_KQP_CUDA 0
#endif

// ---- begin inlined engine/src/kernels/cuda/s26_tsum.cuh ----
// S26: several warp sums at once (P per-lane values -> P sums), bitwise equal to P separate xor-butterfly warp sums
// (`for (o = 16; o > 0; o >>= 1) v += shfl_xor(v, o)`).  At offset 16 a lane keeps half of its P values and adds the
// partner's copy of that half, at 8 half again, ... until one value is left, then plain xor steps for the remaining
// offsets.  Every level adds the same pair of values as the butterfly does (fp add commutes, so x + y == y + x
// bitwise), only each lane carries fewer of them: P - 1 + (5 - log2 P) cross-lane moves instead of 5 P.  Value j's sum
// ends in the lanes whose bits 4, 3, .. (MSB first) spell j: tsum_lane<P>(j) is one of them.  On AMD the moves are
// DPP row_xmask / permlanex16 instead of ds_bpermute.
#pragma once
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
// (before the first use of   / __float_as_int: a gfx906 build gets them from its shim)

namespace strata::kernels::s26ts {



 constexpr int pow2_ceil(int t) { return t <= 1 ? 1 : t <= 2 ? 2 : t <= 4 ? 4 : t <= 8 ? 8 : t <= 16 ? 16 : 32; }
 constexpr int log2c(int p) { return p <= 1 ? 0 : p == 2 ? 1 : p == 4 ? 2 : p == 8 ? 3 : p == 16 ? 4 : 5; }


// v[0..CNT) (CNT a power of two <= 32): this lane's values; returns the sum of value tsum_token<CNT>(lane)




}  // namespace strata::kernels::s26ts

// ---- end inlined engine/src/kernels/cuda/s26_tsum.cuh ----

#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/grid_pad.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

// The FP32-activation MMVF implementation below is adapted from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/{mmvf.cu,common.cuh}.
// Scope: ordinary contiguous BF16 matrix, one FP32 activation vector, no fusion/ids/channels.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.


// `fast`: bit 0 = STRATA_SMALL_UNR bit 0, 2 = that plus STRATA_MMVF_CHECK (mmvf_fast).  The q4_lite 2048-wide reads (STRATA_Q4_OPT) take any
// non-zero `fast` on CUDA, as before.  A HIP q4_lite build (-DSTRATA_HALO_Q4_BUILD=ON, or the RDNA23 cards' build) compiles them only for the cards that
// switch them on: there they also need bit 2 (4), which mmvf_fast sets when q4_opt_enabled() (STRATA_HALO_Q4=1 on a Strix Halo), so every other AMD card
// in that binary reads a 2048-wide row as a build without the macro did.
#define STRATA_MMVF_Q4W(fast) (((fast) & 4) != 0)
#define STRATA_MMVF_CHK(fast) (((fast) & 3) == 2)

// STRATA_MMVF_CHECK=1 (diagnostic): the constant-trip fast path also runs the plain loop with volatile loads (so the loads happen again, later) and
// compares each thread's accumulator bit for bit: g_mmvf_chk[0] checks, [1] differing accumulators, [2..4] block / thread / n_in of the first one.
// A difference means the activations or weights changed between the early and the late loads (no arithmetic differs between the two loops).





// the same kernel for up to 8 activation rows - the weight row is read ONCE and every
// token keeps its own accumulator with exactly the single-row kernel's order (pairs, two ordered FMAs, the same warp
// and block reductions), so each output is bit-identical to a bf16_f32_mmvf_kernel launch of its own.


// S25 (STRATA_MMVF_ROWS=1): RPB output rows per block. Each block read its row's weights once but all T activation
// rows again (n_out blocks x T x n_in floats through L2 - the part that grew with T); here a block reads the
// activations once for RPB rows. Per output, thread t still walks pairs t, t + BLOCK_SIZE, ... with the same two
// ordered FMAs and the same warp and block reductions: bit-identical to bf16_f32_mmvf_multi_kernel.
// S26 STRATA_LFUSE=1 (AUX): one more block computes row 0 of w_aux into y_aux[k * ldy_aux] - the same per-output
// code, so each aux output is bitwise what its own bf16_f32_mmvf_multi_kernel launch gave (the shared expert's gate)


template <int B>
void launch_rows(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int n_in, int n_out, int n_tok,
                 strata::rt::Stream st, const uint16_t* w_aux = nullptr, float* y_aux = nullptr, int64_t ldy_aux = 0) {
    constexpr int RPB = 4;
    const unsigned nb = (unsigned) ((n_out + RPB - 1) / RPB);
    static const bool ts = [] { const char* v = std::getenv("STRATA_TSUM"); return v && v[0] == '1'; }();
    if (w_aux != nullptr) {   // S26 STRATA_LFUSE: + one aux row block
#define S26_AUX(TSV) \
        if (n_tok <= 4)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_rows_kernel"), ::strata::rt::to_dim3((nb + 1)), ::strata::rt::to_dim3((B)), (size_t)(0), (::strata::rt::Stream)(st), x, ldx, w, y, ldy, n_in, n_out, n_tok, w_aux, y_aux, ldy_aux); \
        else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_rows_kernel"), ::strata::rt::to_dim3((nb + 1)), ::strata::rt::to_dim3((B)), (size_t)(0), (::strata::rt::Stream)(st), x, ldx, w, y, ldy, n_in, n_out, n_tok, w_aux, y_aux, ldy_aux);
        if (ts) { S26_AUX(true) } else { S26_AUX(false) }
#undef S26_AUX
        return;
    }
    if (ts) {
        if (n_tok <= 4)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_rows_kernel"), ::strata::rt::to_dim3((nb)), ::strata::rt::to_dim3((B)), (size_t)(0), (::strata::rt::Stream)(st), x, ldx, w, y, ldy, n_in, n_out, n_tok);
        else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_rows_kernel"), ::strata::rt::to_dim3((nb)), ::strata::rt::to_dim3((B)), (size_t)(0), (::strata::rt::Stream)(st), x, ldx, w, y, ldy, n_in, n_out, n_tok);
        return;
    }
    if (n_tok <= 4)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_rows_kernel"), ::strata::rt::to_dim3((nb)), ::strata::rt::to_dim3((B)), (size_t)(0), (::strata::rt::Stream)(st), x, ldx, w, y, ldy, n_in, n_out, n_tok);
    else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_rows_kernel"), ::strata::rt::to_dim3((nb)), ::strata::rt::to_dim3((B)), (size_t)(0), (::strata::rt::Stream)(st), x, ldx, w, y, ldy, n_in, n_out, n_tok);
}

void mmvf_chk_report() {
    // ACE 内核不保留 `g_mmvf_chk` 诊断计数器（CHK 分支省略）
}
// BW-DENSE STRATA_SMALL_UNR bit 0: see bf16_f32_mmvf_multi_kernel (bw_dense_defaults.hpp: on for a 12.0 card, else off; the variable wins)
int mmvf_fast_bit() {
    static int per_dev[64];   // 0 unknown, else bit + 1
    const char* e = std::getenv("STRATA_SMALL_UNR");
    if (e != nullptr) return std::atoi(e) & 1;
    return 0;
}
// AMD-Q STRATA_MMVF_CHECK=1 (with the switch on): the kernel also computes the plain read and counts the accumulators that differ (2 = check mode)
int mmvf_fast() {
    const int b = mmvf_fast_bit();
    if (b == 0) return 0;
    static const bool chk = [] {
        const char* c = std::getenv("STRATA_MMVF_CHECK");
        const bool on = c != nullptr && c[0] == '1';
        if (on) std::atexit(mmvf_chk_report);
        return on;
    }();
    // the q4_lite 2048-wide read (STRATA_MMVF_Q4W): only where q4_opt_enabled() (a constant false without STRATA_Q4_OPT)
    return (chk ? 2 : b) | (strata::core::q4_opt_enabled() ? 4 : 0);
}
int mmvf_block_size(int64_t n_in) {
    int best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

}  // namespace

// ---- qwen4-opt (alesha-pro/Strata 0d42d69f1a): the shared expert's gate row (w_aux -> y_aux) rides in the router GEMV launch of a 1..8 row window, one extra CTA
// (STRATA_LFUSE; before, only the rows kernels took it, opt-in STRATA_MMVF_ROWS).  Each CTA is the plain / multi kernel's: bitwise the separate launches.






// Opt-in STRATA_WIDE_LFUSE_16=1: 2D blockIdx.y 8-token-tiled router + shared-gate aux GEMV for n_tok = 9..kVerifyMaxT.
// Each CTA processes at most TILE_T (=8) tokens [t0, t0 + nt) with the exact same 8-row register footprint (STACK:0)
// and ascending-pair __fmaf_rn + warp/CTA mmvf_warp_sum order as bf16_f32_mmvf_multi_kernel (0-ULP bit-identical).


static bool bf16_tc_enabled();

bool bf16_gemv_fp32_mmvf_multi_aux(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                   int64_t n_in, int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux,
                                   int64_t ldy_aux, void* stream) {
    if (strata::core::q4_opt_enabled() && n_tok == 1 && n_out >= 64 && n_in > 0 && (n_in & 1) == 0 && x != nullptr && w != nullptr &&
        y != nullptr && w_aux != nullptr && y_aux != nullptr && (reinterpret_cast<uintptr_t>(x) & 7u) == 0) {
        const strata::rt::Stream st = (strata::rt::Stream) stream;
        const int ni = (int) n_in, no = (int) n_out, f = mmvf_fast();
        const bool use_pdl = false;
        if (use_pdl) {
            switch (mmvf_block_size(n_in)) {
                case 32:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_aux1_kernel"),  strata::rt::Dim3((unsigned)(no + 1)), strata::rt::Dim3(32),  0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                case 64:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_aux1_kernel"),  strata::rt::Dim3((unsigned)(no + 1)), strata::rt::Dim3(64),  0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                case 96:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_aux1_kernel"),  strata::rt::Dim3((unsigned)(no + 1)), strata::rt::Dim3(96),  0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                case 128: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_aux1_kernel"), strata::rt::Dim3((unsigned)(no + 1)), strata::rt::Dim3(128), 0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                case 160: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_aux1_kernel"), strata::rt::Dim3((unsigned)(no + 1)), strata::rt::Dim3(160), 0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                case 192: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_aux1_kernel"), strata::rt::Dim3((unsigned)(no + 1)), strata::rt::Dim3(192), 0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                case 224: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_aux1_kernel"), strata::rt::Dim3((unsigned)(no + 1)), strata::rt::Dim3(224), 0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
                default:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_aux1_kernel"), strata::rt::Dim3((unsigned)(no + 1)), strata::rt::Dim3(256), 0, st, x, w, y, w_aux, y_aux, ni, no, f); break;
            }
        } else {
            switch (mmvf_block_size(n_in)) {
                case 32:   ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_aux1_kernel"), ::strata::rt::to_dim3(((unsigned)(no + 1))), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)(st), x, w, y, w_aux, y_aux, ni, no, f); break;
                case 64:   ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_aux1_kernel"), ::strata::rt::to_dim3(((unsigned)(no + 1))), ::strata::rt::to_dim3((64)), (size_t)(0), (::strata::rt::Stream)(st), x, w, y, w_aux, y_aux, ni, no, f); break;
                case 96:   ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_aux1_kernel"), ::strata::rt::to_dim3(((unsigned)(no + 1))), ::strata::rt::to_dim3((96)), (size_t)(0), (::strata::rt::Stream)(st), x, w, y, w_aux, y_aux, ni, no, f); break;
                case 128:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_aux1_kernel"), ::strata::rt::to_dim3(((unsigned)(no + 1))), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(st), x, w, y, w_aux, y_aux, ni, no, f); break;
                case 160:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_aux1_kernel"), ::strata::rt::to_dim3(((unsigned)(no + 1))), ::strata::rt::to_dim3((160)), (size_t)(0), (::strata::rt::Stream)(st), x, w, y, w_aux, y_aux, ni, no, f); break;
                case 192:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_aux1_kernel"), ::strata::rt::to_dim3(((unsigned)(no + 1))), ::strata::rt::to_dim3((192)), (size_t)(0), (::strata::rt::Stream)(st), x, w, y, w_aux, y_aux, ni, no, f); break;
                case 224:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_aux1_kernel"), ::strata::rt::to_dim3(((unsigned)(no + 1))), ::strata::rt::to_dim3((224)), (size_t)(0), (::strata::rt::Stream)(st), x, w, y, w_aux, y_aux, ni, no, f); break;
                default:   ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_aux1_kernel"), ::strata::rt::to_dim3(((unsigned)(no + 1))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), x, w, y, w_aux, y_aux, ni, no, f); break;
            }
        }
        const strata::rt::Error result = strata::rt::last_error();
        if (result != strata::rt::Ok)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_aux1 launch: ") + strata::rt::error_string(result));
        return true;
    }
    static const bool rows = [] { const char* v = std::getenv("STRATA_MMVF_ROWS"); return v && v[0] == '1'; }();
    const int aux_max_t =
        8;
    if (strata::core::q4_opt_enabled() && !rows && n_tok >= 2 && n_tok <= aux_max_t && n_out >= 64 && n_in > 0 && (n_in & 1) == 0 && (ldx & 1) == 0 &&
        x != nullptr && w != nullptr && y != nullptr && w_aux != nullptr && y_aux != nullptr &&
        (reinterpret_cast<uintptr_t>(x) & 7u) == 0 && mmvf_block_size(n_in) == 256) {
        // the multi kernel's layout with n_out + 1 CTAs: block n_out computes w_aux -> y_aux
        const strata::rt::Stream st = (strata::rt::Stream) stream;
        const int ni = (int) n_in, no = (int) n_out, f = mmvf_fast();
        const bool use_pdl = false;
        if (use_pdl) {
            switch (n_tok) {
                case 2: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_multi_aux_cta_kernel"), strata::rt::Dim3((unsigned)(no + 1)), strata::rt::Dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 3: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_multi_aux_cta_kernel"), strata::rt::Dim3((unsigned)(no + 1)), strata::rt::Dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 4: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_multi_aux_cta_kernel"), strata::rt::Dim3((unsigned)(no + 1)), strata::rt::Dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 5: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_multi_aux_cta_kernel"), strata::rt::Dim3((unsigned)(no + 1)), strata::rt::Dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 6: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_multi_aux_cta_kernel"), strata::rt::Dim3((unsigned)(no + 1)), strata::rt::Dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 7: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_multi_aux_cta_kernel"), strata::rt::Dim3((unsigned)(no + 1)), strata::rt::Dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 8: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_multi_aux_cta_kernel"), strata::rt::Dim3((unsigned)(no + 1)), strata::rt::Dim3(256), 0, st, x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
            }
        } else {
            switch (n_tok) {
                case 2:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_multi_aux_cta_kernel"), ::strata::rt::to_dim3(((unsigned)(no + 1))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 3:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_multi_aux_cta_kernel"), ::strata::rt::to_dim3(((unsigned)(no + 1))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 4:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_multi_aux_cta_kernel"), ::strata::rt::to_dim3(((unsigned)(no + 1))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 5:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_multi_aux_cta_kernel"), ::strata::rt::to_dim3(((unsigned)(no + 1))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 6:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_multi_aux_cta_kernel"), ::strata::rt::to_dim3(((unsigned)(no + 1))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 7:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_multi_aux_cta_kernel"), ::strata::rt::to_dim3(((unsigned)(no + 1))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
                case 8:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_f32_mmvf_multi_aux_cta_kernel"), ::strata::rt::to_dim3(((unsigned)(no + 1))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), x, ldx, w, y, ldy, w_aux, y_aux, ldy_aux, ni, no, f); break;
            }
        }
        const strata::rt::Error result = strata::rt::last_error();
        if (result != strata::rt::Ok)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi_aux_cta launch: ") + strata::rt::error_string(result));
        return true;
    }
    // exactly the conditions under which both calls would take the rows / multi kernels at the same block size
    if (!rows || n_out < 64 || n_tok < 2 || n_tok > 8 || n_in <= 0 || (n_in & 1) != 0 || (ldx & 1) != 0 || x == nullptr ||
        w == nullptr || y == nullptr || w_aux == nullptr || y_aux == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        return false;
    const strata::rt::Stream st = (strata::rt::Stream) stream;
    const int ni = (int) n_in, no = (int) n_out;
    switch (mmvf_block_size(n_in)) {
        case 32: launch_rows<32>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 64: launch_rows<64>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 96: launch_rows<96>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 128: launch_rows<128>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 160: launch_rows<160>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 192: launch_rows<192>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 224: launch_rows<224>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        default: launch_rows<256>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
    }
    const strata::rt::Error result = strata::rt::last_error();
    if (result != strata::rt::Ok)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi_aux launch: ") + strata::rt::error_string(result));
    return true;
}


#define STRATA_BF16_TC_SM80 0



// SM80+ BF16 Tensor Core GEMM: Y[T, n_out] (stride ldy) = X_f32[T, n_in] (stride ldx) * W_bf16[n_out, n_in]^T
// 4 warps (128 threads), 16 output rows x (NTILES*8) tokens per CTA, K-split across 4 warps (K_CHUNK = 64).







static bool bf16_kqp_exact() {
    return false;
}

static bool bf16_tc_enabled() {
    return false;
}

bool bf16_gemv_pair_r97(const float* x, int64_t ldx,
                        const uint16_t* w1, float* y1, int64_t ldy1, int64_t n_out1,
                        const uint16_t* w2, float* y2, int64_t ldy2, int64_t n_out2,
                        int64_t n_in, int n_tok, void* stream) {
    (void) x; (void) ldx; (void) w1; (void) y1; (void) ldy1; (void) n_out1;
    (void) w2; (void) y2; (void) ldy2; (void) n_out2; (void) n_in; (void) n_tok; (void) stream;
    return false;
}

void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    if (n_tok == 1 && ldy >= n_out) { bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream); return; }
    if (n_tok < 1 || n_tok > STRATA_VERIFY_MAX_T || n_in <= 0 || (n_in & 1) != 0 || n_out <= 0 || (ldx & 1) != 0 ||
        x == nullptr || w == nullptr || y == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi: 1..8 rows (16 in a wide build), even n_in/ldx, aligned pointers");
    if (n_tok >= 9 && n_tok <= STRATA_VERIFY_MAX_T && n_in >= 64 && (n_in % 64) == 0 && (n_out % 16) == 0 && n_out >= 64 &&
        (reinterpret_cast<uintptr_t>(w) & 3u) == 0 && bf16_tc_enabled()) {
        const strata::rt::Stream st_tc = (strata::rt::Stream) stream;
        const unsigned g_tc = (unsigned) ((n_out + 15) / 16);
        bool dsm_ran = false;
        const bool tc_ks_legacy = !dsm_ran && [] {
            const char* v = std::getenv("STRATA_BF16_TC_KS");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        if (dsm_ran) {
            // handled by deterministic DSM-cluster split-K above
        } else if (tc_ks_legacy && n_out <= 512 && n_in >= 1024) {
            constexpr int KS = 4;
            const unsigned z_blocks = (unsigned) ((n_tok * (int) n_out + 255) / 256);
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_zero_rows_kernel"), ::strata::rt::to_dim3((z_blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st_tc), y, ldy, (int) n_out, n_tok);
            const unsigned gz = (unsigned) ((n_tok + 31) / 32);
            const strata::rt::Dim3 gk(g_tc, (unsigned) KS, gz);
            if (n_tok <= 16)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_gemm_tc_ksplit_kernel"), ::strata::rt::to_dim3((gk)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(st_tc), x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok);
            else if (n_tok <= 24)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_gemm_tc_ksplit_kernel"), ::strata::rt::to_dim3((gk)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(st_tc), x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok);
            else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_gemm_tc_ksplit_kernel"), ::strata::rt::to_dim3((gk)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(st_tc), x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok);
        } else {
            for (int t0 = 0; t0 < n_tok; t0 += 32) {
                const int nt = (n_tok - t0) < 32 ? (n_tok - t0) : 32;
                const float* xp = x + (size_t) t0 * (size_t) ldx;
                float* yp = y + (size_t) t0 * (size_t) ldy;
                if (nt <= 16)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_gemm_tc_kernel"), ::strata::rt::to_dim3((g_tc)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(st_tc), xp, ldx, w, yp, ldy, (int) n_in, (int) n_out, nt);
                else if (nt <= 24)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_gemm_tc_kernel"), ::strata::rt::to_dim3((g_tc)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(st_tc), xp, ldx, w, yp, ldy, (int) n_in, (int) n_out, nt);
                else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("bf16_gemm_tc_kernel"), ::strata::rt::to_dim3((g_tc)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(st_tc), xp, ldx, w, yp, ldy, (int) n_in, (int) n_out, nt);
            }
        }
        const strata::rt::Error e_tc = strata::rt::last_error();
        if (e_tc != strata::rt::Ok)
            throw std::runtime_error(std::string("bf16_gemm_tc launch: ") + strata::rt::error_string(e_tc));
        return;
    }
    if (n_tok > 16 && n_tok <= STRATA_VERIFY_MAX_T) {
        for (int t0 = 0; t0 < n_tok; t0 += 16) {
            const int nt = (n_tok - t0) < 16 ? (n_tok - t0) : 16;
            bf16_gemv_fp32_mmvf_multi(x + (size_t) t0 * ldx, ldx, w, y + (size_t) t0 * ldy, ldy, n_in, n_out, nt, stream);
        }
        return;
    }
    const strata::rt::Stream st = (strata::rt::Stream) stream;
    static const bool rows = [] { const char* v = std::getenv("STRATA_MMVF_ROWS"); return v && v[0] == '1'; }();
    if (rows && n_out >= 64 && n_tok <= 8) {   // (the opt-in rows kernels hold 8 columns: a wider window takes the switch below)
        const int ni = (int) n_in, no = (int) n_out;
        switch (mmvf_block_size(n_in)) {
            case 32: launch_rows<32>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 64: launch_rows<64>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 96: launch_rows<96>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 128: launch_rows<128>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 160: launch_rows<160>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 192: launch_rows<192>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 224: launch_rows<224>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            default: launch_rows<256>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
        }
        const strata::rt::Error result = strata::rt::last_error();
        if (result != strata::rt::Ok)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + strata::rt::error_string(result));
        return;
    }
    // 9..16 rows (wide builds only): one exact instantiation per row count, each row's dot independent of the others.  7 and 8
    // rows stay with the default case below, the instantiation they always had.
#define STRATA_MMVF_WIDE(N)
#define STRATA_MMVF_M(N) case N: \
    switch (n_tok) { \
        STRATA_MMVF_WIDE(N) \
        case 1: ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_bf16_f32_mmvf_multi_kernel_v0<N, 1, true>), strata::rt::Dim3((unsigned) n_out), strata::rt::Dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 2: ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_bf16_f32_mmvf_multi_kernel_v0<N, 2, true>), strata::rt::Dim3((unsigned) n_out), strata::rt::Dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 3: ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_bf16_f32_mmvf_multi_kernel_v0<N, 3, true>), strata::rt::Dim3((unsigned) n_out), strata::rt::Dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 4: ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_bf16_f32_mmvf_multi_kernel_v0<N, 4, true>), strata::rt::Dim3((unsigned) n_out), strata::rt::Dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 5: ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_bf16_f32_mmvf_multi_kernel_v0<N, 5, true>), strata::rt::Dim3((unsigned) n_out), strata::rt::Dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        case 6: ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_bf16_f32_mmvf_multi_kernel_v0<N, 6, true>), strata::rt::Dim3((unsigned) n_out), strata::rt::Dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
        default: ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_bf16_f32_mmvf_multi_kernel_v0<N, 8, false>), strata::rt::Dim3((unsigned) n_out), strata::rt::Dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast()); break; \
    } break
    switch (mmvf_block_size(n_in)) {
        STRATA_MMVF_M(32); STRATA_MMVF_M(64); STRATA_MMVF_M(96); STRATA_MMVF_M(128);
        STRATA_MMVF_M(160); STRATA_MMVF_M(192); STRATA_MMVF_M(224); STRATA_MMVF_M(256);
    }
#undef STRATA_MMVF_M
#undef STRATA_MMVF_WIDE
    const strata::rt::Error result = strata::rt::last_error();
    if (result != strata::rt::Ok)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + strata::rt::error_string(result));
}

void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y,
                         int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() ||
        n_out <= 0 || n_out > std::numeric_limits<int>::max())
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: require positive even n_in and positive n_out <= INT_MAX");
    if (x == nullptr || w == nullptr || y == nullptr ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: null or misaligned pointer");
    const strata::rt::Stream st = (strata::rt::Stream) stream;
#define STRATA_MMVF_CASE(N) case N: \
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_bf16_f32_mmvf_kernel_v0<N>), ::strata::rt::to_dim3((grid_pad(unsigned(n_out), N))), ::strata::rt::to_dim3((N)), (size_t)(0), (::strata::rt::Stream)(st), \
        x, w, y, (int) n_in, mmvf_fast(), (int) n_out); break
    switch (mmvf_block_size(n_in)) {
        STRATA_MMVF_CASE(32);
        STRATA_MMVF_CASE(64);
        STRATA_MMVF_CASE(96);
        STRATA_MMVF_CASE(128);
        STRATA_MMVF_CASE(160);
        STRATA_MMVF_CASE(192);
        STRATA_MMVF_CASE(224);
        STRATA_MMVF_CASE(256);
    }
#undef STRATA_MMVF_CASE
    const strata::rt::Error result = strata::rt::last_error();
    if (result != strata::rt::Ok)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf launch: ") + strata::rt::error_string(result));
}



void bf16_gemv_fp32_mmvf_cols(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, int ncols,
                              void* stream) {
    // columns contiguous: the existing multi-row kernel (weight read once, each output bitwise its one-row call),
    // up to 8 rows per launch
    const int step = (STRATA_VERIFY_MAX_T >= 16 && strata::core::r9700_q4_bf16_cols16()) ? 16 : 8;
    for (int c0 = 0; c0 < ncols; c0 += step) {
        const int nc = ncols - c0 < step ? ncols - c0 : step;
        if (nc == 1) bf16_gemv_fp32_mmvf(x + (size_t) c0 * n_in, w, y + (size_t) c0 * n_out, n_in, n_out, stream);
        else bf16_gemv_fp32_mmvf_multi(x + (size_t) c0 * n_in, n_in, w, y + (size_t) c0 * n_out, n_out, n_in, n_out, nc,
                                       stream);
    }
}

}  // namespace strata::kernels
