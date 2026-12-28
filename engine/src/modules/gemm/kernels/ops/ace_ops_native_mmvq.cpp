// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h. See docs/native-mmvq.md for exact scope.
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

#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/q8_tc_exact_v2_contract.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include <atomic>
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/mmvq_wide_exact.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/halo_q4.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/kqp_cuda.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/core/q4_opt.hpp"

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

#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_tc_exact_contract.hpp"
#include "strata/kernels/grid_pad.hpp"

#include <atomic>
// ---- begin inlined engine/src/kernels/cuda/ad102_qsa.cuh ----
#pragma once

// ---- end inlined engine/src/kernels/cuda/ad102_qsa.cuh ----


#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include "strata/kernels/t32_dense_exact_contract.hpp"
#include <limits>
#include <stdexcept>
#include <type_traits>
#include "strata/kernels/q8_tc_exact_w32_contract.hpp"
#include "strata/program/batch_window_planner.hpp"
#include <string>
#include <unordered_map>
#include <cstdio>
#include <vector>
#include <atomic>
#include "strata/kernels/q6k_tc_exact_contract.hpp"

namespace strata::kernels {

bool rdna_q6k_enabled();
bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q80_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);

namespace {

constexpr int QK = 256;
constexpr int Q8K = 32;
constexpr int QI = 32;
constexpr int VDR = 2;
constexpr int WARPS = 4;
constexpr int WARP = 32;
constexpr int QUANT_THREADS = 256;

struct Q5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
struct Q20Block {
    half d;
    uint8_t qs[16];
};
struct Q3KBlock {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    half d;
};
struct IQ4XSBlock {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct Q4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
struct Q40Block {
    half d;
    uint8_t qs[16];
};
struct Q50Block {
    half d;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct Q80Block {
    half d;
    int8_t qs[32];
};
struct IQ4NLBlock {
    half d;
    uint8_t qs[16];
};
static_assert(sizeof(Q5KBlock) == 176 && alignof(Q5KBlock) == 4);
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4);
static_assert(sizeof(Q20Block) == 18 && alignof(Q20Block) == 2 && offsetof(Q20Block, qs) == 2);
static_assert(sizeof(Q3KBlock) == 110 && alignof(Q3KBlock) == 2 && offsetof(Q3KBlock, qs) == 32 &&
              offsetof(Q3KBlock, scales) == 96 && offsetof(Q3KBlock, d) == 108);
static_assert(sizeof(IQ4XSBlock) == 136 && alignof(IQ4XSBlock) == 2 &&
              offsetof(IQ4XSBlock, scales_h) == 2 && offsetof(IQ4XSBlock, scales_l) == 4 &&
              offsetof(IQ4XSBlock, qs) == 8);
static_assert(offsetof(Q5KBlock, scales) == 4 && offsetof(Q5KBlock, qh) == 16 &&
              offsetof(Q5KBlock, qs) == 48 && offsetof(Q81Block, qs) == 4);
static_assert(sizeof(Q4KBlock) == 144 && alignof(Q4KBlock) == 4 &&
              offsetof(Q4KBlock, scales) == 4 && offsetof(Q4KBlock, qs) == 16);
static_assert(sizeof(Q6KBlock) == 210 && alignof(Q6KBlock) == 2 &&
              offsetof(Q6KBlock, qh) == 128 && offsetof(Q6KBlock, scales) == 192 &&
              offsetof(Q6KBlock, d) == 208);
static_assert(sizeof(Q40Block) == 18 && alignof(Q40Block) == 2 && offsetof(Q40Block, qs) == 2);
static_assert(sizeof(Q50Block) == 22 && alignof(Q50Block) == 2 &&
              offsetof(Q50Block, qh) == 2 && offsetof(Q50Block, qs) == 6);
static_assert(sizeof(Q80Block) == 34 && alignof(Q80Block) == 2 && offsetof(Q80Block, qs) == 2);
static_assert(sizeof(IQ4NLBlock) == 18 && alignof(IQ4NLBlock) == 2 && offsetof(IQ4NLBlock, qs) == 2);










// Exact pinned vec_dot_q5_K_q8_1_impl_vmmq expression and integer dot order.




// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.


// Exact pinned vec_dot_q2_0_q8_1: each thread handles one 32-element chunk.
// The weight block is only 2-byte aligned, so qs is intentionally loaded as
// int16_t, unlike the naturally 4-byte aligned activation codes.


// Q2_0 generic MMVQ: QK=64, QI=2, VDR=1, 64 blocks per iteration.
// Preserve the same outer accumulation and cross-warp reduction as the oracle.


// Q3_K's 110-byte stride gives alternate blocks only two-byte alignment.
// #6526: on RDNA4 (gfx1200/gfx1201), __builtin_memcpy preserves align-2 semantics while letting AMDGPU lower
// unaligned 32-bit global loads directly instead of two 16-bit loads + shift + OR. Older targets and CUDA keep
// the pinned pair of 16-bit loads and little-endian combine.






// Q3_K generic MMVQ: QK=256, QI=16, VDR=1, eight blocks per iteration.


// The pinned nonlinear IQ4 codebook and its CUDA two-stage byte lookup. The
// explicit alignment satisfies the four 32-bit table loads; values are unchanged.




// Exact pinned vec_dot_iq4_xs_q8_1: a lane consumes one 32-element subblock,
// computes integer dot products, applies signed scale in the integer domain,
// then multiplies the two half scales and integer sum in the original order.


// IQ4_XS generic MMVQ: QK=256, QI=32, VDR=4,16 blocks per iteration.


// Exact pinned vec_dot_q4_K_q8_1_impl_vmmq expression and integer dot order.




// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.


// P2: __vsubss4(x, 0x20202020) for bytes of x in [0, 63] (Q6_K's codes, so nothing saturates): x | 0x80 is x + 0x80 per
// byte, minus 0x20 never borrows (0x60..0x9f), and the xor takes the 0x80 back: the same int8 bytes, 2 instructions
// instead of ptxas's 8 for the saturating subtract sm_80 lacks

// Exact pinned vec_dot_q6_K_q8_1: keep signed per-16-element scales,
// signed-byte subtraction, DP4A order, and the float accumulation sequence.

// q6_q8_dot_impl with the two scales already in registers (#6526: shared by Q6KTraits on CUDA & HIP and by
// CUDA's interleaved kernels): the same expression in the same order







// P2: (float) p for |p| < 2^22 as an add on the FMA pipe instead of the quarter-rate I2F: p + 1.5 * 2^23
// as float bits is exactly 1.5 * 2^23 + p (unit ulp), and the subtraction is exact (Sterbenz), so the value is the
// conversion's, +0 included

constexpr int kI2fMagic = 0x4B400000;
// q6_q8_dot_sc with P2's integer forms: the dp4a inputs are the same 32-bit values, (dp * sc) the same int, and
// i2f_small its exact float (|dp * sc| <= 4 * 32 * 127 * 128 = 2.1M < 2^22), so every FFMA sees the bits q6_q8_dot_impl's does




// Q6_K generic MMVQ: QK=256, QI=32, VDR=1, four blocks per iteration.


// The four 32-element formats use native two-byte loads and VDR=2. The affine
// Q4_0/Q5_0 correction consumes the original-input sum stored in Q8_1, exactly
// as the pinned CUDA dot does; a signed-integer code substitution would differ.








// QI=4 for Q4_0/Q5_0/IQ4_NL and QI=8 for Q8_0. With VDR=2 this preserves
// the pinned 64/32-block iteration and 2048/1024-element small-K thresholds.


// ============================ plan v0.3 P3: ncols = 2..8 (speculative verify, small batches) ============================
//
// One generic kernel for every format, parameterized by the format's iteration traits below, which are
// transcribed from the ncols = 1 kernels above (same thread-to-block mapping, same blocks per iteration, same
// small-K rule). Column j reads activation blocks x + j * (n_in / 32) and writes y + j * n_out. Each (column,
// row) value is accumulated over kbx in the same order, summed across warps in the same order and reduced with
// the same warp tree as the ncols = 1 kernel, so every column is BITWISE equal to a single-column call on that
// column (checked by bench/micro/native_mmvq_multi.cpp). The ncols = 1 kernels are untouched.
// Columns one launch takes: 8, the 0.2.7 limit, or 16 where windows are wide (window_limits.hpp: the cases 9..16 are
// compiled only then, so an engine built with STRATA_WINDOW_MAX_T=8 has exactly the kernels it had).  A window has one
// column per row.  The wide launches read every weight once for all their columns; running 16 columns as two 8-column
// passes (native_mmvq below does it for more than MAX_NCOLS) reads the dense weights twice and measured slower than 8 rows.
constexpr int MAX_NCOLS = STRATA_VERIFY_MAX_T > 16 ? 16 : (STRATA_VERIFY_MAX_T > 8 ? STRATA_VERIFY_MAX_T : 8);

// Each format splits its dot product into `load` (everything that depends only on the weight block: codes,
// unpacked scales, block scale) and `apply` (the activation loads and the original *_impl expression). `load` runs
// once per (row, block) and `apply` once per column, so adding columns adds only activation work. `apply` calls
// the same impl functions, in the same order, with the same values as the ncols = 1 dot, which is what keeps
// every column bitwise equal to it.
#define STRATA_PDL_RESTRICT_SM90 __restrict__

struct Q5KTraits {
    using Block = Q5KBlock;
    [[maybe_unused]] static constexpr int TYPE = 13;   // ggml type
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    
    struct W { int vl[2], vh[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    
    
};
struct Q4KTraits {
    using Block = Q4KBlock;
    [[maybe_unused]] static constexpr int TYPE = 12;   // ggml type
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    
    struct W { int v[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    
    
};
struct Q20Traits {
    using Block = Q20Block;
    static constexpr int DIV = 64, T = 2, KBY = 2, BPI = WARPS * WARP / 2;
    
    struct W { int qx[4], qy[4]; float d2; };
    
    
};
struct Q3KTraits {
    using Block = Q3KBlock;
    [[maybe_unused]] static constexpr int TYPE = 11;   // ggml type
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    
    struct W { int vl, vh; float d; const uint8_t* scales; int scale_offset, bq8_offset; };
    
    
};
struct Q6KTraits {
    using Block = Q6KBlock;
    [[maybe_unused]] static constexpr int TYPE = 14;   // ggml type
    static constexpr int DIV = 256, T = 32, KBY = 8, BPI = WARPS * WARP / 32;
    
    struct W { int vl, vh, vi0, vi1, sc0, sc1; float d; int bq8_offset; };
    
    
};
struct IQ4XSTraits {
    using Block = IQ4XSBlock;
    [[maybe_unused]] static constexpr int TYPE = 23;   // ggml type
    static constexpr int DIV = 256, T = 8, KBY = 8, BPI = 4 * WARPS * WARP / 32;
    
    struct W { int2 v[4]; int ls; float dw; float d; };
    
    
};
// The four 32-element formats: `load` decodes the two 32-bit weight chunks and block scale once per (row, block),
// and `apply` runs the exact same STRATA_DP4A and scale arithmetic per activation column as `small_q8_dot`.
template<typename Weight, int Qi>
struct SmallTraits;

template<>
struct SmallTraits<Q40Block, 4> {
    using Block = Q40Block;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    
    struct W { int vi0[2], vi1[2]; float d; };
    
    
};

template<>
struct SmallTraits<Q50Block, 4> {
    using Block = Q50Block;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    
    struct W { int vi0[2], vi1[2]; float d; };
    
    
};

template<>
struct SmallTraits<Q80Block, 8> {
    using Block = Q80Block;
    static constexpr int DIV = 32, T = 4, KBY = 1, BPI = 2 * WARPS * WARP / 8;
    
    struct W { int v[2]; float d0; };
    
    
};

template<>
struct SmallTraits<IQ4NLBlock, 4> {
    using Block = IQ4NLBlock;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    
    struct W { int2 v[2]; float dw; };
    
    
};

// NW warps per block and ROWS rows per block. The EXACT layout (NW = 4, ROWS = 1, or 4 for small K) is the
// ncols = 1 layout and keeps every column bitwise equal to a single-column call. The UPSTREAM layout is
// llama.cpp's generic multi-column table (ncols 2-4: 4 warps; 5-8: 2 warps; always 2 rows per block): faster,
// equal to ncols = 1 only to float rounding (the cross-warp reduction groups partial sums differently).
bool g_multi_exact = true;   // until the upstream layout is timed on an idle GPU (plan rule: default only what is measured)
// B6 STRATA_B6_MMVQ_ROWS (lab, default 0 = off): see native_mmvq_set_b6_rows
// read at first use (not at load): a per-architecture default set at start (nv_defaults.hpp) must be seen
int g_b6_rows = -1;
int b6_rows_mode() { if (g_b6_rows < 0) { const char* v = std::getenv("STRATA_B6_MMVQ_ROWS"); g_b6_rows = v ? std::atoi(v) : 0; } return g_b6_rows; }

// S26 STRATA_TSUM=1 (TS): warp 0's NCOLS x ROWS sums as one transposed butterfly (s26_tsum.cuh), bitwise the same
static bool s26_tsum_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_TSUM"); return v && v[0] == '1'; }();
    return on;
}

// S26 STRATA_LFUSE (PAIR): blocks n_out.. compute the same rows of w2 into y2 (two matrices of one shape on one
// input in one launch; each output's code is the single matrix's)


// MODEL-UPDATE: the dense Q8_0 projections of Unsloth's files (all of attention, SSM and the shared expert are Q8_0
// there) take one row per block where that was measured faster - the same per-row sums and reduction as two rows per
// block (each row its own partials), so every output is the same bits.  q8_gemv_bench, 2-4 columns:
//   gfx1201 (R9700): n_in <= 4096 with n_out >= 4096 (qkv 2560->10240 73-79% -> 83-84% of the 644 GB/s, gate 2560->6144
//     51-68% -> 76-78%, q 2560->12288 74-80% -> 85-86%); 6144->2560 is slower there (79% -> 55-59%) and keeps two rows.
//   sm_86 (RTX A4000): every n_out >= 2048 (+1-4% at 2-4 columns, 6144->2560 at 6 columns 70% -> 76%).
//   sm_120 (RTX 5090, BW-6a, STRATA_Q80_ROWS1=1, opt-in): every shape the one-row kernel exists for (n_in / 32 >= 4 blocks per
//     iteration); the gains are in the 2-6 column table of q8_gemv_bench (phaseA-tests/bw/RESULTS-BW-C.md).
// Other cards keep two rows until measured (STRATA_NO_MMVQ_ROWS2=1 forces one row everywhere; =0 keeps two everywhere).
int dev_class() {   // 1 = gfx12, 2 = sm_86, 3 = sm_120, 0 = the rest; per device
    static int cls[16];   // 0 unknown, else class + 1
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok || dev < 0 || dev >= 16) return 0;
    if (cls[dev] == 0) {
        int c = 0;
        strata::rt::DeviceProps p;
        if (strata::rt::get_device_properties(&p, dev) == strata::rt::Ok && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName)) c = 1;
        (void) strata::rt::last_error();
        cls[dev] = c + 1;
    }
    return cls[dev] - 1;
}
template<typename F>
bool q8_0_rows1(int n_in, int n_out) {
    if constexpr (!std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
        (void) n_in; (void) n_out;
        return false;
    } else {
        static const int env = [] {
            const char* v = std::getenv("STRATA_NO_MMVQ_ROWS2");
            return v == nullptr || v[0] == '\0' ? -1 : v[0] != '0';
        }();
        if (env == 0) return false;
        const int c = dev_class();
        static const bool sm120_rows1 = [] {   // BW-6a: opt-in until the engine A/B is read
            const char* v = std::getenv("STRATA_Q80_ROWS1");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        return (c == 1 && n_in <= 4096 && n_out >= 4096) || (c == 2 && n_out >= 2048) || (c == 3 && sm120_rows1);
    }
}

// ---- B6 STRATA_B6_MMVQ_ROWS (lab, opt-in): the exact multi-column layout with each column's activation fragment
// loaded ONCE per weight block and reused across ROWS rows of the block (the default kernel reloads it for every row
// it applies it to, and the K-quant scales once per column).  A thread keeps the same blocks (kbx = tid / T, stride
// BPI with WARPS warps), each (row, column) sum adds the same per-block values in the same order, and the cross-warp
// and warp reductions are the default kernel's: every output is bitwise the default exact layout's, so bitwise a
// single-column call.  Only the formats with a B6X below; the others keep the default kernel.
template<typename F> struct B6X { static constexpr bool ok = false; };
template<> struct B6X<Q6KTraits> {
    static constexpr bool ok = true;
    struct X { int u[2]; float d8[2]; };
    struct W { int vl, vh, sc[2]; float d; };
    
    
    
};
template<typename T, int KIND> struct B6XK {   // Q4_K (KIND 4) and Q5_K (KIND 5): the same activation fragment
    static constexpr bool ok = true;
    struct X { int u[4]; float d8[2]; };
    using W = typename T::W;
    
    
    
};
template<> struct B6X<Q4KTraits> : B6XK<Q4KTraits, 4> {};
template<> struct B6X<Q5KTraits> : B6XK<Q5KTraits, 5> {};
template<> struct B6X<IQ4XSTraits> {
    static constexpr bool ok = true;
    struct X { int u0[4], u1[4]; float dx; };
    using W = IQ4XSTraits::W;
    
    
    
};
template<> struct B6X<SmallTraits<Q80Block, 8>> {
    static constexpr bool ok = true;
    struct X { int u0, u1; float dx; };
    using W = SmallTraits<Q80Block, 8>::W;
    
    
    
};








// the B6 launch for a format that has a B6X: true when it ran.  g_b6_rows: 1 = 2 rows per block (the fastest on both
// cards in b6_mmvq_bench), else 2 / 4 / 8 rows.
template<typename F, int NCOLS>
bool b6_launch(const typename F::Block* w, const Q81Block* x, float* y, int n_in, int n_out, strata::rt::Stream s) {
    if constexpr (!B6X<F>::ok) {
        return false;
    } else {
        if constexpr (std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
            if (!strata::core::rdna23_active() && !strata::core::r9700_q4_active()) return false;
        }
        // b6_rows_mode() > 0 takes precedence over s26_tsum_on() on B6 formats so STRATA_TSUM=1 stays active on
        // HC Q8 (fused_gr.cu), BF16, and non-B6 MMVQ formats.
        if (b6_rows_mode() <= 0 || !g_multi_exact || n_in / F::DIV < 1) return false;
        const int rows = b6_rows_mode() == 1 ? 2 : b6_rows_mode();
        const strata::rt::Dim3 threads(WARP, WARPS);
        if (rows == 2) {
            if (strata::core::rdna23_active() || strata::core::r9700_q4_active())
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("b6_mmvq_rows_hip_occ_kernel"), ::strata::rt::to_dim3((unsigned((n_out + 1) / 2))), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
            else
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("b6_mmvq_rows_kernel"), ::strata::rt::to_dim3((unsigned((n_out + 1) / 2))), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
        } else if (rows == 8)
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("b6_mmvq_rows_kernel"), ::strata::rt::to_dim3((unsigned((n_out + 7) / 8))), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
        else
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("b6_mmvq_rows_kernel"), ::strata::rt::to_dim3((unsigned((n_out + 3) / 4))), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
        return true;
    }
}

template<typename F, int NCOLS>
void launch_multi_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, strata::rt::Stream s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    if (b6_launch<F, NCOLS>(w, x, y, n_in, n_out, s)) return;   // STRATA_B6_MMVQ_ROWS
    if (!g_multi_exact) {
        constexpr int NW = NCOLS <= 4 ? 4 : 2;
        const unsigned blocks = unsigned((std::size_t(n_out) + 1) / 2);
        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_mmvq_multi_kernel"),
            strata::rt::Dim3(grid_pad(blocks, WARP * NW)), strata::rt::Dim3(WARP, NW), 0, s, w, x, y, n_in, n_out,
                   (const typename F::Block*) nullptr, (float*) nullptr);
        return;
    }
    const strata::rt::Dim3 threads(WARP, WARPS);
    // the PAIR arguments, unused here (launch_pdl passes every parameter)
    const typename F::Block* const no_w2 = nullptr;
    float* const no_y2 = nullptr;
    // #783 PR-h (stuchapin909): two rows per block for every K, not only small K - each row keeps its own partial sums and
    // reduction, so a row's result does not depend on its neighbour; STRATA_NO_MMVQ_ROWS2=1 keeps one row for large K
    static const bool rows1 = [] {
        const char* v = std::getenv("STRATA_NO_MMVQ_ROWS2");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    if ((rows1 || q8_0_rows1<F>(n_in, n_out)) && n_in / F::DIV >= F::BPI) {
        const strata::rt::Dim3 grid(grid_pad(unsigned(n_out), WARP * WARPS));
        if (s26_tsum_on())
            ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_mmvq_multi_kernel"),
                grid, threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
        else
            ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_mmvq_multi_kernel"),
                grid, threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
        return;
    }
    constexpr int ROWS = 2;
    const strata::rt::Dim3 grid(grid_pad(unsigned((std::size_t(n_out) + ROWS - 1) / ROWS), WARP * WARPS));
    if (s26_tsum_on())
        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_mmvq_multi_kernel"),
            grid, threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
    else
        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_mmvq_multi_kernel"),
            grid, threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
}



template<typename F>
void launch_multi(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                  void* stream) {
    const auto s = static_cast<strata::rt::Stream>(stream);
    // Avoid instantiating NCOLS=9..16 (which spill registers in b6_mmvq_rows_kernel / native_mmvq_multi_kernel).
    // Supported dense formats (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS) already run single-pass ncols=9..16 in dense_i8_tc_mmvq;
    // any remaining fallback splits ncols > 8 into <= 8-column chunks (2..8 here, or single-column if rem == 1).
    if (ncols > 8) {
        const std::size_t x_col_bytes = std::size_t(n_in / 32) * sizeof(Q81Block);
        const auto* xb = static_cast<const uint8_t*>(x_q8_1);
        int c0 = 0;
        while (c0 < ncols) {
            int rem = ncols - c0;
            int chunk = rem > 8 ? (rem == 9 ? 5 : 8) : rem;
            launch_multi<F>(weights, xb + std::size_t(c0) * x_col_bytes, y + std::size_t(c0) * std::size_t(n_out),
                            n_in, n_out, chunk, stream);
            c0 += chunk;
        }
        return;
    }
    switch (ncols) {
        case 2: launch_multi_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: launch_multi_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: launch_multi_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: launch_multi_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: launch_multi_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: launch_multi_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: launch_multi_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
        default: throw std::invalid_argument("native MMVQ multi-column launch requires 2 <= ncols <= MAX_NCOLS");
    }
}


void validate_shape(int n_in, int ncols, int block_elems = Q8K, int max_cols = MAX_NCOLS) {
    if (n_in <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1 || ncols > max_cols) throw std::invalid_argument("native MMVQ requires 1 <= ncols <= MAX_NCOLS");
}
void validate_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % 4 != 0) {
        throw std::invalid_argument("native MMVQ requires non-null 4-byte aligned device pointers");
    }
}
void validate_stream(void* stream) {
    if (!stream) throw std::invalid_argument("native MMVQ requires an explicit non-null CUDA stream");
}
void launch_check() {
    const auto error = strata::rt::last_error();
    if (error != strata::rt::Ok) {
        throw std::runtime_error(std::string("native MMVQ launch: ") + strata::rt::error_string(error));
    }
}


// ---- AMD (wave64) layout: one wavefront per R rows, four wavefronts per block, the row's blocks strided over the
// 64 lanes exactly as the CUDA kernels stride them over a block (kbx = lane / T, stride 64 / T), and a 64-lane
// butterfly instead of the LDS partials and __syncthreads of the one-block-per-row layout: on gfx906 a block per
// 2 KB row spent most of its time being launched and joined.  The SAME kernel serves every column count 1..8, so a
// column's sums do not depend on how many columns (verify tokens) ride along.  STRATA_MMVQ_WAVE=0: the CUDA layout.
bool g_wave_off = std::getenv("STRATA_MMVQ_WAVE") && std::string(std::getenv("STRATA_MMVQ_WAVE")) == "0";

template<typename F, int NCOLS>
void wave_launch_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, strata::rt::Stream s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    // R rows a wavefront (S30 experiment, gfx906): the per-row arithmetic and its k order do not depend on R, so
    // every row's sum is bitwise the R=1 output (mmvq_multi_parity).  R > 1 cuts the wave count and lets a wave
    // keep several rows' weight loads in flight; the q8_1 activation words are then read once per row (L1 hits).
    // STRATA_MMVQ_WAVE_R=2 or 4 (default 1) applies where the row count pays (n_out >= 2560; the test
    // hook STRATA_MMVQ_WAVE_R_MINOUT=<n>, default 2560, lets mmvq_multi_parity exercise the wide shapes too).
    static const int g_wave_r = [] {
        const char* v = std::getenv("STRATA_MMVQ_WAVE_R");
        const int r = v != nullptr ? std::atoi(v) : 1;
        return (r == 2 || r == 4) ? r : 1;
    }();
    static const int g_wave_r_minout = [] {
        const char* v = std::getenv("STRATA_MMVQ_WAVE_R_MINOUT");
        const int n = v != nullptr ? std::atoi(v) : 2560;
        return n > 0 ? n : 1;
    }();
    const int rows = (g_wave_r > 1 && n_out >= g_wave_r_minout) ? g_wave_r : 1;
    if (rows == 4) {
        const unsigned blocks = unsigned((std::size_t(n_out) + 4 * 4 - 1) / (4 * 4));
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_mmvq_wave_kernel_v0<F, NCOLS, 4>), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
    } else if (rows == 2) {
        const unsigned blocks = unsigned((std::size_t(n_out) + 4 * 2 - 1) / (4 * 2));
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_mmvq_wave_kernel_v0<F, NCOLS, 2>), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
    } else {
        const unsigned blocks = unsigned((std::size_t(n_out) + 4 - 1) / 4);
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_mmvq_wave_kernel_v0<F, NCOLS, 1>), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
    }
}
template<typename F>
void wave_launch(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const auto s = static_cast<strata::rt::Stream>(stream);
    switch (ncols) {
        case 1: wave_launch_n<F, 1>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 2: wave_launch_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: wave_launch_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: wave_launch_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: wave_launch_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: wave_launch_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: wave_launch_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: wave_launch_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
        default: throw std::invalid_argument("native MMVQ (wave) requires 1 <= ncols <= MAX_NCOLS");
    }
}
#define STRATA_WAVE_MMVQ(...) \
    if (!g_wave_off) { wave_launch<__VA_ARGS__>(weights, x_q8_1, y, n_in, n_out, ncols, stream); launch_check(); return; }

/* 非 Q8_0 的 9 种类型：运行时 ncols 的 dyn wave 内核（每类型一个，键 = GGUF 类型号；
 * 编译期 NC×R 组合空间过大，且各列相互独立、运行时 ncols 不改变每列累加顺序）。
 * grid=(ceil(n_out/4))、block=256，与 Q8_0 wave 内核同一几何约定。 */
template <int TYPE>
void wave_launch_dyn_t(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, strata::rt::Stream s) {
    const unsigned blocks = unsigned((std::size_t(n_out) + 4 - 1) / 4);
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_mmvq_dyn_kernel_v0<TYPE>),
        ::strata::rt::to_dim3(blocks), ::strata::rt::to_dim3(256), (size_t)(0), s,
        weights, x_q8_1, y, n_in, n_out, ncols);
}
bool wave_launch_dyn(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                     int n_in, int n_out, int ncols, void* stream) {
    const auto s = static_cast<strata::rt::Stream>(stream);
    switch (ggml_type) {
    case 2: wave_launch_dyn_t<2>(weights, x_q8_1, y, n_in, n_out, ncols, s); return true;
    case 6: wave_launch_dyn_t<6>(weights, x_q8_1, y, n_in, n_out, ncols, s); return true;
    case 11: wave_launch_dyn_t<11>(weights, x_q8_1, y, n_in, n_out, ncols, s); return true;
    case 12: wave_launch_dyn_t<12>(weights, x_q8_1, y, n_in, n_out, ncols, s); return true;
    case 13: wave_launch_dyn_t<13>(weights, x_q8_1, y, n_in, n_out, ncols, s); return true;
    case 14: wave_launch_dyn_t<14>(weights, x_q8_1, y, n_in, n_out, ncols, s); return true;
    case 20: wave_launch_dyn_t<20>(weights, x_q8_1, y, n_in, n_out, ncols, s); return true;
    case 23: wave_launch_dyn_t<23>(weights, x_q8_1, y, n_in, n_out, ncols, s); return true;
    case 42: wave_launch_dyn_t<42>(weights, x_q8_1, y, n_in, n_out, ncols, s); return true;
    case 7: wave_launch_dyn_t<7>(weights, x_q8_1, y, n_in, n_out, ncols, s); return true;
    case 16: wave_launch_dyn_t<16>(weights, x_q8_1, y, n_in, n_out, ncols, s); return true;
    case 17: wave_launch_dyn_t<17>(weights, x_q8_1, y, n_in, n_out, ncols, s); return true;
    case 18: wave_launch_dyn_t<18>(weights, x_q8_1, y, n_in, n_out, ncols, s); return true;
    case 19: wave_launch_dyn_t<19>(weights, x_q8_1, y, n_in, n_out, ncols, s); return true;
    case 21: wave_launch_dyn_t<21>(weights, x_q8_1, y, n_in, n_out, ncols, s); return true;
    case 22: wave_launch_dyn_t<22>(weights, x_q8_1, y, n_in, n_out, ncols, s); return true;
    case 29: wave_launch_dyn_t<29>(weights, x_q8_1, y, n_in, n_out, ncols, s); return true;
    default: return false;
    }
}
#define STRATA_WAVE_MMVQ_DYN(TYPE) \
    if (!g_wave_off && wave_launch_dyn(TYPE, weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }

template<typename Weight, int Qi>
void small_mmvq(const void* weights, const void* x_q8_1, float* y,
                int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(SmallTraits<Weight, Qi>)
    if (ncols > 1) {
        launch_multi<SmallTraits<Weight, Qi>>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Weight*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<strata::rt::Stream>(stream);
    const strata::rt::Dim3 threads(WARP, WARPS);
    if (n_in / 32 < 2 * WARPS * WARP / Qi) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_small_mmvq_kernel"), ::strata::rt::to_dim3((grid_pad(blocks, WARP * WARPS))), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_small_mmvq_kernel"), ::strata::rt::to_dim3((grid_pad(unsigned(n_out), WARP * WARPS))), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
    }
    launch_check();
}

template<typename Weight, int Qi>
void small_f32(const void* weights, const float* x, void* scratch_q8_1,
               float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    small_mmvq<Weight, Qi>(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

// STRATA_Q8_SM60=1 (opt-in, written for Pascal GP100): every Q8_0 dense matrix and the head get the packed planes
// below and run q8sm60::kernel on them (q8_sm60.cuh) instead of the exact kernels.
bool q8_sm60_on() {
    return false;   // a CUDA kernel for one NVIDIA chip: HIP builds never compile it
}
bool q8_inplace_on() {
    // HIP: the matrices STRATA_Q8_PACKED=1 would copy, packed in their own allocation and read by
    // native_q8_0_packed_kernel (bitwise the packed copy's outputs; see native_q8_0_inplace_eligible)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q8_INPLACE");
        const bool yes = v && v[0] == '1' && v[1] == '\0';
        if (yes) std::fprintf(stderr, "strata q8 inplace: eligible dense Q8_0 matrices packed in-place (+0 MiB VRAM)\n");
        return yes;
    }();
    return on;
}
int q8_inplace_min_out() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_Q8_INPLACE_MIN_OUT");
        const int n = e ? std::atoi(e) : 0;
        return n >= 1 ? n : 640;
    }();
    return v;
}

// ============================ STRATA_Q8_PACKED=1: the packed Q8_0 decode layout (opt-in) ============================
//
// A lossless load-time repack of a Q8_0 matrix: the SAME int8 values in a qs plane (row-major, n_in bytes per row)
// followed by the SAME fp16 scales in a d plane (row-major, n_in / 32 per row) - no requantization, same bytes.
// The GGUF's 34-byte blocks leave every int 2-byte aligned (load_int_b2 = two 16-bit loads); the planes give each
// thread one aligned 8-byte run, read with streaming (non-temporal) loads. Every thread owns exactly the bytes of
// the ncols = 1 / multi-column EXACT layout (block kbx = tid / 4 + 32 i, ints 2 (tid % 4) and +1), accumulates them
// in the same order with the same expression, and the cross-warp sum and XOR tree are the same: every output is
// BITWISE equal to native_small_mmvq_kernel / native_mmvq_multi_kernel<SmallTraits<Q80Block, 8>, NC, 4, 1>.
// Eligible: 1024 <= n_in <= 4096 and n_out >= 2048, run as 640 persistent workgroups (a grid-stride over rows, two
// partial buffers). Measured on gfx1151 (S26, 8 real UD-IQ4_XS layers per shape, paired, 1-5 columns): 2560 ->
// 6144/10240/12288 +10-12% per call (engine trace: -10.7% on those calls). 6144 -> 2560 (one workgroup per row)
// was +2-4% standalone but -3% in the engine, and rows < 2048 lose: neither is packed.
#define STRATA_Q8P_LOAD(p) __builtin_nontemporal_load(p)
typedef unsigned int q8p_u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned int q8p_u32x2 __attribute__((ext_vector_type(2)));


constexpr int Q8P_PERSIST_GRID = 640;
constexpr int Q8P_PERSIST_MAX_IN = 4096;



struct Q8Packed { const int8_t* qs; const half* d; int n_in, n_out; };
std::unordered_map<const void*, Q8Packed>& q8_packed_registry() {
    static std::unordered_map<const void*, Q8Packed> registry;
    return registry;
}

// gfx906 wave64 packed Q8_0 decode kernel.  The planes give every lane one aligned vector weight load per block
// (int2 for L=4, int4 for L=2) instead of the GGUF layout's two 16-bit loads per int, and R rows share the
// activation block in registers.  L=4 keeps the exact lane/block ownership and accumulation order of the GGUF
// wave kernel (bitwise equal); L=2 halves the loop trip count with a different reduction tree.
int q8p_wave_r() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_Q8P_R");
        const int n = e ? std::atoi(e) : 1;
        return n == 1 ? 1 : (n == 4 ? 4 : 2);
    }();
    return v;
}
int q8p_wave_lanes(int nb) {
    // lanes per 32-value block: L=4 covers 16 blocks per wave pass with all 64 lanes (a 512-value row is 16 blocks),
    // L=2 covers 32 (a 2048-value row is 64 blocks, two passes); L=2 loads int4 (16 B) per lane per block, L=4 int2;
    // L=1 covers 64 blocks (2048 values) in one pass, 32 B per lane per block.  L=1 halves the loop trip count of the
    // 4096-value rows and doubles the independent loads per lane per iteration.
    static const int v = [] {
        const char* e = std::getenv("STRATA_Q8P_LANES");
        const int n = e ? std::atoi(e) : 0;
        return n == 4 ? 4 : (n == 1 ? 1 : (n == 2 ? 2 : 0));
    }();
    if (v != 0) return v;
    return nb <= 16 ? 4 : 2;
}
// The explicit group loop + runtime row_stride/grid_blocks parameters are load-bearing on gfx906: written as a
// straight-line kernel (single block group, stride folded from n_in) LLVM sinks the per-row bound checks into the
// k-loop as exec-mask conditional blocks with a branch back edge (45.8us for a 2048-row matrix, 97 GB/s); the
// parameterised loop form generates a single fall-through loop body with batched vector loads (10.1us, 439 GB/s,
// same arithmetic and iteration order).  Keep this shape.
// STRATA_Q8P_SMEM=1 (opt-in): stage the pass's activation blocks in shared memory once per block, so the
// four warps of the block read them from LDS instead of each loading them from global/L1.  Same lane/block
// ownership, accumulation order and reduction: bitwise equal to native_q8_0_packed_wave_kernel.  Used only
// where the measurement shows a win (NCOLS == 1 and the small n_in=512/n_out=512 matrices at low NCOLS
// stay on the original kernel).




int q8p_smem_on() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_Q8P_SMEM");
        return e != nullptr && std::atoi(e) != 0 ? 1 : 0;
    }();
    return v;
}
bool q8p_stream_on() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_Q8P_STREAM");
        return e != nullptr && std::atoi(e) != 0 ? 1 : 0;
    }();
    return v != 0;
}
bool q8p_smem_nc1_on() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_Q8P_SMEM1");
        return e != nullptr && std::atoi(e) != 0 ? 1 : 0;
    }();
    return v != 0;
}
int q8p_grid_cap() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_Q8P_GRID");
        const int n = e ? std::atoi(e) : 0;
        return n > 0 ? n : 0;
    }();
    return v;
}
template<int NCOLS, int R, int L>
void q8p_wave_launch_rl(const Q8Packed& w, const Q81Block* x, float* y, strata::rt::Stream s) {
    const bool smem = L >= 2 && ((q8p_smem_on() && NCOLS > 1 &&
                      (w.n_in <= 512 ? NCOLS >= 5 : (w.n_out <= 512 ? NCOLS >= 4 : true))) ||
                      (NCOLS == 1 && q8p_smem_nc1_on()));
    const int total_groups = (w.n_out + 4 * R - 1) / (4 * R);
    const int cap = q8p_grid_cap();
    const int grid_blocks = (cap > 0 && cap < total_groups) ? cap : total_groups;
    if (smem)
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_q8_0_packed_wave_smem_kernel_v0<NCOLS, R, L>), ::strata::rt::to_dim3((unsigned(grid_blocks))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), w.qs, w.d, x, y, w.n_in, w.n_out, w.n_in, grid_blocks);
    else if (q8p_stream_on())
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_q8_0_packed_wave_kernel_v0<NCOLS, R, L, true>), ::strata::rt::to_dim3((unsigned(grid_blocks))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), w.qs, w.d, x, y, w.n_in, w.n_out, w.n_in, grid_blocks);
    else
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_q8_0_packed_wave_kernel_v0<NCOLS, R, L>), ::strata::rt::to_dim3((unsigned(grid_blocks))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), w.qs, w.d, x, y, w.n_in, w.n_out, w.n_in, grid_blocks);
}
template<int NCOLS>
void q8p_wave_launch(const Q8Packed& w, const Q81Block* x, float* y, strata::rt::Stream s) {
    const int lanes = q8p_wave_lanes(w.n_in / 32);
    if (lanes == 2) {
        if (q8p_wave_r() == 1) q8p_wave_launch_rl<NCOLS, 1, 2>(w, x, y, s);
        else if (q8p_wave_r() == 4) q8p_wave_launch_rl<NCOLS, 4, 2>(w, x, y, s);
        else q8p_wave_launch_rl<NCOLS, 2, 2>(w, x, y, s);
    } else if (lanes == 4) {
        if (q8p_wave_r() == 1) q8p_wave_launch_rl<NCOLS, 1, 4>(w, x, y, s);
        else if (q8p_wave_r() == 4) q8p_wave_launch_rl<NCOLS, 4, 4>(w, x, y, s);
        else q8p_wave_launch_rl<NCOLS, 2, 4>(w, x, y, s);
    } else {
        if (q8p_wave_r() == 1) q8p_wave_launch_rl<NCOLS, 1, 1>(w, x, y, s);
        else if (q8p_wave_r() == 4) q8p_wave_launch_rl<NCOLS, 4, 1>(w, x, y, s);
        else q8p_wave_launch_rl<NCOLS, 2, 1>(w, x, y, s);
    }
}
#define STRATA_Q8P_CASE(NC) \
    case NC: q8p_wave_launch<NC>(found->second, x, y, s); break;

template<int NCOLS>
void q8_packed_launch(const Q8Packed& w, const Q81Block* x, float* y, strata::rt::Stream s) {
    const bool persist = w.n_in <= Q8P_PERSIST_MAX_IN;
    const int grid = persist ? (std::min)(w.n_out, Q8P_PERSIST_GRID) : w.n_out;
    if (s26_tsum_on())
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_q8_0_packed_kernel"), ::strata::rt::to_dim3((unsigned(grid))), ::strata::rt::to_dim3((strata::rt::Dim3(WARP, WARPS))), (size_t)(0), (::strata::rt::Stream)(s), w.qs, w.d, x, y, w.n_in, w.n_out,
                                                                                          persist ? grid : w.n_out);
    else
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_q8_0_packed_kernel"), ::strata::rt::to_dim3((unsigned(grid))), ::strata::rt::to_dim3((strata::rt::Dim3(WARP, WARPS))), (size_t)(0), (::strata::rt::Stream)(s), w.qs, w.d, x, y, w.n_in, w.n_out,
                                                                                    persist ? grid : w.n_out);
}

bool q8_packed_shape(int n_in, int n_out) {   // the shapes native_q8_0_packed_kernel was measured on
    return n_in > 0 && n_in % 32 == 0 && n_in / 32 >= 2 * WARPS * WARP / 8 && n_in <= Q8P_PERSIST_MAX_IN &&
           n_out >= 2048;
}

bool q8_packed_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q8_packed_registry();
    if (!registry.empty()) {
        const auto found = registry.find(weights);
        if (found == registry.end() || found->second.n_in != n_in || found->second.n_out != n_out) return false;
        validate_shape(n_in, ncols, 32);
        validate_pointer(x_q8_1);
        validate_pointer(y);
        validate_stream(stream);
        const auto* x = static_cast<const Q81Block*>(x_q8_1);
        const auto s = static_cast<strata::rt::Stream>(stream);
        switch (ncols) {
            STRATA_Q8P_CASE(1) STRATA_Q8P_CASE(2) STRATA_Q8P_CASE(3) STRATA_Q8P_CASE(4)
            STRATA_Q8P_CASE(5) STRATA_Q8P_CASE(6) STRATA_Q8P_CASE(7) STRATA_Q8P_CASE(8)
            default: throw std::invalid_argument("native MMVQ requires 1 <= ncols <= MAX_NCOLS");
        }
        launch_check();
        return true;
    }
    if (registry.empty()) return false;
    const auto found = registry.find(weights);
    if (found == registry.end()) return false;
    // STRATA_Q8_INPLACE=1 on HIP: the planes replaced the GGUF blocks, so the GGUF-layout kernels cannot read this matrix -
    // the packed kernel runs it whatever the column count (with the exact multi-column layout, the default, that is what a
    // packed copy runs too: the same bits)
    const bool in_place = static_cast<const void*>(found->second.qs) == weights;
    if (found->second.n_in != n_in || found->second.n_out != n_out) {
        if (!in_place) return false;
        std::fprintf(stderr, "strata q8 inplace: in-place tensor (%d x %d) read as %d x %d\n", found->second.n_out,
                     found->second.n_in, n_out, n_in);
        std::abort();
    }
    if (ncols > 1 && !g_multi_exact && !in_place) return false;   // packed = the EXACT layout only
    validate_shape(n_in, ncols, 32);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<strata::rt::Stream>(stream);
    switch (ncols) {
        case 1: q8_packed_launch<1>(found->second, x, y, s); break;
        case 2: q8_packed_launch<2>(found->second, x, y, s); break;
        case 3: q8_packed_launch<3>(found->second, x, y, s); break;
        case 4: q8_packed_launch<4>(found->second, x, y, s); break;
        case 5: q8_packed_launch<5>(found->second, x, y, s); break;
        case 6: q8_packed_launch<6>(found->second, x, y, s); break;
        case 7: q8_packed_launch<7>(found->second, x, y, s); break;
        case 8: q8_packed_launch<8>(found->second, x, y, s); break;
        default: throw std::invalid_argument("native MMVQ requires 1 <= ncols <= MAX_NCOLS");
    }
    launch_check();
    return true;
}



// ============================ STRATA_Q6_PACKED=1: the packed Q6_K head layout (opt-in) ============================
//
// The output heads (the main head, 248320 rows, and the MTP draft head's row subset) are Q6_K matrices of 2560-wide
// rows: 10 blocks of 210 bytes each, so every int load is 2-byte aligned and a row is 2100 bytes. The packed copy
// holds the SAME bytes as four planes - ql (128 B per block), qh (64 B), scales (16 B), d (2 B) - so a thread's
// two words are aligned dword loads (non-temporal). Thread ownership (block tid / 32 + 4 i, word tid % 32), the
// q6_q8_dot_impl expression, the per-thread order and the reduction are those of native_q6_k_mmvq_kernel<false> /
// native_mmvq_multi_kernel<Q6KTraits, NC, 4, 1>: every output is bitwise equal. Persistent workgroups.
int g_q6p_grid_override = 0;   // the self-test's grid sweep (STRATA_Q6P_SELFTEST=2)
int q6p_grid() {
    if (g_q6p_grid_override > 0) return g_q6p_grid_override;
    static const int grid = [] {
        const char* v = std::getenv("STRATA_Q6P_GRID");
        const int g = v ? std::atoi(v) : 0;
        return g > 0 ? g : 640;
    }();
    return grid;
}



bool g_q6_bypass = false;   // the load-time self-test times the GGUF-layout kernels with the copy registered

// the packed planes of one Q6_K matrix (base != nullptr: owned by native_q6_k_pack, freed by native_q6_k_unpack;
// base == nullptr: caller-owned via native_q6_k_packed_register, only erased by native_q6_k_packed_unregister)
struct Q6Packed { void* base; const int* ql; const int* qh; const int8_t* sc; const half* d; int n_in, n_out; };
std::unordered_map<const void*, Q6Packed>& q6_packed_registry() {
    static std::unordered_map<const void*, Q6Packed> registry;
    return registry;
}



template<int NCOLS>
void q6_packed_launch(const Q6Packed& w, const Q81Block* x, float* y, strata::rt::Stream s) {
    const int grid = (std::min)(w.n_out, q6p_grid());
    if (s26_tsum_on())
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_q6_k_packed_kernel"), ::strata::rt::to_dim3((unsigned(grid))), ::strata::rt::to_dim3((strata::rt::Dim3(WARP, WARPS))), (size_t)(0), (::strata::rt::Stream)(s), w.ql, w.qh, w.sc, w.d, x, y, w.n_in,
                                                                                          w.n_out, grid);
    else
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_q6_k_packed_kernel"), ::strata::rt::to_dim3((unsigned(grid))), ::strata::rt::to_dim3((strata::rt::Dim3(WARP, WARPS))), (size_t)(0), (::strata::rt::Stream)(s), w.ql, w.qh, w.sc, w.d, x, y, w.n_in,
                                                                                    w.n_out, grid);
}

bool q6_packed_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q6_packed_registry();
    if (registry.empty() || g_q6_bypass || (ncols > 1 && !g_multi_exact)) return false;
    const auto found = registry.find(weights);
    if (found == registry.end() || found->second.n_in != n_in || found->second.n_out != n_out) return false;
    const int q6_max_cols = MAX_NCOLS;
    validate_shape(n_in, ncols, 256, q6_max_cols);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<strata::rt::Stream>(stream);
    switch (ncols) {
        case 1: q6_packed_launch<1>(found->second, x, y, s); break;
        case 2: q6_packed_launch<2>(found->second, x, y, s); break;
        case 3: q6_packed_launch<3>(found->second, x, y, s); break;
        case 4: q6_packed_launch<4>(found->second, x, y, s); break;
        case 5: q6_packed_launch<5>(found->second, x, y, s); break;
        case 6: q6_packed_launch<6>(found->second, x, y, s); break;
        case 7: q6_packed_launch<7>(found->second, x, y, s); break;
        case 8: q6_packed_launch<8>(found->second, x, y, s); break;
        default: throw std::invalid_argument("native MMVQ requires 1 <= ncols <= MAX_NCOLS");
    }
    launch_check();
    return true;
}

} // namespace

bool native_q8_0_packed_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_Q8_PACKED");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    if (!(enabled || q8_sm60_on())) return false;
    // packed Q8_0 内核按 wave64 几何实现；warp32 设备（如 CUDA）回退到 GGUF 布局的 raw wave 内核，避免静默错算。
    int dev = 0;
    strata::rt::DeviceProps props{};
    if (strata::rt::get_device(&dev) != strata::rt::Ok ||
        strata::rt::get_device_properties(&props, dev) != strata::rt::Ok) {
        (void) strata::rt::last_error();
        return false;
    }
    return props.warp_size >= 64;
}

bool native_q8_0_packed_eligible(int n_in, int n_out) {
    if (q8_sm60_on()) return n_in >= 128 && n_in % 32 == 0 && n_out > 0;   // the Pascal kernel takes any of them
    if (q8_inplace_on() && native_q8_0_inplace_eligible(n_in, n_out)) return true;
    // the gfx906 wave kernel takes every Q8_0 matrix of the dense arena, including the small shared-expert
    // projections (n_ff = 512) that the former shape test excluded
    return n_in > 0 && n_in % 32 == 0 && n_out > 0;
    return q8_packed_shape(n_in, n_out);
}

bool native_q8_0_inplace_enabled() {
    return q8_inplace_on();
}

bool native_q8_0_inplace_eligible(int n_in, int n_out) {
    // HIP has no q8sm60 kernel: in place takes exactly the shapes STRATA_Q8_PACKED=1 copies, which
    // native_q8_0_packed_kernel runs for every column count
    return q8_packed_shape(n_in, n_out);
}

bool native_q8_0_is_inplace(const void* weights) {
    const auto& reg = q8_packed_registry();
    if (reg.empty() || !weights) return false;
    const auto it = reg.find(weights);
    return it != reg.end() && static_cast<const void*>(it->second.qs) == weights;
}

bool native_q8_0_packed_lookup(const void* gguf_weights, const int8_t** qs, const void** d_half,
                               int* n_in, int* n_out) {
    auto& reg = q8_packed_registry();
    if (reg.empty() || !gguf_weights) return false;
    const auto it = reg.find(gguf_weights);
    if (it == reg.end()) return false;
    if (qs) *qs = it->second.qs;
    if (d_half) *d_half = it->second.d;
    if (n_in) *n_in = it->second.n_in;
    if (n_out) *n_out = it->second.n_out;
    return true;
}

namespace {
// packed copies made here (the head), freed by release; null: packed in place (release only unregisters it)
std::unordered_map<const void*, void*>& q8_sm60_owned() {
    static std::unordered_map<const void*, void*> owned;
    return owned;
}
bool q8_sm60_pack_impl(const void* weights, int n_in, int n_out, const char* what, bool quiet);
} // namespace

bool native_q8_0_sm60_pack(const void* weights, int n_in, int n_out, const char* what) {
    return q8_sm60_pack_impl(weights, n_in, n_out, what, false);
}
bool native_q8_0_sm60_pack_quiet(const void* weights, int n_in, int n_out, const char* what) {
    return q8_sm60_pack_impl(weights, n_in, n_out, what, true);
}

namespace {
// GGUF Q8_0 blocks (34 bytes: half d, int8 qs[32]) -> the packed planes the packed Q8_0 kernels read (row-major
// qs plane, then the d plane): the SAME values, no requantization; every 16-bit load is aligned.  Built on every
// backend: the output head (any GGUF-layout Q8_0 matrix handed here) gets the packed kernel where STRATA_Q8_PACKED
// selects it (gfx906's wave kernel, the wave32 generic packed kernel, CUDA's native_q8_0_packed_kernel).

bool q8p_pack_register(const void* weights, int n_in, int n_out, const char* what, bool quiet, const char* tag) {
    if (q8_packed_registry().count(weights)) return true;
    const std::size_t count = std::size_t(n_in / 32) * std::size_t(n_out);
    const std::size_t bytes = count * 34;
    void* packed = nullptr;
    if (strata::rt::malloc(&packed, bytes) != strata::rt::Ok) {
        strata::rt::last_error();
        std::fprintf(stderr, "strata %s: no VRAM for the packed %s (%.0f MiB); it keeps the GGUF layout\n", tag, what,
                     double(bytes) / 1048576.0);
        return false;
    }
    auto* qs = static_cast<int8_t*>(packed);
    auto* d = reinterpret_cast<half*>(qs + std::size_t(n_in) * n_out);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_q8p_repack_kernel_v0), ::strata::rt::to_dim3((unsigned((count + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(nullptr), static_cast<const Q80Block*>(weights), qs, d, count);
    if (strata::rt::device_sync() != strata::rt::Ok) {
        strata::rt::last_error();
        strata::rt::free(packed);
        std::fprintf(stderr, "strata %s: packing the %s failed; it keeps the GGUF layout\n", tag, what);
        return false;
    }
    q8_packed_registry()[weights] = Q8Packed{qs, d, n_in, n_out};
    q8_sm60_owned()[weights] = packed;
    if (!quiet)
        std::fprintf(stderr, "strata %s: packed %s (%d x %d, %.0f MiB more VRAM)\n", tag, what, n_out, n_in,
                     double(bytes) / 1048576.0);
    return true;
}
bool q8_sm60_pack_impl(const void* weights, int n_in, int n_out, const char* what, bool quiet) {
    // HIP (gfx906's wave kernel and the generic packed kernel of the wave32 builds): the output head (any
    // GGUF-layout Q8_0 matrix handed here) gets a packed copy exactly like the dense arena's matrices; the GGUF
    // copy stays for every other reader.
    if (native_q8_0_packed_enabled() && weights && native_q8_0_packed_eligible(n_in, n_out))
        return q8p_pack_register(weights, n_in, n_out, what, quiet, "q8 packed");
    (void) weights; (void) n_in; (void) n_out; (void) what; (void) quiet;
    return false;
}
} // namespace

void native_q8_0_sm60_release(const void* weights) {
    auto& owned = q8_sm60_owned();
    const auto it = owned.find(weights);
    if (it == owned.end()) return;
    q8_packed_registry().erase(weights);
    if (it->second) strata::rt::free(it->second);
    owned.erase(it);
}

void native_q8_0_pack_host(const void* gguf_blocks, void* out, int n_in, int n_out) {
    const auto* blocks = static_cast<const Q80Block*>(gguf_blocks);
    auto* qs = static_cast<int8_t*>(out);
    auto* d = reinterpret_cast<half*>(qs + std::size_t(n_in) * n_out);
    const std::size_t count = std::size_t(n_in / 32) * n_out;
    for (std::size_t b = 0; b < count; ++b) {
        std::memcpy(qs + b * 32, blocks[b].qs, 32);
        std::memcpy(d + b, &blocks[b].d, sizeof(half));
    }
}

void native_q8_0_packed_register(const void* gguf_weights, const void* packed, int n_in, int n_out) {
    validate_pointer(gguf_weights);
    validate_pointer(packed);
    if (!native_q8_0_packed_eligible(n_in, n_out)) throw std::invalid_argument("Q8_0 packed: ineligible shape");
    const auto* qs = static_cast<const int8_t*>(packed);
    q8_packed_registry()[gguf_weights] =
        Q8Packed{qs, reinterpret_cast<const half*>(qs + std::size_t(n_in) * n_out), n_in, n_out};
}

void native_q8_0_packed_unregister(const void* gguf_weights) { q8_packed_registry().erase(gguf_weights); }

bool native_q8_0_sm60_pack_in_place(void* weights, int n_in, int n_out, const char* what) {
    (void) weights; (void) n_in; (void) n_out; (void) what;
    return false;
}

bool native_q6_k_packed_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_Q6_PACKED");
        if (v != nullptr && v[0] != '\0') return v[0] == '1' && v[1] == '\0';
        return false;
    }();
    return enabled;
}

std::size_t native_q6_k_packed_bytes(int n_in, int n_out) {
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + nb * 64 + 255) & ~std::size_t(255);
    const std::size_t o_d = (o_sc + nb * 16 + 255) & ~std::size_t(255);
    return o_d + nb * 2;
}

void native_q6_k_pack_host(const void* gguf_blocks, void* out, int n_in, int n_out) {
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + nb * 64 + 255) & ~std::size_t(255);
    const std::size_t o_d = (o_sc + nb * 16 + 255) & ~std::size_t(255);
    const auto* src = static_cast<const Q6KBlock*>(gguf_blocks);
    auto* dst = static_cast<uint8_t*>(out);
    std::memset(dst + nb * 128, 0, o_qh - nb * 128);
    std::memset(dst + o_qh + nb * 64, 0, o_sc - (o_qh + nb * 64));
    std::memset(dst + o_sc + nb * 16, 0, o_d - (o_sc + nb * 16));
    for (std::size_t b = 0; b < nb; ++b) {
        std::memcpy(dst + b * 128, src[b].ql, 128);
        std::memcpy(dst + o_qh + b * 64, src[b].qh, 64);
        std::memcpy(dst + o_sc + b * 16, src[b].scales, 16);
        std::memcpy(dst + o_d + b * 2, &src[b].d, 2);
    }
}

void native_q6_k_packed_register(const void* gguf_weights, const void* packed, int n_in, int n_out) {
    if (!gguf_weights || !packed || n_in <= 0 || n_in % 256 != 0 || n_out <= 0) return;
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + nb * 64 + 255) & ~std::size_t(255);
    const std::size_t o_d = (o_sc + nb * 16 + 255) & ~std::size_t(255);
    const auto* base = static_cast<const uint8_t*>(packed);
    q6_packed_registry()[gguf_weights] = Q6Packed{nullptr, reinterpret_cast<const int*>(base),
                                                  reinterpret_cast<const int*>(base + o_qh),
                                                  reinterpret_cast<const int8_t*>(base + o_sc),
                                                  reinterpret_cast<const half*>(base + o_d), n_in, n_out};
}

void native_q6_k_packed_unregister(const void* gguf_weights) {
    auto& registry = q6_packed_registry();
    const auto found = registry.find(gguf_weights);
    if (found == registry.end()) return;
    if (found->second.base != nullptr) strata::rt::free(found->second.base);
    registry.erase(found);
}

bool native_q6_k_pack(const void* weights, int n_in, int n_out, const char* what) {
    if (!weights || n_in <= 0 || n_in % 256 || n_in / 256 < WARPS * WARP / 32 || n_out < 2048) return false;
    if (q6_packed_registry().count(weights)) return true;
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    const std::size_t bytes = nb * sizeof(Q6KBlock);
    std::vector<Q6KBlock> host(nb);
    if (strata::rt::memcpy(host.data(), weights, bytes, strata::rt::CopyDeviceToHost) != strata::rt::Ok) { strata::rt::last_error(); return false; }
    // planes: ql | qh | scales | d, each 256-byte aligned
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + nb * 64 + 255) & ~std::size_t(255);
    const std::size_t o_d = (o_sc + nb * 16 + 255) & ~std::size_t(255);
    const std::size_t total = o_d + nb * 2;
    std::vector<uint8_t> packed(total, 0);
    for (std::size_t b = 0; b < nb; ++b) {
        std::memcpy(packed.data() + b * 128, host[b].ql, 128);
        std::memcpy(packed.data() + o_qh + b * 64, host[b].qh, 64);
        std::memcpy(packed.data() + o_sc + b * 16, host[b].scales, 16);
        std::memcpy(packed.data() + o_d + b * 2, &host[b].d, 2);
    }
    void* dev = nullptr;
    if (strata::rt::malloc(&dev, total) != strata::rt::Ok) { strata::rt::last_error(); return false; }
    if (strata::rt::memcpy(dev, packed.data(), total, strata::rt::CopyHostToDevice) != strata::rt::Ok) {
        strata::rt::free(dev); strata::rt::last_error(); return false;
    }
    auto* base = static_cast<uint8_t*>(dev);
    q6_packed_registry()[weights] = Q6Packed{dev, reinterpret_cast<const int*>(base),
                                             reinterpret_cast<const int*>(base + o_qh),
                                             reinterpret_cast<const int8_t*>(base + o_sc),
                                             reinterpret_cast<const half*>(base + o_d), n_in, n_out};
    std::fprintf(stderr, "strata: STRATA_Q6_PACKED=1 packed the %s (%d x %d, +%.1f MiB)\n", what, n_out, n_in,
                 total / 1048576.0);
    // STRATA_Q6P_SELFTEST=1: bitwise check against the GGUF-layout kernels (1..4 columns) and paired timings
    if (const char* v = std::getenv("STRATA_Q6P_SELFTEST"); v && (v[0] == '1' || v[0] == '2')) {
        strata::rt::Stream s = nullptr;
        strata::rt::stream_create(&s, strata::rt::StreamNonBlocking);
        const int nq = n_in / Q8K;
        std::vector<Q81Block> hx(std::size_t(4) * nq);
        uint32_t r = 12345u;
        for (auto& blk : hx) {
            for (auto& q : blk.qs) { r = r * 1664525u + 1013904223u; q = int8_t(int((r >> 24) & 255u) - 128); }
            r = r * 1664525u + 1013904223u;
            blk.ds = __floats2half2_rn(0.001f + float(r >> 8) * 1e-9f, 0.0f);
        }
        void *dx = nullptr, *ya = nullptr, *yb = nullptr;
        strata::rt::malloc(&dx, hx.size() * sizeof(Q81Block));
        strata::rt::malloc(&ya, std::size_t(4) * n_out * 4);
        strata::rt::malloc(&yb, std::size_t(4) * n_out * 4);
        strata::rt::memcpy(dx, hx.data(), hx.size() * sizeof(Q81Block), strata::rt::CopyHostToDevice);
        std::vector<float> a(std::size_t(4) * n_out), c(std::size_t(4) * n_out);
        bool same = true;
        for (int nc = 1; nc <= 4; ++nc) {
            g_q6_bypass = true;
            native_q6_k_mmvq(weights, dx, (float*) ya, n_in, n_out, nc, s);
            g_q6_bypass = false;
            native_q6_k_mmvq(weights, dx, (float*) yb, n_in, n_out, nc, s);
            strata::rt::stream_sync(s);
            strata::rt::memcpy(a.data(), ya, std::size_t(nc) * n_out * 4, strata::rt::CopyDeviceToHost);
            strata::rt::memcpy(c.data(), yb, std::size_t(nc) * n_out * 4, strata::rt::CopyDeviceToHost);
            same = same && std::memcmp(a.data(), c.data(), std::size_t(nc) * n_out * 4) == 0;
        }
        strata::rt::Event e0, e1;
        strata::rt::event_create(&e0); strata::rt::event_create(&e1);
        for (int nc : {1, 2, 4}) {
            std::vector<float> tb, tc;
            for (int k = 0; k < 11; ++k) {
                for (int pass = 0; pass < 2; ++pass) {
                    const bool cand = (pass == 0) == (k % 2 == 1);
                    g_q6_bypass = !cand;
                    strata::rt::event_record(e0, s);
                    for (int it = 0; it < 5; ++it) native_q6_k_mmvq(weights, dx, (float*) (cand ? yb : ya), n_in, n_out, nc, s);
                    strata::rt::event_record(e1, s);
                    strata::rt::event_sync(e1);
                    float ms = 0; strata::rt::event_elapsed_time(&ms, e0, e1);
                    (cand ? tc : tb).push_back(ms * 1000.0f / 5);
                }
            }
            g_q6_bypass = false;
            std::sort(tb.begin(), tb.end()); std::sort(tc.begin(), tc.end());
            std::fprintf(stderr, "strata: Q6_K packed self-test %s ncols %d: GGUF %.1f us (%.1f-%.1f), packed %.1f us "
                         "(%.1f-%.1f), 11 paired samples\n", what, nc, tb[5], tb[0], tb[10], tc[5], tc[0], tc[10]);
        }
        std::fprintf(stderr, "strata: Q6_K packed self-test %s: outputs %s (1-4 columns)\n", what,
                     same ? "BITWISE EQUAL" : "DIFFER");
        if (v[0] == '2') {   // grid sweep of the packed kernel
            for (int grid : {160, 320, 640, 1280, 2560, 5120, 20480}) {
                g_q6p_grid_override = grid;
                for (int nc : {1, 2, 4}) {
                    std::vector<float> tc;
                    for (int k = 0; k < 7; ++k) {
                        strata::rt::event_record(e0, s);
                        for (int it = 0; it < 5; ++it) native_q6_k_mmvq(weights, dx, (float*) yb, n_in, n_out, nc, s);
                        strata::rt::event_record(e1, s);
                        strata::rt::event_sync(e1);
                        float ms = 0; strata::rt::event_elapsed_time(&ms, e0, e1);
                        tc.push_back(ms * 1000.0f / 5);
                    }
                    std::sort(tc.begin(), tc.end());
                    std::fprintf(stderr, "strata: Q6_K packed grid sweep %s grid %d ncols %d: %.1f us (%.1f-%.1f)\n",
                                 what, grid, nc, tc[3], tc[0], tc[6]);
                }
            }
            g_q6p_grid_override = 0;
        }
        strata::rt::event_destroy(e0); strata::rt::event_destroy(e1);
        strata::rt::free(dx); strata::rt::free(ya); strata::rt::free(yb);
        strata::rt::stream_destroy(s);
        if (!same) { native_q6_k_unpack(weights); return false; }
    }
    return true;
}

void native_q6_k_unpack(const void* weights) {
    auto& registry = q6_packed_registry();
    const auto found = registry.find(weights);
    if (found == registry.end()) return;
    if (found->second.base != nullptr) strata::rt::free(found->second.base);
    registry.erase(found);
}

bool native_q45_k_packed_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_Q45_PACKED");
        if (v != nullptr && v[0] != '\0') return v[0] == '1' && v[1] == '\0';
        return false;
    }();
    return enabled;
}

std::size_t native_q45_k_packed_bytes(int ggml_type, int n_in, int n_out) {
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    if (ggml_type == 23) {
        const std::size_t o_meta = (nb * 128 + 255) & ~std::size_t(255);
        return o_meta + nb * 8;
    }
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + (ggml_type == 13 ? nb * 32 : 0) + 255) & ~std::size_t(255);
    const std::size_t o_dm = (o_sc + nb * 12 + 255) & ~std::size_t(255);
    return o_dm + nb * 4;
}

void native_q45_k_pack_host(int ggml_type, const void* gguf_blocks, void* out, int n_in, int n_out) {
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    auto* dst = static_cast<uint8_t*>(out);
    if (ggml_type == 23) {
        const std::size_t o_meta = (nb * 128 + 255) & ~std::size_t(255);
        std::memset(dst, 0, o_meta + nb * 8);
        auto* qs_out = reinterpret_cast<uint4*>(dst);
        auto* meta_out = reinterpret_cast<uint2*>(dst + o_meta);
        const auto* src = static_cast<const IQ4XSBlock*>(gguf_blocks);
        for (std::size_t b = 0; b < nb; ++b) {
            std::memcpy(qs_out + b * 8, src[b].qs, 128);
            std::memcpy(meta_out + b, &src[b], 8);   // {half d, uint16_t scales_h, uint8_t scales_l[4]}
        }
        return;
    }
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + (ggml_type == 13 ? nb * 32 : 0) + 255) & ~std::size_t(255);
    const std::size_t o_dm = (o_sc + nb * 12 + 255) & ~std::size_t(255);
    std::memset(dst, 0, o_dm + nb * 4);
    auto* qs_out = reinterpret_cast<uint2*>(dst);
    auto* qh_out = reinterpret_cast<uint32_t*>(dst + o_qh);
    auto* sc_out = reinterpret_cast<uint32_t*>(dst + o_sc);
    auto* dm_out = reinterpret_cast<uint32_t*>(dst + o_dm);
    if (ggml_type == 13) {
        const auto* src = static_cast<const Q5KBlock*>(gguf_blocks);
        for (std::size_t b = 0; b < nb; ++b) {
            const auto* ql = reinterpret_cast<const uint32_t*>(src[b].qs);
            for (int l16 = 0; l16 < 16; ++l16) {
                const int bq8_off = 2 * (l16 >> 2), qp = l16 & 3;
                qs_out[b * 16 + l16] = make_uint2(ql[4 * bq8_off + qp], ql[4 * bq8_off + qp + 4]);
            }
            std::memcpy(qh_out + b * 8, src[b].qh, 32);
            std::memcpy(sc_out + b * 3, src[b].scales, 12);
            std::memcpy(dm_out + b, &src[b].dm, 4);
        }
    } else if (ggml_type == 12) {
        const auto* src = static_cast<const Q4KBlock*>(gguf_blocks);
        for (std::size_t b = 0; b < nb; ++b) {
            const auto* ql = reinterpret_cast<const uint32_t*>(src[b].qs);
            for (int l16 = 0; l16 < 16; ++l16) {
                const int bq8_off = 2 * (l16 >> 2), qp = l16 & 3;
                qs_out[b * 16 + l16] = make_uint2(ql[4 * bq8_off + qp], ql[4 * bq8_off + qp + 4]);
            }
            std::memcpy(sc_out + b * 3, src[b].scales, 12);
            std::memcpy(dm_out + b, &src[b].dm, 4);
        }
    }
}

void native_q45_k_packed_register(int ggml_type, const void* gguf_weights, const void* packed, int n_in, int n_out) {
    (void) ggml_type; (void) gguf_weights; (void) packed; (void) n_in; (void) n_out;
}

void native_q45_k_packed_unregister(const void* gguf_weights) {
    (void) gguf_weights;
}

void native_mmvq_set_multi_exact(bool exact) { g_multi_exact = exact; }
bool native_mmvq_multi_exact() { return g_multi_exact; }
void native_mmvq_set_b6_rows(int mode) { g_b6_rows = mode; }
int native_mmvq_b6_rows() { return b6_rows_mode(); }

std::size_t native_q8_1_bytes(int n_in, int ncols) {
    validate_shape(n_in, ncols, Q8K, STRATA_VERIFY_MAX_T);
    return std::size_t(ncols) * std::size_t(n_in / Q8K) * sizeof(Q81Block);
}


void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols, Q8K, STRATA_VERIFY_MAX_T);
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    // Columns are contiguous and n_in is a multiple of 32, so ncols columns quantize as one vector of
    // ncols * n_in elements: every 32-element block stays inside one column.
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_quantize_q8_1_kernel_v0), strata::rt::Dim3(blocks), strata::rt::Dim3(QUANT_THREADS), 0, static_cast<strata::rt::Stream>(stream), x,
               static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1,
                                 int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols, Q8K, STRATA_VERIFY_MAX_T);
    validate_pointer(gate);
    validate_pointer(up);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_swiglu_quantize_q8_1_kernel_v0), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((QUANT_THREADS)), (size_t)(0), (::strata::rt::Stream)(static_cast<strata::rt::Stream>(stream)), gate, up, static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (rdna_kq_mmvq(13, weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    STRATA_WAVE_MMVQ_DYN(13)
    if (ncols > 1) {
        launch_multi<Q5KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q5KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<strata::rt::Stream>(stream);
    const strata::rt::Dim3 threads(WARP, WARPS);
    if (n_in / QK < VDR * WARPS * WARP / QI) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_q5_k_mmvq_kernel"), ::strata::rt::to_dim3((grid_pad(blocks, WARP * WARPS))), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_q5_k_mmvq_kernel"), ::strata::rt::to_dim3((grid_pad(unsigned(n_out), WARP * WARPS))), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    // Validate all outputs before enqueueing the first operation.
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q5_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

namespace {
// Turing: Q2_0 one to four columns with one warp per RPW rows.  The exact layout gives each row four warps, a chunk of
// a 64-weight block per thread and a cross-warp reduction; at the engine's 2560 inputs (40 blocks a row) 48 of the 128
// threads have no chunk and the reduction is most of the time (QSA attn_q 2560x12288 at 3 columns: 80 us, 110 GB/s on
// an RTX 2080 Ti).  Here lane l runs the chunks of the exact kernel's threads l, 32+l, 64+l and 96+l in their loop
// order, adds the four sums as warp 0 adds the other warps' partials, then the same warp_sum: every output is bit for
// bit native_q2_0_mmvq_kernel's (one column) and launch_multi's exact layout (two to four).  80 -> 31 us at three
// columns, 37 -> 25 us at one.  STRATA_Q2_WARP=0 keeps the old kernels; =1 takes this one on any CUDA card.
constexpr int kQ20WarpRows = 4;

bool q2_0_warp_rows_on() {
    static int on[16] = {};   // by device ordinal: 0 unknown, 1 yes, -1 no
    static const int env = [] { const char* v = std::getenv("STRATA_Q2_WARP"); return v ? (v[0] == '0' ? 0 : 1) : -1; }();
    if (env >= 0) return env == 1;
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok || dev < 0 || dev >= 16) return false;
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = strata::rt::device_get_attribute(&maj, strata::rt::DeviceAttr::ComputeMajor, dev) == strata::rt::Ok &&
                        strata::rt::device_get_attribute(&mnr, strata::rt::DeviceAttr::ComputeMinor, dev) == strata::rt::Ok;
        if (!ok) strata::rt::last_error();
        on[dev] = ok && strata::sm75_default(maj, mnr) ? 1 : -1;   // Turing only, with STRATA_SM75_PERF=1
    }
    return on[dev] > 0;
}
}  // namespace

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ_DYN(42)
    if (ncols > 1) {
        launch_multi<Q20Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q20Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<strata::rt::Stream>(stream);
    const strata::rt::Dim3 threads(WARP, WARPS);
    if (n_in / 64 < WARPS * WARP / 2) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_q2_0_mmvq_kernel"), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_q2_0_mmvq_kernel"), ::strata::rt::to_dim3((unsigned(n_out))), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q2_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ_DYN(11)
    if (ncols > 1) {
        launch_multi<Q3KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q3KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<strata::rt::Stream>(stream);
    const strata::rt::Dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_q3_k_mmvq_kernel"), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_q3_k_mmvq_kernel"), ::strata::rt::to_dim3((unsigned(n_out))), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q3_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q3_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (rdna_kq_mmvq(23, weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    STRATA_WAVE_MMVQ_DYN(23)
    if (ncols > 1) {
        launch_multi<IQ4XSTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const IQ4XSBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<strata::rt::Stream>(stream);
    const strata::rt::Dim3 threads(WARP, WARPS);
    if (n_in / 256 < 4 * WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_iq4_xs_mmvq_kernel"), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_iq4_xs_mmvq_kernel"), ::strata::rt::to_dim3((unsigned(n_out))), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_iq4_xs_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_iq4_xs_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (rdna_kq_mmvq(12, weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    STRATA_WAVE_MMVQ_DYN(12)
    if (ncols > 1) {
        launch_multi<Q4KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q4KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<strata::rt::Stream>(stream);
    const strata::rt::Dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_q4_k_mmvq_kernel"), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_q4_k_mmvq_kernel"), ::strata::rt::to_dim3((unsigned(n_out))), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q4_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q4_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

// ---- begin inlined engine/src/kernels/cuda/q6k_tc_exact.cuh ----
// src/kernels/cuda/q6k_tc_exact.cuh - Clean-room MIT 0-ULP coalesced cp.async.cg + exact-4
// mma.m16n8k16 Q6_K wide MMVQ kernel (sm_80+, opt-in via STRATA_Q6K_TC_EXACT=1|2, ncols = 9..16).
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Included inside namespace strata::kernels in native_mmvq.cu (compiled with identical compiler
// flags as native_mmvq_multi_kernel) right before native_q6_k_mmvq, after Q6KBlock, Q81Block,
// i2f_small, kI2fMagic, MAX_NCOLS, g_multi_exact, launch_pdl, and launch_check are defined.
//
// Design & 0-ULP Proof (v3 zero-spill 2-CTA/SM architecture):
//   - Eliminates both bottlenecks of native_mmvq_multi_kernel<Q6KTraits, 16, 4, 1|2> on lm_head
//     (2048 -> 248320 Q6_K, 417 MB/win) and dense Q6_K projections:
//       (1) replaces uncoalesced scalar LDG.U16 weight reads on 210B stride with 16B-aligned
//           L1-bypassing cp.async.cg into double-buffered sw[2][16][240] (7.5 KiB, 0 bank conflicts)
//           with exact zero-OOB scalar boundary fixup for tensor head/tail edges, and
//       (2) replaces 16-col x_q8_1 L1/L2 reloading + dp4a/I2F compute with single-buffered
//           L2-resident sx[16][304] (4.75 KiB, 0 bank conflicts) + exact-4 tig-masked mma.m16n8k16_z.
//   - Zero-spill REG <= 64 design at full 2 CTAs/SM (1,024 threads/SM = 32 warps/SM):
//       * Persistent warp-fold accumulator sm.sum[8][4][16][16] (32 KiB SMEM, touched only 4x total
//         per CTA at is_last_it) eliminates 16 sum_w registers AND merges the 2-pass epilogue into
//         a single 0-bank-conflict reduction pass (saving 2 __syncthreads() + 16 stores/thread).
//       * Total static SMEM = 45,312 B (+1,024 B runtime = 46,336 B <= 48 KiB static limit;
//         2 CTAs/SM = 92,672 B <= 100 KiB with cudaFuncAttributePreferredSharedMemoryCarveout=100).
//       * Output-only zero-C mma.m16n8k16_z eliminates 32 MOV RZ insns/warp/superblock; direct
//         float/int8 scale loads eliminate half2/sc_pack overhead; 32-bit SMEM indexing and cold-path
//         st_row recomputation keep peak live GPRs ~52 <= 64 (STACK:0, LOCAL:0).
//   - 512 threads = KW=8 x TW=2 warps partition staging 1:1 with zero overlap and zero idle threads
//     (tid < 224 stages 16x14 weight uint4s; tid >= 224 stages 16x18 activation uint4s).
//   - Preserves bit-for-bit identical arithmetic to Q6KTraits + q6_q8_dot_sc + native_mmvq_multi_kernel:
//       * Warp kw in [0..7] maps directly to Q6KTraits lane = 4*kw + w4 (w4 in 0..3):
//         n = kw>>2, sub32 = (kw>>1)&1, half16 = kw&1, b0 = 4*n+sub32, b1 = b0+2.
//       * One ql + one qh SMEM read per thread decodes both b0 and b1 signed int8 weights via
//         exact 2-insn sub32_bytes ((x + 0x60606060) ^ 0x80808080).
//       * For each w4 in 0..3, tig-masked mma.sync.aligned.m16n8k16 computes the exact 4-element
//         int32 dp4a for b0 and b1 (|dp| <= 16384, |dp*sc| <= 2^21 < 2^22 -> i2f_small exact).
//       * Exact q6_q8_dot_sc order: s = 0.0f; s += d8_0 * f0; s += d8_1 * f1; tmp_w[w4] += d * s.
//       * Superblocks are visited in exact (w = 0..3, it = 0..nit-1) order (chunk = w + 4*it),
//         folded into sm.sum in exact w = 0,1,2,3 order, and reduced in exact XOR-butterfly tree
//         ((0+4)+(2+6)) + ((1+5)+(3+7)) then (c0+c2)+(c1+c3).
//   - Zero extra VRAM (+0 MiB), 1 kernel covering all ncols = 9..16, PDL stage-0 weight prefetch.
#pragma once

namespace {

[[maybe_unused]] static int q6k_tc_exact_mode() { return 0; }


[[maybe_unused]] static bool q6k_tc_exact_launch(const void*, const void*, float*, int, int, int, void*) {
    (void) q6k_tc_exact_mode();
    return false;
}


}  // namespace

// ---- end inlined engine/src/kernels/cuda/q6k_tc_exact.cuh ----


void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    if (q6_packed_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q6_PACKED=1 heads
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (q6k_tc_exact_launch(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q6K_TC_EXACT=1|2 (0-ULP)
    if (rdna_q6k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    STRATA_WAVE_MMVQ_DYN(14)
    if (ncols > 1) {
        launch_multi<Q6KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<strata::rt::Stream>(stream);
    const strata::rt::Dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_q6_k_mmvq_kernel"), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_q6_k_mmvq_kernel"), ::strata::rt::to_dim3((unsigned(n_out))), ::strata::rt::to_dim3((threads)), (size_t)(0), (::strata::rt::Stream)(s), w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q6_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q6_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ_DYN(2)
    small_mmvq<Q40Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q40Block, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ_DYN(6)
    small_mmvq<Q50Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q50Block, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

// ---- begin inlined engine/src/kernels/cuda/q8_tc_exact_v2.cuh ----
// src/kernels/cuda/q8_tc_exact_v2.cuh - Clean-room MIT 0-ULP Q8_0 INT8 Tensor Core
// v2 single & multi-matrix MMVQ kernel (sm_80+, opt-in via STRATA_Q8_TC_EXACT_V2=1|2|3,
// ncols = 5..16).
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Included inside namespace strata::kernels in native_mmvq.cu (compiled with identical
// --use_fast_math flags as native_mmvq_multi_kernel) after Q81Block, i2f_small,
// kI2fMagic, MAX_NCOLS, g_multi_exact, q8_packed_registry, launch_pdl, and launch_check.
//
// Key v2 upgrades over q8_tc_exact v1 (all strictly 0-ULP bit-identical to
// SmallTraits<Q80Block, 8> + native_mmvq_multi_kernel):
//   1. Paired K_CHUNK=512 (2 x 256-elem sub-chunks of the SAME warp-slice w) in
//      zero-bank-conflict sw[2][2][BM][272] + sx[2][2][TMAX][304]: halves __syncthreads()
//      barriers (4 stages for n_in=2048, 8 for n_in=4096) with 0 extra accum regs.
//   2. Even kw replaces 2x LDS.U16+SHL+OR with 4B-aligned LDS.32 + __funnelshift_r;
//      odd kw uses direct 4B-aligned LDS.32.
//   3. Output-only zero-C mma.sync.aligned.{m16n8k16,m8n8k16}.row.col.s32.s8.s8.s32
//      (PTX 9.5 sec. 9.7.16.5.3 & 9.7.16.5.14; RZ C-inputs).
//   4. Scalar-arg multi-matrix CTA routing (1/2/3 matrices sharing xq_) fuses
//      40x sh_gate+sh_up [512+512], 10x QSA wq+wk+wv [8192+512+512], and
//      30x GDN wqkv+wg [8192+4096] in a single launch (+0 B VRAM).
//   5. BM=8 (mma.m8n8k16_z) covers small total_out (1024 -> 128 CTAs, 512 -> 64 CTAs;
//      mode=2 also covers 2048 -> 256 CTAs) with 0 B scratch and 0 fold launch.
//   6. Extends exact 0-ULP coverage to T = 5..8 (256 thr, TW=1, 18-26.5 KiB SMEM)
//      on both MAX_T=8 and MAX_T=16 builds.
#pragma once

namespace {


[[maybe_unused]] static int q8_tc_exact_v2_mode() { return 0; }

[[maybe_unused]] static bool q8_tc_exact_v2_launch_impl(
    const void*, int, int, const void*, float*, int, const void*, float*, int,
    const void*, float*, int, void*) {
    return false;
}

[[maybe_unused]] static bool q8_tc_exact_v2_launch(const void*, const void*, float*, int, int, int, void*) {
    return false;
}


}  // namespace

// ---- end inlined engine/src/kernels/cuda/q8_tc_exact_v2.cuh ----


bool native_q8_0_tc_exact_v2_multi(const void* x_q8_1, int n_in, int ncols,
                                   const void* w0, float* y0, int n0,
                                   const void* w1, float* y1, int n1,
                                   const void* w2, float* y2, int n2,
                                   void* stream) {
    if (!q8_tc_exact_v2_launch_impl(x_q8_1, n_in, ncols, w0, y0, n0, w1, y1, n1, w2, y2, n2, stream)) {
        return false;
    }
    strata::dispatch::kernel(strata::dispatch::kDense, 0, 8, n_in, n0 + n1 + n2, ncols);
    return true;
}

bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2,
                      int n_in, int n_out, int ncols, void* stream) {
    (void) ggml_type; (void) w1; (void) w2; (void) x_q8_1; (void) y1; (void) y2;
    (void) n_in; (void) n_out; (void) ncols; (void) stream;
    return false;   // ACE 后端暂未移植融合 pair 内核，由调用方回退到两次单次 MMVQ
}

// ---- begin inlined engine/src/kernels/cuda/q8_tc_exact.cuh ----
// src/kernels/cuda/q8_tc_exact.cuh - Clean-room MIT 0-ULP coalesced cp.async.cg + exact-8
// mma.m16n8k16 Q8_0 wide MMVQ kernel (sm_80+, opt-in via STRATA_Q8_TC_EXACT=1|2, ncols = 9..16).
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Included inside namespace strata::kernels in native_mmvq.cu (compiled with identical --use_fast_math
// flags as native_mmvq_multi_kernel) right before native_q8_0_mmvq, after Q81Block, i2f_small,
// kI2fMagic, MAX_NCOLS, g_multi_exact, launch_pdl, and launch_check are defined.
//
// Design & 0-ULP Proof:
//   - Eliminates both bottlenecks of native_mmvq_multi_kernel<SmallTraits<Q80Block, 8>, 16, 4, 1|2>:
//       (1) replaces 5x narrow LDG.E.U16 weight reads + L1 pollution with 16B-aligned L1-bypassing
//           cp.async.cg into sw[2][16][272] (8.5 KiB), and
//       (2) replaces 16-col x_q8_1 per-row L1 thrashing (25.3 GB/win) + dp4a/I2F/F2F compute with
//           16-row shared sx[2][16][304] (9.5 KiB, 0 bank conflicts) + 4x masked mma.m16n8k16.
//   - Preserves bit-for-bit identical arithmetic to SmallTraits<Q80Block, 8> + native_mmvq_multi_kernel:
//       * Each Q80Block is decomposed into the exact 4 x 8-element int32 sub-dots (t = 0..3) via
//         tig-masked mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 (exact int32, |d| <= 131,072).
//       * Exact scale order sc = dw * dx reused across t = 0..3; i2f_small(d + kI2fMagic) matches
//         (float) d bit-for-bit for all |d| <= 131,072; tmp_w += sc * f matches SmallTraits FMA/FTZ.
//       * Chunks are visited in exact (w = 0..3, it = 0..nit-1) order (chunk = w + 4*it) so tmp_w
//         accumulates kbx = b_w + 8*w + 32*it identically and folds sum_w in exact w = 0,1,2,3 order.
//       * 2-pass SMEM union epilogue (u.red[8][2][16][16], 16 KiB <= 18 KiB) reduces b_w = 0..7 in
//         exact XOR-butterfly tree ((0+4)+(2+6)) + ((1+5)+(3+7)), then (c0+c2) + (c1+c3).
//   - Zero extra VRAM (+0 MiB), 1 kernel instantiation covering all ncols = 9..16, PDL stage-0 weight
//     prefetch before pdl_wait()/pdl_trigger() (REVIEW-NV S4: wait before trigger).
#pragma once

namespace {

[[maybe_unused]] static int q8_tc_exact_mode() { return 0; }


[[maybe_unused]] static bool q8_tc_exact_launch(const void*, const void*, float*, int, int, int, void*) {
    (void) q8_tc_exact_mode();
    return false;
}


}  // namespace

// ---- end inlined engine/src/kernels/cuda/q8_tc_exact.cuh ----

template <int NCOLS>
static void q8_wave_mmvq_launch(const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, void* stream) {
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_mmvq_wave_q80_r1_v0<NCOLS>),
                                ::strata::rt::to_dim3((unsigned) ((n_out + 3) / 4)), ::strata::rt::to_dim3((256)),
                                (size_t) (0), (::strata::rt::Stream) (stream), weights, x_q8_1, y, n_in, n_out);
}

static bool q8_wave_mmvq(const void* weights, const void* x_q8_1, float* y,
                         int n_in, int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 32 != 0 || n_out <= 0 || ncols < 1) return false;
    if (ncols > 8) {
        const std::size_t x_col_bytes = std::size_t(n_in / 32) * 36;
        const auto* xb = static_cast<const std::uint8_t*>(x_q8_1);
        for (int c0 = 0; c0 < ncols;) {
            const int chunk = (std::min)(8, ncols - c0);
            q8_wave_mmvq(weights, xb + std::size_t(c0) * x_col_bytes,
                         y + std::size_t(c0) * std::size_t(n_out), n_in, n_out, chunk, stream);
            c0 += chunk;
        }
        return true;
    }
    switch (ncols) {
        case 1: q8_wave_mmvq_launch<1>(weights, x_q8_1, y, n_in, n_out, stream); break;
        case 2: q8_wave_mmvq_launch<2>(weights, x_q8_1, y, n_in, n_out, stream); break;
        case 3: q8_wave_mmvq_launch<3>(weights, x_q8_1, y, n_in, n_out, stream); break;
        case 4: q8_wave_mmvq_launch<4>(weights, x_q8_1, y, n_in, n_out, stream); break;
        case 5: q8_wave_mmvq_launch<5>(weights, x_q8_1, y, n_in, n_out, stream); break;
        case 6: q8_wave_mmvq_launch<6>(weights, x_q8_1, y, n_in, n_out, stream); break;
        case 7: q8_wave_mmvq_launch<7>(weights, x_q8_1, y, n_in, n_out, stream); break;
        case 8: q8_wave_mmvq_launch<8>(weights, x_q8_1, y, n_in, n_out, stream); break;
        default: return false;
    }
    return true;
}

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    if (q8_packed_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q8_PACKED=1 tensors
    if (q8_wave_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    if (ncols >= 8 && rdna_q80_wmma_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    if (q8_tc_exact_launch(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q8_TC_EXACT=1|2 (0-ULP)
    small_mmvq<Q80Block, 8>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    if ((!q8_packed_registry().empty() && q8_packed_registry().count(weights)) ||
        (q8_tc_exact_mode() > 0 && ncols > 8 && ncols <= q8_tc_exact::kTileCols)) {
        validate_shape(n_in, ncols, 32);
        if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        validate_pointer(weights);
        validate_pointer(x);
        validate_pointer(scratch_q8_1);
        validate_pointer(y);
        validate_stream(stream);
        native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
        native_q8_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
        return;
    }
    small_f32<Q80Block, 8>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}


// ---- begin inlined engine/src/kernels/cuda/q8_tc_exact_w32.cuh ----
// engine/src/kernels/cuda/q8_tc_exact_w32.cuh - Single-pass 0-ULP Q8_0 Tensor Core
// single & multi-matrix MMVQ kernel for T = 17..32 (sm_80+, opt-in via
// STRATA_BATCH_WINDOW_PLANNER=1|2 on STRATA_WINDOW_MAX_T > 16 builds).
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Included inside namespace strata::kernels in native_mmvq.cu after Q81Block,
// i2f_small, kI2fMagic, g_multi_exact, q8_packed_registry, launch_pdl, and launch_check.
//
// Key properties (all strictly 0-ULP bit-identical to SmallTraits<Q80Block, 8> +
// native_mmvq_multi_kernel):
//   1. Single-pass over Q8_0 weights for all 17..32 columns (eliminates 2x16 / 4x8
//      weight re-reads at B=16+MTP T=32, including Q8_0 lm_head and all GDN/QSA/ShExp).
//   2. 1024 threads = 8 KW x 4 TW x 32 lanes, double-buffered K_CHUNK=256 in 32.0 KiB
//      static SMEM (zero bank conflicts: sw stride 272B, sx stride 304B; <= 48 KiB default).
//   3. Disjoint <=1 cp.async.cg per thread: tid in [0, 17*BM) stages sw, tid in [448, 1024)
//      stages sx (272 <= 448 -> 100% disjoint).
//   4. Even kw uses 4B-aligned LDS.32 + __funnelshift_r; odd kw uses direct 4B-aligned LDS.32.
//   5. Output-only zero-C mma.sync.aligned.{m16n8k16,m8n8k16}.row.col.s32.s8.s8.s32 (PTX 9.5).
//   6. Scalar-arg multi-matrix CTA routing (1/2/3 matrices sharing xq_): fuses sh_gate+sh_up,
//      QSA wq+wk+wv, and GDN wqkv+wg in one launch (+0 B VRAM).
//   7. Compiled ONLY when STRATA_VERIFY_MAX_T > 16 (+0 B cubin on MAX_T=8/16 builds).
#pragma once

namespace {


[[maybe_unused]] static bool q8_tc_exact_w32_launch_impl(
    const void*, int, int,
    const void*, float*, int,
    const void*, float*, int,
    const void*, float*, int,
    void*) {
    return false;
}

[[maybe_unused]] static bool q8_tc_exact_w32_try_single(
    const void*, const void*, float*, int, int, int, void*) {
    return false;
}


}  // namespace

// ---- end inlined engine/src/kernels/cuda/q8_tc_exact_w32.cuh ----


bool native_q8_0_tc_exact_w32_multi(const void* x_q8_1, int n_in, int ncols,
                                    const void* w0, float* y0, int n0,
                                    const void* w1, float* y1, int n1,
                                    const void* w2, float* y2, int n2,
                                    void* stream) {
    return q8_tc_exact_w32_launch_impl(x_q8_1, n_in, ncols, w0, y0, n0, w1, y1, n1, w2, y2, n2, stream);
}

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ_DYN(20)
    small_mmvq<IQ4NLBlock, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_nl_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<IQ4NLBlock, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

// ---- begin inlined engine/src/kernels/cuda/t32_dense_exact.cuh ----
// engine/src/kernels/cuda/t32_dense_exact.cuh
// 512-thread (2 CTAs/SM) single-pass 0-ULP Q6_K and Q8_0 Tensor Core MMVQ kernels for T = 17..32
// (sm_80+, opt-in via STRATA_T32_DENSE_EXACT=1|2|3 on STRATA_WINDOW_MAX_T > 16 builds).
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Included inside namespace strata::kernels in native_mmvq.cu after Q81Block, i2f_small,
// kI2fMagic, g_multi_exact, q8_packed_registry, launch_pdl, and launch_check.
#pragma once

namespace {


[[maybe_unused]] static bool t32_dense_exact_q8_multi_impl(
    const void*, int, int,
    const void*, float*, int,
    const void*, float*, int,
    const void*, float*, int,
    void*) {
    return false;
}

[[maybe_unused]] static bool t32_dense_exact_try_single(
    int, const void*, const void*, float*, int, int, int, void*) {
    return false;
}


}  // namespace

// ---- end inlined engine/src/kernels/cuda/t32_dense_exact.cuh ----


bool native_t32_dense_exact_q8_multi(const void* x_q8_1, int n_in, int ncols,
                                     const void* w0, float* y0, int n0,
                                     const void* w1, float* y1, int n1,
                                     const void* w2, float* y2, int n2,
                                     void* stream) {
    return t32_dense_exact_q8_multi_impl(x_q8_1, n_in, ncols, w0, y0, n0, w1, y1, n1, w2, y2, n2, stream);
}

bool native_mmvq_supported(int ggml_type) noexcept {
    return ggml_type == 2 || ggml_type == 6 || ggml_type == 7 || ggml_type == 8 || ggml_type == 11 ||
           ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 20 ||
           ggml_type == 23 || ggml_type == 42 || ggml_type == 16 || ggml_type == 17 || ggml_type == 18 ||
           ggml_type == 21 || ggml_type == 22 || ggml_type == 29;
}

std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out) {
    int block_elems, block_bytes;
    switch (ggml_type) {
    case 2: block_elems = 32; block_bytes = 18; break;
    case 6: block_elems = 32; block_bytes = 22; break;
    case 7: block_elems = 32; block_bytes = 24; break;
    case 8: block_elems = 32; block_bytes = 34; break;
    case 20: block_elems = 32; block_bytes = 18; break;
    case 11: block_elems = 256; block_bytes = 110; break;
    case 12: block_elems = 256; block_bytes = 144; break;
    case 13: block_elems = 256; block_bytes = 176; break;
    case 14: block_elems = 256; block_bytes = 210; break;
    case 23: block_elems = 256; block_bytes = 136; break;
    case 42: block_elems = 64; block_bytes = 18; break;
    case 16: case 17: case 18: case 19: case 21: case 22: case 29:
        block_elems = 256; block_bytes = (int) iq_row_bytes(ggml_type, 256); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
    validate_shape(n_in, 1, block_elems);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    const std::size_t row_bytes = std::size_t(n_in / block_elems) * block_bytes;
    if (row_bytes > std::numeric_limits<std::size_t>::max() / std::size_t(n_out)) {
        throw std::length_error("native MMVQ weight byte count overflows size_t");
    }
    return row_bytes * std::size_t(n_out);
}

static int dense_i8_tc_min_t() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_DENSE_I8_TC_MIN_T");
        if (e != nullptr && e[0] != '\0') return std::max(1, std::atoi(e));
        return -1;
    }();
    if (v > 0) return v;
    if (strata::core::r9700_q4_dense_wmma()) return strata::core::r9700_q4_dense_wmma_min_t();
    return 9;
}

static bool dense_i8_tc_q8_only_allow(int ggml_type, int n_out, int ncols) {
    if (q8_tc_exact_v2::blocks_dense_tc(q8_tc_exact_v2_mode(), g_multi_exact, ggml_type, n_out, ncols, MAX_NCOLS)) {
        return false;
    }
    static const bool q8_only = [] {
        const char* e = std::getenv("STRATA_DENSE_I8_TC_Q8_ONLY");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    if (!q8_only || ncols > 8) return true;
    return ggml_type == 8 || (ggml_type == 14 && n_out >= 16384);
}

void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream) {
    // Opt-in 0-ULP Q6_K INT8 Tensor Core wide path (STRATA_Q6K_TC_EXACT=1|2, ncols=9..16):
    // tried directly before non-0-ULP dense_i8_tc so any declined shape (mode=2 n_out<1024,
    // !g_multi_exact, sm_75, host-pinned ptrs, unaligned x) falls through cleanly without a gap.
    if (q6k_tc_exact::blocks_dense_tc(q6k_tc_exact_mode(), g_multi_exact, ggml_type, n_out, ncols, MAX_NCOLS) &&
        (q6_packed_registry().empty() || g_q6_bypass || q6_packed_registry().find(weights) == q6_packed_registry().end()) &&
        q6k_tc_exact_launch(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
        strata::dispatch::kernel(strata::dispatch::kDense, 0, ggml_type, n_in, n_out, ncols);
        return;
    }
    // Clean-room MIT coalesced INT8 Tensor Core path (sm_80+: RTX 3090 & RTX 5090):
    // Evaluates T >= min_t (default 3; STRATA_DENSE_I8_TC=0 disables; STRATA_DENSE_I8_TC_MIN_T overrides)
    // up to T=16 in a single coalesced smem-staged weight pass using mma.m16n8k32/k16.
    if (n_out >= 256 && ncols >= dense_i8_tc_min_t() && ncols <= 64 &&
        dense_i8_tc_type_ok(ggml_type) && dense_i8_tc_decode_enabled() &&
        dense_i8_tc_q8_only_allow(ggml_type, n_out, ncols) &&
        !q8_tc_exact::blocks_dense_tc(q8_tc_exact_mode(), ggml_type, ncols, MAX_NCOLS) &&
        !(ggml_type == 8 && native_q8_0_is_inplace(weights))) {   // an in-place Q8_0 matrix has no GGUF blocks for the TC reader
        if (dense_i8_tc_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
            strata::dispatch::kernel(strata::dispatch::kDense, 30, ggml_type, n_in, n_out, ncols);
            return;
        }
    }
    // W=128 (ncols in 65..128): run ceil(ncols / 64) passes of dense_i8_tc_mmvq(64) instead of falling through to MAX_NCOLS=16.
    if (ncols > 64 && n_out >= 256 && dense_i8_tc_type_ok(ggml_type) && dense_i8_tc_decode_enabled() &&
        dense_i8_tc_q8_only_allow(ggml_type, n_out, 64)) {
        const std::size_t col_blocks = std::size_t(n_in / Q8K);
        for (int j = 0; j < ncols; j += 64) {
            const int nj = (ncols - j < 64) ? (ncols - j) : 64;
            native_mmvq(ggml_type, weights, static_cast<const Q81Block*>(x_q8_1) + std::size_t(j) * col_blocks,
                        y + std::size_t(j) * std::size_t(n_out), n_in, n_out, nj, stream);
        }
        return;
    }
    // more columns than one launch takes: ceil(ncols / MAX_NCOLS) passes over the same weights.  Every column of a
    // multi-column pass is bitwise the single-column result (bench/micro/native_mmvq_multi.cpp), so the split changes no
    // arithmetic.  Column j starts at activation block j * (n_in / Q8K) and writes y + j * n_out.  (Never reached by a
    // window of up to 16 rows in a wide build, nor of up to 8 in a narrow one: a guard for a caller that asks for more.)
    if (ncols > MAX_NCOLS) {
        const std::size_t col_blocks = std::size_t(n_in / Q8K);
        for (int j = 0; j < ncols; j += MAX_NCOLS) {
            const int nj = (ncols - j < MAX_NCOLS) ? (ncols - j) : MAX_NCOLS;
            native_mmvq(ggml_type, weights, static_cast<const Q81Block*>(x_q8_1) + std::size_t(j) * col_blocks,
                        y + std::size_t(j) * std::size_t(n_out), n_in, n_out, nj, stream);
        }
        return;
    }
    strata::dispatch::kernel(strata::dispatch::kDense, 0, ggml_type, n_in, n_out, ncols);   // BW-MEASURE: the multi-column MMVQ kernels
    switch (ggml_type) {
    case 2: native_q4_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 6: native_q5_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 7:
        STRATA_WAVE_MMVQ_DYN(7)
        iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 8:
        if (q8_tc_exact_v2_launch(weights, x_q8_1, y, n_in, n_out, ncols, stream)) break;
        native_q8_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        break;
    case 20: native_iq4_nl_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 11: native_q3_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 12: native_q4_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 13: native_q5_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 14: native_q6_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 23: native_iq4_xs_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 42: native_q2_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 21:
        if (rdna_kq_mmvq(21, weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); break; }
        STRATA_WAVE_MMVQ_DYN(21)
        iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 16: case 17: case 18: case 19: case 22: case 29:
        STRATA_WAVE_MMVQ_DYN(ggml_type)
        iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
}

std::size_t native_q8_1_il_bytes(int n_in, int ncols) { return native_q8_1_bytes(n_in, ncols) * 2; }
void native_quantize_q8_1_il(const float*, void*, void*, int, int, void*) {
    throw std::invalid_argument("native_quantize_q8_1_il is CUDA only");
}
void native_q8_1_interleave(const void*, void*, int, int, void*) {
    throw std::invalid_argument("native_q8_1_interleave is CUDA only");
}
bool native_mmvq_il_supported(int, int, int) { return false; }
int native_mmvq_il_rows_for(int, int, int, int) { return 0; }
void native_mmvq_il(int ggml_type, const void* weights, const void* x_q8_1, const void*, float* y, int n_in, int n_out,
                    int ncols, void* stream) {
    native_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}
void native_mmvq_il_tune(int) {}
bool native_mmvq_set_q8_unroll(int) { return false; }
void native_mmvq_il_pf(int) {}

} // namespace strata::kernels
