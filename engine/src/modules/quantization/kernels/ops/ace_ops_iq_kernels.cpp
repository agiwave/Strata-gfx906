// src/kernels/cuda/iq_kernels.cu - see include/strata/kernels/iq_kernels.hpp.
//
// The dot products (vec_dot_*_q8_1), the dequantizers and the q8_1 quantizer are transcribed from llama.cpp
// (ggml/src/ggml-cuda/vecdotq.cuh, dequantize.cuh, quantize.cu at the commit in third_party/ggml/VERSION.txt;
// MIT license, third_party/ggml/LICENSE).  The block structs and codebook grids come from its ggml-common.h,
// included unchanged.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/kernels/nvfp4_decode_sm120.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/r9700_q4_pf.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/halo_q4.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/program/batch_window_planner.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/i8_expert_rule.hpp"
#include "strata/kernels/q3_k_scale.hpp"
#include "strata/kernels/pdl.hpp"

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
#include "strata/core/kqp_cuda.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
// APR trellis types (agention llama.cpp fork)

// ---- begin inlined engine/src/kernels/cuda/tq_lut_i8.cuh ----
#pragma once
// int8 copy of the TQ codebook tq2t_lut_f16 (2048 2-D points): point i = (lo byte, hi byte) as int8,
// value ~= TQ_LUT_I8_SCALE * int8. One global scale (max |point| = 3.984375 -> 127); relative RMS error
// 0.0085 of the codebook std, far below the trellis quantization error.
// Generated from ggml-common.h (the tq2t codebook).
#include <cstdint>
#define TQ_LUT_I8_SCALE (3.984375f/127.0f)


// ---- end inlined engine/src/kernels/cuda/tq_lut_i8.cuh ----
       // int8 copy of the trellis codebook (one global scale) for the dp4a dot

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <utility>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <type_traits>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) { std::fprintf(stderr, "%s: %s\n", what, strata::rt::error_string(e)); std::exit(1); }
}

// ---------------------------------------------------------------- llama.cpp helpers (vecdotq.cuh)


// STRATA_HIP_WAVE32_KERNELS (CMake option, OFF by default): the wave32 HIP rewrites of the IQ2/IQ3 decode (sign
// negation, 24-bit scale multiplies, no staged sign-mask tables), the DPP reductions and the LDS-only barriers.
// OFF (the default, and every CUDA / gfx906 build) compiles upstream's code everywhere STRATA_IQ_W32 is tested.
// RDNA2 (gfx1030 / gfx1031 / gfx1032, the rx6000 package) takes the variants by default in its DEVICE code: on an RX 6700 XT (gfx1031,
// Qwen4-35B-A3B GSQ-RCO-IQ2_S) the greedy tokens are identical and decode is 1.0-1.4 % faster (6 interleaved pairs, MTP and plain; the
// same on top of the gfx103x STRATA_RDNA2_PERF default: MTP +1.4 %, plain +0.7-0.9 %).  Only the
// device pass sees these macros; every use of STRATA_IQ_W32 is inside device code (codebook staging, sign math, scale multiplies; the DPP and
// LDS-barrier parts are gfx11/gfx12 only and stay behind the CMake option).  -DSTRATA_HIP_WAVE32_GFX103=OFF keeps upstream's code there.
#define STRATA_IQ_W32 0



#define ggml_cuda_dp4a(a, b, c) STRATA_DP4A((a), (b), (c))

// ---------------------------------------------------------------- the dot products (vecdotq.cuh)


















// IQ4_XS: 256 values as 8 sub-blocks of 32 (6-bit scale each); one call covers one sub-block (iqs = 4 * sub-block),
// and `bq8_1` is the super-block's first q8_1 block, so the call's activation is bq8_1[iqs / 4].  The GSQ-RCO IQ3_S
// file keeps one layer's routed gate/up experts in this format.


// ---------------------------------------------------------------- Unsloth's UD-Q4_K_XL experts
// Q4_K / Q5_K gate/up and Q5_1 / Q8_0 down: llama.cpp's vec_dot_*_q8_1 (vecdotq.cuh, VDR 2 each), transcribed; the
// Q5_1 min term is the one departure (below).  Via eddoursul/Strata 8029fa9 (iq_dot.cuh) and #255 (Q8_0,
// gopinath87607), which agree with llama.cpp and with each other.
constexpr int VDR_Q4_K = 2, VDR_Q5_K = 2, VDR_Q5_1 = 2, VDR_Q5_0 = 2, VDR_Q4_1 = 2, VDR_Q4_0 = 2, VDR_Q8_0 = 2, VDR_Q6_K = 1;



// the 6-bit scales and mins of the 32-value group pair bq8_offset / 2, branchless (llama.cpp; shared by Q4_K, Q5_K)



// Q5_1: llama.cpp's integer chain, but the min term multiplies the sum of the QUANTIZED activations (dp4a with
// 0x01010101, times d8) instead of the q8_1 block's `ds.y`, which our quantizer (like llama.cpp's) fills with the sum
// of the ORIGINAL activations.  That is ggml-cpu's convention (its q8_1 `s` is d * sum(q)) and the one the K-quant
// mins above use; the scaled and the min term then see the same activation (eddoursul/Strata measured 1.1-1.2%
// against 1.9% relative error per expert).  Result: sumi * (d5 * d8) + sumu * (m5 * d8).
// Q5_0: llama.cpp's integer chain (vecdotq.cuh vec_dot_q5_0_q8_1_impl), but the constant -16 per-weight offset multiplies
// the sum of the QUANTIZED activations (dp4a with 0x01010101, times d8), like the Q5_1 and Q4_0 paths and ggml-cpu's q8_0
// dot, instead of the q8_1 block's `ds.y` (the sum of the ORIGINAL activations, upstream CUDA).  Round 0214 (owner's yes,
// 11-05): the original sum does not see the activations' rounding, which the experts' SwiGLU outputs (not zero-mean)
// make large: the whole-expert error with Q5_0 down was 2.1e-2 .. 3.1e-2 against 1.2e-2 for every other down type, and the
// GPU now agrees with the CPU path (UD-IQ4_XS, UD-Q3_K_XL).  Result: d5 * d8 * (sumi - 16 * sumu).

// Q4_0 (plain llama-quantize Q4_0 files, e.g. bartowski's: gate/up and most down projections): the codes are centred
// (q - 8 as signed bytes) before the dot, the exact integer form ggml-cpu's q4_0 x q8_0 dot uses, rather than
// llama.cpp's CUDA chain (uncentred codes minus 8 x the q8_1 block's float sum `ds.y`).  On a real Q4_0 expert
// (2560 x 640) the CUDA chain measured 1.4e-2 relative error against the float product, the centred form 5.3e-3;
// with the CUDA chain native_expert_parity failed its 3e-2 limit on two layers of a Q4_0 Flash-Next file.  The
// centring is the same idea as the Q5_1 min term above: the offset is applied to the activations' own int8 codes.


// Q4_1 (llama-quantize puts it on a few down projections of its Q4_0 files): the Q5_1 chain above without the fifth
// bit, the same min-term choice (the activations' own int8 codes): sumi * (d4 * d8) + sumu * (m4 * d8).


// Q6_K: llama.cpp's integer chain verbatim (vecdotq.cuh vec_dot_q6_K_q8_1_impl_mmvq / vec_dot_q6_K_q8_1) -- signed
// per-16-element scales, the -32 offset folded into the per-byte value, the q8_1 block's ds.low for the scales,
// upstream exactly as pulled (no min-term choice exists: Q6_K has no learned min).



// Warp-uniform fast 32-bit load when 4B-aligned, 2B-safe fallback on 2-byte-shifted mixed blobs.

// Q2_K (ggml type 10, 84 B / 256 values): 8 calls of 32 values (iqs in 0..7 = two 16-value sub-blocks with 4-bit scale & min).

// Q3_K (ggml type 11, 110 B / 256 values): 8 calls of 32 values (iqs in 0..7 = two 16-value sub-blocks with 6-bit signed scales).
// q3_k_scale_at: strata/kernels/q3_k_scale.hpp (branch-free; the per-lane four-way select diverged on RDNA).

// Unaligned-safe FP32 load for NVFP4 expert tail scales {s_gate, s_up, s_down, 0} on mixed (gu_type, d_type) blobs.


// NVFP4 (ModelOpt): 64 values = 4 sub-blocks of 16, one UE4M3 scale each, E2M1 codes split-half like Q4_0.
// kvalues_fp4 holds the E2M1 values doubled (0, 1, 2, 3, 4, 6, 8, 12), so the scale is halved here - exactly
// ggml's ggml_cuda_ue4m3_to_fp32, decoded in software so the GPU and ggml-cpu agree bit for bit (NaN -> 0).


// One call = two sub-blocks (32 values); `bq8_1` is the block's first q8_1 block (two per 64 values).


// ---------------------------------------------------------------- APR trellis types (ggml 144 TQ2_T, 145 TQK6, 146 TQK7)
// Transcribed from the agention llama.cpp fork's ggml-cuda/tq.cuh (6d3f2b1b8; format in ggml-common-tq.h).  A
// 128-value block is 8 lanes of 4 trellis steps (16 values); the dot of lane l reads q8_1 block l/2, ints 4(l&1)..
template<int TY> struct TqInfo;
template<> struct TqInfo<144> { using block_t = block_tq2_t; };   // byte-aligned, no K
template<> struct TqInfo<145> { using block_t = block_tqk6; static constexpr int K = 6; };
template<> struct TqInfo<146> { using block_t = block_tqk7; static constexpr int K = 7; };
// Gyro-L: pair trellis (64 steps x K bits, 2 weights per step), the TQ2_T codebook's first pair
template<> struct TqInfo<147> { using block_t = block_tqp5; static constexpr int K = 5; };
template<> struct TqInfo<148> { using block_t = block_tqp6; static constexpr int K = 6; };
template<> struct TqInfo<149> { using block_t = block_tqp7; static constexpr int K = 7; };

// the four unscaled weights of the step with state s: (a.x, a.y, b.x, b.y)

// the states of steps 4l..4l+3 of one block (qs is 2-byte aligned: every trellis block has an even size)
// Compute capability 6.0 (Tesla P100): the block's words are read with ld.global.nc (the weights are read-only; a generic
// pointer made these LD.E), and TQK6's lane window needs only three words (34 bits from a bit offset of 0 or 8), TQK7's
// four.  The same bits either way.
#define STRATA_TQ_LD16(p) ((uint32_t) *(p))

// lane iqs/4 of block kbx against the q8_1 blocks aligned with the block's start (4 per trellis block).  Split in
// two, like the IQ types' decode-once kernels below: tq_load decodes the lane's 16 codebook values (weight side only),
// tq_apply does the activation side.  vec_dot_tq_q8_1 is apply(load()), and the decode-once kernels call tq_load once
// per weight part and tq_apply per entry: the same integer and float operations in the same order, so the two kernel
// families are bitwise equal to EACH OTHER (native_expert_parity: "decode-once vs per-entry kernels").  Neither is
// bitwise equal to a float decode of the weights, see Numerics.
// The lane's 16 codebook values as 4 ints of packed int8: a trellis step's 4 weights are two 2-byte entries = one
// int, so the apply side is 4 dp4a instead of 16 int8->float + 16 FMAs, and a decoded lane takes 5 registers
// instead of 17.
//
// Numerics.  Decode (these kernels) reads the int8 codebook tq_lut_i8: one global scale TQ_LUT_I8_SCALE, relative
// RMS error 0.85% of the codebook std, far below the trellis quantization error.  The prompt path decodes the
// trellis otherwise: the FP16 path (dq_tq below) through the fp16 codebook tq_lut_f16, which is what ggml's to_float
// reads, and the MMQ path through the GGML fork's tile loader (the int8 codebook too on the fork's main since
// 2026-10-03; the fp16 codebook requantized to int8 per 16 weights before that and with GGML_CUDA_TQ_F32_DOT).
// Decode and prompt therefore agree within tolerance, not bitwise.  native_expert_parity bounds this path: one
// expert (int8 codebook, q8_1 activations) against ggml's float dequantizer and a float SwiGLU, relative L1 error
// sum|gpu - ref| / sum|ref| < 3e-2 (the bound every expert type's CPU and GPU paths get there); the prompt path's
// fp16 dequantizers against to_float at < 1e-6, their fp16 output equal to the fp16 of the float one.
struct TqLane { int q[4]; float d; };
// STAGED: the int8 codebook is read from shared memory (s_lut: the 2048 u16 of tq_lut_i8, copied by stage_iq_grid)
// instead of the global table.  The same 16-bit entries, so the same weights.




// ---- TQP (Gyro-L): 64 trellis steps of 2 weights; a lane is 8 steps (16 values).
// State of step t: the 16 stream bits from bit (63 - t)*K, LSB-first, circular over 64*K bits
// (tqp_state in the fork's ggml-common.h). The step's 2 weights are tq2t_lut_f16[2*hyb(2*s)+j],
// i.e. the FIRST pair of TQ2_T state s = tq_lut_i8[x >> 21] (tq_lut_i8 holds the pair as two int8).
// A lane's 8 states are the 16-bit fields at bit i*K of the bit stream starting at its 8th-to-last
// step, so the whole lane needs K + 2 bytes (7, 8 or 9 for K = 5, 6, 7): one byte-built 64-bit
// window plus one byte for K = 7's first state (which ends at bit 65), then eight shifts.  That is
// 7-9 loads per lane instead of 24.  The bytes are loaded (not one u64) because a block's qs array
// is only 2-byte aligned (block strides are 42/50/58 bytes).

// The per-state form: 3 byte loads and a shift, no window.  Used by dq_tqp (the f16 expert uploads), which
// benches faster with it than with the window (the window's register pressure costs the copy kernels).




// ---------------------------------------------------------------- the formats
// qk = values per block, ipb = dot calls per block (qi / vdr), step = the iqs stride between calls.
template<int TY> struct Fmt;
template<> struct Fmt<16> { static constexpr int qk = 256, ipb = 8, step = 2;
     };
template<> struct Fmt<17> { static constexpr int qk = 256, ipb = 8, step = 2;
     };
template<> struct Fmt<18> { static constexpr int qk = 256, ipb = 8, step = 2;
     };
template<> struct Fmt<20> { static constexpr int qk = 32, ipb = 2, step = 2;
     };
template<> struct Fmt<21> { static constexpr int qk = 256, ipb = 8, step = 2;
     };
template<> struct Fmt<23> { static constexpr int qk = 256, ipb = 8, step = 4;
     };
template<> struct Fmt<22> { static constexpr int qk = 256, ipb = 8, step = 2;
     };
template<> struct Fmt<19> { static constexpr int qk = 256, ipb = 8, step = 1;
     };
template<> struct Fmt<29> { static constexpr int qk = 256, ipb = 8, step = 1;
     };
template<> struct Fmt<42> { static constexpr int qk = 64, ipb = 2, step = 1;
     };
template<> struct Fmt<10> { static constexpr int qk = 256, ipb = 8, step = 1;
     };
template<> struct Fmt<11> { static constexpr int qk = 256, ipb = 8, step = 1;
     };
template<> struct Fmt<12> { static constexpr int qk = 256, ipb = QI4_K / VDR_Q4_K, step = VDR_Q4_K;
     };
template<> struct Fmt<13> { static constexpr int qk = 256, ipb = QI5_K / VDR_Q5_K, step = VDR_Q5_K;
     };
template<> struct Fmt<14> { static constexpr int qk = 256, ipb = QI6_K / VDR_Q6_K, step = VDR_Q6_K;
     };
template<> struct Fmt<7> { static constexpr int qk = 32, ipb = QI5_1 / VDR_Q5_1, step = VDR_Q5_1;
     };
template<> struct Fmt<2> { static constexpr int qk = 32, ipb = QI4_0 / VDR_Q4_0, step = VDR_Q4_0;
     };
template<> struct Fmt<3> { static constexpr int qk = 32, ipb = QI4_1 / VDR_Q4_1, step = VDR_Q4_1;
     };
template<> struct Fmt<6> { static constexpr int qk = 32, ipb = QI5_0 / VDR_Q5_0, step = VDR_Q5_0;
     };
template<> struct Fmt<8> { static constexpr int qk = 32, ipb = QI8_0 / VDR_Q8_0, step = VDR_Q8_0;
     };
// APR trellis types: 8 lanes of 4 steps per 128-value block, iqs = 4 * lane
template<> struct Fmt<144> { static constexpr int qk = 128, ipb = 8, step = 4;
     };
template<> struct Fmt<145> { static constexpr int qk = 128, ipb = 8, step = 4;
     };
template<> struct Fmt<146> { static constexpr int qk = 128, ipb = 8, step = 4;
     };
// Gyro-L pair trellis: 8 lanes of 8 steps (16 values) per 128-value block
#define STRATA_TQP_FMT(T) template<> struct Fmt<T> { static constexpr int qk = 128, ipb = 8, step = 4; \
      static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return 0.0f; } };
STRATA_TQP_FMT(147)
STRATA_TQP_FMT(148)
STRATA_TQP_FMT(149)
#undef STRATA_TQP_FMT

// The formats of each role, one list each so a type cannot be in one switch and missing from another.  Every
// entry is a kernel template for each CUDA architecture of the build, hence two lists rather than one.
#define STRATA_GU_FMTS(X) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42) X(10) X(11) X(12) X(13) X(14) X(6) X(2) X(3) X(8) X(40) X(144) X(145) X(147) X(148) X(149)
// Q5_K / Q6_K downs: Qwen3.6-35B-A3B (FF 512, whole 256-blocks per row); Flash-Next's FF 640 never selects them
// Q4_K / IQ3_XXS / IQ3_S / Q3_K / Q2_K as well: Unsloth UD-* and heretic down experts
#define STRATA_D_FMTS(X) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42) X(7) X(6) X(10) X(11) X(12) X(2) X(3) X(8) X(13) X(14) X(40) X(144) X(146) X(147) X(148) X(149)
#define STRATA_MMVQ_FMTS(X) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(29) X(42) X(10) X(11) X(12) X(13) X(7) X(6) X(2) X(3) X(8) X(40) X(144) X(145) X(146) X(147) X(148) X(149)
template<> struct Fmt<40> { static constexpr int qk = 64, ipb = 2, step = 4;     // NVFP4: 2 calls of 32 values
     };

// STRATA_HIP_WAVE32_KERNELS only: DPP row_xmask / permlanex16 butterflies on gfx11/115x/12 (OFF: upstream's shuffles).
#if STRATA_IQ_W32 && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_IQ_W32_DPP 1
#else
#define STRATA_IQ_W32_DPP 0
#endif






// One row against one q8_1 activation, the whole warp: call k = (block, part) is lane-strided.




// ---------------------------------------------------------------- decode once, apply to every column
// The kernels above call Fmt<TY>::dot once per (call, column): each column re-reads the weight words and redoes
// the grid lookups and sign unpacking.  Here each dot is split, as native_mmvq.cu's multi-column traits are, into
// `load` (everything that depends only on the weight: the signed grid words, the integer scales, the fp16 block
// scale as a float) and `apply` (the activation loads, the dp4a chain in the same order, the same integer scale
// step and the same float expression).  `apply(load(...))` does the dot's integer and float operations in the same
// order on the same values, so a column of the kernels below is BITWISE equal to the same column of mmvq_kernel /
// native_gu_kernel / native_down_kernel (iq_multi_parity checks it; STRATA_OLD_IQ_MMVQ=1 keeps the old kernels).
template<int TY> struct Split;
// Formats with a Split below take the decode-once kernels; the others (Q4_K, Q5_K, Q5_1, Q8_0: UD-Q4_K_XL) the
// per-entry ones, which call Fmt<TY>::dot per column exactly as before #242 (the launchers test kSplit at compile
// time, so the multi kernels are never instantiated for a type without a Split).
template<int TY> inline constexpr bool kSplit = false;
// The K-quant / Q8_0 / Q5_1 formats (UD-Q4_K_XL) have Split traits (SplitK below), but their decode-once multi kernels
// run only with STRATA_KQ_SPLIT=1 until the A/B on the measured cards decides (bitwise the old kernels either way).
template<int TY> inline constexpr bool kq_type = (TY == 12 || TY == 13 || TY == 8);   // not Q5_1: its Split apply is not bitwise the old dot (FMA contraction), see notes-151-amd
inline int kq_split_env() noexcept {
    static const int env = [] {
        const char* v = std::getenv("STRATA_KQ_SPLIT");
        if (v == nullptr || v[0] == '\0') return -1;
        return v[0] == '1' ? 1 : 0;
    }();
    return env;
}
template<int TY> inline bool split_off() {
    if constexpr (!kq_type<TY>) {
        return false;
    } else {
        const int env = kq_split_env();
        if (env >= 0) return env == 0;
        return !strata::core::rdna23_active();
    }
}
template<int TY> inline constexpr bool kTqType = (TY == 144 || TY == 145 || TY == 146);
// the trellis types stage their int8 codebook (4 KB) too, but only where it pays: tq_stage_on() below (compute capability 6.0)
template<int TY> inline constexpr bool kStageIqGrid = (TY == 16 || TY == 17 || TY == 18 || TY == 19 || TY == 21 || TY == 22 || TY == 29 || kTqType<TY>);
// the gate/up and down types of the n_embd 2048 / FF 512 sub-warp rows (iq_sub64_on: ISTA-DASLab's GSQ-RCO Qwen4 GGUFs)
template<int TY> inline constexpr bool kSub64Gu = (TY == 16 || TY == 17 || TY == 18 || TY == 19 || TY == 21 || TY == 22 || TY == 29);
template<int TY> inline constexpr bool kSub64Down = (TY == 16 || TY == 17 || TY == 18 || TY == 21 || TY == 22);

// LDS-only barrier (#3259, bsorensen110): the staging barriers of the grid / activation tables need the shared-memory stores to be
// visible, not a global-memory fence; on gfx12 __syncthreads() is s_wait_loadcnt_dscnt 0; s_barrier; global_inv scope:SCOPE_SE.

// the staging barriers of native_down_lds_kernel / native_gu_fused_kernel: iq_sync_lds under STRATA_HIP_WAVE32_KERNELS,
// upstream's __syncthreads() otherwise




template<> inline constexpr bool kSplit<16> = true;
template<> struct Split<16> {   // IQ2_XXS
    struct W { int g[8]; int ls; float dw; };
    
    
    // `apply` with the q8_1 block already in registers: u = its 8 words, d8 = __low2float(ds).  Same operations in
    // the same order (the EXPDEC kernels, see expdec below).
    
};
// IQ2_XS and IQ2_S share the apply: two half sums, two 4-bit scales
struct SplitLs2 {
    struct W { int g[8]; int ls0, ls1; float dw; };
    
    
};
template<> inline constexpr bool kSplit<17> = true;
template<> struct Split<17> : SplitLs2 {   // IQ2_XS
    
};
template<> inline constexpr bool kSplit<22> = true;
template<> struct Split<22> : SplitLs2 {   // IQ2_S
    
};
template<> inline constexpr bool kSplit<18> = true;
template<> struct Split<18> {   // IQ3_XXS
    struct W { int g[8]; int ls; float dw; };
    
    
    
};
template<> inline constexpr bool kSplit<21> = true;
template<> struct Split<21> {   // IQ3_S
    struct W { int g[8]; int ls; float dw; };
    
    
    
};
template<> inline constexpr bool kSplit<19> = true;
template<> struct Split<19> {   // IQ1_S
    struct W { int g[8]; float delta; int sc; float dw; };
    
    
};
template<> inline constexpr bool kSplit<29> = true;
template<> struct Split<29> {   // IQ1_M
    struct W { int g[8]; float delta[4]; int sc0, sc1; float dw; };
    
    
};
template<> inline constexpr bool kSplit<20> = true;
template<> struct Split<20> {   // IQ4_NL
    struct W { int2 v[2]; float dw; };
    
    
    // `apply` with the block's words in registers: p0 = words iqs, iqs + 1; p1 = words iqs + 4, iqs + 5; d8 = __low2float(ds)
    
};
template<> inline constexpr bool kSplit<23> = true;
template<> struct Split<23> {   // IQ4_XS
    struct W { int2 v[4]; int ls; float dw; };
    
    
};
template<> inline constexpr bool kSplit<42> = true;
template<> struct Split<42> {   // Q2_0
    struct W { int qx[4], qy[4]; float d2; };
    
    
    // `apply` with the q8_1 block (2 kbx + iqs) in registers: u = its 8 words, d8 = __low2float(ds)
    
};
template<int TY> struct S27;
template<> struct S27<12> {   // Q4_K
    struct W { int v[2]; uint16_t aux[2]; half2 dm; };
    
    
};
template<> struct S27<13> {   // Q5_K
    struct W { int vl[2]; int vh[2]; uint16_t aux[2]; half2 dm; };
    
    
};
template<> struct S27<7> {   // Q5_1
    struct W { int vl[VDR_Q5_1]; int qh; half2 dm; };
    
    
};
template<> struct S27<8> {   // Q8_0
    struct W { int q[VDR_Q8_0]; float d; };
    
    
};
// K-quants and Q5_1 / Q8_0 (UD-Q4_K_XL): the S27 load / apply (below the same file used them first for the V2K
// grouped kernels) as Split traits, so the generic multi-column kernels decode a weight once per call for these
// formats too.  Bitwise the old per-column Fmt<TY>::dot (the S27 apply is that dot's own expression; iq_multi_parity).
// STRATA_OLD_IQ_MMVQ=1 keeps the old kernels; STRATA_KQ_SPLIT=0 keeps them for these four formats only.
template<int TY> struct SplitK : S27<TY> {
    
};
template<> inline constexpr bool kSplit<12> = true;
template<> inline constexpr bool kSplit<13> = true;
template<> inline constexpr bool kSplit<8> = true;
template<> struct Split<12> : SplitK<12> {};
template<> struct Split<13> : SplitK<13> {};
template<> struct Split<8> : SplitK<8> {};
template<> inline constexpr bool kSplit<10> = true;
template<> struct Split<10> {   // Q2_K: exact same operations & order as vec_dot_q2_K_q8_1
    struct W { int q[8]; int s0, s1, m0, m1; half2 dm; };
    
    
    
};
template<> inline constexpr bool kSplit<11> = true;
template<> struct Split<11> {   // Q3_K: exact same operations & order as vec_dot_q3_K_q8_1
    struct W { int w[8]; int s0, s1; float d; };
    
    
};
template<> inline constexpr bool kSplit<14> = true;
template<> struct Split<14> {   // Q6_K: exact same operations & order as vec_dot_q6_K_q8_1
    struct W { int vi[QR6_K]; int sc[QR6_K]; float d; };
    
    
};
template<> inline constexpr bool kSplit<40> = true;
template<> struct Split<40> {   // NVFP4: vec_dot_nvfp4_q8_1's two 16-value sub-blocks, weights decoded once per call
    struct W { int2 v0[2], v1[2]; float sc[2]; };
    
    
};
// APR trellis types: the lane's 16 decoded codebook values (tq_load / tq_apply above)
template<> inline constexpr bool kSplit<144> = true;
template<> inline constexpr bool kSplit<145> = true;
template<> inline constexpr bool kSplit<146> = true;
template<int TY> struct SplitTq {
    using W = TqLane;
    
    
};
template<> struct Split<144> : SplitTq<144> {};
template<> struct Split<145> : SplitTq<145> {};
template<> struct Split<146> : SplitTq<146> {};
// Gyro-L TQP (147-149): the pair layout needs tq_load_tqp, not tq_load, so its split is its own trait.
// Until this existed the launchers took the per-entry mmvq/native kernels for TQP, and row_dot_multi's
// callers re-decoded the lane once per activation.
template<int TY> struct SplitTqp {
    using W = TqLane;
    
    
};
template<> inline constexpr bool kSplit<147> = true;
template<> inline constexpr bool kSplit<148> = true;
template<> inline constexpr bool kSplit<149> = true;
template<> struct Split<147> : SplitTqp<147> {};
template<> struct Split<148> : SplitTqp<148> {};
template<> struct Split<149> : SplitTqp<149> {};

// One row against the n <= NC activations x + off[0..n) (n >= 1, warp-uniform; offsets in q8_1 blocks, 32-bit to
// spare registers), the whole warp.  Per activation this is row_dot: the same calls k, lane-strided the same way,
// summed in the same order, then the same warp_sum.  Only the weight side moves out of the per-activation loop.


// 8-lane sub-warp row dot for K = nb * ipb == 40 (TD == 20, IQ4_NL with n_ff == 640):
// 4 rows per warp (32 rows per 256-thread block), 100% active lanes, bitwise identical addition tree to row_dot_multi.


// 8-lane sub-warp row dot for K = nb * ipb == 20 (TD == 40, NVFP4 with n_ff == 640): 4 rows per warp (32 rows per
// 256-thread block).  Bitwise row_dot_multi's tree: warp_sum adds lane i + 16 (terms k and k + 16; lanes 20-31 hold
// +0) then i + 8, then 4, 2, 1 - so lane t here takes k = t (+ k = t + 16 for t < 4, else + 0) and k = t + 8 (+ 0).
// NITEMS = 16 (n_ff 512: NVFP4, and the IQ down rows of iq_sub64_on) drops the k = t + 16 term; STAGE_GRID reads the
// codebook from s_grid (stage_iq_grid's layout), as row_dot_80_sub16.


// 16-lane sub-warp row dot for K = nb * ipb == 20 (TD == 42, Q2_0, and TD == 40, NVFP4, with n_ff == 640):
// 2 rows per warp (16 rows per 256-thread block), bitwise identical addition tree to row_dot_multi.


// 16-lane sub-warp row dot for K = nb * ipb == 80 (all kSplit gate/up formats with n_embd == 2560):
// 2 rows per warp (16 rows per 256-thread block), 100% active lanes, bitwise identical addition tree to row_dot_multi.
// NITEMS = 64 (n_embd 2048, iq_sub64_on): lane t takes k = t, t + 32 and k = t + 16, t + 48 - the same tree for 64 dots.


// 8-lane sub-warp row dot for K = nb * ipb == 160 (the APR trellis gate/up types at n_embd 2560): 4 rows per warp (32 per
// 256-thread block).  Bitwise row_dot_multi's tree: its lane L sums the calls k = L, L + 32, ... L + 128 in that order, then
// warp_sum adds lane + 16, then + 8, then 4, 2, 1.  Here lane t of 8 keeps the four sums of the lanes t, t + 8, t + 16 and
// t + 24 (v = 0..3) and adds them (v0 + v2) + (v1 + v3), which is what the first two steps give; 3 steps follow.  A trellis
// block is 8 lanes, so lane t always takes lane t of block v + 4 j: its bit offsets are the same for all 20 calls.


// 147-verify: row_dot_80_sub16 for two rows (a gate row and its up row) at once, both rows' weight loads of a step issued
// before either is applied; each row's sums are row_dot_80_sub16's, in its order (the same bits).


// 16-lane sub-warp dual-row for exact multiples of 32 items (q4_lite n_embd=2048: KITEMS=64 for IQ*/Q2_K/Q3_K/Q2_0/NVFP4,
// KITEMS=128 for Q4_K/Q5_K). Bitwise identical addition tree to warp_sum (`k = lane; k < KITEMS; k += 32`).




// The sign-mask tables that follow the codebook words in a staged IQ3_XXS / IQ3_S table (see stage_iq_grid): the byte
// masks of every 7-bit sign field (IQ3_XXS, 2 x 128 words at +256) and of a sign byte's bits 0-3 and 4-7 (IQ3_S, 2 x 256
// words at +512).  Split<18>::load<true> and Split<21>::load<true> read them, so every kernel that stages these two
// codebooks (the default kernels through stage_iq_grid, the STRATA_EXPDEC window kernels through EdGrid) fills them too.







template<int TY, bool STAGE_GRID = kStageIqGrid<TY>>
struct IqGridWords {
    static constexpr int value = !STAGE_GRID ? 4 : (TY == 19 || TY == 22 || TY == 29) ? 2048 : (TY == 17 || TY == 21 || kTqType<TY>) ? 1024 : (TY == 16 || TY == 18) ? 512 : 4;
};

// mmvq_kernel with the columns taken NC at a time.  After warp_sum every lane holds the same sum, so lane c stores
// column c.
// #778: `__shared__ alignas(16)` does not compile for gfx1030 (HIP); the attribute after the declarator does, but nvcc
// with MSVC as host does not take it.  Same layout either way.  #5795 / #5518: the int4 staging arrays of the expdec kernels
// take the same form (ROCm 6.4 and Fedora's ROCm stopped there).
#define STRATA_SHARED_ALIGN16(T, name, ...)   T name[__VA_ARGS__] __attribute__((aligned(16)))
#define STRATA_SHARED_ALIGN16_U32(name, ...) STRATA_SHARED_ALIGN16(uint32_t, name, __VA_ARGS__)


// ---------------------------------------------------------------- grouped native experts
constexpr int GU_ROWS = 8;     // rows per block (one warp each)

// Group g is computed by block row g % gridDim.y: rows y, y + gridDim.y, ... < *n_groups.  The callers size the
// launch for the most groups a call can have (cap: every entry its own expert), but the count is only known on the
// device, and a verify window's PCIe call usually has no group at all: with one block row per possible group every
// unused one was cap x (2 n_ff / 8 + n_embd / 8) blocks that started only to return.  A smaller gridDim.y strides
// instead.  Each group's rows are computed by the same warp code in the same order either way, so the results do
// not depend on gridDim.y (gridDim.y = cap_groups is the one-row-per-group launch).


// native_gu_kernel with the group's entries taken GRP_NC at a time, each weight part decoded once per pass.
// A group has at most one entry per token of the window (kVerifyMaxT = 8; setup writes --spec 4, and a split window
// has halves of <= 4), so 4 takes such windows in one pass; 8 would take ~64-80 registers against ~48 (ptxas -v).
constexpr int GRP_NC = 4;

// SUB64: the 16-lane rows also for 64 calls a row (n_embd 2048, the IQ gate/up types; launch_gu sets it where
// iq_sub64_gu holds, with the 16-row grid of native_expert_grouped's gu_sub16_rows).


// APR (prism.hadamard): y = H_block (signs * x) per block of each row, block = blockDim.x (a power of two <= 1024),
// one thread block per (row block, row).  The butterflies are the CPU's (hadamard.cpp) in the same order, so the
// rotated values are the same floats.










// the 8-lane down rows: IQ4_NL's K = 40, NVFP4's K = 20


// native_down_kernel with the entries taken GRP_NC at a time.  NV16_SUB8: the 8-lane rows also for the IQ down types'
// 16 calls a row (n_ff 512; launch_down sets it where iq_sub64_d holds, with native_expert_grouped's 32-row grid);
// STAGE_TQ then stages the IQ codebook (stage_iq_grid), as for the trellis types.


// ---------------------------------------------------------------- EXPDEC (STRATA_EXPDEC=1): the group's activations
// in shared memory, R rows per lane
//
// native_gu_multi_kernel / native_down_multi_kernel decode each weight part once and apply it to every entry of the
// group, but the gate/up apply re-reads the entry's q8_1 block from global memory with 9 scattered 4-byte loads
// (36-byte blocks: a warp's load touches 32 sectors), so an entry costs about 60% of a whole expert (nsys, 2080 Ti,
// L02 at 131k: ~2.6 us per expert and ~1.6 us per entry and layer) although it reads nothing from DRAM.  Here a
// block stages its group's entries (ED_NC at a time, as the default) in shared memory laid out so that a call's
// words are two 16-byte loads (gate/up, Q2_0 down: the block's two halves in separate planes, conflict-free) or two
// 8-byte loads (IQ4_NL down), the fp16 block scale already a float; every lane computes R rows at once, so the
// activation words are loaded once per R rows; the IQ3_XXS / IQ3_S codebooks are staged too (IQ2_* already were),
// and a block takes `rb` rows (auto: the most that keep ~STRATA_EXPDEC_MINBLK blocks in flight) instead of 16.
// Each (row, entry) sum is the default kernel's sum tree (row_dot_80_sub16 / row_dot_40_sub8 / row_dot_20_sub16: the
// same lane does the same calls in the same order with the same operations, `apply_u` = `apply` on the block's
// words), so the output is bitwise the same (expdec_bench checks it; docs/EXPERTDEC.md).
#define STRATA_EXPDEC_MINB 4   // gate/up __launch_bounds__ min blocks per SM by default (STRATA_EXPDEC_MINB at runtime): 4 = up to 64
                               // registers, as the default kernels (bench: equal on the 2080 Ti, 0.87-0.95 on the 3060); 2 = up to 128
constexpr int ED_NC = GRP_NC;   // entries staged at once
constexpr int ED_XB = 64;       // q8_1 blocks of a gate/up row (Qwen4 n_embd 2048)
constexpr int ED_HB = 16;       // q8_1 blocks of a down row (Qwen4 n_ff 512)

// the codebook of a gate/up or IQ down format in shared memory: words, and the copy (every thread of the block; sync after)
template<int TG> struct EdGrid { static constexpr int words = 1;  };
template<> struct EdGrid<16> { static constexpr int words = 512;
     };
template<> struct EdGrid<17> { static constexpr int words = 1024;
     };
template<> struct EdGrid<22> { static constexpr int words = 2048;
     };
// (IQ3_XXS / IQ3_S: the codebook and, behind it, the sign-mask tables Split<TG>::load<true> reads - stage_iq_grid's layout)
template<> struct EdGrid<18> {
    static constexpr int words = 512;
     };
template<> struct EdGrid<21> {
    static constexpr int words = 1024;
     };

// One entry's q8_1 row (XB blocks of 36 bytes, 4-byte aligned) into shared memory as entry c: the 8 words of block k
// in planes (HALVES: s_u[(2 c + h) XB + k] = words 4h..4h+3, two 16-byte loads per call, conflict-free over 16
// consecutive k; else s_u[(c XB + k) 2 + h], the block's 32 bytes together, for the IQ4_NL pairs) and the fp16 scale
// as s_ds[c XB + k] = __low2float(ds), the value `apply` computes.  All 256 threads.



// R gate/up rows against the NC staged entries, lane t of a 16-lane sub-warp: row_dot_80_sub16's tree (calls t,
// t+32, t+64 into s; t+16, t+48 into s16; s = __fadd_rn(s, s16); xor 8-4-2-1), every call's weight part decoded once
// per row and the entry's block loaded once per NC x R products.


// gate/up: 16 sub-warps of 16 lanes, R rows each = 16 R rows per pass, `rb` rows per block (a multiple of 16 R; 2 n_ff
// is one too, so a pass is whole or absent for the entire block).  Group stride as native_gu_multi_kernel.


// R IQ4_NL down rows, lane t of an 8-lane sub-warp: row_dot_40_sub8's tree.  s_p: the block's 8 words together
// (ed_stage_entry<ED_HB, false>), read as the int2 pairs (iqs, iqs + 1) and (iqs + 4, iqs + 5).


// R Q2_0 down rows, lane t of a 16-lane sub-warp: row_dot_20_sub16's tree (call t; call t + 16 for t < 4 into s16).


// Qwen4 n_ff = 512 (ED_HB = 16): R IQ3_XXS / IQ3_S / IQ2_S down rows, 16-lane sub-warp (exact 1 call/lane, 0 tail).


// down (IQ4_NL: 32 sub-warps of 8 lanes; Q2_0 / IQ3 / IQ2_S: 16 of 16), R rows per lane, `rb` rows per block.


// STRATA_SM86_DOWN_WS: zero-spill (REG:64, STACK:0, 2,880 B smem) IQ4_NL down kernel for sm_86.
// Eliminates native_down_multi_kernel<20>'s 64-byte stack spill by staging up to ED_NC=4 q8_1 hidden rows
// (n_ff = 640 -> ED_HB = 20 blocks) in shared memory and running 32 sub-warps of 8 lanes via ed_d20_rows<1, NC>.
// Bit-exact with native_down_multi_kernel<20> (same dp4a order and reduction tree).


// ---------------------------------------------------------------- q8_1 (quantize.cu)
// value i of a q8_1 row set (the warp holds block i / 32, lane = i % 32)




// swiglu_entries_kernel and quantize_q8_1_kernel in one pass, over the call's own entries only:
// [grp_start[0], grp_start[*n_groups]) (a call's entries are contiguous; the verify window's PCIe call starts after
// its VRAM call) instead of all cap_entries twice - nothing reads the others: the down kernel reads its groups'.
// n_ff is a multiple of 32, so a warp is one q8_1 block and the bounds are warp-uniform.  The values are the two
// kernels': the SwiGLU product is rounded on its own - it must not contract into the first add of q8_1_store's block
// sum, as it could not when it went through memory (CUDA: __fmul_rn; HIP's __fmul_rn is a plain product, so there
// the product is written here under contract(off)) - then q8_1_store unchanged: the same blocks, bit for bit.


// 147-verify (STRATA_GU_SWIGLU=1): native_gu_multi_kernel's 16-lane gate and up rows, SwiGLU and the q8_1 blocks in ONE
// launch.  A block owns 32 consecutive hidden columns r of a group: its 32 sub-warps each compute gate row r and up row
// r (the same row_dot_80_sub16 calls, entries GRP_NC at a time, the same NVFP4 tail scale), so the product
// h = silu(gate) * up is formed in the block and warp k quantizes entry k's 32 values with q8_1_store - the q8_1 block
// of those columns.  Every value is the separate kernels': the dots are the same calls, gate and up are the same floats
// (written to memory before), the product is rounded on its own as in swiglu_q8_1_entries_kernel, and q8_1_store is the
// same.  It saves the gate/up round trip through memory and one launch per layer.
// XB = 64: the 64-call rows of n_embd 2048 (row_dot2_80_sub16's 64-dot form; launch_gu_swiglu takes it where iq_sub64_gu holds).


// ---------------------------------------------------------------- dequant (dequantize.cuh)












// Q2_K (ggml type 10, 84 B / 256 values): 32 threads, each writes 8 values (n in 0..1, il in 0..15, j in 0..3).

// Q3_K (the Q2_0 file's token_embd): llama.cpp's dequantize_block_q3_K, its 64 threads folded onto 32




// llama.cpp's dequantize_q4_K / dequantize_q5_K (dequantize.cuh; q5_K's 64 threads folded onto 32) and the 32-value
// blocks of Q5_1 / Q8_0, 8 of them per 256-value "superblock" (thread tid writes 8 values of block tid % 8).










// BF16 (the token embedding as the checkpoint ships it, tools/embd_bf16_pack.py): 8 values per thread.


// NVFP4: one "superblock" = 256 values = 4 blocks of 64; thread tid writes 8 values of block tid / 8.
// Sub-block s (16 values) keeps its codes in qs[8 s .. 8 s + 7]: byte j = value j (low nibble) and j + 8 (high).


// APR trellis types: one 256-value call = two 128-blocks; thread tid decodes block tid/16, lane (tid/2)%8, steps
// 2(tid%2)..2(tid%2)+1 (8 values)


// TQP (Gyro-L): pair trellis; the step's 2 weights are the first pair of TQ2_T state s.

// one 256-value call = two 128-blocks; thread tid decodes block tid/16, lane (tid>>1)&7, steps
// 8*l + 4*half .. +3 (8 values, 2 per step)


// Every type below must also be in is_iq() (BF16: embed_type_supported): the host entry points refuse the others,
// so the default is unreachable.


// flat: superblock i -> y + 256 i

// gate/up: superblock i of a role matrix (n_embd/256 per row) -> interleaved row 2r + parity


// the types dq_dispatch dequantizes
bool is_iq(int t) {
    return t == 16 || t == 17 || t == 18 || t == 19 || t == 20 || t == 21 || t == 22 || t == 23 || t == 29 || t == 42 || t == 10 || t == 11 ||
           t == 12 || t == 13 || t == 14 || t == 7 || t == 6 || t == 2 || t == 3 || t == 8 || t == 40 || t == 144 || t == 145 || t == 146 || t == 147 || t == 148 || t == 149;
}
// values per block of the types the grouped expert kernels take (0 = none)
int gu_qk(int t) {
    switch (t) {
#define STRATA_QK(T) case T: return Fmt<T>::qk;
        STRATA_GU_FMTS(STRATA_QK)
#undef STRATA_QK
        default: return 0;
    }
}
// the calls a gate/up row of n_embd values takes (Fmt<T>::ipb per qk values); 0 for a type outside the list
int gu_calls(int t, int64_t n_embd) {
    switch (t) {
#define STRATA_GC(T) case T: return (int) ((n_embd / Fmt<T>::qk) * Fmt<T>::ipb);
        STRATA_GU_FMTS(STRATA_GC)
#undef STRATA_GC
        default: return 0;
    }
}
int d_qk(int t) {
    switch (t) {
#define STRATA_QK(T) case T: return Fmt<T>::qk;
        STRATA_D_FMTS(STRATA_QK)
#undef STRATA_QK
        default: return 0;
    }
}
bool gu_split(int t) {
    switch (t) {
#define STRATA_SP(T) case T: return kSplit<T> && !split_off<T>();
        STRATA_GU_FMTS(STRATA_SP)
#undef STRATA_SP
        default: return false;
    }
}

bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}
// STRATA_OLD_IQ_MMVQ=1 keeps the per-column kernels (bitwise equal to the new ones; kept for A/B timing)
bool g_old_kernels = env_on("STRATA_OLD_IQ_MMVQ");
bool g_no_sub16_gu = env_on("STRATA_NO_SUB16_GU");
// STRATA_IQ_STAGE_GRID=0 disables staging 64-bit i-quant codebook tables into shared memory
bool g_stage_grid = [] {
    const char* v = std::getenv("STRATA_IQ_STAGE_GRID");
    return v == nullptr || v[0] == '\0' || v[0] != '0';
}();
// The single-matrix mmvq (128-thread blocks, one per 4 rows) pays the 2-8 KB staging per block: on the RTX 5070 its
// IQ2_XS / IQ2_S / IQ1_M calls were 10-20% slower staged at 3-8 columns (iq_multi_parity --bench), while the grouped
// expert kernels gain.  So mmvq stages only with STRATA_IQ_STAGE_GRID_MMVQ=1 (bitwise the same either way).
bool g_stage_grid_mmvq = g_stage_grid && [] {
    const char* v = std::getenv("STRATA_IQ_STAGE_GRID_MMVQ");
    return v != nullptr && v[0] == '1';
}();
// IQ3_XXS's and IQ3_S's codebooks and sign-mask tables staged in shared memory by the grouped expert kernels (the
// single-matrix mmvq does not): bitwise the same either way.  OPT-IN: STRATA_IQ_STAGE_TABLES=1.  The PR (#1424) made it
// the default on compute capability 6.0 (GP100: no __dp4a, these kernels decode-bound at 70-140 GB/s); on a Tesla P100
// (IQ3_XXS and IQ3_S packs, 5-6 interleaved pairs each) the decode was 0.97-1.03x of the unstaged kernels, noise, so
// it is not on by default.  On an RTX 3090 Ti, forced on, the IQ3_S layers took 3-13% longer.
bool stage_tables_on() {
    if (!g_stage_grid) return false;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_IQ_STAGE_TABLES");
        return v && v[0] && v[0] != '0';
    }();
    return on;
}

// The trellis types (Gyro: TQ2_T / TQK6 / TQK7) read a 4 KB int8 codebook with 8 random lookups per 16 weights.  The
// grouped expert kernels stage it in shared memory on compute capability 6.0 (Tesla P100: no dp4a, ~28 ALU ops per
// weight in the decode, the global lookups are replayed per distinct line) and leave it in global memory elsewhere
// (the newer cards' L1 absorbs it).  STRATA_TQ_STAGE=1 / 0 forces it either way; bitwise the same result both ways.
bool tq_stage_on() {
    static const int env = [] { const char* v = std::getenv("STRATA_TQ_STAGE"); return v != nullptr && v[0] != '\0' ? (v[0] != '0' ? 1 : 0) : -1; }();
    if (env >= 0) return env == 1 && g_stage_grid;
    return false;
}
// Everywhere but cc 6.0 (tq_stage_on) the trellis kernels stage the codebook too, and the 160-dot gate/up rows are 8-lane rows (4 per
// warp, 32 per block, row_dot_160_sub8) while the down rows are the staged 8-lane rows above: on an RTX 3060 (Gyro-M, 24 groups of one
// token) gate/up 221 -> 140 us and down 182 -> 86 us.  Bitwise the same sums as before.  STRATA_TQ_STAGE=0 or STRATA_TQ_SUB8=0 turn it off
// (CUDA only: the AMD builds keep the old kernels), STRATA_IQ_STAGE_GRID=0 as for every staged table.
bool tq_sub8_on() {
    return false;
}
// The 16-lane gate/up rows (64 calls a row) and the 8-lane down rows (16 calls) for the IQ expert packs of n_embd 2048 /
// expert FF 512 (ISTA-DASLab's GSQ-RCO Qwen4-35B-A3B GGUFs; kSub64Gu / kSub64Down): native_gu_multi_kernel's SUB64,
// native_gu_swiglu_kernel's XB = 64, native_down_multi_kernel's NV16_SUB8, and in mode 7 / 8 native_gu_fused_kernel's
// NV64_SUB16 and native_down_lds_kernel's NV16_SUB8.  The full-warp rows left the lanes of the 16-call down rows half idle;
// the sub-warp rows add the same calls in the same tree, so the outputs are bitwise the same (iq_multi_parity).  Measured
// on compute capability 8.6 (RTX 3060 Ti, GSQ-RCO-IQ3_XXS 256K A/B: new-code 164.4 -> 168.2 tok/s, cached-rewrite 256K
// Kept strictly opt-in (default off on all CUDA architectures, including sm_86) so the default path stays
// bitwise identical to #10198; STRATA_IQ_SUB64=1 turns it on for any CUDA card, =0 off. Never on HIP.
bool iq_sub64_on() {
    return false;
}
// the layer's gate/up (64 calls a row at n_embd 2048) and down (16 calls at FF 512) take those rows; launch_gu /
// launch_gu_swiglu / launch_down and native_expert_grouped's grids test the same functions, so kernel and grid agree
bool iq_sub64_gu(const NativeExpertLayout& L) {
    const int t = L.gu_type;
    return (t == 16 || t == 17 || t == 18 || t == 19 || t == 21 || t == 22 || t == 29) && L.n_embd == 2048 &&
           gu_split(t) && gu_calls(t, L.n_embd) == 64 && iq_sub64_on();
}
bool iq_sub64_d(const NativeExpertLayout& L) {
    const int t = L.d_type;
    return (t == 16 || t == 17 || t == 18 || t == 21 || t == 22) && L.n_ff == 512 && L.n_embd % 32 == 0 && iq_sub64_on();
}
// row chunks per block of the staged trellis gate/up and down kernels (STRATA_TQ_ROWCH, default 4)
int tq_row_chunks() {
    static const int n = [] {
        const char* v = std::getenv("STRATA_TQ_ROWCH");
        const int k = v != nullptr ? std::atoi(v) : 4;
        return k < 1 ? 1 : k > 32 ? 32 : k;
    }();
    return n;
}

template<int TY, bool STAGE_GRID = kStageIqGrid<TY>>
void launch_mmvq_multi_nc(strata::rt::Dim3 grid, strata::rt::Dim3 block, strata::rt::Stream s, const uint8_t* W, size_t rb, const block_q8_1* X,
                          float* y, int n_in, int n_out, int ncols) {
    switch (ncols) {
        case 1:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("mmvq_multi_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((block)), (size_t)(0), (::strata::rt::Stream)(s), W, rb, X, y, n_in, n_out, 1); break;
        case 2:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("mmvq_multi_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((block)), (size_t)(0), (::strata::rt::Stream)(s), W, rb, X, y, n_in, n_out, 2); break;
        case 3:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("mmvq_multi_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((block)), (size_t)(0), (::strata::rt::Stream)(s), W, rb, X, y, n_in, n_out, 3); break;
        case 4:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("mmvq_multi_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((block)), (size_t)(0), (::strata::rt::Stream)(s), W, rb, X, y, n_in, n_out, 4); break;
        case 5:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("mmvq_multi_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((block)), (size_t)(0), (::strata::rt::Stream)(s), W, rb, X, y, n_in, n_out, 5); break;
        case 6:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("mmvq_multi_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((block)), (size_t)(0), (::strata::rt::Stream)(s), W, rb, X, y, n_in, n_out, 6); break;
        default:
            if (ncols <= 1)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("mmvq_multi_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((block)), (size_t)(0), (::strata::rt::Stream)(s), W, rb, X, y, n_in, n_out, ncols);
            else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("mmvq_multi_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((block)), (size_t)(0), (::strata::rt::Stream)(s), W, rb, X, y, n_in, n_out, ncols);
            break;
    }
}

template<int TY>
void launch_mmvq(const uint8_t* W, size_t rb, const block_q8_1* X, float* y, int n_in, int n_out, int ncols,
                 strata::rt::Stream s) {
    const strata::rt::Dim3 grid((unsigned) ((n_out + 3) / 4)), block(32, 4);
    if constexpr (!kSplit<TY>)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("mmvq_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((block)), (size_t)(0), (::strata::rt::Stream)(s), W, rb, X, y, n_in, n_out, ncols);
    else if (g_old_kernels || split_off<TY>())  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("mmvq_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((block)), (size_t)(0), (::strata::rt::Stream)(s), W, rb, X, y, n_in, n_out, ncols);
    else if constexpr (kStageIqGrid<TY>) {
        if (!g_stage_grid_mmvq) {
            launch_mmvq_multi_nc<TY, false>(grid, block, s, W, rb, X, y, n_in, n_out, ncols);
            return;
        }
        launch_mmvq_multi_nc<TY, true>(grid, block, s, W, rb, X, y, n_in, n_out, ncols);
    } else {
        launch_mmvq_multi_nc<TY, false>(grid, block, s, W, rb, X, y, n_in, n_out, ncols);
    }
}


// ---------------------------------------------------------------- S26 STRATA_EXPERT_V2=1 (opt-in): IQ3_S gate/up + IQ4_NL down
// Bitwise equal to native_gu_multi_kernel / native_down_multi_kernel (S26 harness, real UD-IQ4_XS expert blobs, T 1-3,
// memcmp of every output): each row's lane sums and warp_sum are the same; a warp interleaves RPW rows (more loads in
// flight) and reads the chunk's activation rows from LDS and, for IQ3_S, the grid table from LDS (the same values).
#define STRATA_NT_LOAD(p) __builtin_nontemporal_load(p)




template<int TY, bool NT> struct S26Split;
template<bool NT> struct S26Split<21, NT> {   // IQ3_S: Split<21>::load with the loads made explicit
    using W = Split<21>::W;
    
    
};
template<bool NT> struct S26Split<20, NT> {   // IQ4_NL
    using W = Split<20>::W;
    
    
};

// S26 v13+: v6 (4 interleaved rows per warp) with the IQ3_S grid table (LT) and / or the chunk's activation rows (LX)
// read from LDS: the same table values and the same q8_1 bytes, so the same arithmetic and bits.
struct S26IQ3S {   // Split<21>::load with the grid from `grid` (LT) or iq3s_grid itself
    using W = Split<21>::W;
    
};

constexpr int S26_XMAX = 2560 / 32;   // q8_1 blocks of one activation row (n_embd 2560)

// S26 BAL: step I of a warp's RPW x NI items (item p = 32 I + lane): rows QA / QB (lanes >= THR take QB)
template<int I, int NI, int RPW> struct S26Bal {
    static constexpr int P0 = 32 * I, QA = P0 / NI, QB0 = (P0 + 31) / NI, QB = QB0 < RPW ? QB0 : RPW - 1;
    static constexpr int THR = (QA + 1) * NI - P0;
    static_assert(NI >= 32, "a step spans at most two rows");
};



constexpr int S26_HMAX = 640 / 32;    // q8_1 blocks of one SwiGLU row (n_ff 640)




// S26: swiglu_entries_kernel + quantize_q8_1_kernel in one launch (the same h expression, then the same block quantizer,
// contraction off so the product cannot fuse into the first sum); h is still written (it is the scratch the old pair used)

template<bool LT, bool LX, int RG, int RD, bool SL = false, bool FQ = false, bool TS = false, int BD = 0>
void s26_launch_l(const NativeExpertLayout& L, int64_t cap_groups, strata::rt::Stream s, const unsigned long long* grp_ptr,
                  const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                  const block_q8_1* X, float* gate, float* up, float* h, block_q8_1* hq, float* out, long long nh) {
    const strata::rt::Dim3 ggu((unsigned) (2 * L.n_ff / (GU_ROWS * RG)), (unsigned) cap_groups);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s26_gu_l_kernel"), ::strata::rt::to_dim3((ggu)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    if (FQ) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s26_swiglu_q8_1_kernel"), ::strata::rt::to_dim3(((unsigned) ((nh + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), gate, up, h, hq, nh);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_swiglu_entries_kernel_v0), ::strata::rt::to_dim3(((unsigned) ((nh + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), gate, up, h, nh);
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_quantize_q8_1_kernel_v0), ::strata::rt::to_dim3(((unsigned) ((nh + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), h, hq, nh);
    }
    const strata::rt::Dim3 gd((unsigned) (L.n_embd / (8 * RD)), (unsigned) cap_groups);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s26_down_l_kernel"), ::strata::rt::to_dim3((gd)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}
// ---------------------------------------------------------------- stream B: UD-Q4_K_XL grouped decode experts
// STRATA_EXPERT_V2K=1: s26_gu_l_kernel / s26_down_l_kernel's structure (4 interleaved rows per warp, the chunk's q8_1
// activation rows in LDS, SwiGLU + q8_1 fused, optionally STRATA_TSUM's transposed butterfly) for Q4_K / Q5_K gate/up
// and Q5_1 / Q8_0 down, which otherwise run native_gu_kernel / native_down_kernel (one entry at a time, the weight
// words re-read per column).  Each Fmt<TY>::dot is split into S27<TY>::load (everything that depends on the weight) and
// apply (the activation words and the same integer / float expression), the same impl functions, so a row's lane-strided
// k order, its terms and warp_sum are the old kernels': every output is bitwise the old one's (iq harness, memcmp).





template<int TG, int TD, bool LX, int RG, int RD, bool TS>
void s27_launch(const NativeExpertLayout& L, int64_t cap_groups, strata::rt::Stream s, const unsigned long long* grp_ptr,
                const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                const block_q8_1* X, float* gate, float* up, float* h, block_q8_1* hq, float* out, long long nh) {
    const strata::rt::Dim3 ggu((unsigned) (2 * L.n_ff / (GU_ROWS * RG)), (unsigned) cap_groups);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s27_gu_kernel"), ::strata::rt::to_dim3((ggu)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s26_swiglu_q8_1_kernel"), ::strata::rt::to_dim3(((unsigned) ((nh + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), gate, up, h, hq, nh);
    const strata::rt::Dim3 gd((unsigned) (L.n_embd / (8 * RD)), (unsigned) cap_groups);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s27_down_kernel"), ::strata::rt::to_dim3((gd)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}
template<int TG, int TD>
void s27_launch_ts(bool ts, const NativeExpertLayout& L, int64_t cap_groups, strata::rt::Stream s,
                   const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                   const int32_t* ent_dst, const int32_t* ent_tok, const block_q8_1* X, float* gate, float* up, float* h,
                   block_q8_1* hq, float* out, long long nh) {
    if (ts) s27_launch<TG, TD, true, 4, 4, true>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h, hq, out, nh);
    else s27_launch<TG, TD, true, 4, 4, false>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h, hq, out, nh);
}

// ---- EXPDEC launch: knobs, shapes, rows per block
int env_int_or(const char* name, int dflt) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' ? std::atoi(v) : dflt;
}
// read at first use (not at load), so a per-architecture default set at start (nv_defaults.hpp) is seen; native_expert_set_expdec overrides
int g_expdec = -1;
int expdec_mode() { if (g_expdec < 0) g_expdec = env_on("STRATA_EXPDEC") ? 1 : 0; return g_expdec; }
int g_expdec_r = env_int_or("STRATA_EXPDEC_R", 1);          // gate/up rows per lane: 1, 2 (bench: R=1 wins on the 2080 Ti)
int g_expdec_dr = env_int_or("STRATA_EXPDEC_DR", 4);        // down rows per lane: 1, 2, 4 (Q2_0: R=4 wins on both cards)
int g_expdec_minb = env_int_or("STRATA_EXPDEC_MINB", STRATA_EXPDEC_MINB);   // gate/up __launch_bounds__ min blocks: 2 (<= 128 regs) or 4 (<= 64)
int g_expdec_d20 = env_int_or("STRATA_EXPDEC_D20", 0);      // 1: EXPDEC also for the IQ4_NL down (bench: no gain, default kernel)
// 1: EXPDEC for the down too (Q2_0; IQ4_NL with _D20).  Default 0: in the engine (nsys of a 131k decode on a 2080 Ti) the Q2_0 down
// with EXPDEC was ~10% slower than the default kernel although the bench alone had it at 0.78.  Read at first use, so a per-architecture
// default set at start (arch_defaults.cpp: gfx12) is seen; native_expert_set_expdec_params overrides.
int g_expdec_down = -1;
int expdec_down_on() { if (g_expdec_down < 0) g_expdec_down = env_int_or("STRATA_EXPDEC_DOWN", 0) != 0 ? 1 : 0; return g_expdec_down; }
int g_expdec_rb = env_int_or("STRATA_EXPDEC_RB", 0);        // gate/up rows per block (0 = auto)
int g_expdec_drb = env_int_or("STRATA_EXPDEC_DRB", 0);      // down rows per block (0 = auto)
int g_expdec_minblk = env_int_or("STRATA_EXPDEC_MINBLK", 800);   // auto: the most rows per block that keep this many blocks
int expdec_r() { return g_expdec_r == 2 ? 2 : 1; }
int expdec_dr() { return g_expdec_dr == 1 || g_expdec_dr == 2 ? g_expdec_dr : 4; }

bool expdec_gu_ok(const NativeExpertLayout& L) {
    const bool fmt = L.gu_type == 16 || L.gu_type == 17 || L.gu_type == 18 || L.gu_type == 21 || L.gu_type == 22;
    // the 64-block tile exists for the q4_lite shape; the paths of STRATA_Q4_OPT are on only where q4_opt_enabled() says so (on HIP the
    // STRATA_RDNA23 cards): any other card keeps the old test, which a 2048-wide row never passed
    if (!strata::core::q4_opt_enabled()) return false;
    return fmt && L.had_block == 0 && L.tail_off == 0 && L.n_embd == 32 * ED_XB && L.n_ff % 64 == 0 && L.n_ff > 0;
}
bool expdec_down_ok(const NativeExpertLayout& L) {
    const bool iq_ok = (ED_HB == 16) && (L.d_type == 18 || L.d_type == 21 || L.d_type == 22) && strata::core::q4_opt_enabled();
    const bool legacy_ok = (ED_HB == 20) && ((L.d_type == 20 && g_expdec_d20) || L.d_type == 42);
    return expdec_down_on() && L.had_block == 0 && L.tail_off == 0 && (iq_ok || legacy_ok) && L.n_ff == 32 * ED_HB && L.n_embd % 128 == 0 &&
           L.n_embd > 0;
}
// rows per block: `knob` rounded up to the rows per pass, or (0) doubled from one pass while ceil(nrow / rb) x
// cap_groups blocks stay >= g_expdec_minblk (cap_groups: the launch's group rows; every block row g >= n_groups returns)
int expdec_rows_per_block(int nrow, int rpp, int64_t cap_groups, int knob) {
    if (knob > 0) {
        int rb = (knob + rpp - 1) / rpp * rpp;
        return rb > nrow ? nrow : rb;
    }
    int rb = rpp;
    const int64_t cap = cap_groups > 0 ? cap_groups : 1;
    while (rb * 2 <= nrow && ((int64_t) ((nrow + 2 * rb - 1) / (2 * rb))) * cap >= g_expdec_minblk) rb *= 2;
    return rb;
}

template<int TG, int R, int MINB>
void expdec_gu_r(int64_t gy, int64_t cap_groups, strata::rt::Stream s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L,
                 float* gate, float* up) {
    const int nrow = 2 * (int) L.n_ff;
    const int rb = expdec_rows_per_block(nrow, 16 * R, cap_groups, g_expdec_rb);
    const strata::rt::Dim3 grid((unsigned) ((nrow + rb - 1) / rb), (unsigned) gy);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("expdec_gu_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, rb);
}
template<int TG>
void expdec_gu_t(int64_t gy, int64_t cap_groups, strata::rt::Stream s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L,
                 float* gate, float* up) {
    const bool b4 = g_expdec_minb >= 4;
    if (expdec_r() == 2) {
        if (b4) expdec_gu_r<TG, 2, 4>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else expdec_gu_r<TG, 2, 2>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    } else {
        if (b4) expdec_gu_r<TG, 1, 4>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else expdec_gu_r<TG, 1, 2>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    }
}
// One line on stderr per (role, format, taken or not), the first time STRATA_EXPDEC=1 meets it: the proof in the
// engine's log that the EXPDEC kernels are the ones launched (or captured into the window's graph), with the
// choices in force.
void expdec_note(const NativeExpertLayout& L, bool gu, bool taken, strata::rt::Stream s, int64_t gy, int64_t cap_groups) {
    static bool seen[2][64][2] = {};
    const int ty = gu ? L.gu_type : L.d_type;
    if (ty < 0 || ty >= 64 || seen[gu ? 0 : 1][ty][taken ? 1 : 0]) return;
    seen[gu ? 0 : 1][ty][taken ? 1 : 0] = true;
    strata::rt::CaptureStatus cs = strata::rt::CaptureStatusNone;
    (void) strata::rt::stream_is_capturing(s, &cs);
    int dev = -1;
    (void) strata::rt::get_device(&dev);
    if (!taken) {
        std::fprintf(stderr, "strata expdec: CUDA%d %s type %d (n_embd %lld, n_ff %lld) not covered: the default kernel runs\n", dev,
                     gu ? "gate/up" : "down", ty, (long long) L.n_embd, (long long) L.n_ff);
        return;
    }
    if (gu) {
        const int R = expdec_r(), rb = expdec_rows_per_block(2 * (int) L.n_ff, 16 * R, cap_groups, g_expdec_rb);
        std::fprintf(stderr, "strata expdec: CUDA%d gate/up type %d: expdec_gu_kernel R %d MINB %d, %d rows per block, grid %d x %lld "
                             "(cap %lld groups)%s\n", dev, ty, R, g_expdec_minb >= 4 ? 4 : 2, rb, (2 * (int) L.n_ff + rb - 1) / rb,
                     (long long) gy, (long long) cap_groups, cs != strata::rt::CaptureStatusNone ? ", captured into a graph" : "");
    } else {
        const int R = expdec_dr(), lanes = ty == 20 ? 8 : 16;
        const int rb = expdec_rows_per_block((int) L.n_embd, (256 / lanes) * R, cap_groups, g_expdec_drb);
        std::fprintf(stderr, "strata expdec: CUDA%d down type %d: expdec_down_kernel R %d, %d rows per block, grid %d x %lld "
                             "(cap %lld groups)%s\n", dev, ty, R, rb, ((int) L.n_embd + rb - 1) / rb, (long long) gy,
                     (long long) cap_groups, cs != strata::rt::CaptureStatusNone ? ", captured into a graph" : "");
    }
}

// false: EXPDEC is off or does not take this layout (the caller launches the default kernels)
bool expdec_gu(const NativeExpertLayout& L, int64_t gy, int64_t cap_groups, strata::rt::Stream s, const unsigned long long* grp_ptr,
               const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, float* gate,
               float* up) {
    if (!expdec_mode() || g_old_kernels) return false;
    if (!expdec_gu_ok(L)) { expdec_note(L, true, false, s, gy, cap_groups); return false; }
    expdec_note(L, true, true, s, gy, cap_groups);
    switch (L.gu_type) {
        case 16: expdec_gu_t<16>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 17: expdec_gu_t<17>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 18: expdec_gu_t<18>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 21: expdec_gu_t<21>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        default: expdec_gu_t<22>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
    }
    return true;
}
template<int TD, int R>
void expdec_down_r(int64_t gy, int64_t cap_groups, strata::rt::Stream s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                   const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L, float* out) {
    constexpr int LANES = TD == 20 ? 8 : 16;
    const int nrow = (int) L.n_embd;
    const int rb = expdec_rows_per_block(nrow, (256 / LANES) * R, cap_groups, g_expdec_drb);
    const strata::rt::Dim3 grid((unsigned) ((nrow + rb - 1) / rb), (unsigned) gy);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("expdec_down_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, rb);
}
template<int TD>
void expdec_down_t(int64_t gy, int64_t cap_groups, strata::rt::Stream s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                   const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L, float* out) {
    switch (expdec_dr()) {
        case 1: expdec_down_r<TD, 1>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 2: expdec_down_r<TD, 2>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        default: expdec_down_r<TD, 4>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
    }
}
bool expdec_down(const NativeExpertLayout& L, int64_t gy, int64_t cap_groups, strata::rt::Stream s, const unsigned long long* grp_ptr,
                 const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, float* out) {
    if (!expdec_mode() || g_old_kernels) return false;
    if (!expdec_down_ok(L)) { expdec_note(L, false, false, s, gy, cap_groups); return false; }
    expdec_note(L, false, true, s, gy, cap_groups);
    switch (L.d_type) {
        case 20: expdec_down_t<20>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 42: expdec_down_t<42>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 18: expdec_down_t<18>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 21: expdec_down_t<21>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 22: expdec_down_t<22>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        default: return false;
    }
    return true;
}

// STRATA_SM86_DOWN_WS (opt-in, default 0 = off): bit-exact sm_86 down kernels for n_ff=640:
//   =1 or =6: IQ4_NL (20) -> sm86_down_iq4nl_clean_kernel (rb=32, 0 stack spill); Q2_0 (42) -> expdec_down_kernel<42,2> (rb=64)
//   =5:       Q2_0-only (expdec_down_kernel<42,2>, rb=64), leaving IQ4_NL on default
int sm86_down_ws_mode() {
    static const int mode = [] {
        const int v = env_int_or("STRATA_SM86_DOWN_WS", 0);
        return (v == 1 || v == 5 || v == 6) ? v : 0;
    }();
    return mode;
}
bool sm86_down_ws_ok(const NativeExpertLayout& L) {
    return (L.d_type == 20 || (L.d_type == 42 && L.n_embd % 2 == 0)) && L.n_ff == 32 * ED_HB && L.n_embd > 0 &&
           L.had_block == 0 && L.d_row == (size_t) (L.d_type == 20 ? 360 : 180);
}
void sm86_down_ws_note(const NativeExpertLayout& L, int mode, strata::rt::Stream s, int64_t gy, int64_t cap_groups) {
    static bool seen[64] = {};
    if (L.d_type < 0 || L.d_type >= 64 || seen[L.d_type]) return;
    seen[L.d_type] = true;
    strata::rt::CaptureStatus cs = strata::rt::CaptureStatusNone;
    (void) strata::rt::stream_is_capturing(s, &cs);
    int dev = -1;
    (void) strata::rt::get_device(&dev);
    const int rb = L.d_type == 20 ? 32 : 64;
    const char* kname = L.d_type == 20 ? "sm86_down_iq4nl_clean_kernel" : "expdec_down_kernel<42,2>";
    std::fprintf(stderr, "strata sm86-down-ws: CUDA%d down type %d: %s (mode=%d rb=%d), grid %d x %lld (cap %lld)%s\n",
                 dev, L.d_type, kname, mode, rb, ((int) L.n_embd + rb - 1) / rb, (long long) gy, (long long) cap_groups,
                 cs != strata::rt::CaptureStatusNone ? ", captured into a graph" : "");
}
bool sm86_down_ws(const NativeExpertLayout& L, int64_t gy, int64_t cap_groups, strata::rt::Stream s,
                  const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                  const int32_t* ent_dst, const block_q8_1* hq, float* out) {
    const int mode = sm86_down_ws_mode();
    if (mode == 0 || g_old_kernels || g_no_sub16_gu || !sm86_down_ws_ok(L)) return false;
    if (mode == 5 && L.d_type != 42) return false;
    sm86_down_ws_note(L, mode, s, gy, cap_groups);
    if (L.d_type == 20) {
        const strata::rt::Dim3 grid((unsigned) ((L.n_embd + 31) / 32), (unsigned) gy);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("sm86_down_iq4nl_clean_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    } else {
        const strata::rt::Dim3 grid((unsigned) ((L.n_embd + 63) / 64), (unsigned) gy);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("expdec_down_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, 64);
    }
    return true;
}

template<int TG>
void launch_gu(strata::rt::Dim3 grid, strata::rt::Stream s, const unsigned long long* grp_ptr, const int32_t* grp_start,
               const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L,
               float* gate, float* up) {
    // the sub-16 rows (row_dot_80_sub16) assume 80 dots per row: (n_embd / qk) * ipb == 80. The APR trellis types
    // (qk 128, ipb 8: 160 dots at n_embd 2560) take the full-warp multi kernel, as before the sub-16 kernels.
    const bool g_no_sub16_gu = ::strata::kernels::g_no_sub16_gu || (L.n_embd / Fmt<TG>::qk) * Fmt<TG>::ipb != 80;
    if constexpr (!kSplit<TG>)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_gu_kernel_v0<TG>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    else if (g_old_kernels || split_off<TG>())  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_gu_kernel_v0<TG>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    else if constexpr (kStageIqGrid<TG>) {
        if constexpr (TG == 144 || TG == 145) {   // tq_sub8_on: the 8-lane trellis rows, 32 rows a block
            if (tq_sub8_on() && (L.n_embd / Fmt<TG>::qk) * Fmt<TG>::ipb == 160) {
                strata::rt::Dim3 g8 = grid;
                g8.x = (unsigned) ((2 * L.n_ff + 31) / 32);
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_multi_kernel"), ::strata::rt::to_dim3((g8)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
                return;
            }
        }
        if (!g_stage_grid || ((TG == 18 || TG == 21) && !stage_tables_on()) || (kTqType<TG> && !tq_stage_on())) {
            if (g_no_sub16_gu)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_multi_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_multi_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
        strata::rt::Dim3 sg = grid;
        if constexpr (kTqType<TG>) sg.x = (grid.x + tq_row_chunks() - 1) / tq_row_chunks();   // the staged codebook is paid once per chunks
        if (g_no_sub16_gu)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_multi_kernel"), ::strata::rt::to_dim3((sg)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_multi_kernel"), ::strata::rt::to_dim3((sg)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    } else {
        if (g_no_sub16_gu)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_multi_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_multi_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    }
}

// 147-verify: STRATA_GU_SWIGLU=1 runs gate/up, SwiGLU and the q8_1 blocks as native_gu_swiglu_kernel, where launch_gu would
// run native_gu_multi_kernel's 16-lane path (n_embd 2560, the split formats); bitwise the same hq.  Unset: on for a compute
// capability 12.0 card (sm120_series.hpp; RTX PRO 5000, 6 pairs: decode +0.6% story, +0.9% code, +0.5% 8K, 6/6 each, the
// same tokens), off elsewhere; STRATA_GU_SWIGLU=0 turns it off.
bool gu_swiglu_on() {
    static const int env = [] { const char* v = std::getenv("STRATA_GU_SWIGLU"); return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    return false;
}
template<int TG>
bool launch_gu_swiglu(const NativeExpertLayout& L, int64_t gy, strata::rt::Stream s, const unsigned long long* grp_ptr,
                      const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X,
                      block_q8_1* hq) {
    if constexpr (!kSplit<TG>) {
        return false;
    } else {
        if (g_old_kernels || split_off<TG>() || g_no_sub16_gu || L.had_block != 0 || L.n_ff % 32 != 0 || L.n_ff <= 0) return false;
        const strata::rt::Dim3 grid((unsigned) (L.n_ff / 32), (unsigned) gy);
        bool stage = false;
        if constexpr (kStageIqGrid<TG>) stage = g_stage_grid && !((TG == 18 || TG == 21) && !stage_tables_on()) && !(kTqType<TG> && !tq_stage_on());
        if (L.n_embd != 2560) return false;
        // the 16-lane rows assume 80 dots a row (as launch_gu): the 256-value K-quants and the APR trellis types (TQ2_T /
        // TQK6 gate/up: qk 128, ipb 8) have 160 at n_embd 2560 and take launch_gu's full-warp multi kernel.  Gyro-S (TQK6
        // gate/up) went through here on every 12.0 card from 147-verify on: half of each gate/up row, looping answers.
        if ((L.n_embd / Fmt<TG>::qk) * Fmt<TG>::ipb != 80) return false;
        if constexpr (kStageIqGrid<TG>) {
            if (stage)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_swiglu_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((512)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
            else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_swiglu_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((512)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
        } else {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_swiglu_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((512)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
        }
        return true;
    }
}

template<int TD>
void launch_down(strata::rt::Dim3 grid, strata::rt::Stream s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L,
                 float* out) {
    if constexpr (!kSplit<TD>)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_down_kernel_v0<TD>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else if (g_old_kernels || split_off<TD>())  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_down_kernel_v0<TD>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else if constexpr (kTqType<TD>) {   // the trellis down types: the codebook staged where tq_stage_on() or tq_sub8_on()
        if (tq_stage_on() || tq_sub8_on()) {
            if (g_no_sub16_gu)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_down_multi_kernel_v0<TD, false, true>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            else  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_down_multi_kernel_v0<TD, true, true>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        }
        else  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_down_multi_kernel_v0<TD, true, false>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
    else if (g_no_sub16_gu)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_down_multi_kernel_v0<TD, false>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_down_multi_kernel_v0<TD, true>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}
// ---------------------------------------------------------------- STRATA_DOWN_WS: the decode down projection, staged
// (opt-in, default off; cc 6.0 only).  native_down_multi_kernel's IQ4_NL (K 40, n_ff 640) and Q2_0 (K 20) rows read each
// weight as 2-byte loads, an item at a time, straight from global memory, and a block (32 / 16 rows) waits on that.
// Here a block copies its rows (IQ4_NL 32, Q2_0 64: 11,520 bytes) into shared memory with 16-byte loads - one round
// trip, all in flight - reads the plan words before the group test and the entries' destination rows before the weights
// land, and then runs the production row dots on the copy: the same 8 / 16-lane sub-warp, lane t, items, float
// expressions and order (row_dot_40_sub8 / row_dot_20_sub16: s += item t (+ t + 32), s16, s8, s24, the __fadd_rn's,
// xor 4..1 / 8..1, * sd).  Two integer-only changes inside an item: the dp4a emulation's byte products are taken from
// the table lookup's bytes with vmad byte selectors (no interleaving byte_perm), and IQ4_NL's lookup uses raw prmt
// selectors (bit 3, sign replicate, only touches the bytes the low/high merge drops; lhsi's nibbles are 0..7, so no
// 0x7777 masks).  An item's int32 sum is the sum of the same int8 x int8 products, so every output is bit for bit
// native_down_multi_kernel's (memcmp equal on all 48 layers of the Swift 1.5 IQ3_S pack, all 512 experts, 1-6
// entries a group and T = 1..4 plans; native_expert_bench checks it against mode 0 and mode 8 by output hash).
#define STRATA_DOWN_WS_BUILT 0


// ---------------------------------------------------------------- STRATA_EXPERT_NIBBLE: gate/up on 4-bit slots
// (opt-in, default off; strata/core/expert_nibble.hpp has the slot layout and the item code).  A converted layer's
// VRAM slot holds each 32-weight item of a gate/up row as 16 bytes of 4-bit codes (one 16-byte load), its integer
// scale byte and the superblock's fp16 d bit for bit; the kernels below decode an item into the production
// Split<TG>::W (or IQ3_S's offset form) with 1-4 instructions per four weights instead of the codebook lookups, then
// run the production integer chain and float tail in the production lane / item / addition order (row_dot_80_sub16:
// k = t, t+32, t+64 into s, t+16, t+48 into s16, __fadd_rn, xor 8, 4, 2, 1), so every gate / up value is bit for bit
// native_gu_multi_kernel<TG, *, true>'s.  Two skeletons in the shape of native_gu_multi_kernel (grid (80, gy), 256
// threads, 16 lanes a row, a group's entries GRP_NC at a time, the group stride):
//   S  the entries' q8_1 blocks staged in shared memory, each item's code loaded and decoded where it is used, the
//      production apply on it (IQ3_S: v = 2u - 15 restored per byte - no sum of x)
//   P  the lane's five items' codes, scales and d loaded before the staging (in flight during it), the entries' qs
//      words staged as 16-byte rows and ds as a float, the production chain written out on the registers (IQ3_S:
//      sumi = 2 dot(u, x) - 15 sum(x) with sum(x) from the staged words: the same int32)
// Then the load-time transcoder, the GGUF rebuild (the start-up check and the prompt path's gather) and the slot hash.
// Built only with STRATA_EXPERT_NIBBLE_BUILT (a CUDA build with STRATA_EXPERIMENTAL_SM60); elsewhere a gu_nib layout
// stops in native_expert_grouped, and the switch is refused at start.

// STRATA_EXPERT_NIBBLE: whether a layout's gate/up is a converted slot's 4-bit codes (constant false in a build
// without the kernels, so its dispatch below is today's code)
constexpr bool nib_layout(const NativeExpertLayout& L) {
    static_cast<void>(L);
    return false;
}

}  // namespace

void iq_set_old_kernels(bool old) { g_old_kernels = old; }
bool iq_old_kernels() { return g_old_kernels; }

bool iq_supported(int t) noexcept { return is_iq(t); }
// BF16 and Q6_K: embedding only (dq_dispatch has them; no expert or prompt-path kernels take them)
bool embed_type_supported(int t) noexcept { return is_iq(t) || t == 30 || t == 14; }

size_t iq_row_bytes(int t, int64_t n) noexcept {
    switch (t) {
        case 16: return (size_t) (n / 256) * sizeof(block_iq2_xxs);
        case 17: return (size_t) (n / 256) * sizeof(block_iq2_xs);
        case 18: return (size_t) (n / 256) * sizeof(block_iq3_xxs);
        case 20: return (size_t) (n / 32) * sizeof(block_iq4_nl);
        case 21: return (size_t) (n / 256) * sizeof(block_iq3_s);
        case 22: return (size_t) (n / 256) * sizeof(block_iq2_s);
        case 19: return (size_t) (n / 256) * sizeof(block_iq1_s);
        case 29: return (size_t) (n / 256) * sizeof(block_iq1_m);
        case 23: return (size_t) (n / 256) * sizeof(block_iq4_xs);
        case 10: return (size_t) (n / 256) * sizeof(block_q2_K);
        case 11: return (size_t) (n / 256) * sizeof(block_q3_K);
        case 42: return (size_t) (n / 64) * sizeof(block_q2_0);
        case 12: return (size_t) (n / 256) * sizeof(block_q4_K);
        case 13: return (size_t) (n / 256) * sizeof(block_q5_K);
        case 14: return (size_t) (n / 256) * sizeof(block_q6_K);
        case 7: return (size_t) (n / 32) * sizeof(block_q5_1);
        case 6: return (size_t) (n / 32) * sizeof(block_q5_0);
        case 2: return (size_t) (n / 32) * sizeof(block_q4_0);
        case 3: return (size_t) (n / 32) * sizeof(block_q4_1);
        case 40: return (size_t) (n / 64) * sizeof(block_nvfp4);
        case 8: return (size_t) (n / 32) * sizeof(block_q8_0);
        case 30: return (size_t) n * 2;   // BF16: the token embedding only (iq_embed_rows, iq_dequant_f32)
        case 144: return (size_t) (n / 128) * sizeof(block_tq2_t);   // APR trellis types
        case 145: return (size_t) (n / 128) * sizeof(block_tqk6);
        case 146: return (size_t) (n / 128) * sizeof(block_tqk7);
        case 147: return (size_t) (n / 128) * sizeof(block_tqp5);
        case 148: return (size_t) (n / 128) * sizeof(block_tqp6);
        case 149: return (size_t) (n / 128) * sizeof(block_tqp7);
        default: return 0;
    }
}

void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    const long long n = (long long) n_rows * n_cols;
    if (n <= 0) return;
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_quantize_q8_1_kernel_v0), strata::rt::Dim3((unsigned) ((n + 255) / 256)), strata::rt::Dim3(256), 0, (strata::rt::Stream) stream,
               x, (block_q8_1*) y, n);
    check("quantize_q8_1_rows");
}

void iq_mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const size_t rb = iq_row_bytes(t, n_in);
    strata::rt::Stream s = (strata::rt::Stream) stream;
    const auto* W = (const uint8_t*) w;
    const auto* X = (const block_q8_1*) x_q8_1;
    switch (t) {
#define STRATA_MMVQ(T) case T: launch_mmvq<T>(W, rb, X, y, n_in, n_out, ncols, s); break;
        STRATA_MMVQ_FMTS(STRATA_MMVQ)
#undef STRATA_MMVQ
        default: std::fprintf(stderr, "iq_mmvq: type %d is not supported\n", t); std::exit(1);
    }
    check("iq_mmvq");
}

namespace {






bool launch_dequant_flat_f16_r9700(int t, const void* src, int64_t n_sb, __half* dst, strata::rt::Stream st) {
    const unsigned grid = (unsigned) ((n_sb + 7) / 8);
    switch (t) {
        case 16:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_flat_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), src, dst, n_sb); return true;
        case 17:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_flat_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), src, dst, n_sb); return true;
        case 18:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_flat_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), src, dst, n_sb); return true;
        case 21:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_flat_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), src, dst, n_sb); return true;
        case 22:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_flat_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), src, dst, n_sb); return true;
        case 29:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_flat_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), src, dst, n_sb); return true;
        case 12:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_flat_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), src, dst, n_sb); return true;
        case 13:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_flat_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), src, dst, n_sb); return true;
        case 14:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_flat_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), src, dst, n_sb); return true;
        case 8:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_flat_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), src, dst, n_sb); return true;
        default: return false;
    }
}

bool launch_dequant_gu_f16_r9700(int t, const void* gate, const void* up, int64_t per_row, int64_t n_sb, __half* dst, strata::rt::Stream st) {
    const strata::rt::Dim3 grid((unsigned) ((n_sb + 7) / 8), 2);
    switch (t) {
        case 16:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_gu_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), gate, up, per_row, n_sb, dst); return true;
        case 17:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_gu_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), gate, up, per_row, n_sb, dst); return true;
        case 18:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_gu_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), gate, up, per_row, n_sb, dst); return true;
        case 21:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_gu_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), gate, up, per_row, n_sb, dst); return true;
        case 22:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_gu_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), gate, up, per_row, n_sb, dst); return true;
        case 29:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_gu_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), gate, up, per_row, n_sb, dst); return true;
        case 12:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_gu_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), gate, up, per_row, n_sb, dst); return true;
        case 13:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_gu_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), gate, up, per_row, n_sb, dst); return true;
        case 14:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_gu_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), gate, up, per_row, n_sb, dst); return true;
        case 8:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dequant_gu_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), gate, up, per_row, n_sb, dst); return true;
        default: return false;
    }
}
}  // namespace

void iq_dequant_f16(int t, const void* src, int64_t n, uint16_t* dst, void* stream, const float* scale) {
    if (n % 256 != 0 || !is_iq(t)) { std::fprintf(stderr, "iq_dequant_f16: bad arguments\n"); std::exit(1); }
    static const bool r97_dq = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_DEQUANT", true);
    if (scale == nullptr && r97_dq && strata::core::r9700_pf_active() &&
        launch_dequant_flat_f16_r9700(t, src, n / 256, (__half*) dst, (strata::rt::Stream) stream)) {
        check("iq_dequant_f16");
        return;
    }
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_dequant_flat_kernel_v0<__half>), ::strata::rt::to_dim3(((unsigned) (n / 256))), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), t, src, (__half*) dst, scale);
    check("iq_dequant_f16");
}

namespace {

}  // namespace

void iq_embed_rows(int t, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok, int64_t n_embd,
                   float* out, void* stream) {
    if (n_tok <= 0) return;
    if (n_embd % 256 != 0 || !embed_type_supported(t)) { std::fprintf(stderr, "iq_embed_rows: bad arguments\n"); std::exit(1); }
    // grid.y is at most 65535: one row per token failed the launch ("invalid configuration argument") for a longer token
    // list.  The prompt path keeps its chunks under that (generate.cpp, #2743), so this guards other callers: the list is
    // launched in pieces of at most 65535 rows.  n_tok <= 65535 is the one launch as before.
    constexpr int64_t kMaxGridY = 65535;
    for (int64_t t0 = 0; t0 < n_tok; t0 += kMaxGridY) {
        const int64_t nt = std::min<int64_t>(kMaxGridY, n_tok - t0);
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_embed_rows_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) (n_embd / 256), (unsigned) nt))), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), t, (const uint8_t*) table, row_bytes, tokens + t0, n_embd, out + (size_t) t0 * (size_t) n_embd);
    }
    check("iq_embed_rows");
}

void iq_dequant_f32(int t, const void* src, int64_t n, float* dst, void* stream) {
    if (n % 256 != 0 || !embed_type_supported(t)) { std::fprintf(stderr, "iq_dequant_f32: bad arguments\n"); std::exit(1); }
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_dequant_flat_kernel_v0<float>), ::strata::rt::to_dim3(((unsigned) (n / 256))), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), t, src, dst, nullptr);
    check("iq_dequant_f32");
}

void iq_dequant_gu_f16(int t, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst, void* stream,
                       const float* tail) {
    // checked like the other entry points: an unknown type used to leave `dst` unwritten, a wrong prompt and no error
    if (n_embd % 256 != 0 || !is_iq(t)) { std::fprintf(stderr, "iq_dequant_gu_f16: type %d / %lld\n", t, (long long) n_embd); std::exit(1); }
    const int64_t per_row = n_embd / 256;
    static const bool r97_dq = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_DEQUANT", true);
    if (tail == nullptr && r97_dq && strata::core::r9700_pf_active() &&
        launch_dequant_gu_f16_r9700(t, gate, up, per_row, n_ff * per_row, (__half*) dst, (strata::rt::Stream) stream)) {
        check("iq_dequant_gu_f16");
        return;
    }
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_dequant_gu_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) (n_ff * per_row), 2))), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), t, gate, up, per_row,
                                                                                           (__half*) dst, tail);
    check("iq_dequant_gu_f16");
}

// A bad block is a pack or caller error (expert_layout_load already refuses a block that does not divide the expert
// widths): it exits with a message, like check() does for a failed launch.
namespace {
void hadamard_bad_block(const char* what, int block, int64_t width) {
    std::fprintf(stderr, "%s: Hadamard block %d is not a power of two in [2, 1024] dividing the row width %lld "
                         "(hadamard.txt's block and the expert widths disagree)\n", what, block, (long long) width);
    std::exit(1);
}
constexpr int64_t kHadamardMaxRows = 65535;   // gridDim.y
bool hadamard_block_ok(int block, int64_t width) {
    return block >= 2 && block <= 1024 && (block & (block - 1)) == 0 && width % block == 0;
}
}  // namespace

void hadamard_rows(const float* x, float* y, int64_t rows, int64_t width, int block, const float* signs, void* stream) {
    if (rows <= 0) return;
    if (!hadamard_block_ok(block, width)) hadamard_bad_block("hadamard_rows", block, width);
    // gridDim.y is limited to 65535: a prompt chunk's T * K rows (16K tokens x 10 experts) go up in slices
    for (int64_t r0 = 0; r0 < rows; r0 += kHadamardMaxRows) {
        const int64_t n = std::min<int64_t>(kHadamardMaxRows, rows - r0);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("hadamard_rows_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) (width / block), (unsigned) n))), ::strata::rt::to_dim3((block)), (size_t)(block * sizeof(float)), (::strata::rt::Stream)((strata::rt::Stream) stream), x + r0 * width, y + r0 * width, width, signs,
                                                               1.0f / std::sqrt((float) block));
    }
    check("hadamard_rows");
}

void hadamard_rows_f16(uint16_t* x, int64_t rows, int64_t width, int block, const float* signs, void* stream) {
    if (rows <= 0) return;
    if (!hadamard_block_ok(block, width)) hadamard_bad_block("hadamard_rows_f16", block, width);
    for (int64_t r0 = 0; r0 < rows; r0 += kHadamardMaxRows) {   // gridDim.y <= 65535, as in hadamard_rows
        const int64_t n = std::min<int64_t>(kHadamardMaxRows, rows - r0);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("hadamard_rows_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) (width / block), (unsigned) n))), ::strata::rt::to_dim3((block)), (size_t)(block * sizeof(float)), (::strata::rt::Stream)((strata::rt::Stream) stream), (const __half*) x + r0 * width, (__half*) x + r0 * width,
                                                                width, signs, 1.0f / std::sqrt((float) block));
    }
    check("hadamard_rows_f16");
}

const float* hadamard_device_signs(const float* host, int width) {
    if (host == nullptr || width <= 0) return nullptr;
    static std::mutex mu;
    static std::map<std::tuple<int, const float*, int>, float*> table;   // (device, host vector, width)
    int dev = 0;
    strata::rt::get_device(&dev);
    std::lock_guard<std::mutex> lock(mu);
    float*& d = table[std::make_tuple(dev, host, width)];
    if (d == nullptr) {
        if (strata::rt::malloc((void**) &d, (size_t) width * sizeof(float)) != strata::rt::Ok ||
            strata::rt::memcpy(d, host, (size_t) width * sizeof(float), strata::rt::CopyHostToDevice) != strata::rt::Ok) {
            std::fprintf(stderr, "hadamard_device_signs: %s\n", strata::rt::error_string(strata::rt::last_error()));
            std::exit(1);
        }
    }
    return d;
}

bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
    const int qg = gu_qk(gu_type), qd = d_qk(d_type);
    // a type without row bytes would make every row (and the up/down offsets) 0: refused, not run wrong
    return qg > 0 && qd > 0 && iq_row_bytes(gu_type, n_embd) > 0 && iq_row_bytes(d_type, n_ff) > 0 && is_iq(gu_type) && is_iq(d_type) && n_embd % qg == 0 && n_ff % qd == 0 &&
           n_embd % 256 == 0 && (n_ff * n_embd) % 256 == 0;
}

NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    NativeExpertLayout L;
    L.gu_type = gu_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    L.gu_row = iq_row_bytes(gu_type, n_embd);
    L.d_row = iq_row_bytes(d_type, n_ff);
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row;
    // NVFP4: {s_gate, s_up, s_down, 0} after down (tools/iq_pack.py) whenever any projection is NVFP4; a mixed
    // expert's other projection has 1.0 there, so the kernels below multiply by it unconditionally
    if (gu_type == 40 || d_type == 40) {
        L.tail_off = L.bytes;
        L.bytes += 16;
    }
    return L;
}

NativeExpertLayout native_expert_layout_nib(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    namespace nb = strata::core::nibble;
    NativeExpertLayout L = native_expert_layout(gu_type, d_type, n_embd, n_ff);
    L.gu_nib = true;
    L.gu_row = (size_t) (nb::kItems * nb::kItemBytes);   // a row's codes (the scales and d follow all the codes)
    L.up_off = nb::kUpCodesOff;
    L.down_off = nb::kDownOff;
    L.bytes = nb::slot_bytes_for((uint64_t) n_embd * L.d_row);
    return L;
}

bool native_expert_nib_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
    (void) gu_type; (void) d_type; (void) n_embd; (void) n_ff;
    return false;
}

void native_expert_nib_set_variant(int v) {
    (void) v;
}

bool native_expert_nib_variant_attr(int v, int gu_type, int* regs, int* local_bytes, int* blocks_per_sm) {
    (void) v; (void) gu_type; (void) regs; (void) local_bytes; (void) blocks_per_sm;
    return false;
}

size_t native_expert_scratch_bytes(int64_t cap, int64_t n_ff) {
    const size_t f = (size_t) cap * (size_t) n_ff * sizeof(float);
    return 3 * ((f + 255) & ~(size_t) 255) + (((size_t) cap * (size_t) (n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255);
}


// The AMD layouts below (STRATA_EXP_MODE) also build for CUDA: Volta takes mode 8 by default (exp_mode), every
// other CUDA card keeps mode 0, the CUDA layout above.
#define STRATA_EXP_LAYOUTS 1
constexpr int kExpModeDefault = 7;
constexpr int kExpFallback = 2;   // modes 5-8 on a format without an LDS kernel: R2
constexpr bool kExpLds16 = false; // IQ2_XXS gate/up: R2 as measured on gfx906
// ---- AMD layouts for the grouped native experts (STRATA_EXP_MODE; 0 = the CUDA one above).
// 1 (W64): a row per 64-lane wavefront - 4x the wavefronts, ~1-2 calls per lane, a 64-lane butterfly.
// 2 (R2):  a 32-lane logical warp computes TWO rows in one loop - two independent load chains in flight.
// Either way a (row, entry) sum does not depend on the window size.






// ---- STRATA_EXPDEC_ROW: the T=1 decode expert pair (gfx906; the A/B of ACE_INTEGRATION.md, 2026-12, put the
// expert segment ~1.14x above the int8 reference at 244 GB/s against 458, with no launch floor and no bandwidth
// ceiling - the headroom is on this side).  Two kernels replace the segment's four to five launches (gate/up +
// SwiGLU + quantize + down, or the LDS variants) with two:
//   gu: one warp per gate/up column pair (gate row c and up row c, the same activation loads), each sum over the
//       row's nb*ipb calls in the row_dot order (k = lane, step 32, warp_sum) -> the Q4_K / Q5_K gate/up bits are
//       native_gu_kernel's; SwiGLU and the q8_1 block of the 32 columns land in LDS (one block per warp, the
//       quantize_q8_1_kernel code on it) and go straight to hq - the gate/up/h float round trips and the two
//       separate launches disappear.  A block takes 32 consecutive columns of one group (grid.x = n_ff / 32).
//   dn: one warp per row, the row_dot order over the row's nb*ipb calls (Q5_K down: 32 calls, one per lane;
//       Q6_K down: 64, two) -> bitwise the full-warp pass of native_down_lds_kernel / native_down_kernel.
// The group's entries go one at a time (decode T=1: cap_entries <= 8), so no activation staging: each entry's
// q8_1 rows come straight from global.  Off by default; STRATA_EXPDEC_ROW=1 turns it on.
bool expdec_row_on() { static const bool v = env_on("STRATA_EXPDEC_ROW"); return v; }

// the SwiGLU product rounded on its own (must not contract into q8_1_store's block sum; as swiglu_q8_1_entries_kernel)






// ---- 5 (LDS): gate/up of the grid formats (IQ2_S, IQ3_XXS, IQ3_S) with the codebook grid and the group's q8_1
// activations in LDS.  The bench showed gate/up compute-bound, not bandwidth-bound (T = 2 costs ~1.8x T = 1 on the
// same weights, 110-130 GB/s): each call issues its grid lookups and eight activation loads through the vector
// memory path after the weight load.  Same calls, same lane-strided k, same R2 row pairs, same warp_sum: the
// output is bitwise the mode-2 one.
template<int TY> struct GridOf;
template<> struct GridOf<22> { using T = uint64_t; static constexpr int N = 1024;  };
template<> struct GridOf<16> { using T = uint64_t; static constexpr int N = 256;  };
template<> struct GridOf<17> { using T = uint64_t; static constexpr int N = 512;  };
template<> struct GridOf<18> { using T = uint32_t; static constexpr int N = 256;  };
template<> struct GridOf<21> { using T = uint32_t; static constexpr int N = 512;  };
template<> struct GridOf<23> { using T = uint32_t; static constexpr int N = 1;  };   // IQ4_XS: no grid
template<> struct GridOf<40> { using T = uint32_t; static constexpr int N = 1;  };   // NVFP4: no grid

// SG = 1 (mode 6): the signs without byte-SIMD ops, which gfx906 lacks (strata_vcmpne4 / strata_vsub4 unpack to
// ~12 word ops each).  m = the sign nibble as 0x00/0xff bytes; (g ^ m) is g or -g-1 per byte, so
// dp4a(g ^ m, u) - dp4a(m, u) = sum(s g u) exactly - the same integers, the same floats.

template<int TY, int SG> struct DotG;
template<int SG> struct DotG<22, SG> {  };
template<int SG> struct DotG<18, SG> {  };
template<int SG> struct DotG<21, SG> {  };

// IQ2_XXS: vec_dot_iq2_xxs_q8_1 with the grid in LDS - the same integers, the same floats
template<int SG> struct DotG<16, SG> {  };

// IQ2_XS: vec_dot_iq2_xs_q8_1 with the 512-entry iq2xs_grid in LDS (4 KB) - bitwise equal to mode 0
template<int SG> struct DotG<17, SG> {  };

template<int SG> struct DotG<23, SG> {  };
template<int SG> struct DotG<40, SG> {  };

constexpr int LDS_RB = 64;    // gate/up rows per block (4 R2 passes of 16)
constexpr int LDS_NT = 4;     // entries whose activations sit in LDS at once



// ---- 7 (down): the group's q8_1 h rows in LDS, the tokens inside the k loop, the R2 row pairs of mode 2 -
// the same per-(row, entry) sums in the same order: bitwise the mode-2 output.


// ---- 8: mode 7's gate/up with SwiGLU and the q8_1 quantization in the epilogue.  A block takes h rows
// [r0, r0 + 32): gate rows r0.. and up rows r0.. (64 weight rows, the same per-(row, entry) sums as mode 7), so
// one 32-lane warp per entry holds exactly one q8_1 block of h and runs quantize_q8_1_kernel's own code on it -
// bitwise the separate kernels' hq, two launches fewer per call.
// Hoists Split<TG>::load outside the per-entry loop (j = 0..NTC-1) so multi-token verify hits decode weights ONCE
// instead of NTC times, and supports all Unsloth K-quants, Q8_0, IQ*, Q2_0, and NVFP4 with exact tail scales.
// STRATA_GU_NT512: native_gu_fused_kernel and native_down_lds_kernel with 16 warps a block (512 threads) for the K-quant / Q8_0 experts of an n_embd 2048 model (Qwen4-35B-A3B's Unsloth GGUFs):
// the same per-row arithmetic, so the logits are bit-identical; 1 = on, 0 = off, unset = on for compute capability 12.0 and 8.9 (decode, interleaved A/B, 5 pairs each, 5/5 faster: RTX 5090 UD-Q4_K_XL +4.6 %,
// UD-Q6_K_XL +8.4 %; RTX 4090 +1.9 % / +6.1 %), off elsewhere (the other cards are not measured).  Decided per card (the card the calling thread is on).
bool gu_nt512() {
    static const int env = [] { const char* v = std::getenv("STRATA_GU_NT512"); return v == nullptr || v[0] == '\0' ? -1 : (v[0] != '0' ? 1 : 0); }();
    if (env >= 0) return env == 1;
    if (strata::core::kqp_amd_dec()) return false;
    static int per_dev[64];   // 0 unknown, 1 off, 2 on
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        strata::rt::device_get_attribute(&major, strata::rt::DeviceAttr::ComputeMajor, dev);
        strata::rt::device_get_attribute(&minor, strata::rt::DeviceAttr::ComputeMinor, dev);
        per_dev[dev] = (major == 12 && minor == 0) || (major == 8 && minor == 9) ? 2 : 1;
    }
    return per_dev[dev] == 2;
}

[[maybe_unused]] static bool kqp_sm120_dev() {
    return false;
}




// SKIP_HOT / NV64_SUB16: the NVIDIA paths of owner/gpu-rtxpro6000; SUB16_64: the STRATA_RDNA23 path of owner/gpu-rdna23
// (only the rdna23_active() launch sets it). Never both in one instantiation.


// dflash2-kern: Strix Halo (gfx1151) & discrete RDNA3 (gfx1100..gfx1102) take mode 8 (gate/up + SwiGLU + q8_1 in one launch,
// the group's activations + codebook grid in LDS) for the IQ/NVFP4 packs' gate/up:
//   - gfx1151 IQ3_S: gate/up -25% (IQ2_S), -8% (IQ3_XXS), -6% (IQ3_S), bitwise equal to mode 0.
//   - gfx1100 RX 7900 XT IQ2_XS: gen128 94.4 -> 96.9 tps (+2.6% decode, 128/128 bit-identical).
// STRATA_GFX1151_EXP8=0 (or STRATA_GFX11_EXP8=0 / STRATA_GFX11_DEFAULTS=0 on discrete gfx11) keeps the old layout.
bool gfx1151_exp8(int dev) {
    (void) dev;
    return false;
}
int g_exp_mode = -1;   // native_expert_set_mode (the bench); -1 = STRATA_EXP_MODE, else the card's default
int exp_mode() {
    static const int m = [] { const char* v = std::getenv("STRATA_EXP_MODE"); return v ? std::atoi(v) : -1; }();
    if (g_exp_mode >= 0) return g_exp_mode;
    if (m >= 0) return m;
    return kExpModeDefault;
}
int g_exp_phase = 0;   // the bench: 0 all, 1 gate/up + swiglu + quantize only, 2 down only, 3 gate/up only
int sm75_down_em(int em0, int64_t) { return em0; }

void native_expert_set_mode(int mode, int phase) {
    g_exp_mode = mode;
    g_exp_phase = phase;
}

namespace {
bool g_grouped_v1 = env_on("STRATA_GROUPED_V1");

// ---- begin inlined engine/src/kernels/cuda/i8_expert.cuh ----
// src/kernels/cuda/i8_expert.cuh - our own int8 dot-product kernels for a prompt layer of experts (native_expert_i8, declared in
// include/strata/kernels/iq_kernels.hpp), for cards that have no matrix cores the fused kernels can use (RDNA2, Pascal, any
// card with only a byte dot product).  Included once by iq_kernels.cu, INSIDE its anonymous namespace (it uses that file's
// block types, codebook tables, q8_1 helpers and the dp4a wrapper).
//
// What it does, against native_expert_grouped.  The grouped kernels decode every weight block again for each pass of
// GRP_NC = 4 activation rows; an expert of a prompt chunk carries 40-390 rows.  Here a block owns a tile of
//   64 weight rows x BM = 16 TM entries of one expert
// and walks K in stages of 128 values.  Per stage every thread decodes ONE 32-value sub-block of ONE weight row into int8 words
// in shared memory (once per tile, not once per 4 entries), the tile's activations (q8_1) are staged beside them, and every
// thread then multiplies a TM x 4 register tile with `__dp4a`:
//     per 32 values and (entry, weight row):  8 dp4a, the format's integer scale(s), one float fma with d_w * d_x.
// The arithmetic is the quantized-dot arithmetic of the other native kernels: w = d_w * s * q (q the int8 code, s a small
// integer scale), x = d_x * a (a in -127..127; d_x an FP32 scale, i8_quantize_kernel / the epilogue below: MMQ's numbers, not the q8_1 half2), sum w x = d_w d_x sum s (q . a).  The scale algebra is ggml's: IQ2_XXS d (2s+1)/8
// per 32, IQ2_XS / IQ2_S d (2s+1)/8 per 16, IQ3_XXS d (2s+1)/4 per 32, IQ3_S d (2s+1) per 32, IQ4_NL / Q2_0 d.  Unlike the
// decode kernels the integer division inside the dot is not done (the exact value is used), so the error against FP32 is at
// most theirs.
//
// Two kernels and a small prologue per call:
//   i8_tiles_kernel  the tile list: tile_off[g] = first tile of group g (device side, no host sync: graph capture is fine)
//   i8_kernel<T, GU>  GU: gate/up rows of 32 features (32 gate + the same 32 up rows), SwiGLU and the q8_1 quantization of H in the
//                     epilogue (a thread holds gate and up of the same feature; the 16 lanes of a row hold the 32 features of one
//                     q8_1 block), so gate/up never go to memory; !GU: down rows, FP32 into out[ent_dst].
// Formats: gate/up IQ2_XXS(16) IQ2_XS(17) IQ3_XXS(18) IQ3_S(21) IQ2_S(22); down IQ4_NL(20) Q2_0(42).
//
// Iteration 4 (what changed against the iteration-3 kernel, all of it exact: the output is bit-identical):
//   * the byte dot product of a chain starts with the three-operand v_dot4_i32_i8 on gfx1030-1032 (src2 = 0), where the compiler emitted a
//     v_mov 0 and the accumulating v_dot4c for every one of the 16-32 chains of a sub-block;
//   * the integer scales and the float base scale of a (row, sub-block) are one 16-byte record in shared memory ({m0, m1, d, 0}):
//     one read per row, and the two-scale formats use mul24 + mad24 on clean registers (the packed form cost mul, mul, add);
//     the unit-scale formats (IQ4_NL, Q2_0) skip the scale multiply;
//   * the sign pattern of the i-quant grids comes from a 256-entry table in shared memory ({mask lo, +1 lo, mask hi, +1 hi}) and is
//     applied as (grid ^ mask) + 1s: the grids have no zero byte, so no borrow crosses a byte (checked: par/owni8/grid_zero_check.py);
//   * the activation stage is one thread per (row, q8_1 block): 9 dword loads from one base + immediate offsets, two 16-byte and one
//     4-byte store, no branch (the old mapping branched per dword); the weight pieces are read with a uniform base plus a per-thread
//     32-bit offset (global SADDR form) instead of 64-bit address arithmetic per piece;
//   * a tile whose last entries are empty skips the 16-entry slices that hold no entry (uniform branch; bit-identical for the others).
#ifndef I8_BLK_UNROLL
#define I8_BLK_UNROLL 1     // unroll factor of the 32-value sub-block loop of one stage (the full unroll hoisted every LDS read: 256 VGPRs and 55-200 spilled on gfx1031)
#endif
#define I8_STR_(x) #x
#define I8_PRAGMA_UNROLL(n) _Pragma(I8_STR_(unroll n))
constexpr int I8_KS = 128;     // values of K per stage
constexpr int I8_LD = 36;      // dwords per shared row of a stage: 32 + 4 (no bank conflicts for the 16-byte reads)
constexpr int I8_RS = 20;      // dwords per row of the scale records: 4 x 4 + 4 (no bank conflicts for the 16-byte reads)
constexpr int I8_NT = 256;

// Second wave (same arithmetic, new decodes): gate/up IQ4_XS (23: the IQ4_NL table with a 6-bit scale per 32 values) and IQ1_M (29: the grid of +-1 / 0 times 8, with the
// block's two delta signs folded into the int8 values: 8 (g - 1 +- 1/8) is an integer, so no activation-sum term is needed); down Q5_0 (6) and Q8_0 (8), the legacy
// 32-value blocks with one scale (the 5th bit of Q5_0 comes from the 32-bit qh word; 16 is subtracted per byte).
 constexpr int i8_block_bytes(int t) {
    return t == 16 ? 66 : t == 17 ? 74 : t == 22 ? 82 : t == 18 ? 98 : t == 21 ? 110 : t == 19 ? 50 : t == 20 ? 18 : t == 42 ? 18 : t == 23 ? 136 : t == 29 ? 56 : t == 6 ? 22 : t == 8 ? 34 :
           t == 12 ? 144 : t == 13 ? 176 : t == 14 ? 210 : t == 7 ? 24 : 0;
}
 constexpr int i8_block_vals(int t) { return t == 20 || t == 6 || t == 8 || t == 7 ? 32 : t == 42 ? 64 : 256; }
 constexpr int i8_grid_words(int t) { return t == 16 ? 512 : t == 17 ? 1024 : t == 22 ? 2048 : t == 18 ? 256 : t == 21 ? 512 : (t == 19 || t == 29) ? 2048 : 4; }
 constexpr bool i8_two_scales(int t) { return t == 17 || t == 22 || t == 29 || t == 14; }
 constexpr bool i8_unit_scale(int t) { return t == 20 || t == 42 || t == 6 || t == 8 || t == 7; }
 constexpr bool i8_wide_scale(int t) { return t == 23; }   // scale -32..31: |sum x scale| can pass 2^23, plain 32-bit multiply
 constexpr bool i8_sign_type(int t) { return t == 16 || t == 17 || t == 18 || t == 21 || t == 22; }
 constexpr bool i8_gu_type(int t) { return t == 16 || t == 17 || t == 18 || t == 19 || t == 21 || t == 22 || t == 23 || t == 29 || t == 42 || t == 12 || t == 13 || t == 14 || t == 8; }   // (42: the Q2_0 pack gate/up; 8: Q8_0 gate/up of the Qwen3.6 Q8_0 set and the one Q8_0 layer of UD-Q6_K_XL)
 constexpr bool i8_d_type(int t) { return t == 12 || t == 20 || t == 42 || t == 6 || t == 8 || t == 7 || t == 13 || t == 14 || t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 23; }
// (12: Q4_K down of Ornith-1.5-35B Q4_K_M (20 of 41 layers) and of Qwen4-35B-A3B UD-IQ4_XS / UD-IQ4_NL, in a q4_lite build behind q4_opt_lossy() or on gfx1030 / 1031 / 1032;
//  13, 14: Q5_K / Q6_K down of UD-Q4_K_XL; 16, 17, 18, 21, 22, 23: the i-quant downs; 256-value super-block types need n_ff % 256 == 0)
// Third wave: the K-quants Q4_K (12), Q5_K (13), Q6_K (14) as gate/up and Q5_1 (7) as down.  Q4_K / Q5_K / Q5_1 have a per-32-value minimum: w = base * s * q + min, so
// sum w x = d_x (base s sum(q a) + min sum(a)): the kernel keeps d_x * sum(a) of every activation block in shared memory (s_as, summed with dp4a when the block is staged) and
// the decode puts the float `min` (-dmin * m, or + m for Q5_1) in the fourth word of the scale record: one fma more per (row, entry, sub-block).  Q6_K has two int8 scales per 32
// values and no minimum (the two-scale form).  These formats run on the tile-2..4 kernels only (no tile 8).
 constexpr bool i8_min_type(int t) { return t == 12 || t == 13 || t == 7; }
 constexpr bool i8_tile8_type(int t) { (void) t; return true; }  // gfx906: variant B (tile 8) covers the K-quants too (bit-identical arithmetic, half the LDS reads)
// raw words one thread loads for a sub-block, and the packed words the decode reads (Q8_0: the 8 code words and the scale)
template <int T> constexpr int I8NR = T == 8 ? 9 : T == 12 ? 12 : T == 13 ? 20 : T == 14 ? 18 : 6;
template <int T> constexpr int I8NW = T == 8 ? 9 : T == 6 ? 6 : T == 7 ? 6 : T == 12 ? 10 : T == 13 || T == 14 ? 18 : 5;

// Weight bytes are read through a GLOBAL address-space pointer on HIP: a flat load also counts in lgkmcnt, so every LDS wait of the dot loop then waited
// for the prefetch that was meant to overlap it (iteration 2 compiled to flat_load + an immediate s_waitcnt vmcnt(0) before the first dot).
#define I8_AS __attribute__((address_space(1)))
using I8P = const I8_AS uint8_t*;
using I8P16 = const I8_AS uint16_t*;
using I8P32 = const I8_AS uint32_t*;
#define I8_GPTR(x) ((I8P) (uintptr_t) (x))
   // 2-byte aligned only

   // 4-byte aligned

// The activation image of these kernels (the call's x rows and the H the gate/up epilogue writes): blocks of 32 values {float d; int8 q[32]}, 36 bytes (the q8_1 block's size, so the
// tables and strides are unchanged), numbers as MMQ's quantizer (quantize_mmq_q8_1, layout D4): d_inv = 127 / amax, q = round(x * d_inv), d = 1 / d_inv, the scale kept in FP32.
// (The q8_1 half2 would round d to FP16 - up to 2^-11 per block - and the kernels would differ from MMQ's output by more than float rounding.)  An all-zero block: q 0, d 0.



// byte 0 of v (v < 256) in all four bytes (one v_perm instead of a quarter-rate 32-bit multiply)

// a pointer that is the same in every lane, as scalar registers (the compiler cannot tell: it came out of a binary search over loads)

// the first dot product of a chain: 4 byte products plus 0.  gfx1030-1032 have the three-operand v_dot4_i32_i8 (the accumulating v_dot4c needs the
// accumulator zeroed first by a v_mov, one extra instruction per chain; the compiler picks the v_dot4c form for sdot4(a, b, 0)).


// bytes of sub-block `ib` of the block at `bp` (the 256-value super-block, ib 0..7; Q2_0: the 64-value block, ib 0..1; IQ4_NL: the block)
// The raw loads (32-bit words read at 2-byte alignment as one load, a 16-bit scale, byte pieces; nothing combined here) so that the first use of the
// loaded registers sits after the dot loop of the stage: i8_load issues them, i8_pack (called in the decode, after the dot loop) builds the words that
// i8_convert reads.  (Read as 16-bit halves the compiler merged them into one dword load and split the dword again right after the load, which put an
// s_waitcnt vmcnt in front of the dot loop.)
constexpr int I8_NRAW = 6;
typedef uint32_t i8_u32a __attribute__((aligned(2)));
   // AMD global loads may be unaligned
// per-thread byte offsets of the pieces of the thread's sub-block (the thread of sub-block wp of the stage's four), all relative to the expert's blob:
// the row's start plus wp times the stride of the piece's family (8-byte, 4-byte, 1-byte pieces per sub-block; o_h: half a byte), see i8_load
struct I8Off { uint32_t o8, o4, o1, oh, o0, o2; };

// the stage's pieces.  Per stage the bases are uniform (scalar), the offsets per thread: super-block bi = st / 2 and half par = st % 2 of it
// (ib = 4 par + wp); IQ4_NL: block 4 st + wp; Q2_0: block 2 st + wp / 2.



// 8 nibbles through a 16-entry int8 table (4 words): the low nibbles' values in lo, the high ones' in hi


// 8 grid bytes with a sign pattern applied: t = {byte mask of the 4 low values, byte mask of the 4 high values} (the +1 of a negated byte is its mask's low bit); per byte
// (g ^ 0xFF) + 1 = 256 - g = -g for a negated value (g in 1..127, so no carry), g itself otherwise


// the sub-block as 8 words of 4 int8 (natural order), the integer scales of its values 0-15 (m0) and 16-31 (m1), and the float base
// scale: value = base * m * q.  sg = the sign table (shared memory) of the sign formats.




// shared memory of an instance, in dwords: grid | sign table | stage weights x2 | stage activations x2 | scale records x2 |
// activation scales x2 | source rows
// GG (TUNE-0216, Volta): the codebook grid is read from global memory (L1-cached) instead of being staged in shared memory, so that a tile of a big-grid format
// (IQ2_S 8 KB, IQ2_XS 4 KB, IQ1_M 8 KB) fits two blocks into a Volta multiprocessor's 96 KB.  The same grid words are read: the output is bit-identical.
 constexpr bool i8_gg_type(int t) { return i8_grid_words(t) > 512; }
template <int T, int TM, bool GG = false>
struct I8Smem {
    static constexpr int BM = 16 * TM;
    static constexpr int GW = GG ? 0 : (i8_grid_words(T) + 3) / 4 * 4;
    static constexpr int SG = i8_sign_type(T) ? 512 : 0;
    static constexpr int SZ_W = 64 * I8_LD, SZ_A = BM * I8_LD, SZ_R = 64 * I8_RS, SZ_D = BM * 4, SZ_S = i8_min_type(T) ? BM * 4 : 0;   // SZ_S: the activation sums of the minimum formats
    static constexpr int o_sg = GW, o_w = o_sg + SG, o_a = o_w + 2 * SZ_W, o_r = o_a + 2 * SZ_A, o_d = o_r + 2 * SZ_R, o_s = o_d + 2 * SZ_D, o_src = o_s + 2 * SZ_S,
                         total = (o_s + 2 * SZ_S + 3) / 4 * 4;   // (the source rows s_src: in the pad words of s_r, see i8_kernel)
    static constexpr size_t bytes = (size_t) total * 4;
};

// The smallest tile (TM 2) of every covered format fits 48 KB of shared memory per block, the limit of Pascal cards (49,152 bytes on the P100: no opt-in above
// it).  A format whose decode tables grow past it fails the build here, not on a card nobody has at hand.
constexpr size_t I8_SMEM_48K = 48 * 1024;
static_assert(I8Smem<16, 2>::bytes <= I8_SMEM_48K && I8Smem<17, 2>::bytes <= I8_SMEM_48K && I8Smem<18, 2>::bytes <= I8_SMEM_48K &&
              I8Smem<21, 2>::bytes <= I8_SMEM_48K && I8Smem<22, 2>::bytes <= I8_SMEM_48K && I8Smem<23, 2>::bytes <= I8_SMEM_48K &&
              I8Smem<19, 2>::bytes <= I8_SMEM_48K && I8Smem<29, 2>::bytes <= I8_SMEM_48K && I8Smem<20, 2>::bytes <= I8_SMEM_48K && I8Smem<42, 2>::bytes <= I8_SMEM_48K &&
              I8Smem<6, 2>::bytes <= I8_SMEM_48K && I8Smem<8, 2>::bytes <= I8_SMEM_48K && I8Smem<12, 2>::bytes <= I8_SMEM_48K && I8Smem<13, 2>::bytes <= I8_SMEM_48K &&
              I8Smem<14, 2>::bytes <= I8_SMEM_48K && I8Smem<7, 2>::bytes <= I8_SMEM_48K,
              "the TM 2 tile of a covered format must fit 48 KB of shared memory per block");



// The per-(row, entry) dot of one 32-value sub-block pair, the arithmetic of the tile kernel's inner loop: t = integer scale x integer sum (exact), added to the
// accumulator by one fmaf in the caller.  Used by the NR variant (8-entry slices); the original loop keeps its own copy of the same expressions.


// NR = variant "N8" (tile 2 by default, STRATA_I8_N8=1 for tiles 2-4, 0 for none; i8_n8_takes): the entry slices are 8 entries wide instead of 16.  A thread owns 2 weight rows (the row pair `half` = ty / 8:
// rows tx + 16 (2 half + i2)) and one entry of each 8-entry slice (entry ty % 8 + 8 js), so a block with 6 entries runs one slice with all 256 threads busy
// where the 16-entry slice left 10 of 16 entry rows computing nothing.  Every (row, entry) accumulates the same terms in the same order: bit-identical output.
// The gate/up epilogue needs the gate (row pair 0) and up (row pair 1) values of one entry together: the up half hands them over through shared memory.


// ---------------------------------------------------------------- variant B (tile code 8): 128 weight rows x 128 entries, 4 rows x 16 entries per thread
// Iteration 5.  Iteration 4 cut the instructions of the dot loop by a quarter and the 20K time by 3 %: the loop is limited by the shared-memory reads
// (a b128 read takes 4 cycles of the LDS pipe whatever the lanes read; the 4 x 4 register tile needs 16 of them per 128 dots).  Here a lane owns 4 weight
// rows (lane + 32 i: a wave covers 32 rows with full 16-byte reads) and a wave owns 16 entries, which every lane of the wave reads from the same address
// (one request): 8 + 32 b128 reads per 512 dots instead of 4 x 16 = 64 (and half the scale reads).  The arithmetic per (row, entry) is the one of the
// other tiles in the same order (so the output is bit-identical); the stage is 64 values (two sub-blocks) because 128 rows x 128 values would not fit.
// Per stage: thread (row tid / 2, sub-block tid % 2) decodes one sub-block, thread (entry tid / 2, q8_1 block tid % 2) stages one activation block.
constexpr int I8B_BM = 128, I8B_LD = 20, I8B_KS = 64;
template <int T>
struct I8BSmem {
    static constexpr int GW = (i8_grid_words(T) + 3) / 4 * 4;
    static constexpr int SG = i8_sign_type(T) ? 512 : 0;
    static constexpr int SZ_W = 128 * I8B_LD, SZ_A = 128 * I8B_LD, SZ_R = 2 * 128 * 4, SZ_D = 2 * 128, SZ_S = i8_min_type(T) ? 2 * 128 : 0;
    static constexpr int o_sg = GW, o_w = o_sg + SG, o_a = o_w + 2 * SZ_W, o_r = o_a + 2 * SZ_A, o_d = o_r + 2 * SZ_R, o_s = o_d + 2 * SZ_D, o_src = o_s + 2 * SZ_S,
                         total = (o_src + I8B_BM + 3) / 4 * 4;
    static constexpr size_t bytes = (size_t) total * 4;
};
// the raw pieces of sub-block `ib` of the block at bp (one load per piece, see i8_load for the stage-uniform form used by the other tiles)





// ---------------------------------------------------------------- host side
struct I8Args {
    const unsigned long long* grp_ptr;
    const int32_t *grp_start, *n_groups, *tile_off, *ent_tok, *ent_dst;
    const block_q8_1* x;
    block_q8_1* hq;
    float* out;
    NativeExpertLayout L;
    int64_t tiles_ub;
    int bisect;
    bool n8 = false;     // tile codes 2-4: 8-entry slices with two weight rows per thread (see i8_kernel, NR)
    bool gg = false;     // tile codes 2-4, a big-grid format (i8_gg_type): the grid read from global memory (see I8Smem, GG; Volta)
};

// what the last native_expert_i8 call asked its two launches for (the tile code, the dynamic shared memory in bytes passed as the launch's third argument, and
// the launch's own status, read without clearing it): native_expert_i8_last_launch, printed by the bench
struct I8LastLaunch {
    int tile = 0, gu_err = 0, down_err = 0;
    size_t gu_bytes = 0, down_bytes = 0;
};
I8LastLaunch g_i8_last;
void i8_note_launch(bool gu, int tile, size_t bytes) {
    const int e = (int) strata::rt::peek_error();
    g_i8_last.tile = tile;
    if (gu) { g_i8_last.gu_bytes = bytes; g_i8_last.gu_err = e; }
    else { g_i8_last.down_bytes = bytes; g_i8_last.down_err = e; }
}

template <int T, bool GU, int TM, bool GG>
void i8_launch_tm_g(const I8Args& a, strata::rt::Stream s) {
    constexpr size_t smem = I8Smem<T, TM, GG>::bytes;
    const strata::rt::Dim3 grid((unsigned) a.tiles_ub, (unsigned) (GU ? a.L.n_ff / 32 : a.L.n_embd / 64));
    if (a.n8) {   // 8-entry slices (i8_n8_takes)
        if constexpr (GU)
             ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_i8_kernel_v0<T, true, TM, true, GG>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((I8_NT)), (size_t)(smem), (::strata::rt::Stream)(s), a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_tok, a.x, a.hq, a.out, a.L, a.bisect);
        else
             ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_i8_kernel_v0<T, false, TM, true, GG>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((I8_NT)), (size_t)(smem), (::strata::rt::Stream)(s), a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_dst, a.hq, nullptr, a.out, a.L, a.bisect);
    } else {
        if constexpr (GU)
             ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_i8_kernel_v0<T, true, TM, false, GG>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((I8_NT)), (size_t)(smem), (::strata::rt::Stream)(s), a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_tok, a.x, a.hq, a.out, a.L, a.bisect);
        else
             ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_i8_kernel_v0<T, false, TM, false, GG>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((I8_NT)), (size_t)(smem), (::strata::rt::Stream)(s), a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_dst, a.hq, nullptr, a.out, a.L, a.bisect);
    }
    i8_note_launch(GU, TM, smem);
}
template <int T, bool GU, int TM>
void i8_launch_tm(const I8Args& a, strata::rt::Stream s) {
    if constexpr (i8_gg_type(T)) {
        if (a.gg) { i8_launch_tm_g<T, GU, TM, true>(a, s); return; }
    }
    i8_launch_tm_g<T, GU, TM, false>(a, s);
}
template <int T, bool GU>
void i8b_launch(const I8Args& a, strata::rt::Stream s) {
    constexpr size_t smem = I8BSmem<T>::bytes;
    const strata::rt::Dim3 grid((unsigned) a.tiles_ub, (unsigned) (GU ? a.L.n_ff / 64 : a.L.n_embd / 128));
    if constexpr (GU)
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_i8b_kernel_v0<T, true>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((I8_NT)), (size_t)(smem), (::strata::rt::Stream)(s), a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_tok, a.x, a.hq, a.out, a.L, a.bisect);
    else
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_i8b_kernel_v0<T, false>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((I8_NT)), (size_t)(smem), (::strata::rt::Stream)(s), a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_dst, a.hq, nullptr, a.out, a.L, a.bisect);
    i8_note_launch(GU, 8, smem);
}
// shared memory of the instances of a gate/up and a down type for tile code tm (2, 3, 4: rows of 16 entries; 8: variant B), and the device's limit per block
template <int T>
size_t i8_sm(int tm, bool gg = false) {
    if (gg && i8_gg_type(T) && tm != 8) return tm <= 2 ? I8Smem<T, 2, true>::bytes : tm == 3 ? I8Smem<T, 3, true>::bytes : I8Smem<T, 4, true>::bytes;
    return tm == 8 ? I8BSmem<T>::bytes : tm <= 2 ? I8Smem<T, 2>::bytes : tm == 3 ? I8Smem<T, 3>::bytes : I8Smem<T, 4>::bytes;
}
size_t i8_smem_bytes(int gu, int dt, int tm, bool gg = false) {
    const size_t a = gu == 16 ? i8_sm<16>(tm, gg) : gu == 17 ? i8_sm<17>(tm, gg) : gu == 18 ? i8_sm<18>(tm, gg) : gu == 21 ? i8_sm<21>(tm, gg) : gu == 23 ? i8_sm<23>(tm, gg) :
                     gu == 19 ? i8_sm<19>(tm, gg) : gu == 29 ? i8_sm<29>(tm, gg) : gu == 42 ? i8_sm<42>(tm, gg) : gu == 12 ? i8_sm<12>(tm, gg) : gu == 13 ? i8_sm<13>(tm, gg) : gu == 14 ? i8_sm<14>(tm, gg) :
                     gu == 8 ? i8_sm<8>(tm, gg) : i8_sm<22>(tm, gg);
    const size_t b = dt == 20 ? i8_sm<20>(tm, gg) : dt == 6 ? i8_sm<6>(tm, gg) : dt == 8 ? i8_sm<8>(tm, gg) : dt == 7 ? i8_sm<7>(tm, gg) : dt == 12 ? i8_sm<12>(tm, gg) : dt == 13 ? i8_sm<13>(tm, gg) :
                     dt == 14 ? i8_sm<14>(tm, gg) : dt == 16 ? i8_sm<16>(tm, gg) : dt == 17 ? i8_sm<17>(tm, gg) : dt == 18 ? i8_sm<18>(tm, gg) :
                     dt == 21 ? i8_sm<21>(tm, gg) : dt == 22 ? i8_sm<22>(tm, gg) : dt == 23 ? i8_sm<23>(tm, gg) : i8_sm<42>(tm, gg);   // (the i-quant downs)
    return a > b ? a : b;
}
int i8_env_int(const char* name, int dflt);
size_t i8_smem_limit() {
    int dev = 0;
    strata::rt::DeviceProps p{};
    size_t lim = 48 * 1024;
    // ACE 内核用静态共享内存（ACE_SHARED），上限是每块静态共享内存而非 opt-in 动态上限：
    // CUDA sm86 静态上限 48 KiB（tile 4/8 会被列入但编不过），HIP 卡可为 64 KiB。
    if (strata::rt::get_device(&dev) == strata::rt::Ok &&
        strata::rt::get_device_properties(&p, dev) == strata::rt::Ok && p.max_shared_memory > 0)
        lim = p.max_shared_memory;
    const int o = i8_env_int("STRATA_I8_SMEM_LIMIT", 0);   // research / the parity test: pretend a smaller device
    return o > 0 && (size_t) o < lim ? (size_t) o : lim;
}
template <int T, bool GU>
void i8_launch(int tm, const I8Args& a, strata::rt::Stream s) {
    if (tm == 8) { i8b_launch<T, GU>(a, s); return; }
    if (tm <= 2) i8_launch_tm<T, GU, 2>(a, s);
    else if (tm == 3) i8_launch_tm<T, GU, 3>(a, s);
    else i8_launch_tm<T, GU, 4>(a, s);
}

int i8_env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' ? std::atoi(v) : dflt;
}

// ---- end inlined engine/src/kernels/cuda/i8_expert.cuh ----
   // OWN-I8: our own int8 dot-product kernels (native_expert_i8 below)

// ---- begin inlined engine/src/kernels/cuda/moe_sh9_q4.cuh ----
// src/kernels/cuda/moe_sh9_q4.cuh - Clean-room MIT 9th-route Q8_0 shared expert folded into q4_lite MoE (N=2048, FF=512, T<=8).
//
// MIT License
// Copyright (c) 2026 Strata contributors
//
// Folds the layer's Q8_0 shared expert (ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp; 40/40 layers on Qwen4-35B-A3B
// UD-Q4_K_XL) into the routed MoE's two PDL launches at blockIdx.y == 0 (Wave 1, zero tail straggler):
//   - Eliminates 4 low-occupancy shared-expert kernel launches (gate 32 CTAs, up 32 CTAs, swiglu_q8_1 16 CTAs,
//     down 128 CTAs) + 1 redundant native_quantize_q8_1 + 2 sh_cs_ cross-stream event syncs per layer (= 200 launches
//     + 80 stream forks/joins per verify step).
//   - Uses __launch_bounds__(512, 2) with early return on blockIdx.y == 0 so Split<8> and Split<TG>/<TD> live ranges
//     are 100% disjoint -> REG <= 64, STACK: 0, full 2 CTAs/SM (340 CTAs = 32 warps/SM) identical to base!
//   - Routed experts (blockIdx.y = 1..ng) execute identical Split<TG>/Split<TD> arithmetic (0-ULP bitwise exact to
//     native_gu_fused_kernel<TG, 512> + native_down_lds_kernel<TD, 512>).
//   - Shared expert (blockIdx.y == 0) reproduces native_small_mmvq_kernel<Q80Block, 8> / native_mmvq_multi_kernel
//     (exact 4-warp FP32 tree + non-FMA partial adds), native_swiglu_quantize_q8_1_kernel (__fdividef + div.full.f32
//     Q8_1), and down (2-half non-FMA __fadd_rn): 0-ULP bitwise identical (memcmp == 0) to shared_expert_multi!
#pragma once


// ---- end inlined engine/src/kernels/cuda/moe_sh9_q4.cuh ----
   // w4-moe-shared-9th: 9th-route Q8_0 shared expert in q4_lite MoE
// OWN-I8: STRATA_EXPERT_I8, read once: 1 = on, 0 = off, -1 = not set (then the card class decides: i8_expert_rule.hpp)
std::atomic<bool> g_i8_mmq_free{false};   // set before main by a build without MMQ (native_expert_i8_set_mmq_free)
int i8_switch_raw() {
    static const int s = strata::kernels::i8_switch_parse(std::getenv("STRATA_EXPERT_I8"));
    return s;
}
int i8_switch_state() { return strata::kernels::i8_switch_effective(i8_switch_raw(), g_i8_mmq_free.load(std::memory_order_relaxed)); }
// the current device's gcnArchName, read once per device (a HIP card; "" on a CUDA card)
const char* i8_device_gcn() {
    static std::mutex mu;
    static char names[16][64];
    static bool done[16];
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok || dev < 0 || dev >= 16) return "";
    std::lock_guard<std::mutex> lk(mu);
    if (!done[dev]) {
        strata::rt::DeviceProps p{};
        if (strata::rt::get_device_properties(&p, dev) == strata::rt::Ok) std::snprintf(names[dev], sizeof(names[dev]), "%s", p.gcnArchName);
        done[dev] = true;
    }
    return names[dev];
}
// TUNE-0216: the Volta rule of the int8 kernels (i8_expert_rule.hpp, i8_tile_two_blocks; the global grid of I8Smem GG) - on for a compute capability 7.0 card unless
// STRATA_I8_SM70=0; the multiprocessor's shared memory and the per-block reservation read once per device.  A HIP card: off.
struct I8Volta {
    bool on = false;
    size_t smem_sm = 0, reserved = 0;
    bool pascal_grid = false;
};
I8Volta i8_volta() {
    return {};
}
}  // namespace

void native_grouped_set_v1(bool v1) { g_grouped_v1 = v1; }

size_t native_expert_i8_smem_limit() noexcept { return i8_smem_limit(); }

NativeExpertI8Launch native_expert_i8_last_launch() noexcept {
    return {g_i8_last.tile, g_i8_last.gu_bytes, g_i8_last.down_bytes, g_i8_last.gu_err, g_i8_last.down_err};
}

int native_expert_i8_probe_launch(size_t bytes) noexcept {
    (void) bytes;
    return -1;
}

bool native_expert_i8_prompt(const NativeExpertLayout& L, int64_t group_entries) noexcept {
    const int st = i8_switch_state();
    if (st == 0 || group_entries < kI8MinGroupEntries) return false;   // before any device query
    return i8_expert_takes(st, i8_device_gcn(), group_entries, native_expert_i8_supported(L));
}

bool native_expert_i8_by_default() noexcept { return i8_expert_class_default(i8_switch_raw(), i8_device_gcn(), g_i8_mmq_free.load(std::memory_order_relaxed)); }
void native_expert_i8_set_mmq_free() noexcept { g_i8_mmq_free.store(true, std::memory_order_relaxed); }
// The P100 class rule (i8_expert_rule.hpp, i8_chunk_default_allows; declared in prefill.cpp, the one caller): is the int8 DEFAULT of this process the one that gives way to the FP16
// path from the stream floor up?  True only on a Tesla P100 (compute capability 6.0) in a build without MMQ with STRATA_EXPERT_I8 not set; a set value, a build with MMQ, any other
// card and a HIP card: false (no size limit).
bool native_expert_i8_floor_gated() noexcept {
    if (i8_switch_raw() != -1 || !g_i8_mmq_free.load(std::memory_order_relaxed)) return false;   // before any device query
    return false;
}

// OWN-I8 few-rows route: STRATA_I8_FEWROWS read once (not set = the card's class default, 0 = off, N = a limit of N rows per expert); the class default asks the
// current device's compute capability (a HIP card has none that matters: the CUDA rule's 10)
int native_expert_i8_few_rows_limit() noexcept {
    static const char* const text = std::getenv("STRATA_I8_FEWROWS");
    if (i8_switch_state() == 0) return 0;
    int major = 0, minor = 0;
    return i8_fewrows_limit(text, i8_fewrows_class_default(major, minor));
}

size_t native_expert_i8_scratch_bytes(int64_t cap_entries, int64_t cap_groups, int64_t n_ff) {
    const size_t hqb = ((size_t) cap_entries * (size_t) (n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255;   // as native_expert_i8 carves it
    return hqb + (size_t) (cap_groups + 1) * sizeof(int32_t);
}

bool native_expert_i8_supported(const NativeExpertLayout& L) noexcept {
    static const char* const q4_opt_env = std::getenv("STRATA_Q4_OPT");   // q4_opt_lossy: q4_opt_enabled() but not under STRATA_HALO_Q4_EXACT=1 on the Strix Halo; gfx1030 / 1031 / 1032 need only no "0" and no EXACT switch (#9647)
    const bool q4_d12_ok = (strata::core::q4_opt_lossy() && (!strata::core::rdna23_exact() || q4_opt_env != nullptr)) || (L.d_type == 12 && !(q4_opt_env != nullptr && q4_opt_env[0] == '0') &&
                           !strata::core::rdna23_exact() && !strata::core::q4_arch_exact() && gfx_arch_is_gfx103x_i8(i8_device_gcn()));
    return i8_gu_type(L.gu_type) && i8_d_type(L.d_type) && (L.d_type != 12 || q4_d12_ok) && !L.gu_nib && L.tail_off == 0 && L.had_block == 0 && L.n_embd % 256 == 0 &&
           L.n_ff % 128 == 0 && (i8_block_vals(L.d_type) != 256 || L.n_ff % 256 == 0) && L.n_embd % 64 == 0 && L.bytes < ((size_t) 1 << 32) &&   // 32-bit byte offsets inside one expert's blob
           i8_smem_bytes(L.gu_type, L.d_type, 2) <= i8_smem_limit();                  // the smallest tile fits the device's shared memory per block
}

void native_expert_i8_quantize(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    const long long n = (long long) n_rows * n_cols;
    if (n <= 0) return;
    if (n_cols % 32 != 0) { std::fprintf(stderr, "native_expert_i8_quantize: %lld columns\n", (long long) n_cols); std::exit(1); }
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_i8_quantize_kernel_v0), ::strata::rt::to_dim3(((unsigned) ((n + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, (block_q8_1*) y, n);
    check("native_expert_i8_quantize");
}

namespace {
struct I8RecArg {
    uint32_t w[kI8PutRecordMax / 4];
};

}  // namespace

bool native_expert_i8_put_record(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) return true;
    if (bytes > kI8PutRecordMax || bytes % 4 != 0 || dst == nullptr) return false;
    I8RecArg a{};
    std::memcpy(a.w, src, bytes);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_i8_put_record_kernel_v0), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), a, (uint32_t*) dst, (int) (bytes / 4));
    return strata::rt::last_error() == strata::rt::Ok;
}

void native_expert_i8(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                      const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_q8_1,
                      void* scratch, float* out, void* stream) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (!native_expert_i8_supported(L)) {
        std::fprintf(stderr, "native_expert_i8: gate/up type %d, down type %d at %lld x %lld is not covered\n", L.gu_type, L.d_type,
                     (long long) L.n_embd, (long long) L.n_ff);
        std::exit(1);
    }
    if ((size_t) cap_entries * (size_t) (std::max(L.n_embd, L.n_ff) / 32 * 36) >= ((size_t) 1 << 32)) {   // 32-bit byte offsets of the activation rows
        std::fprintf(stderr, "native_expert_i8: %lld entries at %lld x %lld exceed 4 GiB of activation rows\n", (long long) cap_entries,
                     (long long) L.n_embd, (long long) L.n_ff);
        std::exit(1);
    }
    strata::rt::Stream s = (strata::rt::Stream) stream;
    // scratch: the H blocks (q8_1, one per 32 features and entry), then the tile table (cap_groups + 1 ints)
    block_q8_1* hq = (block_q8_1*) scratch;
    const size_t hqb = ((size_t) cap_entries * (size_t) (L.n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255;
    int32_t* tile_off = (int32_t*) ((uint8_t*) scratch + hqb);
    int tm = i8_env_int("STRATA_I8_TM", 0);   // research: the tile code (2, 3 or 4 rows of 16 entries per thread -> 32, 48 or 64 entries; 8 = variant B, 128 entries)
    const int64_t avg = cap_entries / cap_groups;
    const bool b_ok = L.n_embd % 128 == 0 && L.n_ff % 64 == 0;
    const bool tm_set = tm > 0;
    if (tm <= 0) tm = (avg >= 96 && b_ok) ? 8 : (int) std::max<int64_t>(2, std::min<int64_t>(4, (avg + 8) / 16));
    const I8Volta vo = i8_volta();
    // tile 5: the Volta tensor-core form (i8h_volta.cuh; bit-identical output), on a compute capability 7.0 card for the formats it covers
    const bool h_ok = false;   // (i8h_volta.cuh is CUDA only: i8_volta() is off on HIP)
    if (tm == 5 && !h_ok) tm = 4;
    const bool rdna23_t8 = strata::core::rdna23_active() && b_ok &&
                           i8_smem_bytes(L.gu_type, L.d_type, 8) <= i8_smem_limit();
    if (tm != 5) tm = tm <= 2 ? 2 : tm == 3 ? 3 : tm >= 8 && b_ok && ((i8_tile8_type(L.gu_type) && i8_tile8_type(L.d_type)) || rdna23_t8) ? 8 : 4;
    // Volta (i8_expert_rule.hpp, i8_tile_two_blocks): the big-grid formats read their grid from global memory, and the pick is lowered to the largest tile that keeps two blocks
    // per multiprocessor (a tile set by STRATA_I8_TM is kept; STRATA_I8_SM70=0 turns both off)
    bool gg = vo.on && i8_gg_type(L.gu_type);
    if (vo.on && !tm_set) tm = strata::kernels::i8_tile_two_blocks(tm, i8_smem_bytes(L.gu_type, L.d_type, 2, gg), i8_smem_bytes(L.gu_type, L.d_type, 3, gg),
                                                                  i8_smem_bytes(L.gu_type, L.d_type, 4, gg), vo.smem_sm, vo.reserved);
    if (vo.on && !tm_set) tm = strata::kernels::i8_tile_volta(tm, avg, h_ok);   // the tensor-core form from kI8hMinAvg entries an expert (i8_expert_rule.hpp)
    const size_t smem_limit = i8_smem_limit();   // a tile that does not fit the device's shared memory per block falls to the next smaller one
    const auto fitting_tile = [&](bool global_grid) {
        int t = tm;
        while (t > 2 && i8_smem_bytes(L.gu_type, L.d_type, t, global_grid) > smem_limit)
            t = t == 8 || t == 5 ? 4 : t - 1;
        return t;
    };
    const int stock_tile = fitting_tile(gg);
    if (vo.pascal_grid && i8_gg_type(L.gu_type)) {
        // Keep the shared table unless global lookup lets Pascal launch a larger tile.
        const int global_tile = fitting_tile(true);
        if (global_tile > stock_tile) {
            tm = global_tile;
            gg = true;
        } else {
            tm = stock_tile;
        }
    } else {
        tm = stock_tile;
    }
    const int bm = tm == 8 ? 128 : tm == 5 ? 64 : 16 * tm;
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_i8_tiles_kernel_v0), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_start, n_groups, bm, tile_off);
    I8Args a{grp_ptr, grp_start, n_groups, tile_off, ent_tok, ent_dst, (const block_q8_1*) x_q8_1, hq, out, L,
             cap_entries / bm + cap_groups, i8_env_int("STRATA_I8_BISECT", 0), i8_n8_takes(i8_switch_parse(std::getenv("STRATA_I8_N8")), tm), gg};   // 8-entry slices: tile 2 by default, 2-4 with STRATA_I8_N8=1, none with 0
    switch (L.gu_type) {
        case 16: i8_launch<16, true>(tm, a, s); break;
        case 17: i8_launch<17, true>(tm, a, s); break;
        case 18: i8_launch<18, true>(tm, a, s); break;
        case 21: i8_launch<21, true>(tm, a, s); break;
        case 23: i8_launch<23, true>(tm, a, s); break;
        case 19: i8_launch<19, true>(tm, a, s); break;
        case 29: i8_launch<29, true>(tm, a, s); break;
        case 42: i8_launch<42, true>(tm, a, s); break;
        case 12: i8_launch<12, true>(tm, a, s); break;
        case 13: i8_launch<13, true>(tm, a, s); break;
        case 14: i8_launch<14, true>(tm, a, s); break;
        case 8: i8_launch<8, true>(tm, a, s); break;
        default: i8_launch<22, true>(tm, a, s); break;
    }
    check("native_expert_i8/gu");
    if (L.d_type == 20) i8_launch<20, false>(tm, a, s);
    else if (L.d_type == 6) i8_launch<6, false>(tm, a, s);
    else if (L.d_type == 8) i8_launch<8, false>(tm, a, s);
    else if (L.d_type == 7) i8_launch<7, false>(tm, a, s);
    else if (L.d_type == 12) i8_launch<12, false>(tm, a, s);   // Q4_K down
    else if (L.d_type == 13) i8_launch<13, false>(tm, a, s);
    else if (L.d_type == 14) i8_launch<14, false>(tm, a, s);
    else if (L.d_type == 16) i8_launch<16, false>(tm, a, s);   // the i-quant downs (mixed-type builds such as IST-DASLab GSQ-RCO, Unsloth UD-IQ3_S)
    else if (L.d_type == 17) i8_launch<17, false>(tm, a, s);
    else if (L.d_type == 18) i8_launch<18, false>(tm, a, s);
    else if (L.d_type == 21) i8_launch<21, false>(tm, a, s);
    else if (L.d_type == 22) i8_launch<22, false>(tm, a, s);
    else if (L.d_type == 23) i8_launch<23, false>(tm, a, s);
    else i8_launch<42, false>(tm, a, s);
    check("native_expert_i8/down");
}

void native_expert_set_expdec(int on) { g_expdec = on < 0 ? -1 : (on ? 1 : 0); }
int native_expert_expdec() { return expdec_mode(); }
void native_expert_set_expdec_params(const NativeExpertExpdecParams& p) {
    if (p.gu_rows_per_lane > 0) g_expdec_r = p.gu_rows_per_lane;
    if (p.down_rows_per_lane > 0) g_expdec_dr = p.down_rows_per_lane;
    if (p.gu_min_blocks_per_sm > 0) g_expdec_minb = p.gu_min_blocks_per_sm;
    if (p.down_iq4_nl >= 0) g_expdec_d20 = p.down_iq4_nl;
    if (p.down >= 0) g_expdec_down = p.down;
    if (p.gu_rows_per_block >= 0) g_expdec_rb = p.gu_rows_per_block;
    if (p.down_rows_per_block >= 0) g_expdec_drb = p.down_rows_per_block;
    if (p.min_blocks > 0) g_expdec_minblk = p.min_blocks;
}
NativeExpertExpdecParams native_expert_expdec_params() {
    NativeExpertExpdecParams p;
    p.gu_rows_per_lane = expdec_r();
    p.down_rows_per_lane = expdec_dr();
    p.gu_min_blocks_per_sm = g_expdec_minb >= 4 ? 4 : 2;
    p.down_iq4_nl = g_expdec_d20 ? 1 : 0;
    p.down = expdec_down_on() ? 1 : 0;
    p.gu_rows_per_block = g_expdec_rb;
    p.down_rows_per_block = g_expdec_drb;
    p.min_blocks = g_expdec_minblk;
    return p;
}
bool native_expert_expdec_takes(const NativeExpertLayout& L, bool& gu, bool& down) {
    gu = expdec_gu_ok(L);
    down = expdec_down_ok(L);
    return gu || down;
}


bool native_expert_sh9_enabled() {
    return false;
}

bool native_expert_sh9_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    (void) gu_type; (void) d_type; (void) n_embd; (void) n_ff;
    return false;
}

bool native_expert_grouped_sh9(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                               const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                               int64_t cap_groups, int64_t cap_entries, const void* x_q8_1, void* scratch, float* out,
                               const void* sh_gate, const void* sh_up, const void* sh_down, void* sh_hq, float* sh_out,
                               int sh_ntok, void* stream) {
    (void) L; (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_dst; (void) ent_tok;
    (void) cap_groups; (void) cap_entries; (void) x_q8_1; (void) scratch; (void) out;
    (void) sh_gate; (void) sh_up; (void) sh_down; (void) sh_hq; (void) sh_out; (void) sh_ntok; (void) stream;
    return false;
}



void native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    strata::dispatch::kernel(strata::dispatch::kExpert, 0, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);   // BW-MEASURE: one grouped expert call
    if (L.n_ff % 32 != 0) { std::fprintf(stderr, "native_expert_grouped: n_ff %lld\n", (long long) L.n_ff); std::exit(1); }
    // Blackwell sm_120/sm_121 Tensor Core NVFP4 grouped verify (T >= 2, cap_entries > 10):
    // single-token T=1 (cap_entries <= 10) stays on sub-warp row_dot_20_sub8 to avoid m16n8k16 N=8 padding.
    if (!g_grouped_v1 && cap_entries > 10 && L.gu_type == 40 && L.d_type == 40 && !L.gu_nib && L.had_block == 0 && g_exp_phase == 0 &&
        nvfp4_decode_sm120_available()) {
        const size_t f0 = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float);
        const size_t fa0 = (f0 + 255) & ~(size_t) 255;
        void* hq_ptr = (uint8_t*) scratch + 3 * fa0;
        if (nvfp4_decode_sm120_grouped(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                       cap_groups, cap_entries, x_q8_1, hq_ptr, out, stream)) {
            return;
        }
    }
    const bool w64_tc_gu_done = false;
    const bool w64_tc_hot_gu = false; (void) w64_tc_hot_gu;
    const bool w64_tc_hot_dn = false; (void) w64_tc_hot_dn;
    const bool w64_kqp_bucketed = false; (void) w64_kqp_bucketed;
    const int32_t* w64_cold_cnt = nullptr; (void) w64_cold_cnt;
    const int32_t* w64_cold_idx = nullptr; (void) w64_cold_idx;
    // (OWN-I8: this fallback no longer hands its calls to native_expert_i8: that kernel reads its own activation image, native_expert_i8_quantize's, and this call's rows are q8_1
    //  blocks.  The prompt path's MMQ groups, where the kernel was measured, quantize the image themselves.)
    strata::rt::Stream s = (strata::rt::Stream) stream;
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + fa);
    float* h = (float*) ((uint8_t*) scratch + 2 * fa);
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    const auto* X = (const block_q8_1*) x_q8_1;
    if (L.gu_nib) {   // STRATA_EXPERT_NIBBLE's slots: the switch is refused at start in a build without the kernels
        std::fprintf(stderr, "native_expert_grouped: 4-bit gate/up slots are not built into this engine\n");
        std::exit(1);
    }
    // STRATA_EXPDEC_ROW=1 (gfx906 only): the T=1 decode expert pair as the two row kernels above - gate/up with
    // SwiGLU and the q8_1 blocks fused into one launch, the down rows in a second - in place of the segment's
    // four to five launches (CUDA-layout or LDS gate/up + SwiGLU + quantize + down).  Checked before V2 / V2K:
    // this build does not carry those layouts for this model's formats anyway.
    if (expdec_row_on() && !g_grouped_v1 && !nib_layout(L) && L.had_block == 0 && L.tail_off == 0 &&
        g_exp_phase == 0 && cap_entries <= 8 && L.n_embd % 32 == 0 && L.n_ff % 32 == 0 &&
        (L.gu_type == 12 || L.gu_type == 13 || L.gu_type == 23) &&
        (L.d_type == 13
         || L.d_type == 14
         )) {
        static const int gw = [] { const char* v = std::getenv("STRATA_EXPDEC_ROW_W"); return v ? std::atoi(v) : 16; }();
        const strata::rt::Dim3 ggu((unsigned) (L.n_ff / 32), (unsigned) cap_groups);
#define STRATA_EXPDEC_GU_W(W) \
        switch (L.gu_type) { \
            case 12:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_expdec_row_gu_kernel"), ::strata::rt::to_dim3((ggu)), ::strata::rt::to_dim3(((W) * 32)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break; \
            case 13:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_expdec_row_gu_kernel"), ::strata::rt::to_dim3((ggu)), ::strata::rt::to_dim3(((W) * 32)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break; \
            case 23:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_expdec_row_gu_kernel"), ::strata::rt::to_dim3((ggu)), ::strata::rt::to_dim3(((W) * 32)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break; \
            default: break; \
        }
        if (gw == 8) { STRATA_EXPDEC_GU_W(8); }
        else if (gw == 32) { STRATA_EXPDEC_GU_W(32); }
        else { STRATA_EXPDEC_GU_W(16); }
#undef STRATA_EXPDEC_GU_W
        check("native_expdec_row/gu");
        const strata::rt::Dim3 gd((unsigned) ((L.n_embd + 7) / 8), (unsigned) cap_groups);
        switch (L.d_type) {
            case 13:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_expdec_row_dn_kernel"), ::strata::rt::to_dim3((gd)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
            case 14:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_expdec_row_dn_kernel"), ::strata::rt::to_dim3((gd)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
            default: break;
        }
        check("native_expdec_row/dn");
        strata::dispatch::kernel(strata::dispatch::kExpert, 9, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);
        return;
    }
    // STRATA_EXPERT_NIBBLE (nib_layout): only the gate/up step below takes another kernel (launch_gu_nib, in place of
    // launch_gu); SwiGLU, the q8_1 quantization and the down rows (GGUF, at L.down_off) are the layout's own
    static const bool v2 = [] { const char* v = std::getenv("STRATA_EXPERT_V2"); return v && v[0] == '1'; }();
    if (v2 && !nib_layout(L) && L.had_block == 0 && L.tail_off == 0 && L.gu_type == 21 && L.d_type == 20 && L.n_embd == 2560 && L.n_ff == 640) {   // S26: see s26_gu_l_kernel
        // S26 STRATA_TSUM=1: the sums as one transposed butterfly per warp (s26_tsum.cuh; bitwise the same values)
        static const bool ts = [] { const char* v = std::getenv("STRATA_TSUM"); return v && v[0] == '1'; }();
        // (+ down rows' items spread evenly over the lanes, one load group: bitwise, harness 1.09-1.12x vs 1.03-1.06x;
        // the same for gate / up was 0.6-0.8x)
        if (ts) s26_launch_l<true, true, 4, 4, true, true, true, 1>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h,
                                                             hq, out, (long long) cap_entries * L.n_ff);
        else s26_launch_l<true, true, 4, 4, true, true>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h,
                                                        hq, out, (long long) cap_entries * L.n_ff);
        check("native_expert_grouped (v2)");
        return;
    }
    // stream B: UD-Q4_K_XL's Q4_K / Q5_K gate/up and Q5_1 / Q8_0 down (see S27 above)
    // MODEL-UPDATE: on by default on gfx12 (every output the old kernels' bits; R9700, UD-Q4_K_XL decode, 5 interleaved
    // pairs: story +1.2% 5/5, code +0.8% 5/5, after 6K +0.2% 4/5) and, since round 0215, on Windows gfx1151 (below);
    // STRATA_EXPERT_V2K=0 turns it off, =1 turns it on elsewhere (not measured on other cards)
    static const bool v2k = [] {
        const char* v = std::getenv("STRATA_EXPERT_V2K");
        if (v != nullptr && v[0] != '\0') return v[0] == '1';
        return false;
    }();
    // Qwen3.6-35B-A3B / Qwen4-35B-A3B (n_embd 2048, n_ff 512, Q4_K / Q5_K gate+up, Q5_K down): under STRATA_HALO_Q4=1 fast mode,
    // prefer 2-kernel fused EXP_MODE=8 + sub16 down over 3-kernel v2k unless STRATA_EXPERT_V2K=1 was set explicitly.
    const bool halo_skip_v2k = (strata::core::halo_q4_fast() || strata::core::r9700_q4_active()) && std::getenv("STRATA_EXPERT_V2K") == nullptr;
    const bool q36geo = L.n_embd == 2048 && L.n_ff == 512 && L.d_type == 13 && !halo_skip_v2k;
    if (v2k && L.had_block == 0 && L.tail_off == 0 && (L.gu_type == 12 || L.gu_type == 13) &&
        (((L.d_type == 7 || L.d_type == 8) && L.n_embd == 2560 && L.n_ff == 640) || q36geo)) {
        static const bool ts = [] { const char* v = std::getenv("STRATA_TSUM"); return v && v[0] == '1'; }();
        const long long nh = (long long) cap_entries * L.n_ff;
#define STRATA_V2K(G, D) s27_launch_ts<G, D>(ts, L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h, hq, out, nh)
        if (q36geo) {
            // the gate/up of the V2K path (4 rows per warp, the chunk's activations in LDS) + SwiGLU/q8_1, and the old down kernel:
            // for n_ff 512 the new down kernel measured slower (15.1 vs 13.4 us per layer on gfx1201, R9700)
            const strata::rt::Dim3 ggu((unsigned) (2 * L.n_ff / (GU_ROWS * 4)), (unsigned) cap_groups);
            if (L.gu_type == 12)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s27_gu_kernel"), ::strata::rt::to_dim3((ggu)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s27_gu_kernel"), ::strata::rt::to_dim3((ggu)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("s26_swiglu_q8_1_kernel"), ::strata::rt::to_dim3(((unsigned) ((nh + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), gate, up, h, hq, nh);
            const strata::rt::Dim3 gd((unsigned) ((L.n_embd + 7) / 8), (unsigned) cap_groups);
            launch_down<13>(gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        }
        else if (L.gu_type == 12 && L.d_type == 7) STRATA_V2K(12, 7);
        else if (L.gu_type == 12) STRATA_V2K(12, 8);
        else if (L.d_type == 7) STRATA_V2K(13, 7);
        else STRATA_V2K(13, 8);
#undef STRATA_V2K
        check("native_expert_grouped (v2k)");
        return;
    }
    const bool v1 = g_grouped_v1;
    const int64_t gy = (v1 || grid_groups <= 0 || grid_groups > cap_groups) ? cap_groups : grid_groups;
    // gu_sub16_rows: launch_gu takes the 16-row (16-lane) kernel only for a split format whose rows have exactly 80 calls
    // (native_gu_multi_kernel: xb == 80 && nb * ipb == 80); every other row shape runs its full-warp rows, 8 a block, in
    // ONE pass over blockIdx.x, so a 16-row grid there computed only rows 0 .. n_ff - 1 (the gate) and never the up rows.
    // That was the case of Q8_0 gate/up (320 calls at 2560; UD-Q6_K_XL layer 2, the rt-q8 drafter) with STRATA_KQ_SPLIT=1;
    // the old test (qk != 128, not Q4_K / Q5_K) gives the same 16 / 8 as this one for every other split type (IQ*, Q2_0,
    // NVFP4: 80 calls; Q4_K / Q5_K / APR trellis: 160).
    const bool gu_sub16_rows = !g_old_kernels && !g_no_sub16_gu && gu_split(L.gu_type) &&
                               ((L.n_embd == 2560 && gu_calls(L.gu_type, L.n_embd) == 80) || iq_sub64_gu(L));
    const int gu_rows = gu_sub16_rows ? 16 : GU_ROWS;
    const strata::rt::Dim3 ggu((unsigned) ((2 * L.n_ff + gu_rows - 1) / gu_rows), (unsigned) gy);
    const int em0 = exp_mode();
    const bool fused_gu = w64_tc_gu_done || (!nib_layout(L) && L.had_block == 0 && em0 == 8 && L.n_embd <= 4096 &&
                          ((kExpLds16 && L.gu_type == 16) || L.gu_type == 17 || L.gu_type == 18 || L.gu_type == 19 || L.gu_type == 20 ||
                           L.gu_type == 21 || L.gu_type == 22 || L.gu_type == 23 || L.gu_type == 29 || L.gu_type == 42 ||
                           L.gu_type == 8 || L.gu_type == 10 || L.gu_type == 11 || L.gu_type == 12 || L.gu_type == 13 ||
                           L.gu_type == 14 ||
                           L.gu_type == 40) &&
                          L.n_ff % 32 == 0);
    if (fused_gu && g_exp_phase != 2 && !w64_tc_gu_done) {
        const strata::rt::Dim3 gl((unsigned) (L.n_ff / 32), (unsigned) cap_groups);
        const size_t sh = (size_t) LDS_NT * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
#define STRATA_GU_FUSED_PDL(T) ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), gl, strata::rt::Dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, (const int32_t*) nullptr)
#define STRATA_GU_FUSED_PDL_512(T) ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), gl, strata::rt::Dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, (const int32_t*) nullptr)
        const bool nt512 = gu_nt512() && L.n_embd == 2048 && (L.gu_type == 8 || (L.gu_type >= 10 && L.gu_type <= 13)
                                                                || L.gu_type == 14
                                                                );   // K-quant / Q8_0 gate-up of Qwen4's width: 16 warps a block (STRATA_GU_NT512=1)
        if (nt512) {
            switch (L.gu_type) {
                case 8:  STRATA_GU_FUSED_PDL_512(8); break;
                case 10: STRATA_GU_FUSED_PDL_512(10); break;
                case 11: STRATA_GU_FUSED_PDL_512(11); break;
                case 12: STRATA_GU_FUSED_PDL_512(12); break;
                case 13: STRATA_GU_FUSED_PDL_512(13); break;
                case 14: STRATA_GU_FUSED_PDL_512(14); break;
                default: break;
            }
        } else if (strata::core::kqp_amd_dec() && L.n_embd == 2048 &&
                   (L.gu_type == 10 || L.gu_type == 11 || L.gu_type == 12 || L.gu_type == 13 || L.gu_type == 23 || L.gu_type == 42)) {
        // KQP AMD bit-exact 2-3 CTA/CU LNT=8 dual-row 16-lane sub-warp GU + 0-ULP INT8 WMMA for hot buckets (cnt >= min_cnt).
        const size_t sh8 = (size_t) 8 * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
        switch (L.gu_type) {
            case 10:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh8), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 11:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh8), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 12:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh8), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 13:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh8), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 23:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh8), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 42:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh8), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            default: break;
        }
        } else if (strata::core::r9700_q4_moe_lds8() && strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_MOE_GU8", true) && L.n_embd == 2048 &&
                   (L.gu_type == 16 || L.gu_type == 17 || L.gu_type == 18 || L.gu_type == 21 || L.gu_type == 22)) {
        const size_t sh8 = (size_t) 8 * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
        switch (L.gu_type) {
            case 16:
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh8), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 17:
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh8), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 18:
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh8), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 21:
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh8), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 22:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh8), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            default: break;
        }
        } else if (strata::core::rdna23_active() || strata::core::r9700_q4_active()) {
        switch (L.gu_type) {
            case 8:   ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 10:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 11:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 12:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 13:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 14:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 16:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 17:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 18:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 19: STRATA_GU_FUSED_PDL(19); break;   // (gate/up type 19 is fused only since owner/gpu-rtxpro6000: its own launch, not the <22> default)
            case 20:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 21:
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 23:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 29:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 40:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            case 42:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
            default:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_fused_kernel"), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        }
        } else {
#define STRATA_GU_FUSED_IQ(T) STRATA_GU_FUSED_PDL(T)
        switch (L.gu_type) {
            case 8:  STRATA_GU_FUSED_PDL(8); break;
            case 10: STRATA_GU_FUSED_PDL(10); break;
            case 11: STRATA_GU_FUSED_PDL(11); break;
            case 12: STRATA_GU_FUSED_PDL(12); break;
            case 13: STRATA_GU_FUSED_PDL(13); break;
            case 14: STRATA_GU_FUSED_PDL(14); break;
            case 16: STRATA_GU_FUSED_IQ(16); break;
            case 17: STRATA_GU_FUSED_IQ(17); break;
            case 18: STRATA_GU_FUSED_IQ(18); break;
            case 19: STRATA_GU_FUSED_IQ(19); break;
            case 20: STRATA_GU_FUSED_PDL(20); break;
            case 21: {
                static const bool wide = env_on("STRATA_AD102_IQ_GU512");
                if (wide && L.n_embd == 2048) STRATA_GU_FUSED_PDL_512(21);
                else STRATA_GU_FUSED_IQ(21);
                break;
            }
            case 23: STRATA_GU_FUSED_PDL(23); break;
            case 29: STRATA_GU_FUSED_IQ(29); break;
            case 40: {
                    STRATA_GU_FUSED_PDL(40);
                break;
            }
            case 42: STRATA_GU_FUSED_PDL(42); break;
            default: STRATA_GU_FUSED_IQ(22); break;
        }
#undef STRATA_GU_FUSED_IQ
        }
#undef STRATA_GU_FUSED_PDL_512
#undef STRATA_GU_FUSED_PDL
        check("native_expert_grouped/gu fused");
    }
    // 147-verify STRATA_GU_SWIGLU=1: gate/up + SwiGLU + q8_1 in one launch where the CUDA layout's 16-lane kernel would run
    bool gs_done = false;
    const bool gs_layout = !fused_gu && (em0 == 0 || (em0 >= 5 && kExpFallback == 0));
    if (gs_layout && !nib_layout(L) && g_exp_phase == 0 && !v1 && gu_swiglu_on() && !(expdec_mode() && !g_old_kernels && expdec_gu_ok(L))) {
        switch (L.gu_type) {
#define STRATA_GS(T) case T: gs_done = launch_gu_swiglu<T>(L, gy, s, grp_ptr, grp_start, n_groups, ent_tok, X, hq); break;
            STRATA_GU_FMTS(STRATA_GS)
#undef STRATA_GS
            default: break;
        }
        if (gs_done) check("native_expert_grouped/gu+swiglu");
    }
    {   // BW-MEASURE: which gate/up form ran: 1 = fused gate/up/SwiGLU/q8_1 (em 8), 2 = GU_SWIGLU one launch, 3 = separate gate/up + SwiGLU launches
        const int gu_form = fused_gu ? 1 : (gs_done ? 2 : 3);
        strata::dispatch::kernel(strata::dispatch::kExpert, gu_form, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);
    }
    if (g_exp_phase != 2 && !fused_gu && !gs_done) {
    const bool lds_gu = !nib_layout(L) && (em0 == 5 || em0 == 6 || em0 == 7 || em0 == 8) && ((kExpLds16 && L.gu_type == 16) || L.gu_type == 18 || L.gu_type == 21 || L.gu_type == 22 || L.gu_type == 23);
    if (lds_gu) {
        const strata::rt::Dim3 gl((unsigned) ((2 * L.n_ff + LDS_RB - 1) / LDS_RB), (unsigned) cap_groups);
        const size_t sh = (size_t) LDS_NT * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
        switch (L.gu_type) {
            case 16: if (em0 >= 7)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_gu_lds_kernel_v0<16, 1, true>), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else if (em0 == 6)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_gu_lds_kernel_v0<16, 1>), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_gu_lds_kernel_v0<16, 0>), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            case 18: if (em0 >= 7)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_gu_lds_kernel_v0<18, 1, true>), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else if (em0 == 6)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_gu_lds_kernel_v0<18, 1>), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_gu_lds_kernel_v0<18, 0>), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            case 21: if (em0 >= 7)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_gu_lds_kernel_v0<21, 1, true>), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else if (em0 == 6)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_gu_lds_kernel_v0<21, 1>), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_gu_lds_kernel_v0<21, 0>), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            case 23: if (em0 >= 7)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_gu_lds_kernel_v0<23, 1, true>), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_gu_lds_kernel_v0<23, 1>), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            default: if (em0 >= 7)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_gu_lds_kernel_v0<22, 1, true>), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else if (em0 == 6)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_gu_lds_kernel_v0<22, 1>), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_gu_lds_kernel_v0<22, 0>), ::strata::rt::to_dim3((gl)), ::strata::rt::to_dim3((256)), (size_t)(sh), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        }
    } else {
    const int em = em0 >= 5 ? kExpFallback : em0;
    const strata::rt::Dim3 ggu_amd((unsigned) ((2 * L.n_ff + (em == 1 ? 3 : em == 4 ? 31 : 15)) / (em == 1 ? 4 : em == 4 ? 32 : 16)), (unsigned) cap_groups);
#define STRATA_GU_AMD(T) \
    case T: if (em == 1)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_amd_kernel"), ::strata::rt::to_dim3((ggu_amd)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); \
            else if (em == 4)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_amd_kernel"), ::strata::rt::to_dim3((ggu_amd)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); \
            else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_gu_amd_kernel"), ::strata::rt::to_dim3((ggu_amd)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
    // the AMD layouts cover the IQ packs' gate/up types; Unsloth's Q4_K / Q5_K take the CUDA layout below
    const bool amd_gu = L.gu_type == 16 || L.gu_type == 17 || L.gu_type == 18 || L.gu_type == 19 || L.gu_type == 21 || L.gu_type == 22 ||
                        L.gu_type == 23 || L.gu_type == 29 || L.gu_type == 42;
    if ((em == 1 || em == 2 || em == 4) && amd_gu && !nib_layout(L)) {
        switch (L.gu_type) {
            STRATA_GU_AMD(16) STRATA_GU_AMD(17) STRATA_GU_AMD(18) STRATA_GU_AMD(19) STRATA_GU_AMD(21) STRATA_GU_AMD(22) STRATA_GU_AMD(23)
            STRATA_GU_AMD(29) STRATA_GU_AMD(42)
        }
    } else
#undef STRATA_GU_AMD
    if (!expdec_gu(L, gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, gate, up))   // STRATA_EXPDEC=1
    switch (L.gu_type) {
#define STRATA_GU(T) case T: launch_gu<T>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        STRATA_GU_FMTS(STRATA_GU)
#undef STRATA_GU
        default: std::fprintf(stderr, "native_expert_grouped: gate/up type %d\n", L.gu_type); std::exit(1);
    }
    }
    check("native_expert_grouped/gu");
    if (g_exp_phase == 3) return;   // the bench: gate/up only
    const long long nh = (long long) cap_entries * L.n_ff;
    // 默认用单内核完成 SwiGLU 与 q8_1 量化，去掉中间浮点 h 的写回/重读；
    // STRATA_HIP_SWIGLU_FUSED=0 保留原来的两段内核用于 A/B 对比（位级一致）。
    static const bool sw_fused = [] {
        const char* v = std::getenv("STRATA_HIP_SWIGLU_FUSED");
        return v == nullptr || env_on("STRATA_HIP_SWIGLU_FUSED");
    }();
    const bool sw_v1 = v1 || !sw_fused;
    // APR: Hadamard-folded down weights take the rotated h, so h exists as floats first (the separate passes)
    if (sw_v1 || L.had_block > 0) {
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_swiglu_entries_kernel_v0), ::strata::rt::to_dim3(((unsigned) ((nh + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), gate, up, h, nh);
        if (L.had_block > 0)   // APR: the down weights are Hadamard-folded, so is their input (in place, every entry row)
            hadamard_rows(h, h, cap_entries, L.n_ff, L.had_block, L.d_signs, s);
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_quantize_q8_1_kernel_v0), ::strata::rt::to_dim3(((unsigned) ((nh + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), h, hq, nh);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_swiglu_q8_1_entries_kernel_v0), ::strata::rt::to_dim3(((unsigned) ((nh + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), gate, up, grp_start, n_groups,
                                                                                (int) L.n_ff, hq);
    }
    check("native_expert_grouped/swiglu");
    }
    if (g_exp_phase == 1) return;
    const bool tq_sub8 = (L.d_type == 144 || L.d_type == 146) && !g_old_kernels && !g_no_sub16_gu && L.n_ff == 640 && (tq_stage_on() || tq_sub8_on());   // the trellis down rows as 8-lane rows
    // iq_sub64_d: the IQ types' 16-call down rows at FF 512 as 8-lane rows (launch_down's NV16_SUB8 kernel), 32 a block
    const int d_rows = iq_sub64_d(L) ? 32 :
                       (!g_old_kernels && !g_no_sub16_gu && L.n_ff == 640) ? (L.d_type == 20 || L.d_type == 40 || tq_sub8 ? 32 : (L.d_type == 42 ? 16 : 8)) : 8;
    const int tq_ch = tq_sub8 ? tq_row_chunks() : 1;   // the staged trellis down kernel takes this many 32-row chunks a block
    const strata::rt::Dim3 gd((unsigned) (((L.n_embd + d_rows - 1) / d_rows + tq_ch - 1) / tq_ch), (unsigned) gy);
    if (sm86_down_ws(L, gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out)) {
        check("native_expert_grouped/down sm86_ws");
        return;
    }
    const int em0d = sm75_down_em(em0, cap_groups);
    int dev_d = 0;
    strata::rt::get_device(&dev_d);
    // gfx1151: the LDS down kernel is slower than the CUDA layout for IQ4_NL (86 vs 63 us, 24 groups) and faster for Q2_0 (-18%)
    const bool lds_down_ok = L.n_ff <= 4096 &&
                             (L.d_type == 8 || L.d_type == 10 || L.d_type == 11 || L.d_type == 12 || L.d_type == 13 ||
                              L.d_type == 14 ||
                              L.d_type == 16 || L.d_type == 17 || L.d_type == 18 || L.d_type == 21 ||
                              L.d_type == 22 || L.d_type == 23 ||
                              L.d_type == 42 || L.d_type == 40 || (L.d_type == 20 && !gfx1151_exp8(dev_d)));
    if ((em0d == 7 || em0d == 8) && lds_down_ok) {
        const strata::rt::Dim3 gl((unsigned) ((L.n_embd + LDS_RB - 1) / LDS_RB), (unsigned) cap_groups);
        const size_t sh = (size_t) LDS_NT * (size_t) (L.n_ff / 32) * sizeof(block_q8_1);
#define STRATA_DOWN_LDS_PDL(T) ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_down_lds_kernel_v0<T>), gl, strata::rt::Dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr)
#define STRATA_DOWN_LDS_PDL_H(T) ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_down_lds_kernel_v0<T, 256, false, false, true>), gl, strata::rt::Dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr)
#define STRATA_DOWN_LDS_PDL_512(T) ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_down_lds_kernel_v0<T, 512>), gl, strata::rt::Dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr)
        if (gu_nt512() && L.n_embd == 2048 && (L.d_type == 8 || L.d_type == 12 || L.d_type == 13
                                               || L.d_type == 14
                                               )) {   // K-quant / Q8_0 down of Qwen4's width: 16 warps a block (STRATA_GU_NT512=1)
            switch (L.d_type) {
                case 8:  STRATA_DOWN_LDS_PDL_512(8); break;
                case 12: STRATA_DOWN_LDS_PDL_512(12); break;
                case 13: STRATA_DOWN_LDS_PDL_512(13); break;
                case 14: STRATA_DOWN_LDS_PDL_512(14); break;
                default: break;
            }
        } else {
        const int halo_sub512 = (strata::core::halo_q4_fast() || strata::core::r9700_q4_active() || strata::core::kqp_amd_dec()) ? 1 : 0;
        const bool kqp_sub8 = strata::core::kqp_amd_dec() && L.n_ff == 512;
#define STRATA_DOWN_LDS_PDL_S8(T) ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_down_lds_kernel_v0<T, 256, false, false, false, LDS_NT, true>), gl, strata::rt::Dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr)
#define STRATA_DOWN_LDS_IQ(T) STRATA_DOWN_LDS_PDL(T)
        switch (L.d_type) {
            case 8:  if (halo_sub512) STRATA_DOWN_LDS_PDL_H(8); else STRATA_DOWN_LDS_PDL(8); break;
            case 10: if (kqp_sub8) STRATA_DOWN_LDS_PDL_S8(10); else STRATA_DOWN_LDS_PDL(10); break;
            case 11: if (kqp_sub8) STRATA_DOWN_LDS_PDL_S8(11); else STRATA_DOWN_LDS_PDL(11); break;
            case 12: if (halo_sub512) STRATA_DOWN_LDS_PDL_H(12); else STRATA_DOWN_LDS_PDL(12); break;
            case 13: if (halo_sub512) STRATA_DOWN_LDS_PDL_H(13); else STRATA_DOWN_LDS_PDL(13); break;
            case 14: if (halo_sub512) STRATA_DOWN_LDS_PDL_H(14); else STRATA_DOWN_LDS_PDL(14); break;
            case 16: STRATA_DOWN_LDS_IQ(16); break;
            case 17: STRATA_DOWN_LDS_IQ(17); break;
            case 18: STRATA_DOWN_LDS_IQ(18); break;
            case 20: STRATA_DOWN_LDS_PDL(20); break;
            case 21: {
                {
                    static const bool wide = env_on("STRATA_AD102_IQ_DOWN512");
                    static const bool fixed = env_on("STRATA_AD102_IQ_FIXED");
                    if (fixed && L.n_embd == 2048 && L.n_ff == 512) {
                        if (wide) ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_down_lds_kernel_v0<21, 512, false, false, false, LDS_NT, false, 99999, true>), gl, strata::rt::Dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr);
                        else ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_native_down_lds_kernel_v0<21, 256, false, false, false, LDS_NT, false, 99999, true>), gl, strata::rt::Dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, (const int32_t*) nullptr);
                    } else if (wide && L.n_embd == 2048 && L.n_ff == 512) STRATA_DOWN_LDS_PDL_512(21);
                    else STRATA_DOWN_LDS_IQ(21);
                }
                break;
            }
            case 22: STRATA_DOWN_LDS_IQ(22); break;
            case 23: if (kqp_sub8) STRATA_DOWN_LDS_PDL_S8(23); else STRATA_DOWN_LDS_PDL(23); break;
            case 40: {
                    STRATA_DOWN_LDS_PDL(40);
                break;
            }
            default: if (kqp_sub8 && L.d_type == 42) STRATA_DOWN_LDS_PDL_S8(42); else STRATA_DOWN_LDS_PDL(42); break;
        }
#undef STRATA_DOWN_LDS_IQ
#undef STRATA_DOWN_LDS_PDL_S8
        }
#undef STRATA_DOWN_LDS_PDL_512
#undef STRATA_DOWN_LDS_PDL_H
#undef STRATA_DOWN_LDS_PDL
        check("native_expert_grouped/down");
        return;
    }
    const int em = em0d >= 5 ? kExpFallback : em0d;
    const strata::rt::Dim3 gd_amd((unsigned) ((L.n_embd + (em == 1 ? 3 : em == 4 ? 31 : 15)) / (em == 1 ? 4 : em == 4 ? 32 : 16)), (unsigned) cap_groups);
#define STRATA_D_AMD(T) \
    case T: if (em == 1)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_down_amd_kernel"), ::strata::rt::to_dim3((gd_amd)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); \
            else if (em == 4)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_down_amd_kernel"), ::strata::rt::to_dim3((gd_amd)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); \
            else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_down_amd_kernel"), ::strata::rt::to_dim3((gd_amd)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
    // the AMD layouts cover the IQ packs' down types; the others (Unsloth's Q4_K / Q5_K / Q5_1 / Q8_0) take the
    // CUDA layout below
    if ((em == 1 || em == 2 || em == 4) && (L.d_type == 20 || L.d_type == 23 || L.d_type == 42)) {
        switch (L.d_type) {
            STRATA_D_AMD(20) STRATA_D_AMD(23) STRATA_D_AMD(42)
        }
    } else
#undef STRATA_D_AMD
    if (!expdec_down(L, gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out))   // STRATA_EXPDEC=1
    switch (L.d_type) {
#define STRATA_DOWN(T) case T: launch_down<T>(gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        STRATA_D_FMTS(STRATA_DOWN)
#undef STRATA_DOWN
        default: std::fprintf(stderr, "native_expert_grouped: down type %d\n", L.d_type); std::exit(1);
    }
    check("native_expert_grouped/down");
}

bool native_expert_grouped_atomic_r97(const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                                      const int32_t* grp_start, const int32_t* n_groups,
                                      const int32_t* ent_dst, const int32_t* ent_tok, const float* ent_w,
                                      int64_t cap_groups, int64_t cap_entries, const void* x_q8_1,
                                      void* scratch, float* bo_out, void* stream) {
    (void) L; (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_dst; (void) ent_tok; (void) ent_w;
    (void) cap_groups; (void) cap_entries; (void) x_q8_1; (void) scratch; (void) bo_out; (void) stream;
    return false;
}

}  // namespace strata::kernels

// ---------------------------------------------------------------- STRATA_EXPERT_NIBBLE: expert_nibble.hpp's functions
namespace strata::core::nibble {


int prepare(void* stream) {
    (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
}

int transcode(const LayerVram& L, const void* staging, int64_t n, const unsigned long long* slot_ptrs,
              unsigned long long* bad, void* stream) {
    (void) L; (void) staging; (void) n; (void) slot_ptrs; (void) bad; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
}


int check_gguf(const LayerVram& L, const void* staging, int64_t n, const unsigned long long* slot_ptrs,
               unsigned long long* bad, void* stream) {
    (void) L; (void) staging; (void) n; (void) slot_ptrs; (void) bad; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
}

int gather_gguf(const LayerVram& L, const uint8_t* const* slots, int first, int n, void* gu_dst, uint64_t gu_stride,
                void* d_dst, uint64_t d_stride, uint64_t zero_bytes, void* stream) {
    (void) L; (void) slots; (void) first; (void) n; (void) gu_dst; (void) gu_stride; (void) d_dst; (void) d_stride;
    (void) zero_bytes; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
}

int hash_slots(const LayerVram& L, const unsigned long long* slot_ptrs, int64_t n, unsigned long long* out, void* stream) {
    (void) L; (void) slot_ptrs; (void) n; (void) out; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
}

}  // namespace strata::core::nibble

// ---- Volta prompt experts (STRATA_PF_WMMA): a group's experts as one launch of FP16 tensor-core tiles, the weights
// dequantized into shared memory by dq_dispatch (the FP16 path's own formulas), the activations FP16, FP32 sums.
// Replaces MMQ's dp4a products on sm_70, and the FP16 path's dequantize-to-global + one cuBLAS call per expert.
namespace strata::kernels {
bool gemm_iq_f16_grouped(int, const void*, size_t, int, int, const void*, int, const int32_t*, int, int, float*, int, void*) {
    return false;
}
}  // namespace strata::kernels

