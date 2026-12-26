// src/prefill/moe_fused_iq_q36.cu - Strata's fused int8 prompt-expert kernels (moe_fused_iq.cu) compiled a second time
// for Qwen3.6-35B-A3B's expert shape (n_embd 2048, n_ff 512), beside the copy for the compiled geometry (Flash-Next:
// 2560 / 640), so the Qwen3.6 engine (src/qwen35/q36_engine.cu) reads its prompt experts with them instead of llama.cpp's
// MMQ.  moe_fused_iq.cu is not changed: it is included here with the shape override of moe_fused.hpp and its namespace
// renamed to strata::prefill::fused_q36, so every function of the original copy keeps its code and every name here is
// this copy's own.  The API the engine calls is declared in include/strata/prefill/moe_fused_q36.hpp.
//
// CUDA, and HIP on gfx12 (the native_w11_kernel launches; the gfx11 F16 kernels of moe_f16_kq.cu are not part of this copy: its f16kq namespace is a stub below).

// the headers the original includes, processed once here before the rename (none declares a name `fused`)
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

#include "strata/core/emulate.hpp"
#include "strata/core/gfx12_platform_defaults.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/prefill/fused_tile_rule.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/nvfp4_prefill_mode.hpp"
#include "strata/prefill/pf_fused_override.hpp"

#define STRATA_FUSED_GEO_N_EMBD 2048
#define STRATA_FUSED_GEO_N_FF 512
#define fused fused_q36

// ---- begin inlined engine/src/prefill/moe_fused_iq.cu ----
// src/prefill/moe_fused_iq.cu - see include/strata/prefill/moe_fused_iq.hpp (#136: the native packs' prompt experts on
// the fused int8 kernels of moe_fused.cu).
//
// The arithmetic.  An activation block of 32 values is x = d_x * a, a = round(x / d_x) in -127..127, stored in natural
// order (per 64 values: 64 codes, then {d_0, d_1} and 8 unused bytes - 80 bytes, the Q2_0 path's size).  A weight
// block of 32 (or 16) values is w = d_w * q with q an int8: the i-quants' codebook entries with their signs applied
// (IQ2_XXS / IQ2_XS / IQ2_S: 0..43, IQ3_XXS: 0..62, IQ3_S: 0..15, IQ4_XS / IQ4_NL: -127..113), Q2_0's code - 1.  So
//     sum w x = d_w * d_x * sum q a,     |sum q a| <= 32 * 127 * 127 < 2^22,
// and the int32 dot becomes a float exactly with one float add: the mma starts from C = 0x4B400000 (the bits of
// 1.5 * 2^23), so as_float(D) - 1.5 * 2^23 is the dot.  Per output and 32 values: that add, d_w * d_x, one fma (the
// formats with a scale per 16 values: two dots, each times its d_w, then d_x).  d_w is llama.cpp's own: IQ2_XXS
// d (2s + 1) / 8, IQ2_XS / IQ2_S d (2s + 1) / 8 per 16, IQ3_XXS d (2s + 1) / 4, IQ3_S d (2s + 1), IQ4_XS d (s - 32),
// IQ4_NL and Q2_0 d (dequantize_row_* in ggml-quants.c, mmq-load-tiles.cuh).
//
// The load stage.  Per 64 values of K (a stage), a thread decodes one 32-value sub-block of one of the work item's
// weight rows: its block bytes are read from the blob with 16-bit loads (the GGUF blocks are 2-byte aligned: 66 / 74 /
// 82 / 98 / 110 / 136 / 18 bytes) one stage ahead into registers (and two 256-value blocks ahead into L2), then turned
// into 32 int8 and the sub-block's scales in shared memory, double-buffered.  The codebooks live in shared memory (up
// to 8 KB, IQ2_S).  The activations arrive by cp.async, four stages deep, as in moe_fused.cu; the fragments come by
// ldmatrix.  The products are mma.sync m16n8k32 (m16n8k16 for the formats with a scale per 16 values); the epilogues
// (SwiGLU, H to int8 per 32 features; down into the per-slot rows) are moe_fused.cu's.
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/host/schedule_scope.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/nvfp4_prefill_mode.hpp"
#include "strata/prefill/pf_fused_override.hpp"
#include "strata/prefill/fused_tile_rule.hpp"
#include "strata/prefill/fused_tq_default.hpp"
#include "strata/prefill/fused_tq_hip.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/kqp_cuda.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/halo_q4.hpp"
#include "strata/core/r9700_q4_pf.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/gfx12_platform_defaults.hpp"


// ---- begin inlined engine/src/prefill/moe_f16_common.cuh ----
// src/prefill/moe_f16_common.cuh - the parts the gfx11 F16 prompt-expert kernels share (STRATA_PF_F16=1): the
// switch, the work item's width, the int8 activations staged as F16, the WMMA over the token tiles and the two
// epilogues.  moe_f16_kq.cu (the K-quant kernels) and moe_fused_iq.cu (the other native formats) include it.
//
// A work item is 128 weight rows (gate/up: the 64 gate and 64 up rows of 64 features; down: 128 output rows) against
// one 64-row tile of fused::group or two consecutive tiles of one expert; each of the eight waves owns 16 of the
// weight rows.  The F16 WMMA accumulates all of K in F32.  The fragment loop and the epilogues' layouts follow gufo's
// RoutedF16GEMMKernel.
//
// Adapted from gufo 97b8645f: src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp (RoutedF16GEMMKernel).
// MIT License
// Copyright (c) 2026 gufo contributors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include <cstdint>
#include <cstdlib>
#include "strata/prefill/moe_fused.hpp"

#if defined(__HIPCC__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
                           defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
#define STRATA_F16_DEVICE 1
#else
#define STRATA_F16_DEVICE 0
#endif

namespace strata::prefill::fused::f16 {

constexpr int AB = 80;           // activation / H bytes per 64 values: 64 codes, {d0, d1}, {sum0, sum1}
constexpr int THREADS = 256;
constexpr int ROWS = 128;        // weight rows per work item
// The widths are the compiled geometry's (kMoeEmbd 2560 and kMoeFF 640 for Flash-Next: 10 gate/up items and 20 down items a tile).
static_assert(kMoeFF % 64 == 0 && kMoeEmbd % ROWS == 0, "the F16 expert kernels: the expert width must be a multiple of 64 (a gate/up item is 64 features) and the hidden width of 128 (a down item is 128 output rows)");
constexpr int GU_NFB = kMoeFF / 64, D_NFB = kMoeEmbd / ROWS;   // work items per tile: 64 features, 128 output rows
constexpr int GU_ACT_LD = kMoeEmbd / 64 * AB, H_LD = kMoeFF / 64 * AB;   // bytes per activation / H row

/// STRATA_PF_F16=1 (or =2, on top of STRATA_PF_FUSED=1): the covered formats take the F16 kernels on gfx11.
inline bool requested() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_F16");
        return v != nullptr && (v[0] == '1' || v[0] == '2');
    }();
    return on;
}

/// Two tiles a work item when an expert has a tile's rows or more on average.  gfx1151, Q4_K, top 10 over 512
/// experts, one 128-expert launch, ms (64 / 128): 1024 tokens 1.22 / 1.28, 2048 1.51 / 1.64, 4096 2.73 / 2.48, 8192
/// 4.76 / 4.59, 16384 9.19 / 8.46; Q5_1 down 2048 1.02 / 1.04, 4096 1.61 / 1.48, 16384 5.29 / 4.83.
/// STRATA_PF_F16_BN=64|128 forces one.
inline int pick_bn(int64_t n, int n_expert) {
    static const int forced = [] {
        const char* v = std::getenv("STRATA_PF_F16_BN");
        const int t = v ? std::atoi(v) : 0;
        return t == kTileRows || t == 2 * kTileRows ? t : 0;
    }();
    if (forced) return forced;
    return (double) n / (n_expert > 0 ? n_expert : 1) >= kTileRows ? 2 * kTileRows : kTileRows;
}

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;



/// The work item of block `w`: its tile (fused::group's tables), whether it is the second tile of a pair (the first
/// takes it), and its rows.  Returns false when the block has no work.


/// The int8 activation (or H) rows of a work item, staged as F16 per stage: BN rows x 8 chunks of 8 values, chunk
/// sub = kb * 4 + quarter, into LDS [sub][row] (stride BN + 1) - the B fragments' layout of the F16 WMMA.  A row past
/// the item's end is zero.
template <int BN> struct ActStage {
    static constexpr int FETCH = BN * 8 / THREADS, STRIDE = BN + 1, BYTES = 2 * 4 * STRIDE * 16;
    const uint8_t* src[FETCH];
    int slot[FETCH], sub[FETCH];
    uint2 codes[FETCH];
    float d[FETCH];
    // rows[t]: the row of item row t in `base` (rows of `ld` bytes), or -1
    
    
    
};

/// Two F16 WMMAs (K 32) of a wave's 16 weight rows against each live 16-row tile of the staged activations.


constexpr int GU_EPI_STRIDE = 18, GU_EPI_PLANE = 16 * GU_EPI_STRIDE;
constexpr int GU_EPI_BYTES = 8 * GU_EPI_PLANE * 4, D_EPI_BYTES = 8 * 256 * 4;

/// Gate/up epilogue (every wave; `lds` at least GU_EPI_BYTES, free): per token tile, each wave's 16 x 16
/// accumulators as plane [token][row] (waves 0-3 the gate rows, 4-7 the up rows), then a thread per (token, half of
/// the 64 features): SwiGLU, H as int8 per 32 features with its scale and the codes' sum (native_w11_kernel's H).


/// Down epilogue (`lds` at least D_EPI_BYTES, free): each wave's 16 x 16 tile through LDS ([token][row]), then 16
/// consecutive FP32 rows per routed row into dm [routed row][kMoeEmbd].
/// D16 (STRATA_PF_DM16): the rows go out as FP16 (saturated at +-65504, kMoeEmbd halves a row, two neighbouring columns in one 4-byte store from the even lane)
/// for moe_combine16 - half the bytes written here and read there.


}  // namespace strata::prefill::fused::f16

// ---- end inlined engine/src/prefill/moe_f16_common.cuh ----

#include "moe_f16_kq.hpp"
#include "moe_p1a.hpp"
#include "strata/quant/types.hpp"   // the type ids (GGUF's numbers, the same as ggml's): Strata's own table, no ggml.h

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
// (STRATA_PF_FUSED_TQ=1: CUDA sm_80+, HIP gfx12) the trellis types' int8 codebook, the same table the decode kernels and the trellis MMQ tiles
// read (tq.cuh's tq_lane_to_q8): the fused kernels take MMQ's int8 weight values exactly

// ---- begin inlined engine/src/kernels/cuda/tq_lut_i8.cuh ----
#pragma once
// int8 copy of the TQ codebook tq2t_lut_f16 (2048 2-D points): point i = (lo byte, hi byte) as int8,
// value ~= TQ_LUT_I8_SCALE * int8. One global scale (max |point| = 3.984375 -> 127); relative RMS error
// 0.0085 of the codebook std, far below the trellis quantization error.
// Generated from ggml-common.h (the tq2t codebook).
#include <cstdint>
#define TQ_LUT_I8_SCALE (3.984375f/127.0f)


// ---- end inlined engine/src/kernels/cuda/tq_lut_i8.cuh ----


#include <algorithm>
#include <atomic>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>


namespace strata::prefill::fused {
namespace {

void ck(strata::rt::Error e, const char* what) {
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "prefill fused experts (native): %s: %s\n", what, strata::rt::error_string(e));
        std::exit(1);
    }
}

// STRATA_PF_SYNC_DEBUG=1 (a diagnostic, #7115): the launch check ck() after a launch reports the first error the process has pending, which can come from
// any earlier kernel of any stream (an "illegal memory access" at "experts_native" names the check, not the kernel).  With the switch on every launch of the
// native fused kernels is followed by a stream synchronize and, on an error, a line that names THIS launch: stage, pair, rows, experts, tile, grid and the memory
// kind of the batch's blobs.  Off by default (the synchronize stalls the stream); the default launches and bits are unchanged.
bool sync_debug() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_SYNC_DEBUG"); return v != nullptr && v[0] == '1'; }();
    return on;
}
template <class B>
void dbg_sync(strata::rt::Stream s, const char* stage, const B& b, int gu_type, int d_type, int64_t n, int n_expert, int ww, unsigned grid) {
    if (!sync_debug()) return;
    std::vector<int> kind;   // the blobs' memory kinds are asked before the synchronize: after a fault the context answers nothing
    for (int i = b.e0; i < b.e1; ++i) {
        strata::rt::PointerAttributes pa{};   // the HIP build has no mapping for the CUDA names (fnx_hip.h maps the same two)
        if (strata::rt::pointer_get_attributes(&pa, b.blob[i - b.e0]) == strata::rt::Ok) kind.push_back((int) pa.type);
        else { strata::rt::last_error(); kind.push_back(-1); }
    }
    const strata::rt::Error e = strata::rt::stream_sync(s);
    if (e == strata::rt::Ok) return;
    std::fprintf(stderr, "prefill fused experts (native): STRATA_PF_SYNC_DEBUG: %s of pair %d / %d failed: %s (rows %lld, %d experts in the layer, batch experts [%d, %d), tile ww %d, grid %u)\n",
                 stage, gu_type, d_type, strata::rt::error_string(e), (long long) n, n_expert, b.e0, b.e1, ww, grid);
    for (int i = b.e0; i < b.e1; ++i)
        std::fprintf(stderr, "  blob of expert %d: %p memory type %d%s\n", i, (const void*) b.blob[i - b.e0], kind[(size_t) (i - b.e0)], kind[(size_t) (i - b.e0)] < 0 ? " (not known to the driver)" : "");
    std::exit(1);
}

constexpr int AB = 80;                  // activation bytes per 64 values: 64 codes, {d0, d1}, 8 unused
constexpr int MAGIC = 0x4B400000;       // the bits of 1.5 * 2^23
constexpr float MAGICF = 12582912.0f;
// 16 warps, each 64 weight rows x 16 routed rows; WW of them along the weight rows and 16 / WW along the routed rows: a
// work item is (WR = 64 WW weight rows) x (TR = 256 / WW routed rows of one expert) - 256 x 64 or 128 x 128, chosen
// per launch by the rows per expert (pick_ww)
constexpr int THREADS = 512;
constexpr int WLD = 80;                 // bytes per decoded weight row of a stage: 64 int8 + 16 (no bank conflicts)
 constexpr int tile_rows(int ww, int nt = THREADS) { return nt / 32 / ww * 16; }
 constexpr int weight_rows(int ww) { return 64 * ww; }
constexpr int ASTAGES = 4;              // cp.async depth of the activations (64 values of K a stage)
// Turing: 2 (its copies are plain loads, so depth buys nothing, and 4 does not fit its 64 KB of shared memory)
constexpr int ASTAGES_DEV = ASTAGES;
constexpr bool T75_DEV = false;
constexpr int GU_ROWS_K = kMoeEmbd, D_ROWS_K = kMoeFF;   // K of gate/up (n_embd) and of down (n_ff): the compiled geometry's (2560 and 640 for Flash-Next)
// The K-quant DOWNS of UD-Q4_K_XL / UD-IQ4_XS / UD-IQ3_XXS (a Q4_K or Q5_K gate/up with a Q5_K or Q6_K down) on the fused tensor-core kernels of this copy (STRATA_PF_FUSED_KQD, native_supported,
// experts_native).  A K-quant down row is walked in 256-value super-blocks, so K of the down (n_ff) must be a multiple of 256: the q4_lite geometry (Qwen4-35B-A3B, n_ff 512).  Flash-Next's
// 640 is not (its UD-Q4_K_XL has Q5_1 / Q8_0 downs: the pairs above), and the Qwen3.6 copy of this file (STRATA_FUSED_GEO_N_EMBD set by moe_fused_iq_q36.cu) has its own dispatch for the same
// pairs (native_supported_ext), so both keep the code they had: this is false there and every line it guards is discarded at compile time.
constexpr bool kKqDownGeo = false;
constexpr bool kKqDownDefault = false;   // STRATA_PF_FUSED_KQD unset, any card: off; compute capability 12.0, 8.9 and 8.6 (measured, phaseA-tests/notes-q4-bw.md) take it on top of this (dev_info)
// the weight rows of a product: gate/up 2 n_ff (1280), down n_embd (2560)
constexpr int GU_ROWS_N = kMoeGuRows, D_ROWS_N = kMoeEmbd;
constexpr int H_ROW_BYTES = D_ROWS_K / 64 * AB;   // bytes of a row of H in the int8 activation layout (800 for Flash-Next)
static_assert(GU_ROWS_K % 256 == 0 && D_ROWS_K % 64 == 0, "the native expert kernels: K of gate/up is whole 256-value super-blocks, K of down whole 64-value stages");

// the formats (ggml type ids)
static_assert((int) strata::quant::Type::IQ2_XXS == strata::prefill::fused_tile::kTypeIq2Xxs && (int) strata::quant::Type::IQ2_XS == strata::prefill::fused_tile::kTypeIq2Xs &&
              (int) strata::quant::Type::IQ2_S == strata::prefill::fused_tile::kTypeIq2S && (int) strata::quant::Type::IQ3_XXS == strata::prefill::fused_tile::kTypeIq3Xxs &&
              (int) strata::quant::Type::IQ3_S == strata::prefill::fused_tile::kTypeIq3S && (int) strata::quant::Type::IQ4_XS == strata::prefill::fused_tile::kTypeIq4Xs,
              "fused_tile_rule.hpp's default_gate_format uses ggml's type ids");
static_assert((int) strata::quant::Type::Q5_1 == strata::prefill::fused_tile::kTypeQ5_1 && (int) strata::quant::Type::Q8_0 == strata::prefill::fused_tile::kTypeQ8_0 && (int) strata::quant::Type::Q4_K == strata::prefill::fused_tile::kTypeQ4K &&
              (int) strata::quant::Type::Q5_K == strata::prefill::fused_tile::kTypeQ5K && (int) strata::quant::Type::Q6_K == strata::prefill::fused_tile::kTypeQ6K,
              "fused_tile_rule.hpp's wide_pair and kq_flash_kind use ggml's type ids");
constexpr int T_IQ2_XXS = (int) strata::quant::Type::IQ2_XXS, T_IQ2_XS = (int) strata::quant::Type::IQ2_XS, T_IQ2_S = (int) strata::quant::Type::IQ2_S,
              T_IQ3_XXS = (int) strata::quant::Type::IQ3_XXS, T_IQ3_S = (int) strata::quant::Type::IQ3_S, T_IQ4_XS = (int) strata::quant::Type::IQ4_XS,
              T_IQ4_NL = (int) strata::quant::Type::IQ4_NL, T_IQ1_M = (int) strata::quant::Type::IQ1_M, T_Q2_0 = (int) strata::quant::Type::Q2_0,
              // Aurora (opt-in, HIP gfx11 only): Unsloth UD-Q4_K_XL's experts - gate/up Q4_K (one layer Q5_K), down Q5_1
              // (five layers Q8_0).  Their weights are w = d_w q + m_w (a minimum), so a sub-block's dot is
              //   sum w x = d_x (d_w sum q a + m_w sum a):
              // the activation blocks carry sum a per 32 values in their eight spare bytes (quant_act_nat_kernel and
              // the H epilogue write it for every path; no other format reads it)
              T_Q2_K = (int) strata::quant::Type::Q2_K, T_Q3_K = (int) strata::quant::Type::Q3_K,
              T_Q4_K = (int) strata::quant::Type::Q4_K, T_Q5_K = (int) strata::quant::Type::Q5_K, T_Q5_0 = (int) strata::quant::Type::Q5_0, T_Q5_1 = (int) strata::quant::Type::Q5_1, T_Q8_0 = (int) strata::quant::Type::Q8_0,
              // CUDA opt-in (STRATA_PF_FUSED_Q6K=1): UD-Q6_K_XL's gate/up (47 layers; UD-Q5_K_XL's one Q6_K layer): w = d sc (q - 32), an
              // int8 scale per 16 values, no minimum
              T_Q6_K = (int) strata::quant::Type::Q6_K,
              // CUDA opt-in (STRATA_PF_FUSED_TQ=1): the Gyro trellis types (agentionai's ids, cmake/strata_ggml_tq_overlay.cmake; the pinned
              // ggml.h has no enumerators for them): 128 weights a block, {fp16 d; qs}; Gyro-M TQ2_T, Gyro-S TQK6 gate/up + TQK7 down
              T_TQ2_T = 144, T_TQK6 = 145, T_TQK7 = 146,
              // NVFP4 (ModelOpt's packs): 64-value blocks {4 UE4M3 scales, 32 bytes of E2M1 codes}, one block a stage.  Its int8 weights are the E2M1 values
              // doubled (kvalues_fp4: 0, 1, 2, 3, 4, 6, 8, 12 with signs), one scale d_ue4m3 / 2 per 16 values (the per-16 path); the per-expert weight_scale_2
              // values (s_gate, s_up, s_down: the blob's 16-byte tail) go on the FP32 products in the epilogues
              T_NVFP4 = (int) strata::quant::Type::NVFP4;
// These signed codebooks have no additive minimum. Down uses the same per-16
// or per-32 decoder and activation scales as gate/up, four stages per block.
 constexpr bool iq_down_format(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S;
}
// Turing (sm_75, STRATA_PF_FUSED_SM75): the i-quant gate/up formats and the IQ4_NL down that have a set-up instance of native_kernel there, one bit each (DevInfo::t75_set; a down's bits are
// 8 up).  The kernels are the same source as sm_80+'s (the Turing MMAs are m8n8k16, mma32 / mma16 below); the block gets 64 KB of shared memory there, so a format is set up only if its
// instance fits (setup_ww), and its 64-row (WW 4) instance only if that fits too (t75_w4).  kT75Formats is the list of formats taken on Turing (a commit adds one format at a time).
 constexpr int t75_slot(int t) {
    return t == T_IQ2_XXS ? 0 : t == T_IQ2_XS ? 1 : t == T_IQ2_S ? 2 : t == T_IQ3_XXS ? 3 : t == T_IQ3_S ? 4 : t == T_IQ4_XS ? 5 : t == T_IQ4_NL ? 6 : -1;
}
 constexpr unsigned t75_bit(int t, bool gu) { return t75_slot(t) < 0 ? 0u : 1u << (t75_slot(t) + (gu ? 0 : 8)); }
constexpr unsigned kT75Formats = t75_bit(T_IQ3_S, true) | t75_bit(T_IQ4_NL, false) | t75_bit(T_IQ2_S, true) | t75_bit(T_IQ3_XXS, true) | t75_bit(T_IQ4_XS, true) |
                                 t75_bit(T_IQ2_XXS, true) | t75_bit(T_IQ2_XS, true);
// the trellis types: 128-value blocks (32 steps of 4 weights), two 32-value sub-blocks a 64-value stage
 constexpr bool is_tq(int t) { return t == T_TQ2_T || t == T_TQK6 || t == T_TQK7; }
 constexpr int tq_k(int t) { return t == T_TQK6 ? 6 : t == T_TQK7 ? 7 : 8; }
static_assert(sizeof(block_iq2_xxs) == 66 && sizeof(block_iq2_xs) == 74 && sizeof(block_iq2_s) == 82 &&
              sizeof(block_iq3_xxs) == 98 && sizeof(block_iq3_s) == 110 && sizeof(block_iq4_xs) == 136 &&
              sizeof(block_iq4_nl) == 18 && sizeof(block_iq1_m) == 56 && sizeof(block_q2_0) == 18 &&
              sizeof(block_q2_K) == 84 && sizeof(block_q3_K) == 110 && sizeof(block_q4_K) == 144 &&
              sizeof(block_q5_K) == 176 && sizeof(block_q5_0) == 22 && sizeof(block_q5_1) == 24 && sizeof(block_q8_0) == 34 &&
              sizeof(block_q6_K) == 210 && sizeof(block_nvfp4) == 36,
              "the block layouts this file decodes");

// block bytes, scale per 16 values, codebook bytes in shared memory
 constexpr int block_bytes(int t) {
    return t == T_IQ1_M ? 56 : t == T_IQ2_XXS ? 66 : t == T_IQ2_XS ? 74 : t == T_IQ2_S ? 82 : t == T_IQ3_XXS ? 98 : t == T_IQ3_S ? 110
         : t == T_IQ4_XS ? 136 : t == T_Q2_K ? 84 : t == T_Q3_K ? 110 : t == T_Q4_K ? 144 : t == T_Q5_K ? 176 : t == T_Q5_0 ? 22 : t == T_Q5_1 ? 24 : t == T_Q8_0 ? 34
         : t == T_Q6_K ? 210 : t == T_NVFP4 ? 36 : t == T_TQ2_T ? 34 : t == T_TQK6 ? 26 : t == T_TQK7 ? 30 : 18;
}
// the formats with a minimum (w = d q + m), and the raw words a sub-block's load stage holds
 constexpr bool has_min(int t) { return t == T_Q4_K || t == T_Q5_K || t == T_Q5_1; }
// Q2_K has two independent 16-element (scale, min) pairs per 32-element sub-block (handled without changing AB=80 layout)
 constexpr bool has_min16(int t) { return t == T_Q2_K; }
 constexpr int raw_words(int t) {
    return t == T_Q2_K ? 10 : t == T_Q3_K ? 18 : t == T_Q4_K ? 10 : t == T_Q5_K ? 18 : t == T_Q5_0 ? 6 : t == T_Q5_1 ? 6 : t == T_Q8_0 ? 9 : t == T_Q6_K ? 18 : t == T_TQ2_T ? 4 : 5;
}
 constexpr bool per16(int t) {
    return t == T_IQ1_M || t == T_IQ2_XS || t == T_IQ2_S || t == T_Q2_K || t == T_Q3_K || t == T_Q6_K || t == T_NVFP4;
}
 constexpr int grid_bytes(int t) {
    return t == T_IQ2_XXS ? 256 * 8 : t == T_IQ2_XS ? 512 * 8 : t == T_IQ2_S ? 1024 * 8 : t == T_IQ3_XXS ? 256 * 4
         : t == T_IQ3_S ? 512 * 4 : is_tq(t) ? 2048 * 2 : 0;   // (the trellis types: the int8 codebook tq_lut_i8, 2,048 points of two int8)
}
// ---- weight staging (CUDA sm_80+): the 512-thread 128-row instances of the formats below copy each weight row's slot into shared memory with 16-byte
// cp.async (a ring of two slots, issued two slots ahead) instead of every decode thread reading it from global memory in 2- and 4-byte loads; the decode
// then runs the same load_unit on the shared-memory address, so the bits are the same.  It is chosen per instance at compile time, only where it was measured
// faster (RTX A4000, one layer: +10..+16% for these pairs); every other instance keeps its code and its shared memory unchanged.
// A slot is the bytes of SPB stages (64 values of K each) of a row: a 256-value block for the gate/up i-quants, two stages of 32-value blocks (four blocks) for IQ4_NL / Q5_0 / Q8_0 on either side,
// and for the Q6_K gate/up half a super-block gathered from three windows (ql, qh, scales + d).  The GGUF blocks are only 2-byte aligned, so a slot is copied as the 16-byte chunks of the aligned
// window around it (SW_CHUNKS of them).
constexpr int kSwAst = 3;               // the staged instances' activation stages (the ring needs SPB >= AST - 1; 4 stages would not fit the ring beside it)
constexpr size_t kSmemOptIn = 101376;   // 99 KB: the opt-in shared memory a block gets on sm_86 / sm_89 / sm_120 / sm_121
 constexpr bool sw_on(int t, bool gu) {
    (void) t; (void) gu;
    return false;
}
// Card-selection / tile-rule staging predicate (excludes T_IQ2_S so non-sm_121 default/tile rules stay unchanged).
 constexpr bool sw_rule_on(int t, bool gu) { return sw_on(t, gu) && !(gu && t == T_IQ2_S); }
 constexpr bool sw_inst(int t, bool gu, int ww, int nt, bool f16) { return sw_on(t, gu) && ww == 2 && nt == THREADS && !f16; }
// the 32-value-block formats (two blocks a 64-value stage), gate/up (Q8_0) or down
 constexpr bool sw_b32(int t) { return t == T_IQ4_NL || t == T_Q5_0 || t == T_Q8_0; }
// the gate/up formats whose block spans 256 values (the kernel's GU256: one block per four stages)
// (a K-quant down with K a multiple of 256 walks its super-blocks the same way: Q2_K / Q3_K / Q5_K / Q6_K)
 constexpr bool sw_gu256(int t, bool gu) {
    return (gu || ((t == T_Q2_K || t == T_Q3_K || t == T_Q5_K || t == T_Q6_K || t == T_IQ4_XS) && D_ROWS_K % 256 == 0)) && t != T_Q2_0 && t != T_Q8_0 && t != T_NVFP4 && !is_tq(t);
}
// stages a slot: a whole 256-value block (gate/up i-quants), else two (four 32-value blocks; the Q6_K gate/up and the Q5_K / Q6_K downs: half a super-block)
 constexpr int sw_spb(int t, bool gu) { return sw_gu256(t, gu) && t != T_Q6_K && t != T_Q5_K ? 4 : 2; }
 constexpr int sw_slot_bytes(int t, bool gu) { return sw_gu256(t, gu) ? block_bytes(t) : sw_spb(t, gu) * 2 * block_bytes(t); }   // (Q6_K: unused, its slot is three windows)
// 16-byte chunks of a row's slot: the aligned window is at most slot + 14 bytes; Q6_K: ql 64 B (5) + qh 32 B (3) + scales and d, at most 18 B (2);
// Q5_K (down only): qs 64 B (5) + qh 32 B (3) + d, dmin and the 12 scale bytes 16 B (2)
 constexpr int sw_chunks(int t, bool gu) { return (t == T_Q6_K || t == T_Q5_K) ? 10 : (sw_slot_bytes(t, gu) + 14 + 15) / 16; }
constexpr int WLDH = 144;               // F16: bytes per decoded weight row of a stage: 64 halves + 16 (ldmatrix rows apart)
// shared memory of an instance.  `astages` is the device's depth (host_astages()); a staged instance takes kSwAst instead and adds its ring, sized for ITS side
// (gu) only: a failed shared-memory set-up makes dev_info() drop every fused kernel
 constexpr size_t smem_bytes(int t, int ww, int astages, int nt, bool f16, bool gu) {
    const bool sw = sw_inst(t, gu, ww, nt, f16) && astages == ASTAGES;
    return (size_t) 2 * weight_rows(ww) * (f16 ? WLDH : WLD + 16) + (size_t) (sw ? kSwAst : astages) * tile_rows(ww, nt) * AB +
           (size_t) tile_rows(ww, nt) * 4 + grid_bytes(t) + (sw ? (size_t) 2 * weight_rows(ww) * 16 * sw_chunks(t, gu) : 0);
}

// moe_fused.cu's grouping tables (the same layout: fused::group writes them)
struct Tables {
    int32_t *cnt, *off, *fill, *ts;
    int2* tiles;
};
size_t tiles_at(int n_expert) { return ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16; }
Tables tables(void* scratch, int n_expert) {
    int32_t* p = (int32_t*) scratch;
    return {p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1,
            (int2*) ((uint8_t*) scratch + tiles_at(n_expert))};
}

// ---- activations in natural order: one warp per 64 values


// (STRATA_PF_FUSED_TQ=1: CUDA sm_80+, HIP gfx12, wave32) the block-Hadamard rotation of a Hadamard-folded expert's input (include/strata/host/hadamard.hpp):
// y = H_128 (s * x) / sqrt(128) per block of 128 values, H the Sylvester-Walsh-Hadamard matrix.  One warp a block: lane l holds values
// 32 k + l (k = 0..3); the in-place fast transform's butterflies over strides 1-16 by shuffles, 32 and 64 between the registers.

// in place, rows x cols (cols a multiple of 128): every row's blocks rotated (signs: nullptr = identity)

// the FP32 H rows the trellis gate/up wrote (a folded down; n_ff values at the start of each row's n_embd-float down-output row): rotated,
// then int8 per 32 values into the down product's activation layout (quant_act_nat_kernel's: 64 codes, the two scales, the two code sums
// per 80 bytes), for the rows of experts e0..e1 only (tb.off on the device)



// ---- the load stage: a 32-value sub-block's bytes into registers, then int8 and scales



// NVFP4's UE4M3 scale byte, halved (the E2M1 values are doubled): ggml_cuda_ue4m3_to_fp32 and iq_kernels.cu's ue4m3_to_f32_half, from the bits (every such value is exact in FP32);
// 0 and 0x7F (NaN) are 0.  Normal: 2^(exp - 8) (1 + man / 8) = exponent field exp + 119, mantissa man << 20; exp 0: man / 1024.

// llama.cpp's sign unpacking: 7 bits of signs, the 8th their parity (bit 7 of v may be anything)

// 8 bytes of a codebook entry with the sign byte `s` (broadcast) applied: bits 0-3 to .x, 4-7 to .y

// Branchless native-SASS sign application for non-zero codebook grid bytes (e.g. IQ3_S odd values 1..15).
// Since no grid byte is 0, (g ^ 0xFF) + 1 == -g never carries into the next byte; bit-exact with signed8
// while eliminating emulated __vcmpne4/__vsub4 sequences on sm_89.

// gfx11 (Aurora): the signs from a shared-memory table instead of the compare / subtract emulation.  An entry (one per
// sign byte b; for the 7-bit sign formats per 7 bits, the parity bit folded in) is {m0, c0, m1, c1}: m = 0xFF in the
// bytes whose sign bit is set (bits 0-3 for .x, 4-7 for .y), c = m & 0x01010101.  q = (g ^ m) + c is -g where the sign
// is set - the two's complement, byte-wise - and g elsewhere; no byte carries into the next, because no codebook entry
// has a zero byte (256 - g with g in 1..127; the grids' bytes are 1..62), so it is the bytes signed8 gives.

 constexpr int sign_entries(int t) { return t == T_IQ2_S || t == T_IQ3_S ? 256 : 128; }

// 8 nibbles of q4 through a 16-entry int8 table (4 words): the low nibbles' values in .x, the high ones' in .y
// W (X5): direct-selector form on gfx: p = low 3 bits of each nibble picks within the table half, bit 3 picks the half;
// exhaustively bit-exact over all 2^32 inputs (X5). Disable with -DSTRATA_W_NO_T16.



// Raw bytes of sub-block `ib` of the block at `bp` (IQ: the 256-value super-block, ib 0..7; Q2_0: the 64-value block,
// ib 0..1; IQ4_NL: the 32-value block).
// 32 bits at a 2-byte aligned address (one load when it is 4-byte aligned)

// Q3_K signed 6-bit scale (-32..31) for 16-element half a (0..15) from block_q3_K::scales[12] (bp + 96)

// Exact 4-lane packed fold for Q3_K: input r4 has 4 bytes = q + 4 (0..7), output has 4 signed int8 bytes = -s * q in [-128, 124]
// (avoids int8 overflow at (-32)*(-4) = +128; accumulate INT32 via mma32 and negate once via -d).

// Exact 4-lane packed fold for Q2_K: output has 4 signed int8 bytes = (scale & 15) * q in [0, 45].



// load_unit's bytes in two passes (native_kernel's opt-in NT = 256 instances only, CUDA): `issue` loads the 16-bit and
// 8-bit pieces into registers and `take` assembles the words from them a stage later, so no instruction waits on the
// loads in the stage that issues them (in one pass the shifts and ORs right after the loads stalled every stage on a
// memory round trip).  The same bytes in the same words as load_unit.
constexpr int NP = 12;   // pieces: at most IQ4_XS's 10 halves and a byte
struct LdIssue {
    uint32_t* pc; int k;
    
    
};
struct LdTake {
    const uint32_t* pc; int k;
    
    
};






// The sub-block as 32 int8 (q[0..7], natural order) and its scales (s0: values 0-15, s1: 16-31).



// One work item = (TR routed rows of expert e - one or two of group()'s 64-row tiles -, a block of WR weight rows);
// a persistent grid walks the batch's items.  GU: gate/up rows of WR / 2 features (format WT) against the rows'
// tokens' activations, SwiGLU, H to int8 per 32 features into `out`.  !GU: down rows (format WT) against H, FP32 into
// `dm`.  Warp (wf, wt): weight rows 64 wf.. as four m16 tiles (GU: a tile = 8 features, gate rows as mma rows 0-7 and
// up rows as 8-15, so a lane holds gate and up of one feature), routed rows 16 wt.. as two n8.
// NT (STRATA_PF_FUSED_NT=256, sm_80+ opt-in): 256 threads, two blocks a multiprocessor - one block's products run while
// the other waits at a barrier.  WW 2 only (its 2 WR = 256 decode units are the block's threads); a work item is 128
// weight rows x one 64-row tile.  Every output is the same thread's sum in the same order: the same bits.  The NT = 256
// instances take a WideBatch (STRATA_PF_BATCH up to kBatchRoom experts a launch), the default ones Batch.
//
// F16 (STRATA_PF_FUSED_F16=1, NT 256 only; changes the output at rounding level): the decoded weights times their
// scales as F16 and the activations times theirs as F16, m16n8k16 F16 products into FP32 accumulators - no FP32 work
// per 32 values.  The k order inside a 16-value group is permuted the same way for both operands (stored half2 word t
// holds values 4t, 4t + 1 and word 4 + t values 4t + 2, 4t + 3), so the activations' int8 ldmatrix fragments become
// the F16 B fragments in registers; the accumulator layout, and so the epilogues, are the int8 kernel's.


template <int NT> using BatchOf = std::conditional_t<NT == THREADS, Batch, WideBatch>;




// ---- Aurora (S23): the native packs' fused experts on gfx11 (RDNA3 / RDNA3.5) matrix cores, v_wmma_i32_16x16x16_iu8
// (wave32).  The CUDA kernel's arithmetic: a 32-value sub-block decoded to int8 (load_unit / convert above) and its
// scales; per 32 values the int32 dot starts from MAGIC (the C operand), so as_float(d) - 1.5 * 2^23 is the dot; the
// formats with a scale per 16 values take each 16-value k-step's dot alone.  Fragments (gfx11): A lane l holds the 16
// k of row l % 16 (lanes 16..31 repeat lanes 0..15), B lane l the 16 k of column l % 16, C/D lane l holds
// D[2i + l / 16][l % 16].  Both operands are in natural order: the decoded weights (LDS, double-buffered) and the
// activations (quant_act_nat_kernel; read by each lane from global/L2, a stage ahead).
// A work item = NW_ROWS weight rows x a 64-row tile; 8 waves: 4 along the weight rows (32 each) x 2 along the tile
// (32 each), each 2 x 2 WMMA tiles.  Gate/up: local row r is feature r / 2, its gate (r even) or up (r odd) row, so a
// lane pair l, l + 16 holds gate and up of one feature.
// gfx12 (RDNA4: gfx1200 / gfx1201, wave32) has the same instruction with another layout (checked on gfx1201, R9700):
// A lane l holds A[l % 16][8 (l / 16) + j], B lane l B[8 (l / 16) + j][l % 16] (j = 0..7: 8 int8, two VGPRs, no
// replication), C/D lane l holds D[8 (l / 16) + i][l % 16].  A WMMA still contracts 16 k; lane half hi supplies k
// 8 hi .. 8 hi + 7 of them, so a 16-value k-step is still one WMMA (the K16 scales stay per WMMA).  NW_DROW is the
// D row of a lane's element i; on gfx12 a lane's 8 rows are consecutive, so a feature's gate (even local row) and up
// (odd) sit in one lane (elements 2j, 2j + 1) and the SwiGLU needs no cross-lane exchange.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define STRATA_NAT_W11 1
#else
#define STRATA_NAT_W11 0
#endif
#define STRATA_NAT_W12 0
#define STRATA_NAT_WMMA (STRATA_NAT_W11 || STRATA_NAT_W12)
#define NW_DROW(i, hi) (2 * (i) + (hi))
// The VGPR cap of the occupancy variant (amdgpu_waves_per_eu).  8 was measured against a clang before 22; clang 22
// (ROCm 7.10) computes wrong results with it (#1180: gfx1100, every run), so from clang 22 the cap is off - except for
// gfx1151 on clang 23, where the capped kernels give the same bits and take less time (measured with ROCm 7.14.1's
// clang 23, hip_prefill_fused_iq, one layer, 2048-8192 tokens: gate/up IQ2_XXS / IQ3_XXS / IQ3_S / IQ4_XS with down
// Q2_0 / IQ4_NL 8-15%; IQ2_S / Q2_0 2-4%, from its Q2_0 down: IQ2_S's LDS leaves room for 3 blocks per WGP, so the
// compiler keeps its 238 VGPRs).  Two formats stay uncapped there: IQ2_XS gate/up spills 104 VGPRs under the cap and
// takes 61-66% more time, and Q8_0 down (18 spilled) took -1.9% to +1.9% time.  The test is the clang major version:
// other clang 23 builds are not measured, and clang 24 and newer keep the clang 22 rule.  NW_LB is the variant's
// template argument, the same in the host and every device pass (the launch names that instance); whether its cap
// applies is decided per architecture and format in the device pass (nw_capped).  -DSTRATA_W_LB=N sets the cap on
// every architecture and format.
constexpr int NW_LB = 8;
constexpr bool nw_capped(int wt) {
#if defined(STRATA_W_LB) || !defined(__clang_major__) || __clang_major__ < 22
    (void) wt;
    return true;
#elif defined(__gfx1151__) && (__clang_major__ == 23 || (__clang_major__ >= 24 && !defined(STRATA_W_NOCAP24)))
    return wt != T_IQ2_XS && wt != T_Q8_0;
#else
    (void) wt;
    return false;
#endif
}
typedef int nw_i4 __attribute__((ext_vector_type(4)));
typedef int nw_i2 __attribute__((ext_vector_type(2)));
typedef int nw_i8 __attribute__((ext_vector_type(8)));
constexpr int NW_ROWS = 128;
constexpr int NW_THREADS = 256;

// one A / B fragment: gfx11 16 int8 per lane (uint4), gfx12 8 (uint2)
typedef uint4 nw_frag;
typedef nw_i4 nw_ab;

// Workgroup barrier with the LDS wait written out (idea and wording of libstrix's barrier(), asf0/libstrix, MIT): in WGP mode
// the compiler may drop the s_waitcnt before __syncthreads()'s s_barrier (llvm/llvm-project#220357), so a read after the
// barrier can overtake another wave's LDS store.  Release/acquire fences keep LDS accesses from moving across it.



// W (X1): ALIAS = the H tile lives on the weight buffers (one extra barrier); LB > 0 = amdgpu_waves_per_eu(LB) (VGPR cap)
// where nw_capped(WT) says the cap applies.
// Disable both with -DSTRATA_W_NO_OCC (the launch sites then use <WT, GU, false, 0> and grid factor wgp_blocks).


// Strix Halo (gfx1151, STRATA_HALO_Q4=1 fast mode): Register-Direct Wave32 INT8 WMMA (`118.8 TOPS`,
// `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`) for `Q6_K` (`UD-Q6_K_XL`) and `Q8_0` (`UD-Q8_K_XL`) routed experts.
// Zero weight LDS, zero K-loop workgroup barriers, 128 threads (4 Wave32 warps) per CTA.




// STRATA_PF_F16=2 (gfx1100..gfx1151): 128-token pair FP16 WMMA kernel (native_h11p_kernel, MIT, ported from Strata-rdna3).
// Decodes each 64-value K stage once for 128 routed tokens (halving VALU decode/FLOP), stages B[128][72] in LDS, skips empty
// 16-token columns (STRATA_NH_COLSKIP), uses FP16 IQ codebooks + 128-byte nibble sign-bit masks (STRATA_NH_HGRID -> 3 blocks/WGP),
// and writes FP16 H directly from accumulators plus FP16 down rows when DM16=true (moe_combine16).
#define STRATA_NH_COLSKIP 1
#define STRATA_NH_Q2FAST 1
#define STRATA_NH_HGRID 1
#define STRATA_NH_WPE 1
typedef _Float16 nh_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 nh_h2 __attribute__((ext_vector_type(2)));
typedef float nh_f8 __attribute__((ext_vector_type(8)));
constexpr int HLD = 72;   // 64 halves + 8 pad for bank-conflict-free 32B loads






 constexpr int nh_wpe(int t, bool gu) {
    return STRATA_NH_WPE && !gu && t == T_Q2_0 ? 6 : 1;
}



template <int T, bool GU, bool D16 = false>
int nh_blocks_wgp() {
    static const int v = [] {
        strata::rt::KernelAttributes fa{};
        if (strata::rt::func_get_attributes(&fa, nullptr) != strata::rt::Ok || fa.numRegs <= 0) {
            (void) strata::rt::last_error();
            return 2;
        }
        const int lds = std::max<int>(1, (int) fa.sharedSizeBytes);
        const int waves = std::min(16, 1536 / ((fa.numRegs + 23) / 24 * 24));
        return std::max(1, std::min({3, 131072 / lds, waves / 2}));
    }();
    return v;
}

// ---- begin inlined engine/src/prefill/moe_h12p_r9700.inc ----
// engine/src/prefill/moe_h12p_r9700.inc
// Included inside moe_fused_iq.cu (inside anonymous namespace, under #if defined(__HIPCC__)).
// RDNA 4 (gfx1201, Radeon AI PRO R9700, STRATA_R9700_Q4=1) 128-token-pair FP16 WMMA fused MoE kernels:
//   1. native_h12p_bk32_kernel<WT, GU, D16>: Phase 9 2-CTA/CU kernel:
//      - W64=true (IQ3_S, IQ3_XXS, IQ1_M, IQ2_XXS, IQ2_XS, K-quants): wt[128][64] (16 KiB) + bt[128][32] (8 KiB)
//        <= 32,260 B LDS -> 2 CTAs/CU, ONLY 3 barriers per 64-K stage, ZERO hw[16] register buffer,
//        prefetched h=1 bt loads, branchless n_nt==4 fast path!
//      - W64=false (IQ2_S): wt[128][32] + bt[128][32] <= 30,224 B LDS -> STILL 2 CTAs/CU!
//   2. native_h12p_kernel<WT, GU, D16>: 1-CTA/CU BK=64 fallback (STRATA_R9700_Q4_PF_H12P_BK32=0).

typedef _Float16 nh12_h8 __attribute__((ext_vector_type(8)));





// ---- 1. RDNA 4 Phase 9 2-CTA/CU 128x128 FP16 WMMA fused MoE kernel ----


template <int T, bool GU, bool D16 = false>
int nh12_bk32_blocks_wgp() {
    static const int v = [] {
        strata::rt::KernelAttributes fa{};
        if (strata::rt::func_get_attributes(&fa, nullptr) != strata::rt::Ok || fa.numRegs <= 0) {
            (void) strata::rt::last_error();
            return 2;
        }
        int o = 0;
        if (strata::rt::occupancy_max_active_blocks(&o, nullptr, NW_THREADS, 0) != strata::rt::Ok || o < 1) {
            (void) strata::rt::last_error();
            o = 1;
        }
        return std::min(6, std::max(2, o * 2));
    }();
    return v;
}


// ---- 1b. RDNA 4 Phase 15 128x64 BK=64 2-CTA/CU FP16 WMMA fused MoE kernel ----
// 256 threads (4 M-waves x 2 N-waves, 2x2 WMMA acc -> <=128 VGPRs), wt[128][64] (16 KiB) + bt[64][64] (8 KiB)
// + sgrid (<=4 KiB) <= 30.2 KiB -> 2 CTAs/CU (8 waves/SIMD!), ONLY 2 barriers per 64-K stage, O(1) tile indexing!


template <int T, bool GU, bool D16 = false>
int nh12_t64_blocks_wgp() {
    static const int v = [] {
        strata::rt::KernelAttributes fa{};
        if (strata::rt::func_get_attributes(&fa, nullptr) != strata::rt::Ok || fa.numRegs <= 0) {
            (void) strata::rt::last_error();
            return 2;
        }
        int o = 0;
        if (strata::rt::occupancy_max_active_blocks(&o, nullptr, NW_THREADS, 0) != strata::rt::Ok || o < 1) {
            (void) strata::rt::last_error();
            o = 1;
        }
        return std::min(6, std::max(2, o * 2));
    }();
    return v;
}


// ---- 1c. RDNA 4 Phase 17 128x128 BK=64 Direct-L1-B FP16 WMMA fused MoE kernel ----
// Eliminates bt LDS (-8 KiB -> 22.1 KiB IQ3_S, 20.1 KiB IQ3_XXS = 3 CTAs/CU!, 26.2 KiB IQ2_S = full W64!),
// cuts barriers from 4 -> 2 per 64-K stage, and eliminates store_bt + b0..b3 VGPR pressure!


template <int T, bool GU, bool D16 = false>
int nh12_dirb_blocks_wgp() {
    static const int v = [] {
        strata::rt::KernelAttributes fa{};
        if (strata::rt::func_get_attributes(&fa, nullptr) != strata::rt::Ok || fa.numRegs <= 0) {
            (void) strata::rt::last_error();
            return 2;
        }
        int o = 0;
        if (strata::rt::occupancy_max_active_blocks(&o, nullptr, NW_THREADS, 0) != strata::rt::Ok || o < 1) {
            (void) strata::rt::last_error();
            o = 1;
        }
        return std::min(6, std::max(2, o * 2));
    }();
    return v;
}

// ---- 2. RDNA 4 BK=64 128x128 FP16 WMMA fallback (STRATA_R9700_Q4_PF_H12P_BK32=0) ----


template <int T, bool GU, bool D16 = false>
int nh12_blocks_wgp() {
    static const int v = [] {
        strata::rt::KernelAttributes fa{};
        if (strata::rt::func_get_attributes(&fa, nullptr) != strata::rt::Ok || fa.numRegs <= 0) {
            (void) strata::rt::last_error();
            return 2;
        }
        int o = 0;
        if (strata::rt::occupancy_max_active_blocks(&o, nullptr, NW_THREADS, 0) != strata::rt::Ok || o < 1) {
            (void) strata::rt::last_error();
            o = 1;
        }
        return std::min(6, std::max(2, o * 2));
    }();
    return v;
}

// ---- 3. RDNA 4 Phase 16 382-TOPS 128x128 BK=64 2-CTA/CU INT8 WMMA fused MoE kernel ----


template <int T, bool GU, bool D16 = false>
int nw12_blocks_wgp() {
    static const int v = [] {
        strata::rt::KernelAttributes fa{};
        if (strata::rt::func_get_attributes(&fa, nullptr) != strata::rt::Ok || fa.numRegs <= 0) {
            (void) strata::rt::last_error();
            return 2;
        }
        int o = 0;
        if (strata::rt::occupancy_max_active_blocks(&o, nullptr, NW_THREADS, 0) != strata::rt::Ok || o < 1) {
            (void) strata::rt::last_error();
            o = 1;
        }
        return std::min(6, std::max(2, o * 2));
    }();
    return v;
}

// ---- end inlined engine/src/prefill/moe_h12p_r9700.inc ----



// STRATA_PF_F16=1 (gfx11): the other native formats on the F16 matrix cores - moe_f16_common.cuh's work item,
// staged activations and epilogues.  load_unit / convert decode each sub-block once into the weight tile in LDS (int8
// codes, the scales as half2), and each wave turns its own 16 rows into F16 before its products.  Gate/up rows 0..63
// are the item's gate rows, 64..127 its up rows; down rows are output rows.  The output differs from
// native_w11_kernel's (F16 products instead of int8 dots with float scales).
// gfx1151, IQ3_S / IQ4_NL, 16384 tokens x top 10 over 512 experts, one 128-expert launch (ms, native_w11_kernel ->
// this): gate/up 11.65 -> 9.87, down 6.11 -> 4.71; weights decoded to F16 in LDS (18 KB a block) were 9.83 and 5.71.


unsigned blocks(int64_t n, int per) { return (unsigned) ((n + per - 1) / per); }

// per device: whether every kernel here runs (sm_80+, device code in this build, fits), and their occupancy
struct DevInfo {
    bool done = false, ok = false;
    bool g1151 = false; // gfx1151 (Strix Halo): Q8_0 down layers on the F16 kernel by default (q8d_f16_default)
    bool g11_wmma = false; // gfx1100..gfx1151 (incl. gfx1103 780M & gfx1150 Strix Point): RDNA3/3.5 matrix-core targets
    bool w12 = false;   // gfx12 (RDNA4): the native kernels only - the Q2_0 pack's (moe_fused.cu) are not ported there
    bool g11 = false;   // gfx1100 / gfx1101 / gfx1102 (RDNA3 cards): the trellis pairs by fused_tq_hip::g11_on (#6067)
    bool g1103 = false; // the Radeon 780M: the trellis pairs only with STRATA_PF_TQ_G11=1 (fused_tq_hip::g1103_on)
    bool t75 = false;   // Turing (STRATA_PF_FUSED_SM75): the Q2_0 / Q2_0 layers only (what was set up and checked there)
    unsigned t75_set = 0, t75_w4 = 0;   // Turing: the i-quant gate/up and IQ4_NL down instances set up (t75_bit), and those whose 64-row (WW 4) instance fits 64 KB too
    bool q2n = false;   // sm_80+ with STRATA_PF_FUSED_Q2N=1: the native Q2_0 pack's Q2_0 gate/up is set up as well (opt-in)
    bool s120 = false;  // compute capability 12.0 (sm120_series.hpp): the default for the formats measured there
    bool s121 = false;  // GB10 (sm_121, DGX Spark): 128-row tiles win from 65,536 routed rows a launch up (pick_ww)
    bool s86 = false;   // the sm_86 rule class, compute capability 8.0 / 8.6 / 8.9 (RTX A6000 / A40 / RTX 3090 class; A100 and RTX 40 since 11-12): the same default as s120 with 80+ SMs (STRATA_PF_FUSED_SM86=0 off)
    bool s120_mid_all = false;   // sm_120 with 150+ SMs takes the mid rule of the 100-149 SM cards (fused_tile::Card::mid_all; STRATA_PF_S120_MID_ALL)
    int sms = 0, occ = 1;
    int occ_nt = 0;     // blocks per multiprocessor of the NT = 256 kernels (0: not set up)
    bool ws = false;    // STRATA_PF_FUSED_WS: the warp-specialized kernels are set up
};
std::mutex g_mu;
DevInfo g_dev[32];

// nvcc before 12.1 caps kernel parameters at 4096 bytes; the WideBatch kernels (STRATA_PF_FUSED_NT=256 / _F16 / _WS,
// all opt-in) take 4216, so such a build leaves them out and their setup reports them unavailable
#define STRATA_PF_WIDE_PARAMS 1


// Resident blocks per multiprocessor for the gfx11 WMMA prompt-expert kernels' persistent grids.  HIP counts a gfx11
// WGP (two CUs, which these kernels use as one in the default WGP mode) as one multiprocessor, and the occupancy query
// answers 1 block for these kernels where 2 run side by side - so the grid was half the GPU's room.  gfx1151 (20
// WGPs), 8192 tokens x top 10, IQ3_S / IQ4_NL, one layer: 1 block per WGP 60.7 ms, 2 44.7, 3 49.9, 4 45.2 (the same
// work items and arithmetic: the results do not change).  STRATA_PF_OCC=N sets the blocks per WGP (an experiment knob).
static int wgp_blocks(int occ) {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_OCC");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    return env > 0 ? env : 2 * std::max(occ, 1);
}
// The occupancy variants' (W, X1) blocks per WGP: as many as are resident at once, so the persistent grid has no second
// wave.  gfx12 (a WGP: 128 KB of LDS, 1536 VGPRs per SIMD; the compiler's occupancy, -Rpass-analysis=kernel-resource-usage,
// clang 23): gate/up IQ2_S (37,120 B of LDS) and IQ2_XS (203 VGPRs) 3, every other one 4.  R9700, IQ2_S / IQ4_NL, one
// layer, 4 runs each: 4K 8.80-8.93 ms at 4, 8.18-8.33 at 3; 16K -3%; IQ3_S / IQ4_NL 2-3% slower at 3.  gfx11 keeps 4
// (measured on gfx1151).  Not from the occupancy API: it counts 64 KB of LDS per multiprocessor (37,120 B -> 1 block).
// STRATA_PF_OCC_W=N sets it for every occupancy variant (an experiment knob).
static int occ_blocks(bool w12, int type, bool gu) {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_OCC_W");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    if (env > 0) return env;
    // gfx11 too (gfx1151, IQ2_S gate/up: 235 VGPRs and 37,120 B of LDS leave room for 3 blocks of 8 waves per WGP; a grid of 4 per WGP
    // ran a second, lopsided wave: 16K tokens, one layer, IQ2_S / IQ4_NL 81.7 -> 76.5 ms)
    // The K-quant kernels (Q4_K / Q5_K gate/up, Q5_1 down) reach this launch only with the trial switch STRATA_PF_KQ_OCC=1 (experts_native):
    // 3 blocks per WGP, measured on gfx1201 (R9700, hip_prefill_fused_iq, one layer, 8,192 tokens x top 10 over 512 experts): Q4_K / Q5_1 16.57 ms
    // on the default launch, 15.96 at 4 blocks, 15.54 at 3, 16.52 at 2; Q5_K / Q5_1 17.25 / 16.69 / 16.20 / 17.18; parity and outputs unchanged.
    if (type == T_Q4_K || type == T_Q5_K || type == T_Q6_K || type == T_Q5_1) return 3;
    return gu && (type == T_IQ2_S || type == T_IQ2_XS) ? 3 : 4;
}
const DevInfo& dev_info() {
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok || dev < 0 || dev >= 32) {
        (void) strata::rt::last_error();
        static const DevInfo unavailable{};
        return unavailable;
    }
    std::lock_guard<std::mutex> lk(g_mu);
    DevInfo& d = g_dev[dev];
    if (d.done) return d;
    d.done = true;
    // gfx906 reports compute capability 9.0 through HIP, but the mma.sync bodies above are CUDA sm_80+ only and
    // empty in a hipcc build: never available here (the prompt path keeps its own expert GEMMs)
    return d;
    return d;
}

// opt-in on top of STRATA_PF_FUSED=1: STRATA_PF_FUSED_KQ=1 takes UD-Q4_K_XL's formats (the output differs from the FP16
// expert path's at rounding level; KL-gated, see aurora_s23.md)
bool kq_on() {
    // The explicit switch is process-wide; the default depends on the current device and must not be
    // frozen by whichever GPU happened to call first.
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_KQ");
        return (v != nullptr && v[0] != '\0') ? (v[0] == '1' ? 1 : 0) : -1;
    }();
    if (env >= 0) return env == 1;
    if (strata::core::rdna23_rx7900xt() && !strata::core::rdna23_exact()) return true;
    if (!strata::core::halo_q4_fast()) return false;   // Linux: the gfx1151 default only under the Strix Halo switch (STRATA_HALO_Q4=1 fast form)
    // Round 0215 (STRIX-FIT): on a Strix Halo (gfx1151) under Windows (Linux: STRATA_HALO_Q4=1 fast form) the K-quant experts of UD-Q4_K_XL (Q4_K / Q5_K gate/up, Q5_1 / Q8_0 down)
    // take the fused matrix-core kernels (the F16 ones with STRATA_PF_F16=1, which the gfx1151 prompt set turns on) by default.
    // STRATA_PF_FUSED_KQ=0 or STRATA_GFX1151_DEFAULTS=0 keeps the earlier route.
    // kq_on() is asked per layer and prompt chunk: the device answer is read once per device (0 unknown, else 1 + answer), as 0.1.75.1's whole-answer
    // cache did, and not with a cudaGetDeviceProperties on every call.
    static const bool gfx1151_off = [] {
        const char* off = std::getenv("STRATA_GFX1151_DEFAULTS");
        return off != nullptr && off[0] == '0';
    }();
    if (gfx1151_off) return false;
    static std::atomic<int> per_dev[64] = {};
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok || dev < 0 || dev >= 64) { strata::rt::last_error(); return false; }
    int cached = per_dev[dev].load(std::memory_order_relaxed);
    if (cached == 0) {
        strata::rt::DeviceProps prop;
        bool is1151 = false;
        if (strata::rt::get_device_properties(&prop, dev) == strata::rt::Ok) is1151 = strata::kernels::gfx_arch_is_gfx1151(prop.gcnArchName);
        else strata::rt::last_error();
        cached = 1 + (is1151 ? 1 : 0);
        per_dev[dev].store(cached, std::memory_order_relaxed);
    }
    return cached == 2;
    return false;
}
// STRATA_PF_F16=1 (gfx11): the formats native_f16_kernel takes (the K-quants are moe_f16_kq.cu's)
bool f16_gu(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS;
}
bool f16_d(int t) { return t == T_Q2_0 || t == T_IQ4_NL || t == T_Q8_0 || t == T_Q5_0 || (t == T_Q6_K && D_ROWS_K % 256 == 0); }
bool tq_hip_requested();   // (STRATA_PF_FUSED_TQ on HIP: below)
bool tq_hip_device(const DevInfo& d);   // (the trellis instances on this device: gfx12, gfx1151 by its own rule; below)
bool q8gu_hip_requested();   // (STRATA_PF_FUSED_Q8GU on HIP: below)
bool q6k_hip_requested();    // (STRATA_PF_FUSED_Q6K on HIP: below)
bool r9700_exact_moe_on() {
    return strata::core::r9700_pf_exact() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_EXACT_MOE", false);
}
bool r9700_fused_moe_on() {
    return (strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_MOE", true)) ||
           r9700_exact_moe_on();
}
bool r9700_w12p_wanted() {
    return r9700_fused_moe_on() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W12P", false);
}
bool r9700_h12p_wanted() {
    return !r9700_w12p_wanted() && r9700_fused_moe_on() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_MOE_H12P", true);
}
bool r9700_gu_ok(int t) {
    return t == T_IQ1_M || t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S ||
           t == T_IQ4_XS || t == T_Q2_0 || t == T_Q4_K || t == T_Q5_K || t == T_Q6_K || t == T_Q8_0;
}
bool r9700_d_ok(int t) {
    if (t == T_Q2_0 || t == T_IQ4_NL || t == T_Q5_0 || t == T_Q5_1 || t == T_Q8_0) return true;
    if constexpr (D_ROWS_K % 256 == 0) {
        if (t == T_IQ1_M || t == T_Q4_K || t == T_Q5_K || t == T_Q6_K || t == T_IQ4_XS || iq_down_format(t)) return true;
    }
    return false;
}
bool r9700_takes_pair(int gu_type, int d_type) {
    return r9700_gu_ok(gu_type) && r9700_d_ok(d_type);
}
bool kqp_r9700_pf_on() {
    return strata::core::kqp_r9700_active() && strata::core::kqp_amd_pf();
}
bool kqp_strix_pf_on() {
    return strata::core::kqp_strix_active() && strata::core::kqp_amd_pf();
}
bool kqp_gu_ok(int t) {
    return r9700_gu_ok(t) || t == T_Q2_K || t == T_Q3_K;
}
bool kqp_d_ok(int t) {
    if (r9700_d_ok(t)) return true;
    if constexpr (D_ROWS_K % 256 == 0) {
        if (t == T_Q2_K || t == T_Q3_K) return true;
    }
    return false;
}
bool kqp_takes_pair(int gu_type, int d_type) {
    return kqp_gu_ok(gu_type) && kqp_d_ok(d_type);
}
bool kqp_r9700_w12p_wanted() {
    return kqp_r9700_pf_on() && strata::core::kqp_amd_pf_mode() == 2;
}
bool kqp_r9700_h12p_wanted() {
    const int m = strata::core::kqp_amd_pf_mode();
    return kqp_r9700_pf_on() && (m == 0 || m == 1);
}
bool kqp_strix_h11p_wanted() {
    const int m = strata::core::kqp_amd_pf_mode();
    return kqp_strix_pf_on() && (m == 0 || m == 1);
}
bool gu_covered(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS
           || (t == T_Q2_0 && dev_info().w12)   // gfx12: the native Q2_0 pack's gate/up on native_w11_kernel (64-value blocks)
           || ((t == T_Q4_K || t == T_Q5_K) && kq_on())   // the gfx11 kernels only
           || ((t == T_Q4_K || t == T_Q5_K) && dev_info().w12)   // gfx12: the native WMMA K-quant gate/up (STRATA_PF_FUSED=1)
           || ((t == T_TQK6 || t == T_TQ2_T) && tq_hip_device(dev_info()))   // STRATA_PF_FUSED_TQ=1 on gfx12; gfx1151 by fused_tq_hip.hpp
           || (t == T_Q8_0 && (((dev_info().w12 || (dev_info().g11_wmma && strata::core::rdna23_rx7900xt())) && q8gu_hip_requested()) || (dev_info().g1151 && strata::core::halo_q4_fast())))   // STRATA_PF_FUSED_Q8GU=1 on gfx12 / RX 7900 XT fast mode; STRATA_HALO_Q4=1 fast form on gfx1151
           || (t == T_Q6_K && (((dev_info().w12 || (dev_info().g11_wmma && strata::core::rdna23_rx7900xt())) && q6k_hip_requested()) || (dev_info().g1151 && strata::core::halo_q4_fast())))    // STRATA_PF_FUSED_Q6K=1 on gfx12 / RX 7900 XT fast mode; STRATA_HALO_Q4=1 fast form on gfx1151
           || (t == T_NVFP4 && dev_info().g11_wmma && !dev_info().w12 && h11p_wanted())   // gfx11 WMMA (STRATA_PF_F16=2): native_h11p_kernel<T_NVFP4>
           || (dev_info().w12 && r9700_fused_moe_on() && r9700_gu_ok(t))
           || (((dev_info().w12 && kqp_r9700_pf_on()) || (dev_info().g1151 && kqp_strix_pf_on())) && kqp_gu_ok(t))
        ;
}
bool d_covered(int t) {
    return t == T_Q2_0 || t == T_IQ4_NL
           || ((t == T_Q5_1 || t == T_Q8_0 || ((t == T_Q5_K || t == T_Q6_K) && D_ROWS_K % 256 == 0)) && kq_on())
           || ((t == T_Q5_K || t == T_Q6_K) && D_ROWS_K % 256 == 0 && dev_info().w12)   // gfx12: the native WMMA K-quant down (KQD256)
        ;
}
// d_covered on this device: STRATA_PF_F16=1 also takes Q8_0 down on gfx11 without STRATA_PF_FUSED_KQ - the F16 kernel
// has no minimum term, and its output already differs from the int8 kernels' (UD-IQ4_XS: the five Q8_0-down layers
// would otherwise leave the fused path for MMQ).
// gfx1151: a Q8_0 down (UD-IQ4_XS and UD-Q4_K_XL keep five layers of it) takes the F16 matrix-core kernel without STRATA_PF_F16,
// whose output differs from the int8 kernels' only for that layer; every other format keeps the bits it has.  Without it those
// layers leave the fused path for MMQ: UD-IQ4_XS 4K / 8K prompts 1,057 / 1,128 against 1,192 / 1,257 tok/s with it (Windows
// gfx1151, eng034 with STRATA_PF_F16=1, which also covers these layers; A/B in phaseA-tests/strix-u).  STRATA_PF_Q8D_F16=0 turns it off.
bool q8d_f16_default(const DevInfo& d) {
    if (d.w12 || !(d.g1151 || d.g11)) return false;
    if (d.g11) {
        const char* off11 = std::getenv("STRATA_GFX11_DEFAULTS");
        if (off11 != nullptr && off11[0] == '0') return false;
    }
    static const bool off = [] { const char* v = std::getenv("STRATA_PF_Q8D_F16"); return v != nullptr && v[0] == '0'; }();
    return !off;
}
// Q5_0 down (UD-IQ4_XS-v31: 33 of 48 layers, with IQ3_XXS or IQ4_XS gate/up).  Round 0217 (Strix Halo): on gfx1151 under Windows these layers take the F16
// matrix-core kernel (native_f16_kernel, the K-quant experts' route: int8 codes q - 16 times the block scale, F16 products, FP16 down rows for the combine) instead
// of leaving the fused path for gather + FP16 dequantize + hipBLASLt (RESULTS-STRIX2.md: 24-29% of the prompt).  It needs the F16 prompt set (STRATA_PF_F16, on by
// default there), so with STRATA_PF_F16=0 the layers keep the earlier route.  STRATA_PF_FUSED_Q50=0 (or STRATA_GFX1151_DEFAULTS=0) turns it off; =1 turns it on
// for any gfx1151 build (Linux: opt-in).  gfx12 (RDNA4) keeps its int8 kernel (native_w11_kernel, int8 codes q - 16: its WMMA layout), reached through the same
// switch.  gfx12 under Linux: ON by default since 0.2.15 (owner 11-10; R9700, UD-IQ4_XS-v31: prompt x1.31 / x1.47 / x1.16 at 4K / 8K / 20K, first-token KL
// against the FP16 path level with the default's, the neutral-writer forced-token gate PASS, first-8K reads PASS in 64 starts); gfx12 under Windows: opt-in
// (not measured there).  STRATA_PF_FUSED_Q50=0 keeps the layers on gather + FP16 dequantize + hipBLASLt (the earlier route, kept two releases).
// The switch means the same everywhere: 1 on, 0 off, unset = the platform's default.
bool q50_on(const DevInfo& d) {
    if (!d.w12 && !d.g1151 && !d.g11) return false;
    static const int env = [] { const char* v = std::getenv("STRATA_PF_FUSED_Q50"); return v == nullptr || v[0] == '\0' ? -1 : (v[0] == '1' ? 1 : 0); }();
    if (env >= 0) return env == 1;
    if (d.w12) return strata::core::kGfx12PromptDefaultsOn;   // gfx12: on by default under Linux, opt-in under Windows
    if (d.g11) {
        const char* off11 = std::getenv("STRATA_GFX11_DEFAULTS");
        return !(off11 != nullptr && off11[0] == '0');
    }
    return false;
}
// STRATA_PF_FUSED_Q8D on HIP (phase 4, opt-in, gfx12 only): "1" lets a Q8_0 down behind an i-quant gate/up (the pinned UD-IQ4_XS's five Q8_0-down layers:
// IQ3_S / Q8_0 4, IQ4_XS / Q8_0 1) take native_w11_kernel's Q8_0 down instead of MMQ, without STRATA_PF_FUSED_KQ (whose meaning is the K-quant experts).
// The same switch as CUDA's.  No new kernel: the gfx12 int8 Q8_0 down instances exist for the K-quant route.  gfx11 keeps its own rules (q8d_f16_default,
// STRATA_PF_F16): not measured with this switch.
bool q8d_hip_requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_FUSED_Q8D"); return v != nullptr && v[0] == '1'; }();
    return on;
}
// STRATA_PF_FUSED_TQ on HIP (phase 4, opt-in, gfx12 only): "1" lets Gyro-S's TQK6 / TQK7 and Gyro-M's TQ2_T / TQ2_T layers take native_w11_kernel's
// trellis instances instead of MMQ (the decode is CUDA's: 15-bit states, MMQ's int8 codebook tq_lut_i8, one scale a 128-value block; Hadamard-folded
// downs through the FP32-H epilogue and rot_quant_h_kernel, as on CUDA).  The same switch as CUDA's.  gfx1151: STRATA_PF_TQ_G1151 (below); other gfx11: keeps its path.
bool tq_hip_requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_FUSED_TQ"); return v != nullptr && v[0] == '1'; }();
    return on;
}
// STRATA_PF_TQ_G1151 (internal): gfx1151 (Strix Halo) takes the trellis instances too, with STRATA_PF_FUSED_TQ=1 (a build without MMQ sets it): 1 on, any other value
// off, unset = fused_tq_hip::kG1151DefaultOn under Windows (STRATA_GFX1151_DEFAULTS=0 off).  The rule: include/strata/prefill/fused_tq_hip.hpp, pinned by
// tests/prefill/fused_tq_hip_test.cpp.  gfx12 is unchanged (STRATA_PF_FUSED_TQ=1 alone); every other HIP device keeps its path.
static int tq_g1151_switch() {
    static const int v = strata::prefill::fused_tq_hip::parse_switch(std::getenv("STRATA_PF_TQ_G1151"));
    return v;
}
static bool tq_g1151_defaults_off() {
    static const bool off = [] { const char* v = std::getenv("STRATA_GFX1151_DEFAULTS"); return v != nullptr && v[0] == '0'; }();
    return off;
}
constexpr bool kTqWin = false;
// STRATA_PF_TQ_G11 (internal, #6067): gfx1100 / gfx1101 / gfx1102 take both trellis pairs with STRATA_PF_FUSED_TQ=1 (a build without MMQ sets it): 1 on, any other
// value off, unset = fused_tq_hip::kG11DefaultOn.
static int tq_g11_switch() {
    static const int v = strata::prefill::fused_tq_hip::parse_switch(std::getenv("STRATA_PF_TQ_G11"));
    return v;
}
static bool tq_g11(const DevInfo& d) {
    return strata::prefill::fused_tq_hip::g11_on(d.g11, tq_hip_requested(), tq_g11_switch(), strata::prefill::fused_tq_hip::kG11DefaultOn) ||
           strata::prefill::fused_tq_hip::g1103_on(d.g1103, tq_hip_requested(), tq_g11_switch());
}
bool tq_hip_device(const DevInfo& d) {
    return strata::prefill::fused_tq_hip::device_on(d.w12, d.g1151, kTqWin, tq_hip_requested(), tq_g1151_switch(), tq_g1151_defaults_off(),
                                                   strata::prefill::fused_tq_hip::kG1151DefaultOn) || tq_g11(d);
}
static bool tq_hip_pair(const DevInfo& d, bool gyro_s, bool gyro_m) {
    return strata::prefill::fused_tq_hip::pair_on(d.w12, d.g1151, kTqWin, tq_hip_requested(), tq_g1151_switch(), tq_g1151_defaults_off(),
                                                 strata::prefill::fused_tq_hip::kG1151DefaultOn, gyro_s, gyro_m) || (tq_g11(d) && (gyro_s || gyro_m));
}
// STRATA_PF_FUSED_Q8GU on HIP (phase 4, opt-in, gfx12 only): "1" lets a Q8_0 gate/up with a Q8_0 down (the Q8_0 set's 48 layers, UD-Q6_K_XL's one Q8_0
// layer) take native_w11_kernel's Q8_0 gate/up instance instead of MMQ (32-value blocks, two a stage, like the Q8_0 down; the same decode as CUDA's).  The
// same switch as CUDA's.  gfx11: not measured, keeps MMQ.
bool q8gu_hip_requested() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_Q8GU");
        return (v != nullptr && v[0] != '\0') ? (v[0] == '1' ? 1 : 0) : -1;
    }();
    if (env >= 0) return env == 1;
    return strata::core::rdna23_rx7900xt() && !strata::core::rdna23_exact();
}
// STRATA_PF_FUSED_Q6K on HIP: "1" lets a Q6_K gate/up take native_w11_kernel's Q6_K gate/up instance instead of MMQ.
bool q6k_hip_requested() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_Q6K");
        return (v != nullptr && v[0] != '\0') ? (v[0] == '1' ? 1 : 0) : -1;
    }();
    if (env >= 0) return env == 1;
    return strata::core::rdna23_rx7900xt() && !strata::core::rdna23_exact();
}
bool d_covered_on(int t, const DevInfo& d) {
    if (t == T_Q5_0) return d.w12 ? q50_on(d) : q50_on(d) && f16::requested();   // gfx1151 has no int8 kernel for Q5_0 down (the F16 prompt set must be on); gfx12 has only the int8 one
    if (t == T_Q8_0 && !d.w12 && (f16::requested() || q8d_f16_default(d) || (d.g11_wmma && strata::core::rdna23_rx7900xt() && (q8gu_hip_requested() || q6k_hip_requested())))) return true;
    if (t == T_Q8_0 && d.w12 && (q8d_hip_requested() || q8gu_hip_requested() || q6k_hip_requested())) return true;   // (behind an i-quant gate/up with Q8D, a Q8_0 one with Q8GU, a Q6_K one with Q6K: native_supported)
    if (t == T_Q6_K && d.g11_wmma && !d.w12 && D_ROWS_K % 256 == 0 && strata::core::rdna23_rx7900xt() && q6k_hip_requested()) return true;
    if (t == T_TQK7 || t == T_TQ2_T) return tq_hip_device(d);   // STRATA_PF_FUSED_TQ=1 on gfx12, gfx1151 by fused_tq_hip.hpp (behind a trellis gate/up only: native_supported)
    if (t == T_NVFP4) return d.g11_wmma && !d.w12 && h11p_wanted();   // gfx11 WMMA (STRATA_PF_F16=2): behind an NVFP4 gate/up only (native_supported)
    if (d.w12 && r9700_fused_moe_on() && r9700_d_ok(t)) return true;
    if (((d.w12 && kqp_r9700_pf_on()) || (d.g1151 && kqp_strix_pf_on())) && kqp_d_ok(t)) return true;
    (void) d;
    return d_covered(t);
}

int host_astages() { return ASTAGES; }   // (#2145 defines it for CUDA above; HIP keeps the one depth)
template <int T, bool GU>
void launch(int ww, unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* act,
            const int32_t* src, void* out, float* dm, strata::rt::Stream s, bool dm16 = false) {
    (void) dm16;
    const uint8_t* a = (const uint8_t*) act;
    uint8_t* o = (uint8_t*) out;
    if (ww == 4)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(smem_bytes(T, 4, host_astages(), THREADS, false, GU)), (::strata::rt::Stream)(s), b, g, tb, a, src, o, dm);
    else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(smem_bytes(T, 2, host_astages(), THREADS, false, GU)), (::strata::rt::Stream)(s), b, g, tb, a, src, o, dm);
}
// the NT = 256 kernels (WW 2), their F16 form (STRATA_PF_FUSED_F16) or the warp-specialized kernel (ws:
// STRATA_PF_FUSED_WS)
template <int T, bool GU>
void launch(bool ws, unsigned grid, const WideBatch& b, const NativeGeom& g, const Tables& tb, const void* act,
            const int32_t* src, void* out, float* dm, strata::rt::Stream s) {
    const uint8_t* a = (const uint8_t*) act;
    uint8_t* o = (uint8_t*) out;
    (void) ws;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(smem_bytes(T, 2, host_astages(), 256, false, GU)), (::strata::rt::Stream)(s), b, g, tb, a, src, o, dm);
}

// The work item's shape for a layer of `n` routed rows over `n_expert` experts: 128 routed rows when an expert has
// about one such tile (56 to 112 rows on average), else 64.  Measured on the RTX 5070 (tests/cuda/prefill_fused_iq_test,
// a layer of 2048 / 3584 / 8192 tokens, ms, 64 -> 128): IQ2_S 5.2 -> 6.7, 9.5 -> 9.3, 17.5 -> 19.5; IQ2_XXS 4.2 ->
// 5.8, 7.4 -> 7.6, 13.6 -> 16.5; IQ3_S 5.6 -> 6.6, 10.2 -> 8.8, 18.4 -> 19.0; IQ3_XXS 5.1 -> 6.3, 9.1 -> 8.3, 16.5 ->
// 17.5 (256 rows was slower still).  STRATA_PF_FUSED_TILE=64|128 forces one.
// `staged`: the launch's gate/up kernel is a weight-staging instance (sw_on); the rule then takes 128 rows from every size on the sm_86 / sm_120 cards under 80 SMs.
// `wide`: the launch's gate/up is Q6_K or Q8_0: on sm_86 cards with 40+ SMs the rule takes 128 rows above 112 rows an expert (fused_tile_rule.hpp).
// `kq`: 0, or the launch's pair is one of Flash-Next's K-quant pairs (fused_tile::kq_flash_kind: 1 a Q5_1 down, 2 a Q8_0 down): on sm_86-class cards with 80-99 SMs the rule takes 128 rows from 5.8 rows an expert up.
// STRATA_PF_FUSED_TILE=64|128 as a work item (4 / 2), 0 when the variable does not force one.  Read once.
int forced_ww() {
    static const int forced = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_TILE");
        const int t = v ? std::atoi(v) : 0;
        return t == 64 ? 4 : t == 128 ? 2 : 0;
    }();
    return forced;
}
int pick_ww(int64_t n, int n_expert, bool staged, bool wide, int kq) {
    const int forced = forced_ww();
    if (forced) return forced;
    // the rule itself (the card classes, the thresholds and the measurements behind them) is include/strata/prefill/fused_tile_rule.hpp, a pure function the unit test
    // tests/prefill/fused_tile_rule_test.cpp pins for every measured card class.  STRATA_PF_TILE_DEBUG=1 prints the choice of every launch of a class that has its own rule.
    const DevInfo& d = dev_info();
    const strata::prefill::fused_tile::Pick pk = strata::prefill::fused_tile::pick({d.s120, d.s121, d.sms, d.s86, d.s120_mid_all}, n, n_expert, staged, wide, kq);
    using strata::prefill::fused_tile::Why;
    if (pk.why != Why::kBand) {
        static const bool dbg = [] { const char* v = std::getenv("STRATA_PF_TILE_DEBUG"); return v != nullptr && v[0] == '1'; }();
        if (dbg) {
            const double avg = (double) n / std::max(n_expert, 1);
            const char* cls = pk.why == Why::kS121 ? "s121" : pk.why == Why::kS120Small ? "s120 small" : pk.why == Why::kStaged ? "staged" : pk.why == Why::kS86Wide ? "s86 wide" : pk.why == Why::kS86Kq ? "s86 kq" : pk.why == Why::kS120Kq ? "s120 kq" : "s120";
            std::fprintf(stderr, "strata: fused tile: rows %lld experts %d avg %.1f %s yes -> ww %d\n", (long long) n, n_expert, avg, cls, pk.ww);
        }
    }
    return pk.ww;
}

// The work item of one launch of the native kernels: pick_ww's, unless the launch has a weight-staging kernel (`staged`: its gate/up kernel is one; the down's is looked at here) and
// the staging check fails (staged_blobs_ok), in which case the unstaged 64-row instances run (fused_tile::kUnstagedWw), also when STRATA_PF_FUSED_TILE=128 forces the 128-row tile.
// Every call site that launches `launch<...>` with a ww from pick_ww on a batch of blobs takes its ww from here.
int launch_ww(const Batch& b, const NativeGeom& g, int64_t n, int n_expert, bool staged, bool wide, int kq = 0) {
    (void) b;
    (void) g;
    return pick_ww(n, n_expert, staged, wide, kq);
}
}  // namespace

// Launches that took the unstaged kernel because the staging check failed (see staged_blobs_ok); 0 in a HIP build, which has no staging kernels.
int staged_blob_fallbacks() {
    return 0;
}

bool gfx12_iq2s_default() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_IQ2S");
        const char* all = std::getenv("STRATA_PF_FUSED");
        // ON by default on gfx12 (owner decision 11-01, amd-q RESULTS.md section 12; the quick quality suite lost 2 of 19 tasks with it on, the full suite
        // decided).  STRATA_PF_FUSED_IQ2S=0 turns it off, as does STRATA_PF_FUSED=0.
        return strata::core::kGfx12PromptDefaultsOn && !(v != nullptr && v[0] == '0') && !(all != nullptr && all[0] == '0');
    }();
    return on;
}

// IQ2_XXS / IQ2_XS gate/up on gfx12 (the IQ3_XXS pack's 19 layers that kept MMQ, and the IQ2_XS sets): ON by default under Linux since 0.2.15 (owner 11-10;
// R9700, IQ3_XXS: prompt x1.17 / x1.14 / x1.13 at 4K / 8K / 20K, first-token KL against the FP16 path level with the default's, the neutral-writer forced-token
// gate PASS, first-8K reads PASS).  STRATA_PF_FUSED_IQ2X=0 keeps these layers on MMQ (the earlier route, kept two releases), as does STRATA_PF_FUSED=0.
// Windows gfx12: opt-in (STRATA_PF_FUSED=1), as before.  Like gfx12_iq2s_default, native_supported applies it to gfx12 cards only (d.w12).
static bool gfx12_iq2x_default() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_IQ2X");
        const char* all = std::getenv("STRATA_PF_FUSED");
        return strata::core::kGfx12PromptDefaultsOn && !(v != nullptr && v[0] == '0') && !(all != nullptr && all[0] == '0');
    }();
    return on;
}


bool native_supported(int gu_type, int d_type) {
    static const bool off = [] {   // STRATA_PF_FUSED_NATIVE=0: the native packs keep MMQ under STRATA_PF_FUSED=1 (A/B)
        const char* v = std::getenv("STRATA_PF_FUSED_NATIVE");
        return v != nullptr && v[0] == '0';
    }();
    // gfx12: fused::available() (the Q2_0 pack's expert_w11_kernel, not ported) stays false, so requested() does too; the
    // same opt-in (STRATA_PF_FUSED=1) is read here.  Every other device: requested() as before.
    // unset: on by default on gfx12 for IQ3_S, IQ3_XXS and (148-amd) Q2_0 gate/up (R9700: prompt +13..+20%, first-token KL against the FP16
    // prompt path equal to MMQ's within noise, 96 prompts each; Q2_0: prompt 4K +16.7%, 20K +19.0%, teacher-forced KL 0.0004 / 0.0016,
    // tasks equal to MMQ's); STRATA_PF_FUSED=0 turns it off, =1 keeps the opt-in for every covered format
    static const int env_set = [] {
        const char* v = std::getenv("STRATA_PF_FUSED");
        return v == nullptr || v[0] == '\0' ? -1 : (v[0] == '1' ? 1 : 0);
    }();
    // the small-card prompt path (pf_fused_override.hpp) reads an unset STRATA_PF_FUSED as 1
    const int env = strata::prefill::pf_fused_env_effective(env_set, strata::prefill::pf_fused_override().load(std::memory_order_relaxed));
    if (off || env == 0) return false;
    if (strata::prefill::pf_fused_override().load(std::memory_order_relaxed) == 0) return false;   // the small-card prompt path (pf_fused_override.hpp)
    bool covered = gu_covered(gu_type);
    if (!covered) return false;
    // The trellis pairs on gfx12 (opt-in STRATA_PF_FUSED_TQ=1; gu_covered checked it above) and on gfx1151 (tq_hip_pair): Gyro-S's TQK6 / TQK7 and Gyro-M's TQ2_T / TQ2_T only, with
    // CUDA's geometry rule (whole 128-value blocks along both K; a folded down's FP32 H row inside the row's own n_embd-float output row).  Any other
    // pairing with a trellis format: MMQ.
    if (is_tq(gu_type) || is_tq(d_type)) {
        constexpr bool geo_ok = D_ROWS_K <= D_ROWS_N && D_ROWS_K % 128 == 0 && GU_ROWS_K % 128 == 0;
        const DevInfo& d = dev_info();
        // gfx1151 (fused_tq_hip.hpp): Gyro-S's pair by STRATA_PF_TQ_G1151 and its default, Gyro-M's only with STRATA_PF_TQ_G1151=1
        return geo_ok && d.ok && tq_hip_pair(d, gu_type == T_TQK6 && d_type == T_TQK7, gu_type == T_TQ2_T && d_type == T_TQ2_T);
    }
    // A Q8_0 gate/up on gfx12 (opt-in STRATA_PF_FUSED_Q8GU=1), RX 7900 XT fast mode, or the Strix Halo (STRATA_HALO_Q4=1 fast form): with a Q8_0 down only.
    if (gu_type == T_Q8_0) {
        const DevInfo& d = dev_info();
        const bool arch_ok = d.w12 || (d.g11_wmma && strata::core::rdna23_rx7900xt());
        return d_type == T_Q8_0 && d.ok && ((arch_ok && q8gu_hip_requested()) || (d.g1151 && strata::core::halo_q4_fast()));
    }
    // A Q6_K gate/up on gfx12 (opt-in STRATA_PF_FUSED_Q6K=1) or RX 7900 XT fast mode: with Q8_0 (or Q6_K on gfx1100 when D_ROWS_K % 256 == 0) down; on the Strix Halo (STRATA_HALO_Q4=1 fast form):
    // Q6_K or Q8_0 down (e.g. UD-Q6_K_XL).
    if (gu_type == T_Q6_K) {
        const DevInfo& d = dev_info();
        const bool arch_ok = d.w12 || (d.g11_wmma && strata::core::rdna23_rx7900xt());
        const bool d_ok = d_type == T_Q8_0 || (d.g11_wmma && !d.w12 && D_ROWS_K % 256 == 0 && d_type == T_Q6_K);
        const bool halo_q6 = d.g1151 && strata::core::halo_q4_fast() &&
                             (d_type == T_Q8_0 || (d_type == T_Q6_K && D_ROWS_K % 256 == 0));
        return d.ok && ((d_ok && arch_ok && q6k_hip_requested()) || halo_q6);
    }
    // NVFP4 / NVFP4 pair on gfx11 WMMA (STRATA_PF_F16=2): native_h11p_kernel<T_NVFP4> (applies per-expert s_gate/s_up/s_down tail in FP32 epilogue).
    if (gu_type == T_NVFP4 || d_type == T_NVFP4) {
        static const bool mode_ok = [] { const char* v = std::getenv("STRATA_PREFILL_NVFP4"); return v == nullptr || v[0] == '\0' || std::strcmp(v, "w4a8") == 0; }();
        const DevInfo& d = dev_info();
        return gu_type == T_NVFP4 && d_type == T_NVFP4 && mode_ok && d.ok && d.g11_wmma && !d.w12 && h11p_wanted();
    }
    // K-quant pairs on RX 7900 XT (gfx1100) fast mode (!STRATA_RDNA23_EXACT): opt into native_w11_kernel without needing STRATA_PF_FUSED=1.
    if ((gu_type == T_Q4_K || gu_type == T_Q5_K) && strata::core::rdna23_rx7900xt() && !strata::core::rdna23_exact() && kq_on()) {
        const DevInfo& d = dev_info();
        return d.ok && d.g11_wmma && !d.w12 && d_covered_on(d_type, d);
    }
    // R9700 (gfx1201, >=30 GiB, STRATA_R9700_Q4=1 fast mode): unlock fused MoE for GSQ-RCO-IQ3_S and UD-Q*_K_XL pairs.
    if (r9700_fused_moe_on()) {
        const DevInfo& d = dev_info();
        if (d.ok && d.w12 && r9700_takes_pair(gu_type, d_type)) return true;
    }
    // KQP AMD (STRATA_KQP_R9700=1 / STRATA_KQP_STRIX=1): unlock fused grouped scalar K-quant MoE across all 160/160 GSQ-RCO layers.
    if (kqp_r9700_pf_on() || kqp_strix_pf_on()) {
        const DevInfo& d = dev_info();
        if (d.ok && ((d.w12 && kqp_r9700_pf_on()) || (d.g1151 && kqp_strix_pf_on())) && kqp_takes_pair(gu_type, d_type)) return true;
    }
    // default: only these three; the Q2_0 one (148-amd) is on Linux only: on Windows it is opt-in (STRATA_PF_FUSED=1) until tested there.
    // AMD-Q (owner decision 10-31): the IQ2_S and IQ4_XS gate/up layers too (the IQ3_S pack's 21 layers that kept MMQ), Linux only like the Q2_0 entry.
    // R9700 (p620, IQ3_S, serve, 3 interleaved pairs): prompt 2K +9.7%, 8K +12.2%, 32K +8.8%; first-token KL against the MMQ default 0.017 (29 prompts of
    // 1,025 tokens, top-1 28 of 29), the answers are not the MMQ bytes.  STRATA_PF_FUSED_IQ2S=0 turns it off; STRATA_PF_FUSED=0 turns all fused kernels off.
    if (env < 0 && gu_type != T_IQ3_S && gu_type != T_IQ3_XXS && !(gu_type == T_Q2_0 && strata::core::kGfx12PromptDefaultsOn) &&
        !(gfx12_iq2s_default() && (gu_type == T_IQ2_S || gu_type == T_IQ4_XS))
        && !(gfx12_iq2x_default() && (gu_type == T_IQ2_XXS || gu_type == T_IQ2_XS))   // (0.2.15, Linux gfx12: above)
        ) return false;
    const DevInfo& d = dev_info();
    // STRATA_PF_FUSED_Q8D=1 on gfx12 covers the Q8_0 down behind an i-quant gate/up only (as on CUDA): a Q2_0 gate/up with a Q8_0 down keeps MMQ there
    // unless STRATA_PF_FUSED_KQ=1 (the K-quant route's wider rule, unchanged; gfx11's rules unchanged)
    if (d.w12 && gu_type == T_Q2_0 && d_type == T_Q8_0 && !kq_on()) return false;
    // d_covered_on takes a Q8_0 down on gfx12 for STRATA_PF_FUSED_Q8GU=1 too (behind a Q8_0 gate/up, returned above): an i-quant / K-quant gate/up
    // keeps its own rule (STRATA_PF_FUSED_Q8D=1 or the K-quant route's)
    if (d.w12 && d_type == T_Q8_0 && !kq_on() && !q8d_hip_requested()) return false;
    if (!d.ok || !d_covered_on(d_type, d)) return false;
    if (env < 0) return d.w12;
    return requested() || d.w12;
}

void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    if (rows <= 0) return;
    const int64_t nblk = rows * (cols / 64);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("quant_act_nat_kernel"), ::strata::rt::to_dim3((blocks(nblk, 8))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, nblk, (uint8_t*) xa);
    ck(strata::rt::last_error(), "quantize_act_native");
}

// The down rows as FP16 (opt-in per call: the prompt path asks, STRATA_PF_DM16): dm_f16_used() tells which form the last call wrote.
// Per host thread, like g_rot_* below: on a layer split each stage reads its chunks on a thread of its own, at the same time as the
// others (prefill.cpp run_impl hands the next stage its chunk and goes on), and asks, launches and reads back on that thread.
static thread_local bool g_dm16_want = false, g_dm16_used = false;
void want_dm_f16(bool on) { g_dm16_want = on; }
bool dm_f16_used() { return g_dm16_used; }

// STRATA_PF_P1A=1 (gfx1151, HIP; a default on Windows gfx1151, arch_defaults.cpp): the Q4_K gate/up + Q5_1 down layers on moe_p1a.cu's kernels (F16 activations from the
// layer's FP16 input rows, F16 H, FP16 down rows); STRATA_PF_P1A_L2=1 adds the Q5_K gate/up and Q8_0 down layers.  Taken per call only
// when the prompt path handed over the FP16 input (p1a_input), the down rows go out as FP16 (want_dm_f16) and H has room for FP16 rows;
// every other call, and every call with the switch off, runs as before.
static thread_local const void* g_p1a_x16 = nullptr;   // (per host thread: a stage's own device's FP16 rows, see g_dm16_want)
static thread_local size_t g_p1a_h_bytes = 0;
static thread_local bool g_p1a_used = false;
bool p1a_wanted() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_P1A");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on && dev_info().g11_wmma;
}
[[maybe_unused]] static bool p1a_l2() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_P1A_L2"); return v != nullptr && v[0] == '1' && v[1] == '\0'; }();
    return on;
}
bool h11p_wanted() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_F16");
        return v != nullptr && v[0] == '2';
    }();
    const DevInfo& d = dev_info();
    if (d.w12 && (kqp_r9700_h12p_wanted() || r9700_h12p_wanted())) return true;
    if (d.g1151 && !d.w12 && kqp_strix_h11p_wanted()) return true;
    return on && d.g11_wmma && !d.w12;
}
bool h11p_takes_pair(int gu_type, int d_type) {
    if (!h11p_wanted()) return false;
    if (dev_info().w12 && kqp_r9700_h12p_wanted()) return kqp_takes_pair(gu_type, d_type);
    if (dev_info().w12 && r9700_h12p_wanted()) return r9700_takes_pair(gu_type, d_type);
    if (dev_info().g1151 && !dev_info().w12 && kqp_strix_h11p_wanted()) return kqp_takes_pair(gu_type, d_type);
    if (gu_type == T_NVFP4 && d_type == T_NVFP4) return true;
    const bool gu_ok = gu_type == T_IQ2_XXS || gu_type == T_IQ2_XS || gu_type == T_IQ2_S ||
                       gu_type == T_IQ3_XXS || gu_type == T_IQ3_S || gu_type == T_IQ4_XS ||
                       gu_type == T_Q2_0 || gu_type == T_Q4_K || gu_type == T_Q5_K;
    const bool d_ok = d_type == T_Q2_0 || d_type == T_IQ4_NL || d_type == T_Q5_0 || d_type == T_Q5_1 || d_type == T_Q8_0 ||
                      ((d_type == T_Q5_K || d_type == T_Q6_K) && D_ROWS_K % 256 == 0);
    return gu_ok && d_ok;
}
void p1a_input(const void* x16, size_t h_bytes) {
    g_p1a_x16 = (p1a_wanted() || h11p_wanted()) ? x16 : nullptr;
    g_p1a_h_bytes = g_p1a_x16 != nullptr ? h_bytes : 0;
}
bool p1a_used() { return g_p1a_used; }
bool p1a_takes_pair(int gu_type, int d_type) { return p1a_wanted() && p1a::takes(gu_type, d_type, p1a_l2()); }

// (CUDA, STRATA_PF_FUSED_TQ=1) a Hadamard-folded down (set_down_rotation): on, and the down input's sign vector.
// Per host thread: the sign vector lives on the device of the stage that set it (hadamard_device_signs), and on a layer split the
// stages' threads set and clear it per layer at the same time; one process-wide copy let CUDA0's kernels read CUDA1's vector
// (an illegal address without peer access, another layer's signs with it).  prefill.cpp sets, launches and clears on one thread.
static thread_local const float* g_rot_signs = nullptr;
static thread_local bool g_rot_on = false;
void set_down_rotation(bool on, const float* signs) { g_rot_on = on; g_rot_signs = on ? signs : nullptr; }
void hadamard128_rows(float* x, int64_t rows, int64_t cols, const float* signs, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) { std::fprintf(stderr, "hadamard128_rows: %lld columns are not whole 128-value blocks\n", (long long) cols); std::exit(1); }
    const int64_t nblk = rows * (cols / 128);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("hadamard128_kernel"), ::strata::rt::to_dim3((blocks(nblk, 8))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, nblk, (int) cols, signs);
    ck(strata::rt::last_error(), "hadamard128_rows");
}

// Keep every HIP kernel launch in its own non-inlined wrapper taking `const Batch&` so Clang-CL on Windows
// (1 MiB default thread stack) never accumulates 100+ by-value `Batch` stack copies inside `experts_native`.
template<int T, bool GU, bool DM16>
__attribute__((noinline)) static void hip_launch_w12p(unsigned grid, const Batch& b, const NativeGeom& g,
        const Tables& tb, const uint8_t* act, const int32_t* src, uint8_t* out, float* dm, strata::rt::Stream s) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_w12p_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((NW_THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, act, src, out, dm);
}
template<int T, bool GU, bool DM16, bool EXACT>
__attribute__((noinline)) static void hip_launch_h12p_bk32(unsigned grid, const Batch& b, const NativeGeom& g,
        const Tables& tb, const _Float16* act, const int32_t* src, _Float16* out, float* dm, strata::rt::Stream s) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_h12p_bk32_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((NW_THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, act, src, out, dm);
}
template<int T, bool GU, bool DM16>
__attribute__((noinline)) static void hip_launch_h12p_dirb(unsigned grid, const Batch& b, const NativeGeom& g,
        const Tables& tb, const _Float16* act, const int32_t* src, _Float16* out, float* dm, strata::rt::Stream s) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_h12p_dirb_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((NW_THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, act, src, out, dm);
}
template<int T, bool GU, bool DM16>
__attribute__((noinline)) static void hip_launch_h12p_t64(unsigned grid, const Batch& b, const NativeGeom& g,
        const Tables& tb, const _Float16* act, const int32_t* src, _Float16* out, float* dm, strata::rt::Stream s) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_h12p_t64_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((NW_THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, act, src, out, dm);
}
template<int T, bool GU, bool DM16>
__attribute__((noinline)) static void hip_launch_h12p(unsigned grid, const Batch& b, const NativeGeom& g,
        const Tables& tb, const _Float16* act, const int32_t* src, _Float16* out, float* dm, strata::rt::Stream s) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_h12p_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((NW_THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, act, src, out, dm);
}
template<int T, bool GU, bool DM16>
__attribute__((noinline)) static void hip_launch_h11p(unsigned grid, const Batch& b, const NativeGeom& g,
        const Tables& tb, const _Float16* act, const int32_t* src, _Float16* out, float* dm, strata::rt::Stream s) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_h11p_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((NW_THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, act, src, out, dm);
}
template<int T, bool GU, bool OCC = false>
__attribute__((noinline)) static void hip_launch_w11(unsigned grid, const Batch& b, const NativeGeom& g,
        const Tables& tb, const uint8_t* act, const int32_t* src, uint8_t* out, float* dm, strata::rt::Stream s) {
    if constexpr (OCC)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_w11_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((NW_THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, act, src, out, dm);
    else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_w11_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((NW_THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, act, src, out, dm);
}

void experts_native(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream) {
    g_dm16_used = false;
    g_p1a_used = false;
    if (b.e1 <= b.e0 || n <= 0) return;
    const DevInfo& d = dev_info();
    constexpr bool t75_missing = false;
    constexpr bool kqd_pair = false;
    const bool gu_ok = gu_covered(g.gu_type) &&
                       (!iq_down_format(g.d_type) || strata::prefill::fused_tile::default_gate_format(g.gu_type)
                        || (d.w12 && r9700_fused_moe_on()) || (d.w12 && kqp_r9700_pf_on()) || (d.g1151 && kqp_strix_pf_on())
                       );
    if (!d.ok || !gu_ok || (!d_covered_on(g.d_type, d) && !kqd_pair) || t75_missing) {
        std::fprintf(stderr, "prefill fused experts (native): types %d / %d are not covered here\n", g.gu_type, g.d_type);
        std::exit(1);
    }
    const strata::rt::Stream s = (strata::rt::Stream) stream;
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
    {
        const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
        // STRATA_PF_P1A=1 (gfx11 WMMA; p1a_input set only then): gate/up and down on moe_p1a.cu's kernels, H as FP16 in `ha`, the down rows as FP16 in `dm`
        if (g_p1a_x16 != nullptr && g_dm16_want && !g_rot_on && d.g11_wmma && p1a::takes(g.gu_type, g.d_type, p1a_l2()) && tiles <= 65535 &&
            (size_t) n * kMoeFF * 2 <= g_p1a_h_bytes) {
            p1a::gate_up(b, g, tb.ts, tb.tiles, tb.off, tiles, g_p1a_x16, src, ha, s);
            p1a::down(b, g, tb.ts, tb.tiles, tb.off, tiles, ha, dm, s);
            g_dm16_used = true;
            g_p1a_used = true;
            ck(strata::rt::last_error(), "experts_native (P1A)");
            return;
        }
        // R9700 (gfx1201, STRATA_R9700_Q4=1 or STRATA_KQP_R9700=1 w12p mode): 128-token-pair RDNA4 INT8 WMMA kernel (native_w12p_kernel, 382 TOPS!)
        if (d.w12 && !g_rot_on &&
            ((kqp_r9700_w12p_wanted() && kqp_takes_pair(g.gu_type, g.d_type)) ||
             (r9700_w12p_wanted() && r9700_takes_pair(g.gu_type, g.d_type)))) {
            const int64_t gp_gu_items = (tiles / 2 + (b.e1 - b.e0)) * (GU_ROWS_N / NW_ROWS);
            const int64_t gp_d_items = (tiles / 2 + (b.e1 - b.e0)) * (D_ROWS_N / NW_ROWS);
            const uint8_t* xa8 = (const uint8_t*) xa;
            uint8_t* ha8 = (uint8_t*) ha;
            const bool d16_h = g_dm16_want;
            g_dm16_used = d16_h;
#define STRATA_NW12_GU(T) hip_launch_w12p<T, true, false>((unsigned) std::min<int64_t>(gp_gu_items, (int64_t) d.sms * nw12_blocks_wgp<T, true, false>()), b, g, tb, xa8, src, ha8, nullptr, s)
            switch (g.gu_type) {
                case T_IQ1_M:   STRATA_NW12_GU(T_IQ1_M);   break;
                case T_IQ2_XXS: STRATA_NW12_GU(T_IQ2_XXS); break;
                case T_IQ2_XS:  STRATA_NW12_GU(T_IQ2_XS);  break;
                case T_IQ2_S:   STRATA_NW12_GU(T_IQ2_S);   break;
                case T_IQ3_XXS: STRATA_NW12_GU(T_IQ3_XXS); break;
                case T_IQ3_S:   STRATA_NW12_GU(T_IQ3_S);   break;
                case T_Q2_0:    STRATA_NW12_GU(T_Q2_0);    break;
                case T_Q2_K:    STRATA_NW12_GU(T_Q2_K);    break;
                case T_Q3_K:    STRATA_NW12_GU(T_Q3_K);    break;
                case T_Q4_K:    STRATA_NW12_GU(T_Q4_K);    break;
                case T_Q5_K:    STRATA_NW12_GU(T_Q5_K);    break;
                case T_Q6_K:    STRATA_NW12_GU(T_Q6_K);    break;
                case T_Q8_0:    STRATA_NW12_GU(T_Q8_0);    break;
                default:        STRATA_NW12_GU(T_IQ4_XS);  break;
            }
#undef STRATA_NW12_GU
#define STRATA_NW12_D(T) do { \
    if (d16_h) hip_launch_w12p<T, false, true>((unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nw12_blocks_wgp<T, false, true>()), b, g, tb, ha8, src, nullptr, dm, s); \
    else hip_launch_w12p<T, false, false>((unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nw12_blocks_wgp<T, false, false>()), b, g, tb, ha8, src, nullptr, dm, s); \
} while (0)
            if (g.d_type == T_Q2_0) STRATA_NW12_D(T_Q2_0);
            else if (g.d_type == T_Q5_0) STRATA_NW12_D(T_Q5_0);
            else if (g.d_type == T_Q5_1) STRATA_NW12_D(T_Q5_1);
            else if (g.d_type == T_Q8_0) STRATA_NW12_D(T_Q8_0);
            else if constexpr (D_ROWS_K % 256 == 0) {
                if (g.d_type == T_IQ1_M) STRATA_NW12_D(T_IQ1_M);
                else if (g.d_type == T_IQ2_XXS) STRATA_NW12_D(T_IQ2_XXS);
                else if (g.d_type == T_IQ2_XS) STRATA_NW12_D(T_IQ2_XS);
                else if (g.d_type == T_IQ2_S) STRATA_NW12_D(T_IQ2_S);
                else if (g.d_type == T_IQ3_XXS) STRATA_NW12_D(T_IQ3_XXS);
                else if (g.d_type == T_IQ3_S) STRATA_NW12_D(T_IQ3_S);
                else if (g.d_type == T_IQ4_XS) STRATA_NW12_D(T_IQ4_XS);
                else if (g.d_type == T_Q2_K) STRATA_NW12_D(T_Q2_K);
                else if (g.d_type == T_Q3_K) STRATA_NW12_D(T_Q3_K);
                else if (g.d_type == T_Q4_K) STRATA_NW12_D(T_Q4_K);
                else if (g.d_type == T_Q5_K) STRATA_NW12_D(T_Q5_K);
                else if (g.d_type == T_Q6_K) STRATA_NW12_D(T_Q6_K);
                else STRATA_NW12_D(T_IQ4_NL);
            } else STRATA_NW12_D(T_IQ4_NL);
#undef STRATA_NW12_D
            ck(strata::rt::last_error(), "experts_native (w12p)");
            return;
        }
        // R9700 (gfx1201, STRATA_R9700_Q4 or STRATA_KQP_R9700): 128-token-pair RDNA4 FP16 WMMA kernel (native_h12p_bk32_kernel)
        if (d.w12 && g_p1a_x16 != nullptr && !g_rot_on && (size_t) n * kMoeFF * 2 <= g_p1a_h_bytes &&
            ((kqp_r9700_h12p_wanted() && kqp_takes_pair(g.gu_type, g.d_type)) ||
             (r9700_h12p_wanted() && r9700_takes_pair(g.gu_type, g.d_type)))) {
            const int64_t gp_gu_items = (tiles / 2 + (b.e1 - b.e0)) * (GU_ROWS_N / NW_ROWS);
            const int64_t gp_d_items = (tiles / 2 + (b.e1 - b.e0)) * (D_ROWS_N / NW_ROWS);
            const _Float16* x16 = (const _Float16*) g_p1a_x16;
            _Float16* h16 = (_Float16*) ha;
            const bool exact_moe = (strata::core::kqp_r9700_exact() && kqp_r9700_h12p_wanted()) || r9700_exact_moe_on() ||
                (strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_EXACT_UNPACK", false));
            const bool d16_h = g_dm16_want && !exact_moe;
            g_dm16_used = d16_h;
            static const bool bk32_on = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_H12P_BK32", true);
            static const bool t64_on = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_H12P_T64", false);
            static const bool dirb_on = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_H12P_DIRB", false);
            const int64_t t64_gu_items = tiles * (GU_ROWS_N / NW_ROWS);
            const int64_t t64_d_items = tiles * (D_ROWS_N / NW_ROWS);
#define STRATA_NH12_GU(T) do { \
    if (exact_moe) hip_launch_h12p_bk32<T, true, false, true>((unsigned) std::min<int64_t>(gp_gu_items, (int64_t) d.sms * nh12_bk32_blocks_wgp<T, true, false>()), b, g, tb, x16, src, h16, nullptr, s); \
    else if (dirb_on) hip_launch_h12p_dirb<T, true, false>((unsigned) std::min<int64_t>(gp_gu_items, (int64_t) d.sms * nh12_dirb_blocks_wgp<T, true, false>()), b, g, tb, x16, src, h16, nullptr, s); \
    else if (t64_on && grid_bytes(T) <= 4096) hip_launch_h12p_t64<T, true, false>((unsigned) std::min<int64_t>(t64_gu_items, (int64_t) d.sms * nh12_t64_blocks_wgp<T, true, false>()), b, g, tb, x16, src, h16, nullptr, s); \
    else if (bk32_on) hip_launch_h12p_bk32<T, true, false, false>((unsigned) std::min<int64_t>(gp_gu_items, (int64_t) d.sms * nh12_bk32_blocks_wgp<T, true, false>()), b, g, tb, x16, src, h16, nullptr, s); \
    else hip_launch_h12p<T, true, false>((unsigned) std::min<int64_t>(gp_gu_items, (int64_t) d.sms * nh12_blocks_wgp<T, true, false>()), b, g, tb, x16, src, h16, nullptr, s); \
} while (0)
            switch (g.gu_type) {
                case T_IQ1_M:   STRATA_NH12_GU(T_IQ1_M);   break;
                case T_IQ2_XXS: STRATA_NH12_GU(T_IQ2_XXS); break;
                case T_IQ2_XS:  STRATA_NH12_GU(T_IQ2_XS);  break;
                case T_IQ2_S:   STRATA_NH12_GU(T_IQ2_S);   break;
                case T_IQ3_XXS: STRATA_NH12_GU(T_IQ3_XXS); break;
                case T_IQ3_S:   STRATA_NH12_GU(T_IQ3_S);   break;
                case T_Q2_0:    STRATA_NH12_GU(T_Q2_0);    break;
                case T_Q2_K:    STRATA_NH12_GU(T_Q2_K);    break;
                case T_Q3_K:    STRATA_NH12_GU(T_Q3_K);    break;
                case T_Q4_K:    STRATA_NH12_GU(T_Q4_K);    break;
                case T_Q5_K:    STRATA_NH12_GU(T_Q5_K);    break;
                case T_Q6_K:    STRATA_NH12_GU(T_Q6_K);    break;
                case T_Q8_0:    STRATA_NH12_GU(T_Q8_0);    break;
                default:        STRATA_NH12_GU(T_IQ4_XS);  break;
            }
#undef STRATA_NH12_GU
#define STRATA_NH12_D(T) do { \
    if (exact_moe) { \
        hip_launch_h12p_bk32<T, false, false, true>((unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh12_bk32_blocks_wgp<T, false, false>()), b, g, tb, h16, src, nullptr, dm, s); \
    } else if (dirb_on) { \
        if (d16_h) hip_launch_h12p_dirb<T, false, true>((unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh12_dirb_blocks_wgp<T, false, true>()), b, g, tb, h16, src, nullptr, dm, s); \
        else hip_launch_h12p_dirb<T, false, false>((unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh12_dirb_blocks_wgp<T, false, false>()), b, g, tb, h16, src, nullptr, dm, s); \
    } else if (t64_on && grid_bytes(T) <= 4096) { \
        if (d16_h) hip_launch_h12p_t64<T, false, true>((unsigned) std::min<int64_t>(t64_d_items, (int64_t) d.sms * nh12_t64_blocks_wgp<T, false, true>()), b, g, tb, h16, src, nullptr, dm, s); \
        else hip_launch_h12p_t64<T, false, false>((unsigned) std::min<int64_t>(t64_d_items, (int64_t) d.sms * nh12_t64_blocks_wgp<T, false, false>()), b, g, tb, h16, src, nullptr, dm, s); \
    } else if (bk32_on) { \
        if (d16_h) hip_launch_h12p_bk32<T, false, true, false>((unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh12_bk32_blocks_wgp<T, false, true>()), b, g, tb, h16, src, nullptr, dm, s); \
        else hip_launch_h12p_bk32<T, false, false, false>((unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh12_bk32_blocks_wgp<T, false, false>()), b, g, tb, h16, src, nullptr, dm, s); \
    } else { \
        if (d16_h) hip_launch_h12p<T, false, true>((unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh12_blocks_wgp<T, false, true>()), b, g, tb, h16, src, nullptr, dm, s); \
        else hip_launch_h12p<T, false, false>((unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh12_blocks_wgp<T, false, false>()), b, g, tb, h16, src, nullptr, dm, s); \
    } \
} while (0)
            if (g.d_type == T_Q2_0) STRATA_NH12_D(T_Q2_0);
            else if (g.d_type == T_Q5_0) STRATA_NH12_D(T_Q5_0);
            else if (g.d_type == T_Q5_1) STRATA_NH12_D(T_Q5_1);
            else if (g.d_type == T_Q8_0) STRATA_NH12_D(T_Q8_0);
            else if constexpr (D_ROWS_K % 256 == 0) {
                if (g.d_type == T_IQ1_M) STRATA_NH12_D(T_IQ1_M);
                else if (g.d_type == T_IQ2_XXS) STRATA_NH12_D(T_IQ2_XXS);
                else if (g.d_type == T_IQ2_XS) STRATA_NH12_D(T_IQ2_XS);
                else if (g.d_type == T_IQ2_S) STRATA_NH12_D(T_IQ2_S);
                else if (g.d_type == T_IQ3_XXS) STRATA_NH12_D(T_IQ3_XXS);
                else if (g.d_type == T_IQ3_S) STRATA_NH12_D(T_IQ3_S);
                else if (g.d_type == T_IQ4_XS) STRATA_NH12_D(T_IQ4_XS);
                else if (g.d_type == T_Q2_K) STRATA_NH12_D(T_Q2_K);
                else if (g.d_type == T_Q3_K) STRATA_NH12_D(T_Q3_K);
                else if (g.d_type == T_Q4_K) STRATA_NH12_D(T_Q4_K);
                else if (g.d_type == T_Q5_K) STRATA_NH12_D(T_Q5_K);
                else if (g.d_type == T_Q6_K) STRATA_NH12_D(T_Q6_K);
                else STRATA_NH12_D(T_IQ4_NL);
            } else STRATA_NH12_D(T_IQ4_NL);
#undef STRATA_NH12_D
            ck(strata::rt::last_error(), "experts_native (h12p)");
            return;
        }
        // STRATA_PF_F16=2 / STRATA_KQP_STRIX=1 (gfx11 WMMA): 128-token pair FP16 WMMA kernel (native_h11p_kernel) on FP16 layer input (m.mixed_h)
        if (h11p_wanted() && g_p1a_x16 != nullptr && !g_rot_on && d.g11_wmma && !d.w12 && h11p_takes_pair(g.gu_type, g.d_type) &&
            (size_t) n * kMoeFF * 2 <= g_p1a_h_bytes) {
            const int64_t gp_gu_items = (tiles / 2 + (b.e1 - b.e0)) * (GU_ROWS_N / NW_ROWS);
            const int64_t gp_d_items = (tiles / 2 + (b.e1 - b.e0)) * (D_ROWS_N / NW_ROWS);
            const _Float16* x16 = (const _Float16*) g_p1a_x16;
            _Float16* h16 = (_Float16*) ha;
            const bool d16_h = g_dm16_want;
            g_dm16_used = d16_h;
#define STRATA_NH_GU(T) hip_launch_h11p<T, true, false>((unsigned) std::min<int64_t>(gp_gu_items, (int64_t) d.sms * nh_blocks_wgp<T, true, false>()), b, g, tb, x16, src, h16, nullptr, s)
            switch (g.gu_type) {
                case T_IQ1_M: STRATA_NH_GU(T_IQ1_M); break;
                case T_IQ2_XXS: STRATA_NH_GU(T_IQ2_XXS); break;
                case T_IQ2_XS: STRATA_NH_GU(T_IQ2_XS); break;
                case T_IQ2_S: STRATA_NH_GU(T_IQ2_S); break;
                case T_IQ3_XXS: STRATA_NH_GU(T_IQ3_XXS); break;
                case T_IQ3_S: STRATA_NH_GU(T_IQ3_S); break;
                case T_Q2_0: STRATA_NH_GU(T_Q2_0); break;
                case T_Q2_K: STRATA_NH_GU(T_Q2_K); break;
                case T_Q3_K: STRATA_NH_GU(T_Q3_K); break;
                case T_Q4_K: STRATA_NH_GU(T_Q4_K); break;
                case T_Q5_K: STRATA_NH_GU(T_Q5_K); break;
                case T_Q6_K: STRATA_NH_GU(T_Q6_K); break;
                case T_Q8_0: STRATA_NH_GU(T_Q8_0); break;
                case T_NVFP4: STRATA_NH_GU(T_NVFP4); break;
                default: STRATA_NH_GU(T_IQ4_XS); break;
            }
#undef STRATA_NH_GU
#define STRATA_NH_D(T) do { \
    if (d16_h) hip_launch_h11p<T, false, true>((unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh_blocks_wgp<T, false, true>()), b, g, tb, h16, src, nullptr, dm, s); \
    else hip_launch_h11p<T, false, false>((unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh_blocks_wgp<T, false, false>()), b, g, tb, h16, src, nullptr, dm, s); \
} while (0)
            if (g.d_type == T_Q2_0) STRATA_NH_D(T_Q2_0);
            else if (g.d_type == T_Q5_0) STRATA_NH_D(T_Q5_0);
            else if (g.d_type == T_Q5_1) STRATA_NH_D(T_Q5_1);
            else if (g.d_type == T_Q8_0) STRATA_NH_D(T_Q8_0);
            else if (g.d_type == T_NVFP4) STRATA_NH_D(T_NVFP4);
            else if constexpr (D_ROWS_K % 256 == 0) {
                if (g.d_type == T_IQ1_M) STRATA_NH_D(T_IQ1_M);
                else if (g.d_type == T_IQ2_XXS) STRATA_NH_D(T_IQ2_XXS);
                else if (g.d_type == T_IQ2_XS) STRATA_NH_D(T_IQ2_XS);
                else if (g.d_type == T_IQ2_S) STRATA_NH_D(T_IQ2_S);
                else if (g.d_type == T_IQ3_XXS) STRATA_NH_D(T_IQ3_XXS);
                else if (g.d_type == T_IQ3_S) STRATA_NH_D(T_IQ3_S);
                else if (g.d_type == T_IQ4_XS) STRATA_NH_D(T_IQ4_XS);
                else if (g.d_type == T_Q2_K) STRATA_NH_D(T_Q2_K);
                else if (g.d_type == T_Q3_K) STRATA_NH_D(T_Q3_K);
                else if (g.d_type == T_Q4_K) STRATA_NH_D(T_Q4_K);
                else if (g.d_type == T_Q5_K) STRATA_NH_D(T_Q5_K);
                else if (g.d_type == T_Q6_K) STRATA_NH_D(T_Q6_K);
                else STRATA_NH_D(T_IQ4_NL);
            }
            else STRATA_NH_D(T_IQ4_NL);
#undef STRATA_NH_D
            ck(strata::rt::last_error(), "experts_native (h11p)");
            return;
        }
        // Strix Halo (gfx1151, STRATA_HALO_Q4=1 fast mode): Register-Direct Wave32 INT8 WMMA for UD-Q6_K_XL (Q6_K/Q6_K,
        // Q6_K/Q8_0) and UD-Q8_K_XL (Q8_0/Q8_0) routed experts (zero weight LDS, zero K-loop barriers, 118.8 TOPS INT8 WMMA).
        if (d.g1151 && !d.w12 && strata::core::halo_q4_fast() && !g_rot_on &&
            ((g.gu_type == T_Q8_0 && g.d_type == T_Q8_0) ||
             (g.gu_type == T_Q6_K && (g.d_type == T_Q8_0 || (g.d_type == T_Q6_K && D_ROWS_K % 256 == 0))))) {
            const uint8_t* xa8 = (const uint8_t*) xa;
            uint8_t* ha8 = (uint8_t*) ha;
            const unsigned g_rd_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / 128), (int64_t) d.sms * 8);
            const unsigned g_rd_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / 128), (int64_t) d.sms * 8);
            const bool d16_rd = g_dm16_want;
            g_dm16_used = d16_rd;
            if (g.gu_type == T_Q6_K)
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_gfx1151_regdirect_wmma_q6k_t"), ::strata::rt::to_dim3((g_rd_gu)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, xa8, src, ha8, nullptr);
            else
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_gfx1151_regdirect_wmma_q8_0_t"), ::strata::rt::to_dim3((g_rd_gu)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, xa8, src, ha8, nullptr);
            if (g.d_type == T_Q6_K) {
                if constexpr (D_ROWS_K % 256 == 0) {
                    if (d16_rd)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_gfx1151_regdirect_wmma_q6k_t"), ::strata::rt::to_dim3((g_rd_d)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, ha8, src, nullptr, dm);
                    else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_gfx1151_regdirect_wmma_q6k_t"), ::strata::rt::to_dim3((g_rd_d)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, ha8, src, nullptr, dm);
                }
            } else {
                if (d16_rd)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_gfx1151_regdirect_wmma_q8_0_t"), ::strata::rt::to_dim3((g_rd_d)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, ha8, src, nullptr, dm);
                else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_gfx1151_regdirect_wmma_q8_0_t"), ::strata::rt::to_dim3((g_rd_d)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, ha8, src, nullptr, dm);
            }
            ck(strata::rt::last_error(), "experts_native (gfx1151 regdirect wmma)");
            return;
        }
        // W (X1): LDS alias of the H tile + waves_per_eu(8) (192 VGPRs) + 4 blocks per WGP, only for the types whose
        // kernels do not spill under the cap (measured: gate/up IQ2_*, IQ3_*, IQ4_XS 0-5 regs; down IQ4_NL 11, Q8_0 / Q2_0 0;
        // Q4_K / Q5_K gate/up and Q5_1 down spill 100+ and keep the old launch).
        // Those counts are from a clang before 22; from clang 22 nw_capped decides which of these kernels get the cap
        // (above NW_LB), and the launch is the same.
        // STRATA_PF_KQ_OCC=1 (a trial switch, off by default, HIP only): the K-quant kernels too (Q4_K / Q5_K gate/up, Q5_1 down) take the
        // occupancy launch above (the H tile on the weight buffers, occ_blocks per WGP; the VGPR cap only where nw_capped says so).
        static const bool kq_occ = [] { const char* v = std::getenv("STRATA_PF_KQ_OCC"); return v != nullptr && v[0] == '1'; }();
        const bool occ_gu = g.gu_type == T_IQ2_XXS || g.gu_type == T_IQ2_XS || g.gu_type == T_IQ2_S ||
                            g.gu_type == T_IQ3_XXS || g.gu_type == T_IQ3_S || g.gu_type == T_IQ4_XS || g.gu_type == T_Q2_0 ||
                            (kq_occ && (g.gu_type == T_Q4_K || g.gu_type == T_Q5_K || g.gu_type == T_Q6_K));
        const bool occ_d = g.d_type == T_Q2_0 || g.d_type == T_Q8_0 || g.d_type == T_IQ4_NL || (kq_occ && (g.d_type == T_Q5_1 || g.d_type == T_Q5_K || g.d_type == T_Q6_K || g.d_type == T_Q4_K));
        if (d.w12 && (reinterpret_cast<uintptr_t>(dm) & 15) != 0) {   // gfx12's down store: two float4 per lane
            std::fprintf(stderr, "prefill fused experts (native): the down rows (%p) must be 16-byte aligned\n", (void*) dm);
            std::exit(1);
        }
        const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / NW_ROWS),
                                                           (int64_t) d.sms * (occ_gu ? occ_blocks(d.w12, g.gu_type, true) : wgp_blocks(d.occ)));
        const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / NW_ROWS),
                                                          (int64_t) d.sms * (occ_d ? occ_blocks(d.w12, g.d_type, false) : wgp_blocks(d.occ)));
        const uint8_t* xa8 = (const uint8_t*) xa;
        uint8_t* ha8 = (uint8_t*) ha;
#define STRATA_NW_GU(T) do { if (occ_gu) hip_launch_w11<T, true, true>(g_gu, b, g, tb, xa8, src, ha8, nullptr, s); else hip_launch_w11<T, true, false>(g_gu, b, g, tb, xa8, src, ha8, nullptr, s); } while (0)
        // STRATA_PF_F16=1: gfx11's F16 matrix cores - the K-quants' kernels (moe_f16_kq.cu) and native_f16_kernel for
        // f16_gu / f16_d (gfx12's WMMA layout differs, so it keeps the int8 kernels)
        const bool f16 = !d.w12 && f16::requested();
        const bool f16_q8d = !f16 && g.d_type == T_Q8_0 && q8d_f16_default(d);   // (the Q8_0 down only)
        const bool f16_wide = f16::pick_bn(n, n_expert) == 2 * kTileRows;
        // STRATA_PF_DM16 (the prompt path asks per call): when this layer's down runs on an F16 kernel its rows go to `dm` as FP16 (moe_combine16 reads them)
        const bool d16 = g_dm16_want && ((f16 && (f16kq::covers_down(g.d_type) || f16_d(g.d_type))) || f16_q8d);
        g_dm16_used = d16;
#define STRATA_F16_LAUNCH(T, GU, NFB, ACT, OUT, DM) do { \
    const unsigned grid_f = (unsigned) std::max<int64_t>(1, tiles * (NFB)); \
    if (d16 && !(GU)) { \
        if (f16_wide)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_f16_kernel"), ::strata::rt::to_dim3((grid_f)), ::strata::rt::to_dim3((f16::THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, ACT, src, OUT, DM); \
        else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_f16_kernel"), ::strata::rt::to_dim3((grid_f)), ::strata::rt::to_dim3((f16::THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, ACT, src, OUT, DM); \
    } else if (f16_wide)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_f16_kernel"), ::strata::rt::to_dim3((grid_f)), ::strata::rt::to_dim3((f16::THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, ACT, src, OUT, DM); \
    else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_f16_kernel"), ::strata::rt::to_dim3((grid_f)), ::strata::rt::to_dim3((f16::THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, ACT, src, OUT, DM); \
} while (0)
        if (f16 && f16kq::covers(g.gu_type)) f16kq::gate_up(b, g, tb.ts, tb.tiles, tb.off, n, n_expert, tiles, xa8, src, ha8, s);
        else if (f16 && f16_gu(g.gu_type)) {
#define STRATA_F16_GU(T) STRATA_F16_LAUNCH(T, true, f16::GU_NFB, xa8, ha8, nullptr)
            switch (g.gu_type) {
                case T_IQ2_XXS: STRATA_F16_GU(T_IQ2_XXS); break;
                case T_IQ2_XS: STRATA_F16_GU(T_IQ2_XS); break;
                case T_IQ2_S: STRATA_F16_GU(T_IQ2_S); break;
                case T_IQ3_XXS: STRATA_F16_GU(T_IQ3_XXS); break;
                case T_IQ3_S: STRATA_F16_GU(T_IQ3_S); break;
                default: STRATA_F16_GU(T_IQ4_XS); break;
            }
#undef STRATA_F16_GU
        }
        else switch (g.gu_type) {
            case T_IQ2_XXS: STRATA_NW_GU(T_IQ2_XXS); break;
            case T_IQ2_XS: STRATA_NW_GU(T_IQ2_XS); break;
            case T_IQ2_S: STRATA_NW_GU(T_IQ2_S); break;
            case T_IQ3_XXS: STRATA_NW_GU(T_IQ3_XXS); break;
            case T_IQ3_S: STRATA_NW_GU(T_IQ3_S); break;
            case T_Q2_0: STRATA_NW_GU(T_Q2_0); break;
            case T_Q2_K: hip_launch_w11<T_Q2_K, true>(g_gu, b, g, tb, xa8, src, ha8, nullptr, s); break;
            case T_Q3_K: hip_launch_w11<T_Q3_K, true>(g_gu, b, g, tb, xa8, src, ha8, nullptr, s); break;
            case T_Q4_K: STRATA_NW_GU(T_Q4_K); break;
            case T_Q5_K: STRATA_NW_GU(T_Q5_K); break;
            // (STRATA_PF_FUSED_TQ=1, gfx12) the trellis gate/up: the plain launch; a folded down (set_down_rotation) takes H as FP32 rows in dm
            // (STRATA_PF_FUSED_Q8GU=1, gfx12) the Q8_0 gate/up (a Q8_0 down behind it): the plain launch
            case T_Q8_0: hip_launch_w11<T_Q8_0, true>(g_gu, b, g, tb, xa8, src, ha8, nullptr, s); break;
            // (STRATA_PF_FUSED_Q6K=1, gfx12) the Q6_K gate/up (a Q8_0 down behind it): the plain launch
            case T_Q6_K: hip_launch_w11<T_Q6_K, true>(g_gu, b, g, tb, xa8, src, ha8, nullptr, s); break;
            case T_TQK6: hip_launch_w11<T_TQK6, true>(g_gu, b, g, tb, xa8, src, ha8, g_rot_on ? dm : nullptr, s); break;
            case T_TQ2_T: hip_launch_w11<T_TQ2_T, true>(g_gu, b, g, tb, xa8, src, ha8, g_rot_on ? dm : nullptr, s); break;
            default: STRATA_NW_GU(T_IQ4_XS); break;
        }
#undef STRATA_NW_GU
#define STRATA_NW_D(T) do { if (occ_d) hip_launch_w11<T, false, true>(g_d, b, g, tb, ha8, src, nullptr, dm, s); else hip_launch_w11<T, false, false>(g_d, b, g, tb, ha8, src, nullptr, dm, s); } while (0)
        if (f16 && f16kq::covers_down(g.d_type)) f16kq::down(b, g, tb.ts, tb.tiles, tb.off, n, n_expert, tiles, ha8, dm, s, d16);
        else if ((f16 && f16_d(g.d_type)) || f16_q8d) {
            if (g.d_type == T_Q2_0) STRATA_F16_LAUNCH(T_Q2_0, false, f16::D_NFB, ha8, nullptr, dm);
            else if (g.d_type == T_Q8_0) STRATA_F16_LAUNCH(T_Q8_0, false, f16::D_NFB, ha8, nullptr, dm);
            else if (g.d_type == T_Q5_0) STRATA_F16_LAUNCH(T_Q5_0, false, f16::D_NFB, ha8, nullptr, dm);
            else if constexpr (D_ROWS_K % 256 == 0) {
                if (g.d_type == T_Q6_K) STRATA_F16_LAUNCH(T_Q6_K, false, f16::D_NFB, ha8, nullptr, dm);
                else STRATA_F16_LAUNCH(T_IQ4_NL, false, f16::D_NFB, ha8, nullptr, dm);
            }
            else STRATA_F16_LAUNCH(T_IQ4_NL, false, f16::D_NFB, ha8, nullptr, dm);
        }
        else if (g.d_type == T_TQK7 || g.d_type == T_TQ2_T) {   // (STRATA_PF_FUSED_TQ=1, gfx12; d_covered_on checked it above)
            if (g_rot_on) {   // a folded down: the FP32 H rows of this call's experts (in dm), rotated and quantized into ha, as on CUDA
                const int64_t nw = n * (D_ROWS_K / 128);
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("rot_quant_h_kernel"), ::strata::rt::to_dim3((blocks(nw, 8))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), dm, tb.off, b.e0, b.e1, n, g_rot_signs, ha8);
            }
            if (g.d_type == T_TQK7)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_w11_kernel"), ::strata::rt::to_dim3((g_d)), ::strata::rt::to_dim3((NW_THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, ha8, src, nullptr, dm);
            else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_w11_kernel"), ::strata::rt::to_dim3((g_d)), ::strata::rt::to_dim3((NW_THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, ha8, src, nullptr, dm);
        }
        else if (g.d_type == T_Q2_0) STRATA_NW_D(T_Q2_0);
        else if (g.d_type == T_Q5_0) STRATA_NW_D(T_Q5_0);
        else if (g.d_type == T_Q5_1) STRATA_NW_D(T_Q5_1);
        else if (g.d_type == T_Q8_0) STRATA_NW_D(T_Q8_0);
        else if constexpr (D_ROWS_K % 256 == 0) {
            if (g.d_type == T_IQ2_XXS) hip_launch_w11<T_IQ2_XXS, false>(g_d, b, g, tb, ha8, src, nullptr, dm, s);
            else if (g.d_type == T_IQ2_XS) hip_launch_w11<T_IQ2_XS, false>(g_d, b, g, tb, ha8, src, nullptr, dm, s);
            else if (g.d_type == T_IQ2_S) hip_launch_w11<T_IQ2_S, false>(g_d, b, g, tb, ha8, src, nullptr, dm, s);
            else if (g.d_type == T_IQ3_XXS) hip_launch_w11<T_IQ3_XXS, false>(g_d, b, g, tb, ha8, src, nullptr, dm, s);
            else if (g.d_type == T_IQ3_S) hip_launch_w11<T_IQ3_S, false>(g_d, b, g, tb, ha8, src, nullptr, dm, s);
            else if (g.d_type == T_IQ4_XS) hip_launch_w11<T_IQ4_XS, false>(g_d, b, g, tb, ha8, src, nullptr, dm, s);
            else if (g.d_type == T_Q2_K) hip_launch_w11<T_Q2_K, false>(g_d, b, g, tb, ha8, src, nullptr, dm, s);
            else if (g.d_type == T_Q3_K) hip_launch_w11<T_Q3_K, false>(g_d, b, g, tb, ha8, src, nullptr, dm, s);
            else if (g.d_type == T_Q4_K) hip_launch_w11<T_Q4_K, false>(g_d, b, g, tb, ha8, src, nullptr, dm, s);
            else if (g.d_type == T_Q5_K) hip_launch_w11<T_Q5_K, false>(g_d, b, g, tb, ha8, src, nullptr, dm, s);
            else if (g.d_type == T_Q6_K) hip_launch_w11<T_Q6_K, false>(g_d, b, g, tb, ha8, src, nullptr, dm, s);
            else STRATA_NW_D(T_IQ4_NL);
        }
        else STRATA_NW_D(T_IQ4_NL);
#undef STRATA_NW_D
#undef STRATA_F16_LAUNCH
        ck(strata::rt::last_error(), "experts_native");
        return;
    }
    if (d.occ_nt > 0 || d.ws) {   // STRATA_PF_FUSED_NT=256 / _F16 / _WS: the kernels that take a WideBatch
        WideBatch w;
        w.e0 = b.e0;
        w.e1 = b.e1;
        std::copy(b.blob, b.blob + (b.e1 - b.e0), w.blob);
        experts_native(w, g, n_expert, n, scratch, xa, src, ha, dm, stream);
        return;
    }
    // the launch's gate/up kernel is a staging instance: the tile rule then takes 128 rows (the gate/up is about two thirds of the layer; a down that is not staged, Q2_0 or Q8_0 or Q5_0,
    // still ran faster in the 128-row tile with it: IQ3_S / Q2_0 on the RTX A4000, RESULTS-P4-SM.md S1).  Either kernel staged: the blob check.
    // (kKqDownGeo: Qwen4's K-quant pairs are wide_pair too, the class the Qwen3.6 engine measured its 128-row tile line on: the same shapes, 256 experts top 8, K = 2048 / 512)
    const bool staged = sw_rule_on(g.gu_type, true) || (kKqDownGeo && sw_rule_on(g.d_type, false) && strata::prefill::fused_tile::wide_pair(g.gu_type, g.d_type));
    const bool wide = g.gu_type == T_Q6_K || g.gu_type == T_Q8_0 || (kKqDownGeo && strata::prefill::fused_tile::wide_pair(g.gu_type, g.d_type));   // wide: the Q6_K / Q8_0 gate/up class of the sm_86 tile line (40+ SMs)
    const int ww = launch_ww(b, g, n, n_expert, staged, wide, strata::prefill::fused_tile::kq_flash_kind(g.gu_type, g.d_type));   // (the staging check inside: a launch that fails it takes the unstaged 64-row kernel; the last argument: Flash-Next's K-quant pairs)
    // the most 64-row tiles the batch can have (every row in it, plus a partial tile per expert) - the items of the
    // ones inside a larger item end at once
    const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
    const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ);
    const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ);
    switch (g.gu_type) {
        case T_IQ2_XXS: launch<T_IQ2_XXS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_XS: launch<T_IQ2_XS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_S: launch<T_IQ2_S, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_XXS: launch<T_IQ3_XXS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_S: launch<T_IQ3_S, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_Q2_0: launch<T_Q2_0, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        default: launch<T_IQ4_XS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
    }
    if (g.d_type == T_Q2_0) launch<T_Q2_0, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
    else launch<T_IQ4_NL, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
    dbg_sync(s, "gate/up + down", b, g.gu_type, g.d_type, n, n_expert, ww, g_d);
    ck(strata::rt::last_error(), "experts_native");
}

bool native_wide() { const DevInfo& d = dev_info(); return d.occ_nt > 0 || d.ws; }

void experts_native(const WideBatch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream) {
    g_dm16_used = false;
    if (b.e1 <= b.e0 || n <= 0) return;
    const DevInfo& d = dev_info();
    constexpr bool q50 = false;
    if ((d.occ_nt <= 0 && !d.ws) || !gu_covered(g.gu_type) || !d_covered_on(g.d_type, d) || q50) {
        std::fprintf(stderr, "prefill fused experts (native, NT = 256): types %d / %d are not covered here\n", g.gu_type,
                     g.d_type);
        std::exit(1);
    }
    const strata::rt::Stream s = (strata::rt::Stream) stream;
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
    // WW 2 (128 x 64 items), as many blocks as are resident (the WS kernel: one a multiprocessor); the tiles as in
    // experts_native(const Batch&)
    const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
    const bool ws = d.ws;
    const int occ = ws ? 1 : d.occ_nt;
    const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(2)), (int64_t) d.sms * occ);
    const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(2)), (int64_t) d.sms * occ);
    switch (g.gu_type) {
        case T_IQ2_XXS: launch<T_IQ2_XXS, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_XS: launch<T_IQ2_XS, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_S: launch<T_IQ2_S, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_XXS: launch<T_IQ3_XXS, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_S: launch<T_IQ3_S, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_Q2_0: launch<T_Q2_0, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        default: launch<T_IQ4_XS, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
    }
    if (g.d_type == T_Q2_0) launch<T_Q2_0, false>(ws, g_d, b, g, tb, ha, src, nullptr, dm, s);
    else launch<T_IQ4_NL, false>(ws, g_d, b, g, tb, ha, src, nullptr, dm, s);
    ck(strata::rt::last_error(), "experts_native (NT = 256)");
}
}  // namespace strata::prefill::fused

// ---- end inlined engine/src/prefill/moe_fused_iq.cu ----

#undef fused
#undef STRATA_FUSED_GEO_N_EMBD
#undef STRATA_FUSED_GEO_N_FF

#define STRATA_FUSED_Q36_TU 1
#include "strata/prefill/moe_fused_q36.hpp"

// the hand-written API header (moe_fused_q36.hpp) and this copy's types agree
namespace strata::prefill::fused_q36 {
static_assert(kMoeEmbd == kQ36Embd && kMoeFF == kQ36FF && kMaxBatch == kQ36MaxBatch, "the Qwen3.6 shape");
static_assert(sizeof(Batch) == 2 * sizeof(int) + kQ36MaxBatch * sizeof(const uint8_t*) && offsetof(Batch, blob) == 2 * sizeof(int),
              "fused_q36::Batch as moe_fused_q36.hpp declares it");
static_assert(sizeof(NativeGeom) == 2 * sizeof(int) + 4 * sizeof(size_t) && offsetof(NativeGeom, up_off) == 2 * sizeof(int) + 2 * sizeof(size_t),
              "fused_q36::NativeGeom as moe_fused_q36.hpp declares it");
}  // namespace strata::prefill::fused_q36

// The gfx11 F16 K-quant kernels (moe_f16_kq.cu) are the original copy's: this copy's f16kq namespace (declared by moe_f16_kq.hpp inside the rename) has no kernels, so it covers nothing and
// the int8 kernels run.  They are only reached under `!d.w12 && f16::requested()`, and this copy's layers are taken on gfx12 only (native_layer_ext).
namespace strata::prefill::fused_q36::f16kq {
bool covers(int) { return false; }
bool covers_down(int) { return false; }
void gate_up(const Batch&, const NativeGeom&, const int32_t*, const int2*, const int32_t*, int64_t, int, int64_t, const uint8_t*, const int32_t*, uint8_t*, strata::rt::Stream) {}
void down(const Batch&, const NativeGeom&, const int32_t*, const int2*, const int32_t*, int64_t, int, int64_t, const uint8_t*, float*, strata::rt::Stream, bool) {}
}  // namespace strata::prefill::fused_q36::f16kq
// moe_p1a.cu's kernels likewise: the original copy's only (this copy's p1a_input is never called, so its experts_native never reaches these)
namespace strata::prefill::fused_q36::p1a {
bool takes(int, int, bool) { return false; }
void gate_up(const Batch&, const NativeGeom&, const int32_t*, const int2*, const int32_t*, int64_t, const void*, const int32_t*, void*, strata::rt::Stream) {}
void down(const Batch&, const NativeGeom&, const int32_t*, const int2*, const int32_t*, int64_t, const void*, void*, strata::rt::Stream) {}
}  // namespace strata::prefill::fused_q36::p1a

namespace strata::prefill::fused {
bool requested();
}  // namespace strata::prefill::fused

namespace strata::prefill::fused_q36 {
// the one function of moe_fused.cu (outside the renamed copy) the kernels' rules call: the same answer for both copies
bool requested() { return strata::prefill::fused::requested(); }

// ---- the K-quant downs of UD-Q4_K_XL (Q5_K on 38 layers, Q6_K on 3), item C --------------------------------------------------------------------------
// native_kernel<T, false, ...> walks a K-quant down row's 256-value super-blocks (GU256's `D_ROWS_K % 256 == 0` arm: K = 512 here, two blocks a row) and reads
// the minimum's code sums the Q4_K / Q5_K gate/up epilogue writes into H's spare bytes (has_min); the dispatch is not in the copy's native_supported /
// experts_native (and moe_fused_iq.cu is not edited for it), so it is here: the pair rule of the K-quant gate/up (native_supported(gu, T_Q5_1): the same
// prerequisites - STRATA_PF_FUSED, the K-quant instances set up, no NT = 256 / warp-specialized kernels) plus this file's own set-up of the two down instances,
// then the K-quant launch of experts_native with the new down.  (pick_ww takes the staged / wide arguments as experts_native computes them: both false for the Q4_K / Q5_K gate/up of this path.)
namespace {
bool is_kq_down_pair(int gu_type, int d_type) {
    return (gu_type == T_Q4_K || gu_type == T_Q5_K) && (d_type == T_Q5_K || d_type == T_Q6_K);
}
}  // namespace

bool native_supported_ext(int gu_type, int d_type) {
    // gfx12: native_w11_kernel's K-quant gate/up (native_supported(gu, Q5_1): STRATA_PF_FUSED not 0, STRATA_PF_FUSED_KQ=1 as the engine sets it, the card's kernels set up) and, for the
    // K-quant downs, native_w11_kernel<Q5_K / Q6_K, false> (KQD256); no per-format set-up (the instances are the copy's own and the same kernel body as the gate/up's)
    if (is_kq_down_pair(gu_type, d_type)) return native_supported(gu_type, T_Q5_1) && dev_info().w12;
    return native_supported(gu_type, d_type);
}

// Whether the engine takes the fused kernels for a layer of this pair on the current device: STRATA_PF_FUSED=1 on every card whose kernels cover the pair, unset on the cards
// the Flash-Next engine's default rule takes (fused_tile::q36_takes, which is takes_by_default for the card, the staged gate/up and the staged down), =0 never.
bool native_layer_ext(int gu_type, int d_type) {
    static const int env = strata::prefill::fused_tile::pf_env(std::getenv("STRATA_PF_FUSED"));
    static const int sm40_env = strata::prefill::fused_tile::sm40_env_of(std::getenv("STRATA_PF_FUSED_SM40"));
    if (env == 0 || !native_supported_ext(gu_type, d_type)) return false;
    const DevInfo& d = dev_info();
    // HIP: gfx12 only, and only with STRATA_PF_FUSED=1, which strata-q36 sets itself in a build without MMQ (fused_tile::q36_start_env); a build with MMQ keeps its route unless the user sets it
    (void) sm40_env;
    return strata::prefill::fused_tile::q36_takes_gfx12(env, d.w12, true);
}

// gfx12: the K-quant gate/up (native_w11_kernel<Q4_K / Q5_K, true>, experts_native's own launch) and the K-quant down on the same kernel (<Q5_K / Q6_K, false>: KQD256, two super-blocks a row at
// K = 512), the plain launch (no occupancy variant: the K-quant kernels spill under the cap).  The H the first writes, with the code sums the minimum terms read, is the second's input.
void experts_native_ext(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa, const int32_t* src, void* ha,
                        float* dm, void* stream) {
    if (!is_kq_down_pair(g.gu_type, g.d_type)) {
        experts_native(b, g, n_expert, n, scratch, xa, src, ha, dm, stream);
        return;
    }
    g_dm16_used = false;
    if (b.e1 <= b.e0 || n <= 0) return;
    const DevInfo& d = dev_info();
    if (!d.ok || !d.w12 || !gu_covered(g.gu_type)) {
        std::fprintf(stderr, "prefill fused experts (Qwen3.6): types %d / %d are not covered here\n", g.gu_type, g.d_type);
        std::exit(1);
    }
    if ((reinterpret_cast<uintptr_t>(dm) & 15) != 0) {   // gfx12's down store: two float4 per lane
        std::fprintf(stderr, "prefill fused experts (Qwen3.6): the down rows (%p) must be 16-byte aligned\n", (void*) dm);
        std::exit(1);
    }
    const strata::rt::Stream s = (strata::rt::Stream) stream;
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
    const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
    const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / NW_ROWS), (int64_t) d.sms * wgp_blocks(d.occ));
    const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / NW_ROWS), (int64_t) d.sms * wgp_blocks(d.occ));
    const uint8_t* xa8 = (const uint8_t*) xa;
    uint8_t* ha8 = (uint8_t*) ha;
    if (g.gu_type == T_Q4_K)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_w11_kernel"), ::strata::rt::to_dim3((g_gu)), ::strata::rt::to_dim3((NW_THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, xa8, src, ha8, nullptr);
    else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_w11_kernel"), ::strata::rt::to_dim3((g_gu)), ::strata::rt::to_dim3((NW_THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, xa8, src, ha8, nullptr);
    if (g.d_type == T_Q5_K)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_w11_kernel"), ::strata::rt::to_dim3((g_d)), ::strata::rt::to_dim3((NW_THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, ha8, src, nullptr, dm);
    else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("native_w11_kernel"), ::strata::rt::to_dim3((g_d)), ::strata::rt::to_dim3((NW_THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, tb, ha8, src, nullptr, dm);
    ck(strata::rt::last_error(), "experts_native_ext");
}
}  // namespace strata::prefill::fused_q36
