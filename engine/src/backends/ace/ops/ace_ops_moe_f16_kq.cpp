// src/prefill/moe_f16_kq.cu - see moe_f16_kq.hpp.  gfx11 only (opt-in STRATA_PF_F16=1 with STRATA_PF_FUSED_KQ=1).
//
// gufo's routed-expert kernels for the K-quants, on Strata's tables, int8 activations and H (the work item, the
// activation staging and the epilogues are moe_f16_common.cuh's):
//   - gate/up (Q4_K, Q5_K): the weight codes stay packed in LDS (one 32-byte nibble group per row and stage) and
//     each wave turns its own 16 rows into F16 right after the LDS read: w = q * (d sc) - dmin m as one packed FMA;
//   - down (Q5_1): a K block's 16 code bytes and its high-bit word in LDS, w = q d + m per wave.
// The output differs from native_w11_kernel's (F16 weights instead of int8 sub-blocks), like STRATA_PF_FUSED_KQ's
// does from the MMQ path.
//
// Adapted from gufo 97b8645f: src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp
// (RoutedF16GEMMKernel and its helpers).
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
#include "moe_f16_kq.hpp"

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


#include "strata/quant/types.hpp"   // the type ids (GGUF's numbers, the same as ggml's): Strata's own table, no ggml.h

#include <algorithm>

namespace strata::prefill::fused::f16kq {
namespace {

using namespace f16;

constexpr int T_Q4_K = (int) strata::quant::Type::Q4_K, T_Q5_K = (int) strata::quant::Type::Q5_K;
constexpr int GU_NS = kMoeEmbd / 64, D_NS = kMoeFF / 64;   // stages of 64 values (the compiled geometry's: 40 and 10 for Flash-Next)
constexpr int FEAT = 64;                             // features (gate rows = up rows) per gate/up item

// Byte i of the 16-byte K-quant block header (d, dmin, scales[12]).

// Bit s of each of the four bytes of w, packed into bits 0-3.

// Bits 0-3 of `bits` to bit 4 of each byte.


constexpr uint32_t HALF_MAGIC = 0x64646464U;   // the high bytes of 1024.0 as F16
// Four code bytes (< 32) to four halves: 1024 + q exactly, minus 1024, then q * scale + bias.


// Gate/up (Q4_K / Q5_K): code rows 0..63 are the item's gate rows, 64..127 its up rows; a thread pair per row.


// Q5_1 down: 128 of the kMoeEmbd output rows against a tile's (or pair's) H rows, K = kMoeFF in kMoeFF / 64 stages; the routed rows'
// FP32 outputs in `dm` (native_w11_kernel<T_Q5_1, false>'s).


}  // namespace

bool covers(int gu_type) { return gu_type == T_Q4_K || gu_type == T_Q5_K; }

bool covers_down(int d_type) { return d_type == (int) strata::quant::Type::Q5_1; }

void gate_up(const Batch& b, const NativeGeom& g, const int32_t* ts, const int2* tiles, const int32_t* off, int64_t n,
             int n_expert, int64_t work_bound, const uint8_t* act, const int32_t* src, uint8_t* out, strata::rt::Stream s) {
    // one block per work item, the grid the batch's bound (gufo's launch: the hardware balances the blocks; the items
    // of a tile are consecutive, so they meet its activations in L2)
    const unsigned grid = (unsigned) std::max<int64_t>(1, work_bound * GU_NFB);
    const bool q5k = g.gu_type == T_Q5_K;
    if (pick_bn(n, n_expert) == 2 * kTileRows) {
        if (q5k)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gate_up_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, ts, tiles, off, act, src, out);
        else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gate_up_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, ts, tiles, off, act, src, out);
    } else {
        if (q5k)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gate_up_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, ts, tiles, off, act, src, out);
        else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gate_up_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, ts, tiles, off, act, src, out);
    }
}

void down(const Batch& b, const NativeGeom& g, const int32_t* ts, const int2* tiles, const int32_t* off, int64_t n, int n_expert,
          int64_t work_bound, const uint8_t* h, float* dm, strata::rt::Stream s, bool d16) {
    const unsigned grid = (unsigned) std::max<int64_t>(1, work_bound * D_NFB);
    if (pick_bn(n, n_expert) == 2 * kTileRows) {
        if (d16)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("down_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, ts, tiles, off, h, dm);
        else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("down_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, ts, tiles, off, h, dm);
    } else {
        if (d16)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("down_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, ts, tiles, off, h, dm);
        else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("down_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(s), b, g, ts, tiles, off, h, dm);
    }
}

}  // namespace strata::prefill::fused::f16kq
