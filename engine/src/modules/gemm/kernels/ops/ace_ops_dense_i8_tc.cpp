// src/kernels/cuda/dense_i8_tc.cu - Clean-room MIT INT8 Tensor Core dense GEMM (sm_75+: Turing..Blackwell).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Derived strictly from NVIDIA PTX ISA mma.sync.aligned.m16n8k32 / m16n8k16 (sm_80+) and m8n8k16 (sm_75)
// (.s32.s8.s8.s32) and standard GGUF block layouts (Q8_0=8, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14,
// IQ3_XXS=18, IQ4_NL=20, IQ3_S=21, IQ4_XS=23).
//   - Decode / verify (`dense_i8_tc_mmvq`): K-chunked shared-memory activation caching (K_CHUNK=256 -> only ~5 KB smem
//     per CTA for T <= 16, high occupancy across all K = 256..10240) + warp-level INT8 Tensor Core accumulation.
//   - Prompt prefill (`dense_i8_tc_prefill`): quantizes FP16 activations -> block_q8_1 into caller's scratch, then runs
//     64-row x 64-token INT8 Tensor Core tiles reading quantized GGUF weight blocks directly (no global FP16 weight
//     dequantization round-trip).
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/kqp_cuda.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/program/batch_window_planner.hpp"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace strata::kernels {
namespace {

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ2_K = 10;
constexpr int kTypeQ3_K = 11;
constexpr int kTypeQ4_K = 12;
constexpr int kTypeQ5_K = 13;
constexpr int kTypeQ6_K = 14;
constexpr int kTypeIQ3_XXS = 18;
constexpr int kTypeIQ4_NL = 20;
constexpr int kTypeIQ3_S = 21;
constexpr int kTypeIQ4_XS = 23;

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

#define STRATA_DENSE_I8_SM80 0

// Standard IQ4_NL / IQ4_XS non-linear int8 codebook packed as 4 little-endian uint32 immediates:
//   {-127, -104, -83, -65}, {-49, -35, -22, -10}, {1, 13, 25, 38}, {53, 69, 89, 113}
constexpr uint32_t kIq4NlW0 = 0xBFAD9881u;
constexpr uint32_t kIq4NlW1 = 0xF6EADDCFu;
constexpr uint32_t kIq4NlW2 = 0x26190D01u;
constexpr uint32_t kIq4NlW3 = 0x71594535u;

// Unaligned-safe 32-bit load from 2-byte-aligned GGUF blocks (Q8_0=34B, Q3_K=110B, Q6_K=210B, IQ3_XXS=98B, IQ4_NL=18B, IQ3_S=110B, IQ4_XS=136B).




// Fast 16-entry signed int8 LUT: maps 4 low nibbles -> .x and 4 high nibbles -> .y.


// Expand 4 sign bits (low nibble of n) into per-byte 0x00 / 0xFF mask, then negate masked positive grid bytes.


// Decode Q3_K signed 6-bit scale (us - 32) at sub-block index is in 0..15.


// Decode Q4_K / Q5_K 6-bit scale and min for sub-block sb in 0..7.



// ---- FP16 -> block_q8_1 quantizer for prefill activations (1 warp = 32 elements = 1 block_q8_1) ----


template <int GTYPE>
 constexpr int grid_u32_of() {
    if constexpr (GTYPE == kTypeIQ3_XXS) return 256;
    else if constexpr (GTYPE == kTypeIQ3_S) return 512;
    else return 1;
}



// ---- Core quantized weight-tile x activation-slab INT8 TC evaluator ----
// Evaluates one 16-row weight tile (rows r0 = r_base + g, r1 = r_base + 8 + g) against NTILES*8 activation columns
// stored in shared memory for a K-chunk of 256 elements (8 block_q8_1s; or fewer on Q8_0/IQ4_NL tail).




// Byte count of one K<=256 chunk for a single weight row, padded up to a multiple of 4 bytes.
template <int GTYPE>
 constexpr int chunk_u32_of() {
    if constexpr (GTYPE == kTypeQ8_0) return 68;         // 8 * 34 = 272 B
    else if constexpr (GTYPE == kTypeQ2_K) return 21;    // 84 B
    else if constexpr (GTYPE == kTypeQ3_K) return 28;    // 110 B -> 112 B
    else if constexpr (GTYPE == kTypeQ4_K) return 36;    // 144 B
    else if constexpr (GTYPE == kTypeQ5_K) return 44;    // 176 B
    else if constexpr (GTYPE == kTypeQ6_K) return 53;    // 210 B -> 212 B
    else if constexpr (GTYPE == kTypeIQ3_XXS) return 25; // 98 B -> 100 B
    else if constexpr (GTYPE == kTypeIQ4_NL) return 36;  // 8 * 18 = 144 B
    else if constexpr (GTYPE == kTypeIQ3_S) return 28;   // 110 B -> 112 B
    else return 34;                                      // IQ4_XS: 136 B
}

template <int GTYPE>
 constexpr size_t chunk_bytes_of() {
    if constexpr (GTYPE == kTypeQ8_0) return 272u;
    else if constexpr (GTYPE == kTypeQ2_K) return 84u;
    else if constexpr (GTYPE == kTypeQ3_K) return 110u;
    else if constexpr (GTYPE == kTypeQ4_K) return 144u;
    else if constexpr (GTYPE == kTypeQ5_K) return 176u;
    else if constexpr (GTYPE == kTypeQ6_K) return 210u;
    else if constexpr (GTYPE == kTypeIQ3_XXS) return 98u;
    else if constexpr (GTYPE == kTypeIQ4_NL) return 144u;
    else if constexpr (GTYPE == kTypeIQ3_S) return 110u;
    else return 136u;
}

// 100%-coalesced warp-wide weight stager: all 32 lanes read contiguous words along each of 16 rows in turn.


// Fast shared-memory byte/half/u32 readers for staged rows in s_w (already 4-byte aligned at row start!).






// ---- High-Occupancy 8-Warp K-Split Decode / Verify Kernel: 16 output rows x (NTILES*8) tokens per 256-thread CTA ----
// All 8 warps cooperate on ONE 16-row tile per K=256 superblock:
//   - Load phase: each warp loads ONLY 2 rows coalesced into shared s_w[16][U32] (~3.4 KB total for the whole CTA!),
//     while cooperatively loading T*8 activation blocks into s_xq (~2.0 KB). Total smem ~6-9 KB -> 6+ CTAs/SM = 48 warps/SM!
//   - Compute phase: warp w (0..7) owns sub-block b = w (32 elements of the 256-elem superblock), executing just ONE
//     mma.m16n8k32.s8 (or two m16n8k16 for Q6_K) per 8-token tile!
//   - Epilogue: single warp-reduction across the 8 warps at the very end of the K loop!


// ---- Decode / Verify Kernel (legacy multi-warp, unused when ksplit runs) ----


// ---- Prompt Prefill Kernel: 8 warps (256 threads) = 64 output rows x 64 tokens per CTA ----
// Grid: (ceil(T / 64), min(65535, ceil(N / 64))). Token axis T sits on gridDim.x (2^31 - 1 limit).



// ---- Wide Decode Kernel (T = 9..32): BM = 32 (2 warps) or BM = 64 (4 warps), BN = NTILES*8 ----
// Reuses eval_kchunk_tc directly: 2x-4x less s_xq smem churn than ksplit (BM=16), ZERO k-split epilogue sync!


int current_cc() {
    return 0;
}


}  // namespace

namespace r97_dense {

#define R97_DENSE_HAS_WMMA 0

constexpr int kMaxSplitK = 8;
constexpr int kMaxSplitOut = 2048;
constexpr int kMaxSplitT = 16;
constexpr int kSplitSlots = 8;
constexpr int kActPad = 264;  // 256B + 8B pad for low-conflict LDS reads

static float* g_split_part[64] = {};
static std::atomic<int> g_split_init[64]{};
static std::atomic<uintptr_t> g_split_stream_key[64][kSplitSlots]{};

static int split_slot_for_stream(int dev, strata::rt::Stream st) {
    const uintptr_t key = reinterpret_cast<uintptr_t>(st) + 1u;
    for (int i = 0; i < kSplitSlots; ++i) {
        uintptr_t cur = g_split_stream_key[dev][i].load(std::memory_order_acquire);
        if (cur == key) return i;
        if (cur == 0u) {
            uintptr_t expected = 0u;
            if (g_split_stream_key[dev][i].compare_exchange_strong(expected, key, std::memory_order_acq_rel)) {
                return i;
            }
            if (expected == key) return i;
        }
    }
    return -1;
}

static float* ensure_split_part(int dev, strata::rt::Stream st) {
    if (dev < 0 || dev >= 64) return nullptr;
    const size_t slot_floats = (size_t) kMaxSplitK * (size_t) kMaxSplitT * (size_t) kMaxSplitOut;
    int state = g_split_init[dev].load(std::memory_order_acquire);
    if (state == 1) {
        const int slot = split_slot_for_stream(dev, st);
        return slot >= 0 ? (g_split_part[dev] + (size_t) slot * slot_floats) : nullptr;
    }
    if (state == 2) return nullptr;
    strata::rt::CaptureStatus cap = strata::rt::CaptureStatusNone;
    if (st != nullptr && strata::rt::stream_is_capturing(st, &cap) == strata::rt::Ok && cap != strata::rt::CaptureStatusNone)
        return nullptr;
    int exp = 0;
    if (!g_split_init[dev].compare_exchange_strong(exp, 3, std::memory_order_acq_rel)) {
        if (g_split_init[dev].load(std::memory_order_acquire) != 1) return nullptr;
        const int slot = split_slot_for_stream(dev, st);
        return slot >= 0 ? (g_split_part[dev] + (size_t) slot * slot_floats) : nullptr;
    }
    float* buf = nullptr;
    const size_t bytes = (size_t) kSplitSlots * slot_floats * sizeof(float);
    if (strata::rt::malloc(&buf, bytes) == strata::rt::Ok && buf != nullptr) {
        g_split_part[dev] = buf;
        g_split_init[dev].store(1, std::memory_order_release);
        const int slot = split_slot_for_stream(dev, st);
        return slot >= 0 ? (buf + (size_t) slot * slot_floats) : nullptr;
    }
    (void) strata::rt::last_error();
    g_split_init[dev].store(2, std::memory_order_release);
    return nullptr;
}





// gfx1201 Wave32 16x16x16 INT8 WMMA single-pass dense verify kernel (T = 1..16).
// 4 waves/CTA = 64 output rows x <=16 tokens per CTA; LDS = 5.25 KB; ~60 VGPRs, 0 spills.






// gfx1201 Wave32 Intra-CTA 4-way sub-block K-split INT8 WMMA kernel (T = 1..16).
// 4 waves (128 threads) share ONE 16-row tile (row0 = blockIdx.x * 16) and split each 256-elem chunk
// 4 ways across waves: 5.25 KB LDS (max occupancy!), 4x L0 cache-line sharing across all 4 waves,
// and 4x higher CTA/wave count for n_out <= 8192 (out-proj, z, qkv, q) with ZERO reduce_split_k for split_k=1!



// ---- Addition 2 Stage 1: Native MTILE=2 (T=17..32 single weight-read!) & Multi-Segment Horizontal Fusion ----




struct MultiSegParamR97 {
    int type[3];
    const uint8_t* w[3];
    float* out[3];
    int n_out[3];
    int blk_end[3];
    int n_segs;
};


// Addition 2 Milestone 3: Format-specialized horizontal multi-segment INT8 WMMA kernel!
// Eliminates runtime 5-way gtype switch inside the K-loop -> drops VGPRs from 122/166 to ~75/105 (2x occupancy!).




// Addition 2 Milestone 5: 256-thread (8-wave = 2 wave-groups of 4 waves) INT8 WMMA kernel for out-proj (n_out <= 2048)!
// Doubles occupancy on all 40 GDN/QSA out-proj layers (8 -> 16 waves/CU) with ZERO split_k reduce kernel launch!


template <int GTYPE>
static bool dispatch_type(const uint8_t* w, const Q81Block* xq, float* y,
                          int n_in, int n_out, int T, strata::rt::Stream s) {
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok) { (void) strata::rt::last_error(); return false; }
    const int nchunks = ((n_in >> 5) + 7) >> 3;
    const size_t x_col_blk = (size_t) (n_in >> 5);

    static const bool use_t32 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_T32", true);
    static const bool use_ks8 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_KS8", true);
    static const bool use_ks4 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_KS4", true);
    static const bool use_t64 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_T64", true);
    if (T > 32) {
        if (use_t64 && use_ks8 && n_out >= 1024 && n_out <= 2048 && nchunks >= 8 && T <= 64) {
            const unsigned nb = (unsigned) ((n_out + 15) / 16);
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_ks8_r97_kernel"), ::strata::rt::to_dim3((nb)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_in, n_out, T);
            return strata::rt::last_error() == strata::rt::Ok;
        }
        for (int t0 = 0; t0 < T; t0 += 32) {
            const int nt = (T - t0 > 32) ? 32 : (T - t0);
            if (!dispatch_type<GTYPE>(w, xq + (size_t) t0 * x_col_blk, y + (size_t) t0 * (size_t) n_out, n_in, n_out, nt, s))
                return false;
        }
        return true;
    }

    if (use_ks8 && n_out >= 1024 && n_out <= 2048 && nchunks >= 8 && T >= 1 && T <= 32) {
        const unsigned nb = (unsigned) ((n_out + 15) / 16);
        if (T <= 16)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_ks8_r97_kernel"), ::strata::rt::to_dim3((nb)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_in, n_out, T);
        else          ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_ks8_r97_kernel"), ::strata::rt::to_dim3((nb)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_in, n_out, T);
        return strata::rt::last_error() == strata::rt::Ok;
    }
    static const int ks4_max_n = strata::core::r9700_q4_env_int("STRATA_R9700_Q4_DENSE_KS4_MAX_N", 4096);
    static const int out_sk    = strata::core::r9700_q4_env_int("STRATA_R9700_Q4_DENSE_OUT_SK", 1);
    static const bool allow_split = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_SPLITK", true);

    if (use_t32 && T > 16 && T <= 32 && n_out <= 8192) {
        int split_k = 1;
        float* part = nullptr;
        if (allow_split && n_out <= 512 && nchunks >= 4) {
            part = ensure_split_part(dev, s);
            if (part != nullptr) {
                split_k = (n_out <= 256 && nchunks >= 4) ? 4 : 2;
                if (split_k > nchunks) split_k = nchunks;
            }
        }
        const strata::rt::Dim3 grid((unsigned) ((n_out + 15) / 16), (unsigned) split_k);
        if (split_k > 1) {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_ks4_t32_r97_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, part, n_in, n_out, T, split_k);
            const unsigned rblk = (unsigned) ((T * n_out + 255) / 256);
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("reduce_split_k_kernel"), ::strata::rt::to_dim3((rblk)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), part, y, n_out, T, split_k);
        } else {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_ks4_t32_r97_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_in, n_out, T, 1);
        }
        return strata::rt::last_error() == strata::rt::Ok;
    }

    for (int t0 = 0; t0 < T; t0 += 16) {
        const int nt = (T - t0 < 16) ? (T - t0) : 16;
        const Q81Block* x_sub = xq + (size_t) t0 * x_col_blk;
        float* y_sub = y + (size_t) t0 * (size_t) n_out;

        if (use_ks4 && n_out <= ks4_max_n) {
            int split_k = 1;
            float* part = nullptr;
            if (allow_split && n_out <= kMaxSplitOut) {
                if (n_out <= 512 && nchunks >= 4) {
                    part = ensure_split_part(dev, s);
                    if (part != nullptr) {
                        split_k = (n_out <= 256 && nchunks >= 4) ? 4 : 2;
                        if (split_k > nchunks) split_k = nchunks;
                    }
                } else if (n_out <= 2048 && nchunks >= 8 && out_sk > 1) {
                    part = ensure_split_part(dev, s);
                    if (part != nullptr) {
                        split_k = (out_sk > kMaxSplitK) ? kMaxSplitK : out_sk;
                        if (split_k > nchunks) split_k = nchunks;
                    }
                }
            }
            const strata::rt::Dim3 grid((unsigned) ((n_out + 15) / 16), (unsigned) split_k);
            if (split_k > 1) {
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_ks4_r97_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), w, x_sub, part, n_in, n_out, nt, split_k);
                const unsigned rblk = (unsigned) ((nt * n_out + 255) / 256);
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("reduce_split_k_kernel"), ::strata::rt::to_dim3((rblk)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), part, y_sub, n_out, nt, split_k);
            } else {
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_ks4_r97_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), w, x_sub, y_sub, n_in, n_out, nt, 1);
            }
            continue;
        }

        int split_k = 1;
        float* part = nullptr;
        if (allow_split && n_out <= kMaxSplitOut && ((n_out <= 512 && nchunks >= 4) || (n_out <= 2048 && nchunks >= 8))) {
            part = ensure_split_part(dev, s);
            if (part != nullptr) {
                if (n_out <= 256 && nchunks >= 8) split_k = 8;
                else if (n_out <= 512) split_k = 4;
                else split_k = (nchunks >= 16) ? 4 : 2;
                if (split_k > nchunks) split_k = nchunks;
            }
        }

        if (split_k > 1) {
            const strata::rt::Dim3 grid((unsigned) ((n_out + 63) / 64), (unsigned) split_k);
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_r97_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), w, x_sub, part, n_in, n_out, nt, split_k);
            const unsigned rblk = (unsigned) ((nt * n_out + 255) / 256);
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("reduce_split_k_kernel"), ::strata::rt::to_dim3((rblk)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), part, y_sub, n_out, nt, split_k);
        } else if (n_out <= 512) {
            const strata::rt::Dim3 grid((unsigned) ((n_out + 15) / 16), 1u);
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_r97_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)(s), w, x_sub, y_sub, n_in, n_out, nt, 1);
        } else if (n_out <= 2048) {
            const strata::rt::Dim3 grid((unsigned) ((n_out + 31) / 32), 1u);
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_r97_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((64)), (size_t)(0), (::strata::rt::Stream)(s), w, x_sub, y_sub, n_in, n_out, nt, 1);
        } else {
            const strata::rt::Dim3 grid((unsigned) ((n_out + 63) / 64), 1u);
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_r97_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), w, x_sub, y_sub, n_in, n_out, nt, 1);
        }
    }
    return strata::rt::last_error() == strata::rt::Ok;
}


// ---- Phase 4F-Final: Single-Pass Sequential-Weight 0-ULP Exact-Tree INT8 WMMA IQ4_XS Kernel (gfx1201) ----
// Matches Q4=1 ks4's sequential single-read weight loop (100% cache-line utilization, ZERO weight re-reads!)
// with NGRP=2 (256t = 32 rows/CTA for n_out>=4096 -> 2x less L2 x traffic!) and NGRP=1 (128t = 16 rows/CTA
// for n_out<=2048 -> 128 CTAs on 64-CU R9700!).
// Fused (gw, gw+4) shuffle loop packs (ls_a, ls_b) and shares d_all -> 16 shuffles/sb (50% fewer shuffles!),
// exact 4-warp + warp_sum(xor 16,8,4,2,1) binary tree with v0 barrier -> 0.000000 ULP vs T=1 native_mmvq!




// ---- Phase 3 Exact-Mode MTILE=2 (T=17..32) Single-Pass 0-ULP INT8 WMMA IQ4_XS Kernel ----


// ---- Phase 3 v2: High-Bandwidth 0-ULP Exact-Tree INT8 WMMA Q5_K & Q4_K Kernel (n_in=2048/4096, MTILE=1/2, T=4..32) ----
// Hoists dm/scales decode & half2->float2 conversion outside (qi, mt), ping-pongs s_xq for N_IN=2048 (1 barrier/sb!),
// and preserves exact native_mmvq_multi_kernel<Q5K/Q4K, NC, 4, 2> warp-ascending + XOR-16,8,4,2,1 reduction (0 ULP, PRIV=0).


// ---- Phase 3 v2b: High-Bandwidth LDS-Staged 0-ULP Exact-Tree INT8 WMMA Q8_0 Kernel (n_in=512/2048/4096, MTILE=1/2) ----
// 8 waves (256t) / 16 rows: wave = b8 (0..7). Stages all NITER slots into LDS (1 barrier/w!),
// accumulates exact warp-ascending ((((w0+w1)+w2)+w3)) across NITER in registers with PRIV=0!


static bool launch_exact_r97(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                             int n_in, int n_out, int T, strata::rt::Stream s) {
    if (T < 1 || n_out <= 0) return false;
    const auto* w = reinterpret_cast<const uint8_t*>(weights);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const size_t x_col_blk = (size_t) (n_in >> 5);

    if (ggml_type == kTypeIQ4_XS && (n_in == 2048 || n_in == 4096)) {
        static const bool iq4_on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_IQ4XS_EXACT_WMMA", true);
        if (!iq4_on) return false;
        if (T > 16 && T <= 32) {
            const unsigned grid = (unsigned) ((n_out + 15) / 16);
            if (n_in == 2048)
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_iq4xs_exact_t32_r97_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T);
            else
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_iq4xs_exact_t32_r97_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T);
            return strata::rt::last_error() == strata::rt::Ok;
        }
        const bool use_g2 = (n_out >= 4096);
        const unsigned grid = use_g2 ? (unsigned) ((n_out + 31) / 32) : (unsigned) ((n_out + 15) / 16);
        const unsigned tpb  = use_g2 ? 256u : 128u;
        for (int t0 = 0; t0 < T; t0 += 16) {
            const int nt = (T - t0 < 16) ? (T - t0) : 16;
            if (n_in == 2048) {
                if (use_g2)
                     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_iq4xs_exact_r97_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((tpb)), (size_t)(0), (::strata::rt::Stream)(s), w, xq + (size_t) t0 * x_col_blk, y + (size_t) t0 * n_out, n_out, nt);
                else
                     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_iq4xs_exact_r97_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((tpb)), (size_t)(0), (::strata::rt::Stream)(s), w, xq + (size_t) t0 * x_col_blk, y + (size_t) t0 * n_out, n_out, nt);
            } else {
                if (use_g2)
                     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_iq4xs_exact_r97_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((tpb)), (size_t)(0), (::strata::rt::Stream)(s), w, xq + (size_t) t0 * x_col_blk, y + (size_t) t0 * n_out, n_out, nt);
                else
                     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_iq4xs_exact_r97_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((tpb)), (size_t)(0), (::strata::rt::Stream)(s), w, xq + (size_t) t0 * x_col_blk, y + (size_t) t0 * n_out, n_out, nt);
            }
        }
        return strata::rt::last_error() == strata::rt::Ok;
    }

    static const bool all_on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_EXACT_ALL", true);
    static const int min_t_q45 = strata::core::r9700_q4_env_int("STRATA_R9700_Q4_DENSE_EXACT_MIN_T", 9);
    if (!all_on || T < min_t_q45 || T > 32) return false;
    const unsigned grid16 = (unsigned) ((n_out + 15) / 16);

    if ((ggml_type == kTypeQ5_K || ggml_type == kTypeQ4_K) && (n_in == 2048 || n_in == 4096)) {
        if (ggml_type == kTypeQ5_K) {
            if (n_in == 2048) {
                if (T <= 16)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_q45k_exact_r97_kernel"), ::strata::rt::to_dim3((grid16)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T);
                else          ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_q45k_exact_r97_kernel"), ::strata::rt::to_dim3((grid16)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T);
            } else {
                if (T <= 16)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_q45k_exact_r97_kernel"), ::strata::rt::to_dim3((grid16)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T);
                else          ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_q45k_exact_r97_kernel"), ::strata::rt::to_dim3((grid16)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T);
            }
        } else {
            if (n_in == 2048) {
                if (T <= 16)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_q45k_exact_r97_kernel"), ::strata::rt::to_dim3((grid16)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T);
                else          ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_q45k_exact_r97_kernel"), ::strata::rt::to_dim3((grid16)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T);
            } else {
                if (T <= 16)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_q45k_exact_r97_kernel"), ::strata::rt::to_dim3((grid16)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T);
                else          ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_q45k_exact_r97_kernel"), ::strata::rt::to_dim3((grid16)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T);
            }
        }
        return strata::rt::last_error() == strata::rt::Ok;
    }

    if (ggml_type == kTypeQ8_0 && T > 16 && (n_in == 2048 || n_in == 4096)) {
        if (n_in == 2048)
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_q80_exact_r97_kernel"), ::strata::rt::to_dim3((grid16)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T);
        else
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("dense_i8_wmma_q80_exact_r97_kernel"), ::strata::rt::to_dim3((grid16)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T);
        return strata::rt::last_error() == strata::rt::Ok;
    }

    return false;
}

static bool launch_pair_exact_r97(int, const void*, const void*, const void*,
                                  float*, float*, int, int, int, strata::rt::Stream) {
    return false;
}

// ---- begin inlined engine/src/kernels/cuda/dense_wmma_exact_hip.cuh ----
// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// dense_wmma_exact_hip.cuh - 0.000000-ULP bit-exact Wave32 INT8 WMMA dense kernels
// for BOTH AMD RDNA4 (gfx1200/gfx1201, R9700) and RDNA3/3.5 (gfx1100..gfx1151, Strix Halo).
//
// Included inside namespace r97_dense in dense_i8_tc.cu under #if defined(__HIPCC__).
// Covers Q8_0 (n_in = 512 / 2048 / 4096, single & pair, T = 4..128) and Q4_K / Q5_K / IQ4_XS
// with exact stock native_mmvq warp-ascending + XOR-16,8,4,2,1 FP32 reduction trees.
#pragma once

#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) ||        defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
#define KQP_DENSE_WMMA_GFX12 0
#define KQP_DENSE_WMMA_GFX11 1
#define KQP_DENSE_HAS_WMMA   1
using kqp_i8_frag_t = int __attribute__((ext_vector_type(4)));
using kqp_i32x8_t   = int __attribute__((ext_vector_type(8)));



#else
#define KQP_DENSE_WMMA_GFX12 0
#define KQP_DENSE_WMMA_GFX11 0
#define KQP_DENSE_HAS_WMMA   0
#endif

// ---- Unified RDNA4 (gfx1201) + RDNA3.5 (gfx1151) 0-ULP Exact-Tree INT8 WMMA Q8_0 Kernel ----
// Supports N_IN = 512, 2048, 4096; MTILE = 1 (T=1..16) or 2 (T=17..32); PAIR = false (single) or true (w1+w2).
// 8 waves (256 threads) / 16 rows: wave = b8 (0..7). Preserves exact native_q8_0_mmvq warp-ascending +
// XOR-16,8,4 (over b8=0..7) + XOR-2,1 (over q4=0..3) FP32 reduction tree -> 0.000000 ULP bit-identical!


// ---- Unified RDNA4 (gfx1201) + RDNA3.5 (gfx1151) 0-ULP Exact-Tree INT8 WMMA Q6_K Kernel (n_in=2048) ----
// Matches native_q6_k_mmvq_kernel<false> (WARPS=4, kbx=w,w+4, XOR-16,8,4,2,1) bit-for-bit (0.000000 ULP)!
// Zero-spill design: stages both kbx = w and w+4 into 19.5 KB LDS + keeps sw[MTILE][8] (16 VGPRs).


// rdna_q80_wmma_mmvq only runs for ncols <= 16; for T > 16 stock falls back to scalar native_mmvq
// which is 0.000000-ULP identical to kqp_dense_i8_wmma_q80_exact_kernel, so only defer T <= 16!
static inline bool kqp_strix_defer_q80_to_fast_dec(int T) {
    if (T > 16 || !strata::core::kqp_strix_exact()) return false;
    const char* v = std::getenv("STRATA_HIP_FAST_DEC");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

static bool launch_kqp_exact_hip(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                                 int n_in, int n_out, int T, strata::rt::Stream s) {
    if (T < 4 || n_out <= 0) return false;
    const auto* w = reinterpret_cast<const uint8_t*>(weights);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const size_t x_col_blk = (size_t) (n_in >> 5);
    const unsigned grid16 = (unsigned) ((n_out + 15) / 16);
    const bool is_strix = strata::core::kqp_strix_active();

    if (ggml_type == kTypeQ6_K && n_in == 2048 && T >= (is_strix ? 16 : 8)) {
        if (T <= 16) {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q6k_exact_kernel"), ::strata::rt::to_dim3((grid16)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T);
        } else {
            const int n_chunks = (T + 15) / 16;
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q6k_exact_kernel"), ::strata::rt::to_dim3((grid16 * (unsigned) n_chunks)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T, n_chunks);
        }
        return strata::rt::last_error() == strata::rt::Ok;
    }

    const bool q8_in_ok = (n_in == 512 || n_in == 1024 || n_in == 2048 || n_in == 4096);
    const bool q8_shape_ok = is_strix
        ? (!kqp_strix_defer_q80_to_fast_dec(T) && q8_in_ok && T >= 16)
        : (n_in == 512 || n_in == 1024 || (n_in == 2048 && T >= 12) || n_in == 4096);
    if (ggml_type == kTypeQ8_0 && q8_shape_ok) {
        if (T <= 16) {
            if (n_in == 512)        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid16)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T);
            else if (n_in == 1024)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid16)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T);
            else if (n_in == 2048)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid16)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T);
            else                    ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid16)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T);
        } else if (n_in == 512 || n_in == 1024) {
            // Small n_in (weights L2/MALL-resident): WIDE MTILE=1 maximizes occupancy (2 blocks/CU) in 1 launch.
            const int n_chunks = (T + 15) / 16;
            const unsigned grid_w = grid16 * (unsigned) n_chunks;
            if (n_in == 512)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid_w)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T, nullptr, nullptr, n_chunks);
            else              ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid_w)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T, nullptr, nullptr, n_chunks);
        } else if (T <= 32) {
            if (n_in == 2048)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid16)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T);
            else               ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid16)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T);
        } else {
            // Large n_in (2048/4096): single-launch WIDE MTILE=2 reuses each Q8_0 weight row across 32 tokens + shares in L2 across chunks.
            const int n_chunks = (T + 31) / 32;
            const unsigned grid_w = grid16 * (unsigned) n_chunks;
            if (n_in == 2048)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid_w)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T, nullptr, nullptr, n_chunks);
            else               ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid_w)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), w, xq, y, n_out, T, nullptr, nullptr, n_chunks);
        }
        return strata::rt::last_error() == strata::rt::Ok;
    }

    // For IQ4_XS, Q4_K, Q5_K on gfx1201, tile T > 32 into <=32 chunks through existing 0-ULP launch_exact_r97.
    if (strata::core::kqp_r9700_active() &&
        (ggml_type == kTypeIQ4_XS || ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K) &&
        (n_in == 2048 || n_in == 4096)) {
        for (int t0 = 0; t0 < T; t0 += 32) {
            const int nt = (T - t0 > 32) ? 32 : (T - t0);
            if (!launch_exact_r97(ggml_type, weights, xq + (size_t) t0 * x_col_blk, y + (size_t) t0 * (size_t) n_out, n_in, n_out, nt, s))
                return false;
        }
        return true;
    }
    return false;
}

static bool launch_kqp_pair_exact_hip(int ggml_type, const void* w1, const void* w2, const void* x_q8_1,
                                      float* y1, float* y2, int n_in, int n_out, int T, strata::rt::Stream s) {
    if (T < 4 || n_out <= 0 || ggml_type != kTypeQ8_0) return false;
    if (n_in != 512 && n_in != 1024 && n_in != 2048 && n_in != 4096) return false;
    if (strata::core::kqp_strix_active() && (T < 16 || kqp_strix_defer_q80_to_fast_dec(T))) return false;
    const auto* p1 = reinterpret_cast<const uint8_t*>(w1);
    const auto* p2 = reinterpret_cast<const uint8_t*>(w2);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const unsigned grid = (unsigned) (2 * ((n_out + 15) / 16));
    if (T <= 16) {
        if (n_in == 512)        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), p1, xq, y1, n_out, T, p2, y2);
        else if (n_in == 1024)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), p1, xq, y1, n_out, T, p2, y2);
        else if (n_in == 2048)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), p1, xq, y1, n_out, T, p2, y2);
        else                    ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), p1, xq, y1, n_out, T, p2, y2);
    } else if (n_in == 512 || n_in == 1024 || n_out <= 512) {
        const int n_chunks = (T + 15) / 16;
        const unsigned grid_w = grid * (unsigned) n_chunks;
        if (n_in == 512)        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid_w)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), p1, xq, y1, n_out, T, p2, y2, n_chunks);
        else if (n_in == 1024)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid_w)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), p1, xq, y1, n_out, T, p2, y2, n_chunks);
        else if (n_in == 2048)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid_w)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), p1, xq, y1, n_out, T, p2, y2, n_chunks);
        else                    ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid_w)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), p1, xq, y1, n_out, T, p2, y2, n_chunks);
    } else if (T <= 32) {
        if (n_in == 2048)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), p1, xq, y1, n_out, T, p2, y2);
        else               ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), p1, xq, y1, n_out, T, p2, y2);
    } else {
        const int n_chunks = (T + 31) / 32;
        const unsigned grid_w = grid * (unsigned) n_chunks;
        if (n_in == 2048)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid_w)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), p1, xq, y1, n_out, T, p2, y2, n_chunks);
        else               ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kqp_dense_i8_wmma_q80_exact_kernel"), ::strata::rt::to_dim3((grid_w)), ::strata::rt::to_dim3((256u)), (size_t)(0), (::strata::rt::Stream)(s), p1, xq, y1, n_out, T, p2, y2, n_chunks);
    }
    return strata::rt::last_error() == strata::rt::Ok;
}

// ---- end inlined engine/src/kernels/cuda/dense_wmma_exact_hip.cuh ----


static bool launch(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                   int n_in, int n_out, int T, strata::rt::Stream s) {
    const auto* w = reinterpret_cast<const uint8_t*>(weights);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    switch (ggml_type) {
        case kTypeQ8_0:   return dispatch_type<kTypeQ8_0>(w, xq, y, n_in, n_out, T, s);
        case kTypeQ4_K:   return dispatch_type<kTypeQ4_K>(w, xq, y, n_in, n_out, T, s);
        case kTypeQ5_K:   return dispatch_type<kTypeQ5_K>(w, xq, y, n_in, n_out, T, s);
        case kTypeQ6_K:   return dispatch_type<kTypeQ6_K>(w, xq, y, n_in, n_out, T, s);
        case kTypeIQ4_XS: return dispatch_type<kTypeIQ4_XS>(w, xq, y, n_in, n_out, T, s);
        default:          return false;
    }
}

}  // namespace r97_dense

bool dense_i8_tc_supported() {
    if (!strata::core::r9700_q4_dense_wmma()) return false;
    int dev = 0;
    if (strata::rt::get_device(&dev) == strata::rt::Ok) (void) r97_dense::ensure_split_part(dev, nullptr);
    else (void) strata::rt::last_error();
    return true;
}

bool dense_i8_tc_type_ok(int ggml_type) noexcept {
    return ggml_type == kTypeQ8_0 || ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K ||
           ggml_type == kTypeQ6_K || ggml_type == kTypeIQ4_XS;
}

bool dense_i8_tc_decode_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_DENSE_I8_TC");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (!strata::program::batch_window_planner::allow_dense_i8_tc_decode(
            env, strata::program::batch_window_planner::planner_mode())) return false;
    return dense_i8_tc_supported();
}

bool dense_i8_tc_prefill_enabled() {
    return false;
}


// ---- Coalesced uint4 SMEM-staged Q8_0 INT8 Tensor Core Kernel (BM=16, K_CHUNK=256 = 8 Q8_0 blocks = 272 B/row) ----
// Fixes the 75-87.5% GDDR6X cache-line waste of strided ld32_b2 reads on Q8_0: all 256 threads cooperatively load
// 16 rows x 272 bytes via 100%-coalesced 128-bit uint4 transactions (16 threads/row, zero integer division) into
// 4.35 KB of shared memory, then KW*TW=8 warps execute mma.m16n8k32 over all T <= 64 tokens in ONE weight pass!




// ---- BM=32 Coalesced uint4 SMEM-staged Q8_0 INT8 TC Kernel for n_out >= 4096, T = 33..64 ----
// Halves X (s_xq) traffic & CTAs vs BM=16: 8 warps = 2 row-halves (RM=2) x 2 token-halves (TW=2) x 2 K-slices (KW=2).


// ---- begin inlined engine/src/kernels/cuda/dense_q6k_cpasync.cuh ----
// src/kernels/cuda/dense_q6k_cpasync.cuh - Double-buffered 128-bit cp.async.cg Q6_K INT8 Tensor Core GEMM (sm_80+).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Included inside namespace strata::kernels in dense_i8_tc.cu.
// Eliminates the uncoalesced scalar ld32_b2/LDG.U16 global loads of Q6_K (210 B/superblock, 2 mod 4 on odd chunks)
// by double-buffering 16-byte-aligned 224 B (14 x 16 B) weight slabs per row via L2-coherent cp.async.cg.shared.global
// (LDGSTS.E.BYPASS.128) with exact zero-OOB boundary fixup for tensor head/tail edges, pipelined across mma.m16n8k16.
// Every instantiation fits strictly within <= 32 KiB SMEM (<= 32768 B incl. runtime overhead -> 3-6 CTAs/SM on sm_120,
// zero SMEM carveout bucket cliff, 0 B STACK/LOCAL spills):
//   - dense_i8_tc_q6k_bm16_cpasync_kernel<KW, TW, NTILES>: BM=16, 256 threads (T<=8..32 small/med N, T<=64 N<4096).
//   - dense_i8_tc_q6k_wide_cpasync_kernel<4, 1>:           BM=32, MW=2 x TW=4 = 8 warps (ZERO KW reduction!),
//     covering large-N decode T=17..32 N>=16384 (24 KiB SMEM -> 4 CTAs/SM).
//   - dense_i8_tc_q6k_bm64_cpasync_kernel:                 BM=64, BN=64, MW=4 x TW=2 = 8 warps (ZERO KW reduction!),
//     covering large-N decode T=33..64 N>=4096 (incl. output.weight 248320) and prompt prefill (32 KiB SMEM, 0-bank-conflict XOR-swizzled s_xq).

#pragma once


// ---- BM=16 Double-Buffered Weight cp.async.cg Q6_K Decode Kernel (T=1..64, 256 threads) ----
// Total static SMEM (+1 KiB runtime <= 32 KiB on every config -> 4-6 CTAs/SM, 0 SMEM bucket cliff):
//   - <8, 1, 1> (BN=8):  7168 + 4096  = 11264 B (12 KiB -> 6 CTAs/SM)
//   - <8, 1, 2> (BN=16): 7168 + 8192  = 15360 B (16 KiB -> 6 CTAs/SM)
//   - <8, 1, 3> (BN=24): 7168 + 12288 = 19456 B (20 KiB -> 4 CTAs/SM)
//   - <8, 1, 4> (BN=32): 7168 + 16384 = 23552 B (24 KiB -> 4 CTAs/SM)
//   - <2, 4, 2> (BN=64): 7168 + 17408 = 24576 B (25 KiB -> 4 CTAs/SM)


// ---- Wide BM=32 Double-Buffered Weight cp.async.cg Q6_K Kernel (Decode large-N & Prefill, 256 threads) ----
// MW=2 row warps x TW=4 token warps == 8 warps -> ZERO KW reduction, ZERO epilogue sync!
// Total static SMEM (+1 KiB runtime <= 32 KiB -> 3-4 CTAs/SM, 0 SMEM bucket cliff):
//   - <4, 1> (BN=32): 14336 + 8192 + 512  = 23040 B (24 KiB -> 4 CTAs/SM; T=17..32 N>=16384)


// ---- BM=64 BN=64 Coalesced 128-bit cp.async.cg Q6_K Kernel (T=33..64 N>=4096 & Prefill, 256 threads) ----
// Matches dense_i8_tc_prefill_kernel<Q6_K> geometry (BM=64, BN=64 -> 2x fewer CTAs & 2x less L2 xq traffic than BM=32,
// 0 KW reduction, fully unrolled IMMA=64) while replacing all 82 uncoalesced scalar LDG.U16/LDG.S8 weight loads with
// 4 coalesced 128-bit cp.async.cg loads into sw[64][224] (14,336 B), overlapped with L2 Q8_1 xq staging!
// Transposed __half s_dx[8][64] (1,024 B) enables 4B-aligned half2 broadcast loads (1 LDS.32 for dx0+dx1!).
// Total static SMEM = 14336 + 16384 + 1024 = 31,744 B (+1024 runtime = 32,768 B EXACT <= 32 KiB -> 0 SMEM cliff!).


static int dense_i8_tc_q6k_cpasync_mode(const void* w, const void* xq, int64_t n_in) {
    (void) w; (void) xq; (void) n_in;
    return 0;
}

// ---- end inlined engine/src/kernels/cuda/dense_q6k_cpasync.cuh ----


// ---- Double-Buffered cp.async.cg Q8_0 INT8 Tensor Core Kernel (BM=16, K_CHUNK=256, T=1..64) ----
// Double-buffers Q8_0 weights and Q8_1 activations via L2-coherent cp.async.cg (LDGSTS.E.BYPASS.128, zero L1 stale
// hazard) pipelined across INT8 mma.m16n8k32 tiles.  Reuses sx/red in a union so T<=8 fits in 13.0 KiB (<= 16 KiB
// sm_120 SMEM carveout).  0-ULP bitwise identical to dense_i8_tc_q8_smem_kernel (T<=32 and T>32 n_out<4096) and to
// dense_i8_tc_q8_smem_bm32_kernel (T>32 n_out>=4096 via KW=2, TW=4, NTILES=2).


// ---- Swizzled cp.async.cg Q8_0 INT8 Tensor Core Kernel (BM=16/32/64, T=17..64, single or 2/3-output) ----
// Replaces the 45.5 KiB SMEM / integer-division staging of <2,4,2>/<8,1,3>/<8,1,4> with:
//   - 0-bank-conflict XOR-swizzled s_xq4[BN*16] + transposed half2 broadcast s_dx[8][BN] (zero /18 div!)
//   - L2-streaming cp.async.cg weights (double-buffered for BM=16/32 single-out) + L1-cached X loads after pdl_wait()
//   - Exact 0-ULP bitwise identity to dense_i8_tc_q8_smem_bm32_kernel (KW=2) & dense_i8_tc_q8_smem_kernel (KW=8)
//   - Scalar-argument multi-output selection (STACK:0, LOCAL:0 on sm_86 and sm_120!)


static int dense_i8_tc_cpasync_mode(const void* w, const void* xq, int n_in) {
    (void) w; (void) xq; (void) n_in;
    return 0;
}


bool dense_i8_tc_mmvq_exact_cuda(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                                 int n_in, int n_out, int T, void* stream) {
    (void) ggml_type; (void) weights; (void) x_q8_1; (void) y; (void) n_in; (void) n_out; (void) T; (void) stream;
    return false;
}

// ---- Coalesced cp.async SMEM-staged K-256 (Q4_K / Q5_K / IQ4_XS) INT8 TC Kernel (BM=16, KW=8, TW=1, T<=16) ----
// Fixes the 75% GDDR6 cache-line waste of strided ld32_b2 reads on Q4_K (144B = 9x16B), Q5_K (176B = 11x16B), and
// IQ4_XS (136B = 17x8B) — 88% of dense weights in Qwen4 GSQ-RCO-IQ3_XXS. All 8 warps stage 16 rows x 1 superblock
// via coalesced cp.async into double-buffered SMEM, then warp b (0..7) executes mma.m16n8k32 on sub-block b over
// all T <= 16 tokens in one pass (computing exact dx * sum(qs) in registers via __dp4a + warp shuffle for Q4_K/Q5_K parity).



bool dense_i8_tc_w8a8_prepare(int ggml_type, const void* weights, int n_in, int n_out, void* stream) {
    (void) ggml_type; (void) weights; (void) n_in; (void) n_out; (void) stream;
    return false;
}

bool dense_i8_tc_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int T, void* stream) {
    if (!dense_i8_tc_supported() || !dense_i8_tc_type_ok(ggml_type)) return false;
    if (weights == nullptr || x_q8_1 == nullptr || y == nullptr || T < 1 || T > 128 || n_out <= 0 || n_in <= 0)
        return false;
    const int align_k = (ggml_type == kTypeQ8_0 || ggml_type == kTypeIQ4_NL) ? 32 : 256;
    if ((n_in % align_k) != 0) return false;

    const strata::rt::Stream s = static_cast<strata::rt::Stream>(stream);
    if (T > 64) {
        const auto* xq_all = reinterpret_cast<const Q81Block*>(x_q8_1);
        const size_t x_col_blk = (size_t) (n_in >> 5);
        for (int t0 = 0; t0 < T; t0 += 64) {
            const int nt = (T - t0 > 64) ? 64 : (T - t0);
            if (!r97_dense::launch(ggml_type, weights, xq_all + (size_t) t0 * x_col_blk,
                                   y + (size_t) t0 * (size_t) n_out, n_in, n_out, nt, s))
                return false;
        }
        return true;
    }
    return r97_dense::launch(ggml_type, weights, x_q8_1, y, n_in, n_out, T, s);
}


bool dense_i8_tc_mmvq_exact_r97(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, int T, void* stream) {
    (void) ggml_type; (void) weights; (void) x_q8_1; (void) y; (void) n_in; (void) n_out; (void) T; (void) stream;
    return false;
}

bool dense_i8_tc_mmvq_multi_r97(const DenseI8SegR97* segs, int n_segs, const void* x_q8_1,
                                int n_in, int T, void* stream) {
    (void) segs; (void) n_segs; (void) x_q8_1; (void) n_in; (void) T; (void) stream;
    return false;
}

bool dense_i8_tc_mmvq_pair_exact_r97(int ggml_type, const void* w1, const void* w2, const void* x_q8_1,
                                     float* y1, float* y2, int n_in, int n_out, int T, void* stream) {
    (void) ggml_type; (void) w1; (void) w2; (void) x_q8_1; (void) y1; (void) y2; (void) n_in; (void) n_out; (void) T; (void) stream;
    return false;
}

bool dense_i8_tc_q8_multi_mmvq(
    int ggml_type, const void* x_q8_1, int n_in, int T,
    const void* w0, float* y0, int n_out0,
    const void* w1, float* y1, int n_out1,
    const void* w2, float* y2, int n_out2,
    void* stream) {
    (void) ggml_type; (void) x_q8_1; (void) n_in; (void) T;
    (void) w0; (void) y0; (void) n_out0; (void) w1; (void) y1; (void) n_out1;
    (void) w2; (void) y2; (void) n_out2; (void) stream;
    return false;
}

size_t dense_i8_tc_prefill_scratch_bytes(int64_t T, int64_t K) {
    return (size_t) T * (size_t) (K / 32) * sizeof(Q81Block);
}

bool dense_i8_tc_prefill(const uint16_t* X_f16, int ggml_type, const void* W_blocks, float* Y,
                         int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                         void* scratch, size_t scratch_bytes, void* stream) {
    (void) X_f16; (void) ggml_type; (void) W_blocks; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) scratch; (void) scratch_bytes; (void) stream;
    return false;
}

bool dense_i8_tc_q8_multi_mmvq(const void* x_q8_1, int n_in, int T, const DenseI8TcQ8Out* outs, int n_outs,
                               void* stream) {
    (void) x_q8_1; (void) n_in; (void) T; (void) outs; (void) n_outs; (void) stream;
    return false;
}

}  // namespace strata::kernels
