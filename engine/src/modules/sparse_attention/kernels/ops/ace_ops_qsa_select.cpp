#include <string>
// src/kernels/cuda/qsa_select.cu - see include/strata/kernels/qsa_select.hpp.
#include "strata/core/emulate.hpp"
#include "strata/execution/runtime_policy.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/halo_env.hpp"
#include <cstdlib>
#include <cstring>
#include "strata/kernels/qsa_select.hpp"

// ---- begin inlined engine/src/kernels/cuda/ad102_qsa.cuh ----
#pragma once

#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
// ---- end inlined engine/src/kernels/cuda/ad102_qsa.cuh ----

#include "strata/kernels/qsa_two_pass.hpp"
#include "strata/kernels/qsa_two_pass_status.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/amd_community.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/r9700_q4_pf.hpp"
#include "strata/core/per_device_scratch.hpp"
#include "strata/kernels/tilecert_qsa_contract.hpp"
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/e12_decode_contract.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"

#include "strata/core/dispatch_stats.hpp"

namespace strata::kernels {
namespace {

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
static_assert(IDX_DIM == strata::core::kCompiledGeometry.idx_key_dim && IDX_HEADS == strata::core::kCompiledGeometry.idx_q_heads && R == strata::core::kCompiledGeometry.idx_block,
              "qsa_select is compiled for core/geometry.hpp");
constexpr int SCORE_WARPS = 8;
constexpr int TOPK_T = 256;








// ---- QSA select on tensor cores (perf-review, after D-1): the block scores of many queries are one GEMM,
// rows (query, indexer head) x columns (blocks), K = 128, with relu per head summed. 3xTF32 (each operand split
// into a TF32 hi and lo part, hi*hi + hi*lo + lo*hi) keeps FP32-level accuracy; the summation order differs from
// the warp kernel, so a score can move in its last bits and a near-tie can select differently (not bitwise).
// Blocks < n_bid only; the tail block n_bid (the `dead` key, +1e9) is scored by the warp kernel's own code.
constexpr int TC_QT = 16;                 // queries per CTA (one m16 tile per indexer head)
constexpr int TC_NB = 32;                 // blocks per tile (4 warps x n8)
constexpr int TC_ITER = 4;                // tiles per CTA (the query tile is loaded once)
constexpr int TC_QS = IDX_HEADS * IDX_DIM + 4;   // query row stride in floats
constexpr int TC_KS = IDX_DIM + 4;               // key row stride

// TF32 conversion and MMA need sm_80: below it they compile to a trap and qsa_block_scores_tc refuses the device
#define STRATA_SEL_SM80 0






// ---- gfx12 (RDNA4: gfx1200 / gfx1201) scorer on v_wmma_f32_16x16x16_bf16 (wave32).  Same GEMM as above: for a tile of 16
// queries, every block's score is sum over the 4 indexer heads of relu(q_h . k), K = 128.  FP32-level accuracy from a
// three-way bf16 split of both operands (x = hi + mid + lo EXACTLY - the top 8, next 8 and last 8 bits of the fp32
// mantissa, so bf16's fp32-sized exponent range needs no scaling) and the six products of order <= 2, smallest first;
// like the TF32 kernel it sums in another order than the warp kernel (not bitwise).  The tail block n_bid is the warp
// kernel's arithmetic (block_scores_tail_kernel).
//   D = A x B with A = 16 key blocks (row l%16 of a lane, k = 8*(l/16)+i), B = 16 queries (column l%16, same k):
//   a lane ends up with 8 consecutive blocks of ONE query, written as one run.  No LDS for keys: a lane reads its
//   32-byte slice of the key row from global (the 16 query tiles of a launch re-read them from L2); the queries are
//   split once per CTA into LDS.
// gfx11 (RDNA3 / RDNA3.5) has the same instruction with another fragment layout: a lane holds all 16 k of its row
// (A) or column (B) - lanes 16..31 repeat lanes 0..15 - and D[2i + l/16][l%16]; SEL_KL is the k per lane, SEL_KOFF(g)
// the first, SEL_ROW(i, g) the D row of element i.  Same products, same order per element as on gfx12.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) ||      defined(__gfx1151__) || defined(__gfx1152__)
#define STRATA_SEL_GFX12 0
#define STRATA_SEL_GFX11 1
#else
#define STRATA_SEL_GFX12 0
#define STRATA_SEL_GFX11 0
#endif
constexpr int SEL_KL = 8;
#define SEL_KOFF(g) ((g) * 8)
#define SEL_ROW(i, g) ((g) * 8 + (i))
constexpr int WQT = 16;                    // queries per CTA (the N of one WMMA)
constexpr int WITER = 4;                   // key tiles per warp (the CTA covers 4 warps * WITER * 16 blocks)
constexpr int WQS = IDX_DIM + 8;           // bf16 elements per LDS row: 272 bytes, conflict-free 16-byte reads


// the bf16 pieces of x as fp32 bit patterns whose upper 16 bits are the bf16 (lower 16 are zero)






// ---- R9700 (gfx1201, STRATA_R9700_Q4=1): FP16 WMMA block scorers (32,768 B LDS -> 2 CTAs/CU!) ----
// 1-slice FP16 WMMA: WQT=32 (8 waves = 2 Q-tiles x 4 B-tiles), 1 WMMA vs 6 BF16 WMMAs (6x less compute!),
// 0-bank-conflict XOR-swizzled sq[4][32][128] (exact 32,768 B, register-only nb_q/hi_nbid via warp shuffle!).
// 2-slice FP16 WMMA (exact mode / fallback): WQT=16 (4 waves), hi+lo FP16 (21-bit FP32-exact), 3 WMMAs, exact 32,768 B LDS.


constexpr int WQT_R97 = 32;
constexpr int WITER_R97 = 8;







// the WMMA kernel needs gfx12 (gfx1200/gfx1201) or gfx11 (gfx110x/gfx115x: the other fragment layout) code objects
bool sel_gfx12_device() {
    static int ok[64] = {};   // per device: 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok || dev < 0 || dev >= 64) { strata::rt::last_error(); return false; }
    if (ok[dev] == 0) {
        strata::rt::DeviceProps prop;
        ok[dev] = (strata::rt::get_device_properties(&prop, dev) == strata::rt::Ok &&
                   (std::strncmp(prop.gcnArchName, "gfx1200", 7) == 0 || std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0 ||
                    strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName)))
                      ? 1 : 2;
        strata::rt::last_error();
    }
    return ok[dev] == 1;
}

// RDNA2 (gfx1030-gfx1036): the FP32 tiled scorer's tiling measured there
bool sel_gfx103_device() {
    static int ok[64] = {};   // per device: 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok || dev < 0 || dev >= 64) { strata::rt::last_error(); return false; }
    if (ok[dev] == 0) {
        strata::rt::DeviceProps prop;
        ok[dev] = (strata::rt::get_device_properties(&prop, dev) == strata::rt::Ok && std::strncmp(prop.gcnArchName, "gfx103", 6) == 0) ? 1 : 2;
        strata::rt::last_error();
    }
    return ok[dev] == 1;
}

// the tail block n_bid of each query: exactly block_scores_kernel's arithmetic for that block


// ---- the block scores as an FP32 tiled GEMM for cards without a matrix-core scorer (CUDA below sm_80; HIP, opt-in):
// rows (query, indexer head) x columns (blocks), K = 128 through shared memory, 2 queries x 4 heads x TN blocks per
// thread, relu per head summed in registers.  The warp kernel spends 5 shuffles per 4 products and reached ~1 TFLOPS
// on an RTX 2080 Ti; this one ~6.9 (256 queries: 4.5x at 4K, 6.8x at 120K-250K).  FP32 like the warp kernel in another
// summation order, so not bitwise (as the tensor-core scorer).  Blocks < n_bid only; the tail block is
// block_scores_tail_kernel's.
//
// The tiling (QT queries and NB blocks per CTA, KC of K per shared-memory pass, TN blocks per thread) only decides
// which thread computes which score: every score is still the fmaf chain over k = 0..127 in order and the same relu sum
// over the heads, so every tiling gives the same bytes (an RX 6900 XT, qsa_select_bench at 32K and 128K, 14 tilings,
// also with 60 and 72 of its 80 CUs: all byte-identical).  CUDA keeps the tiling it was written with (32/64/32/4);
// gfx103x runs 32/128/16/8, 15% faster there at 128K (0.695 -> 0.587 ms per 256 queries).


// The FP32 tiled scores and the tail block; false when the grid does not fit.  `rdna2_tiles`: gfx103x's tiling.
static bool block_scores_simt(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                              int64_t nq, int64_t max_blocks, int64_t reach, float* scores, strata::rt::Stream stream,
                              bool rdna2_tiles) {
    const int64_t qt = 32, nb = rdna2_tiles ? 128 : 64;
    const strata::rt::Dim3 grid((unsigned) ((reach + nb - 1) / nb), (unsigned) ((nq + qt - 1) / qt));
    if (grid.y > 65535) return false;
    if (rdna2_tiles)
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_simt_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(stream), pooled, q_idx, steps, nq, max_blocks, reach, scores);
    else
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_simt_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(stream), pooled, q_idx, steps, nq, max_blocks, reach, scores);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_tail_kernel"), ::strata::rt::to_dim3(((unsigned) nq)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)(stream), dead, q_idx, steps, max_blocks, scores);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) { std::fprintf(stderr, "qsa_block_scores (simt): %s\n", strata::rt::error_string(e)); std::exit(1); }
    return true;
}

// block_scores_simt_kernel with larger tiles (QT queries x NB blocks, RI x CJ products per thread) and the next K
// chunk's loads in registers while the current one is used.  Every (row, block) dot is the same fmaf chain over
// k = 0..127 from 0, and the relu sum over the heads in the same order: the same bits as block_scores_simt_kernel.
// STRATA_SELECT_SIMT=2.
constexpr int S2_KC = 32;


// ---- the same top-k with each query's keys read once: 1,024 threads hold up to TK_PER consecutive blocks' keys in
// registers (contexts up to 4 * 1024 * TK_PER cells), per-warp histograms, block-wide scans. The selection rule is
// block_topk_kernel's (radix threshold, ties to the lowest index, cells ascending): identical ids.
constexpr int TK_T = 1024;
constexpr int TK_PER = 33;
// AMD (RDNA, wave32): a 1,024-thread block may use 192 VGPRs per lane, so the keys of 66 blocks per thread fit - contexts
// up to 4 * 1024 * 66 = 270,336 cells (the 262,144 --max-context) keep the register kernel. NVIDIA's 64 registers per
// thread at 1,024 threads allow only TK_PER.
constexpr int TK_PER_MAX = 66;





// ---- a query with more blocks than the register kernel holds (contexts past 4 * 1024 * TK_PER cells): the register
// kernel's threads, per-warp histograms and warp scans, with each key read from memory again on every pass.  A
// histogram has no order, so on the four radix passes thread t reads blocks t, t + 1024, ...: a warp reads 32
// neighbours at a time.  The cells are emitted ascending in the order (warp, row, lane): warp w holds the `per` rows
// of 32 consecutive blocks from block w * 32 * per.  block_topk_kernel's selection rule (radix threshold, ties to the
// lowest index): identical ids.
// campaign3: also compiled on HIP (gfx11: plain shared/atomic code, no sm_90 features; the dispatch still needs
// reach > fit, i.e. the deep contexts where the ref radix was the only option on AMD).

// 2-pass coalesced float4 12-bit radix + SMEM candidate-resolve top-k (100% bit-exact to block_topk_kernel):
// Pass 0: aligned float4 LDG.E.128 stream into 4096-bin 12-bit histogram + parallel warp/block descending scan.
// Pass 1: L2-cached aligned float4 stream compacting >d0 and ==d0 into SMEM, pure-SMEM 20-bit threshold resolve,
// exact lowest-index tie-break, SMEM bitonic sort, and ascending emit. Exact streaming fallback on degenerate inputs.
constexpr int W2_T = 512;
constexpr int W2_WARPS = W2_T / 32;
constexpr int W2_BINS = 4096;
constexpr int W2_MAX_CAND = 2048;
constexpr int W2_MAX_WIN = 1024;

union W2Smem {
    int hist[W2_BINS];                 // 16,384 B (Pass 0)
    struct {
        uint32_t ckey[W2_MAX_CAND];    //  8,192 B (Pass 1+)
        int32_t  cidx[W2_MAX_CAND];    //  8,192 B (Pass 1+)
    } c;
};





constexpr int TS_MAXQ = 4096;
   // block_topk_sample_kernel: 1 = the query is block_topk_wide_kernel<true>'s




// Block scores with every key block read ONCE for all of a call's queries (block_scores_kernel's grid is
// (max_blocks / 8) x nq: ~24,600 mostly-idle blocks per layer at a decode window, each key re-read per query).  A fixed
// grid strides over the blocks; per (block, query) the same arithmetic in the same order as block_scores_kernel.
// qsa_block_scores takes it for every call without an active-block count and at most MQ queries: the captured decode
// window, the uncaptured decode, and prefill's pooled16 call.
constexpr int MQ = 8;








// Wide decode windows (nq = 9..64, no active_blocks): single-pass L=8 lanes/query scorer reading idx_pooled ONCE
// across all nq <= CTA_Q queries (CTA_Q=32/256 thr for nq<=32, CTA_Q=64/512 thr for nq=33..64), with inline tail
// block handling, coalesced output stores, and pure __shfl_xor_sync reduce-scatter (wave32 + wave64 safe).
// Preserves exact 0-ULP bit-for-bit FP32 reduction tree of block_scores_kernel / block_scores_multi_kernel.


static int qsa_wide_sm_count() {
    static std::atomic<int> sm_cache[64];
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok || dev < 0 || dev >= 64) {
        (void) strata::rt::last_error();
        return 128;
    }
    int sms = sm_cache[dev].load(std::memory_order_acquire);
    if (sms == 0) {
        int val = 0;
        if (strata::rt::device_get_attribute(&val, strata::rt::DeviceAttr::MultiprocessorCount, dev) != strata::rt::Ok || val <= 0) {
            (void) strata::rt::last_error();
            val = 128;
        }
        sm_cache[dev].store(val, std::memory_order_release);
        sms = val;
    }
    return sms;
}

// Queries of different slots, each with its own indexer keys: blockIdx.y is the query, and its CTAs run exactly the
// single-query call of block_scores_multi_kernel (qsa_block_scores_slots).
struct ScoreSlotKeys {
    const float* pooled[MQ];
    const float* dead[MQ];
};


// QSAROWS (docs/QSAROWS.md, STRATA_QSA_ROWS=1): block_scores_multi_kernel's work for NQ <= 4 queries with less issue
// pressure per (block, query).  nsys of a 131k decode window (RTX 2080 Ti + RTX 3060): the multi kernel costs ~20 us more a
// call for every row of the window on both cards - per (block, query) it reads the four query slices from shared memory
// (4 x LDS.128) and reduces each head's lane products with its own five shuffles (20 a block and query), and those two
// pipes bound it, not the key reads (the keys are read once for all the queries, as there).  Here (1) the lane's slices
// of the NQ queries (4 heads x 4 floats each) live in registers for the whole kernel, (2) the four heads' lane products
// are reduce-scattered with warp_sum's pairing (xor 16, 8, then 4, 2, 1: six shuffles for the four heads) and gathered
// to lane 0 in head order (three more).  Every sum adds the same two operands as block_scores_kernel's warp_sum at the
// same level (float add commutes), the dot expression is the same text in the same file, the relu-and-add runs over the
// heads in the same order: the same score bits.  The tail block and the +1e9 are as in the multi kernel.




// QSAROWS SMEM extension for NQ = 5..8 (0-ULP bitwise identical to block_scores_rows_body and block_scores_kernel):
// keeps Q in SMEM (NQ * 4 * 32 * 16 B <= 16 KiB, zero register spills) while retaining the 6-shuffle reduce-scatter +
// 3-shuffle gather (9 shuffles vs 20 in block_scores_multi_kernel).


// Slot-grouped block scores: blockIdx.y selects one slot group g, reading that slot's pooled/dead
// keys once across all ntok[g] contiguous draft rows with the exact QSAROWS reduce-scatter arithmetic (bitwise).


// Slot-grouped fallback for groups with 5..MQ rows or STRATA_QSA_ROWS=0: same bitwise block_scores_multi_body.


// Optional gfx1100 port of PR1825 (14bf3215): same FP32 expression and reduction tree.
// Decode and the original top-k stay unchanged. No additional persistent weight/state allocation.
constexpr int TS_Q = 64;     // queries per CTA (8 per wave, four lanes per query)
constexpr int TS_KB = 32;    // key blocks per shared-memory tile
constexpr int TS_BR = 512;   // key blocks per CTA





// The exact scorer runs on gfx1100 (the PR's own card) when STRATA_SCORES_THREAD=1, and on gfx12 (RDNA4) unless STRATA_SCORES_THREAD=0:
// there it is bitwise equal to the warp scorer on an R9700 (qsa_scores_gfx1100_parity --full, 35 cases; exact_pp residual dumps at 70K and
// 131K tokens) and 3.6-4.4x faster in the scorer stage, +8% (131K) to +15% (230K) on a prompt read.  Other wave32 parts have no measurement.
// Returns 0 (not offered), 1 (gfx1100: only on request), 2 (gfx12: the default).
int scores_thread_arch() {
    int device = -1;
    if (strata::rt::get_device(&device) != strata::rt::Ok) { strata::rt::last_error(); return 0; }
    static thread_local int cached_device = -1;
    static thread_local int arch = 0;
    if (device != cached_device) {
        strata::rt::DeviceProps properties{};
        arch = 0;
        if (strata::rt::get_device_properties(&properties, device) == strata::rt::Ok)
            arch = gfx_arch_is_gfx12(properties.gcnArchName) ? 2 : gfx_arch_is_discrete_rdna3(properties.gcnArchName) ? 1 : 0;
        cached_device = device;
        strata::rt::last_error();
    }
    return arch;
}

// STRATA_HALO_Q4=1 (the Strix Halo switch, OFF by default; STRATA_HALO_Q4_EXACT=1 its exact form): 0 off, 1 exact, 2 fast
// for the current device.  Only a real Strix Halo answers non-zero: gcnArchName gfx1151, 40 compute units and
// hipDeviceAttributeIntegrated == 1 (a gfx1100 / gfx1201 / 32-CU part keeps every default here).  The same rule as
// q4lite/q4_halo.hpp, kept local so the shared kernels need no q4lite header.
int qsa_halo_mode() {
    static const int env = [] {
        const char* e = std::getenv("STRATA_HALO_Q4");
        if (!strata::core::halo_env_truthy(e)) return 0;
        const char* x = std::getenv("STRATA_HALO_Q4_EXACT");
        return strata::core::halo_env_truthy(x) ? 1 : 2;
    }();
    if (env == 0) return 0;
    static int ok[64] = {};   // per device: 0 unknown, 1 Strix Halo, 2 not
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok || dev < 0 || dev >= 64) { strata::rt::last_error(); return 0; }
    if (ok[dev] == 0) {
        strata::rt::DeviceProps p{};
        int integ = 0;
        const bool got = strata::rt::get_device_properties(&p, dev) == strata::rt::Ok && strata::rt::device_get_attribute(&integ, strata::rt::DeviceAttr::Integrated, dev) == strata::rt::Ok;
        strata::rt::last_error();
        ok[dev] = got && gfx_arch_is_gfx1151(p.gcnArchName) && (p.multiProcessorCount == 20 || p.multiProcessorCount == 40) && integ == 1 ? 1 : 2;
    }
    return ok[dev] == 1 ? env : 0;
}
// STRATA_HALO_Q4: the prompt's exact scorer (block_scores_thread_kernel, the warp kernel's bits) from this many live blocks
// up on the Strix Halo (default 1024 blocks = 4K tokens; STRATA_HALO_Q4_SCORES_MIN overrides).  The gfx12 default above
// starts at 16385.
int64_t qsa_halo_scores_min() {
    static const int64_t v = [] {
        const char* e = std::getenv("STRATA_HALO_Q4_SCORES_MIN");
        return e != nullptr && e[0] != '\0' ? (int64_t) std::atoll(e) : (int64_t) 1024;
    }();
    return v;
}



bool scores_multi_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_SCORES_MULTI"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
}
// STRATA_QSA_EARLY_EXIT=0 keeps the old staging (every CTA loads the queries first); the scores are the same bits
bool scores_early_exit() {
    static const bool on = [] { const char* v = std::getenv("STRATA_QSA_EARLY_EXIT"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
}

#define STRATA_SELECT_LONG_BUILT 0

}  // namespace

bool qsa_block_scores_slots(const float* const* pooled, const float* const* dead, const float* q_idx,
                            const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                            void* stream) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) {
        std::fprintf(stderr, "qsa_block_scores_slots: unsupported indexer geometry\n");
        std::exit(1);
    }
    if (nq > MQ || !scores_multi_on()) return false;   // the single-query call would not run the multi kernel
    ScoreSlotKeys keys{};
    for (int64_t z = 0; z < nq; ++z) {
        keys.pooled[z] = pooled[z];
        keys.dead[z] = dead[z];
    }
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_slots_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(256, (unsigned) nq))), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), keys, q_idx, steps, max_blocks, scores, scores_early_exit());
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) { std::fprintf(stderr, "qsa_block_scores_slots: %s\n", strata::rt::error_string(e)); std::exit(1); }
    return true;
}

bool qsa_block_scores_slot_groups(const ::strata::scheduler::SelectorOp& dispatch_policy, const QsaScoreGroups& groups, const float* q_idx, const int32_t* steps,
                                  int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (groups.ng <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) {
        std::fprintf(stderr, "qsa_block_scores_slot_groups: unsupported indexer geometry\n");
        std::exit(1);
    }
    if (groups.ng > kScoreMaxGroups || !dispatch_policy.multi) return false;
    int max_ntok = 0;
    for (int g = 0; g < groups.ng; ++g) {
        if (groups.ntok[g] < 1 || groups.ntok[g] > MQ || !groups.pooled[g] || !groups.dead[g]) return false;
        if (groups.ntok[g] > max_ntok) max_ntok = groups.ntok[g];
    }
    const bool rows_env=dispatch_policy.rows;
    const unsigned bx = (unsigned) std::min<int64_t>(256, std::max<int64_t>(1, (max_blocks + SCORE_WARPS - 1) / SCORE_WARPS));
    const strata::rt::Dim3 grid(bx, (unsigned) groups.ng);
    const strata::rt::Stream st = (strata::rt::Stream) stream;
    if (rows_env && max_ntok <= 4) {
        if (max_ntok == 1)
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_slot_groups_rows_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), groups, q_idx, steps, max_blocks, scores);
        else if (max_ntok == 2)
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_slot_groups_rows_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), groups, q_idx, steps, max_blocks, scores);
        else if (max_ntok == 3)
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_slot_groups_rows_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), groups, q_idx, steps, max_blocks, scores);
        else
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_slot_groups_rows_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), groups, q_idx, steps, max_blocks, scores);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_slot_groups_multi_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), groups, q_idx, steps, max_blocks,
                                                                                 scores, dispatch_policy.early_exit);
    }
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) { std::fprintf(stderr, "qsa_block_scores_slot_groups: %s\n", strata::rt::error_string(e)); std::exit(1); }
    return true;
}

// block_scores_multi_kernel with the warp sums as one recursive-halving reduction.  A (query, head) dot is a lane's
// 4-term product summed over the 32 lanes by an xor butterfly (offsets 16, 8, 4, 2, 1): 5 shuffles per value, 20 per
// (block, query) - on Turing the decode scorer's time grew with the window's queries (420K cells: 117 / 265 / 509 us
// for 1 / 3 / 6 queries), the shuffles, not the keys.  Here the V = 4 x queries values (padded to a power of 2) are
// reduced together: at offset o each lane keeps half of its values and adds its partner's copy of them - the pair
// (lane l, lane l ^ o) the butterfly adds for that value at that offset, so every value's additions are the
// butterfly's, operand for operand (float addition commutes): the same bits, with V - 1 shuffles plus the plain
// butterfly's remaining stages instead of 5 V.  Lane l ends with value (l >> (5 - log2 V)); the query's 4 heads are
// then gathered by its head-0 lane and summed in block_scores_multi_kernel's order.  STRATA_SCORES_HALVE=0: the old kernel.


// #1825: the prompt path's thread-per-head scorer (bitwise the warp kernel's scores).  Default: Turing with
// STRATA_SM75_PERF=1 (the P100 gain measured here is +1..3% at 30-60K tokens, under the 3% bar for a new default);
// STRATA_SCORES_THREAD=1 turns it on, =0 off, on any CUDA card
// Cache device properties only. Different owners on one thread can use
// different policies, even when the current CUDA ordinal has not changed.
struct SelectorDevice {
    int raw_cc=0;
    int effective_cc=0;
};
static SelectorDevice selector_device() {
    int dev=-1;
    if (strata::rt::get_device(&dev)!=strata::rt::Ok || dev<0) { strata::rt::last_error(); return {}; }
    static thread_local int cached=-1;
    static thread_local SelectorDevice facts{};
    if (cached!=dev) {
        strata::rt::DeviceProps prop{};
        if (strata::rt::get_device_properties(&prop,dev)!=strata::rt::Ok) { strata::rt::last_error(); return {}; }
        facts={10*prop.major+prop.minor,strata::cc_of(prop.major,prop.minor)};
        cached=dev;
    }
    return facts;
}

bool scores_thread_on(const ::strata::scheduler::SelectorOp& op) {
    return op.thread>=0 ? op.thread!=0 : op.score_defaults(selector_device().effective_cc);
}

bool scores_halve_on(const ::strata::scheduler::SelectorOp& op) {
    return op.halve>=0 ? op.halve!=0 : op.score_defaults(selector_device().effective_cc);
}

void qsa_block_scores(const ::strata::scheduler::SelectorOp& dispatch_policy, const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535) {
        std::fprintf(stderr, "qsa_block_scores: unsupported indexer geometry\n");
        std::exit(1);
    }
    // a block past a query's n_bid returns at once: the grid need only reach the batch's largest n_bid (C-1)
    if (dispatch_policy.multi && nq <= MQ && active_blocks <= 0) {   // no active count: decode (captured or not) and prefill's pooled16
        // QSAROWS: STRATA_QSA_ROWS=1 (exactly) takes block_scores_rows_kernel (NQ<=4, or NQ<=8 under nv8211 SMEM path) - the same bits
        const bool rows_env=dispatch_policy.rows;
        if (rows_env && qsa_block_scores_rows(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream)) return;
        if (scores_halve_on(dispatch_policy)) {   // Turing: block_scores_halve_kernel, the same bits
            const strata::rt::Stream st = (strata::rt::Stream) stream;
            if (nq <= 1)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_halve_kernel"), ::strata::rt::to_dim3((256)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), pooled, dead, q_idx, steps, (int) nq, max_blocks, scores);
            else if (nq <= 2)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_halve_kernel"), ::strata::rt::to_dim3((256)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), pooled, dead, q_idx, steps, (int) nq, max_blocks, scores);
            else if (nq <= 4)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_halve_kernel"), ::strata::rt::to_dim3((256)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), pooled, dead, q_idx, steps, (int) nq, max_blocks, scores);
            else {   // 5-8 queries: two calls of up to 4 (the register form; each query's scores are its own)
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_halve_kernel"), ::strata::rt::to_dim3((256)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), pooled, dead, q_idx, steps, 4, max_blocks, scores);
                const int rest = (int) nq - 4;
                const float* q2 = q_idx + 4 * IDX_HEADS * IDX_DIM;
                const int32_t* st2 = steps + 4 * kStepCount;
                float* sc2 = scores + 4 * max_blocks;
                if (rest <= 1)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_halve_kernel"), ::strata::rt::to_dim3((256)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), pooled, dead, q2, st2, rest, max_blocks, sc2);
                else if (rest <= 2)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_halve_kernel"), ::strata::rt::to_dim3((256)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), pooled, dead, q2, st2, rest, max_blocks, sc2);
                else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_halve_kernel"), ::strata::rt::to_dim3((256)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), pooled, dead, q2, st2, rest, max_blocks, sc2);
            }
            const strata::rt::Error e = strata::rt::last_error();
            if (e != strata::rt::Ok) { std::fprintf(stderr, "qsa_block_scores halve: %s\n", strata::rt::error_string(e)); std::exit(1); }
            return;
        }
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_block_scores_multi_kernel_v0), ::strata::rt::to_dim3((256)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), pooled, dead, q_idx, steps, (int) nq,
                                                                                     max_blocks, scores, dispatch_policy.early_exit);
        const strata::rt::Error e = strata::rt::last_error();
        if (e != strata::rt::Ok) { std::fprintf(stderr, "qsa_block_scores multi: %s\n", strata::rt::error_string(e)); std::exit(1); }
        return;
    }
    if (dispatch_policy.multi && nq > MQ && nq <= 64 && active_blocks <= 0) {
        const int sms = qsa_wide_sm_count();
        const bool ee = dispatch_policy.early_exit;
        if (nq <= 32) {
            const int64_t target = std::max<int64_t>(64, std::min<int64_t>(512, (int64_t) sms * 2));
            const unsigned gx = (unsigned) std::max<int64_t>(1, std::min<int64_t>(target, (max_blocks + 15) / 16));
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_wide_l8_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(gx, 1u))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), pooled, dead, q_idx, steps, (int) nq, max_blocks, scores, ee);
        } else {
            const int64_t target = std::max<int64_t>(64, std::min<int64_t>(512, (int64_t) sms));
            const unsigned gx = (unsigned) std::max<int64_t>(1, std::min<int64_t>(target, (max_blocks + 31) / 32));
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_wide_l8_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(gx, 1u))), ::strata::rt::to_dim3((512)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), pooled, dead, q_idx, steps, (int) nq, max_blocks, scores, ee);
        }
        const strata::rt::Error e = strata::rt::last_error();
        if (e != strata::rt::Ok) { std::fprintf(stderr, "qsa_block_scores wide_l8: %s\n", strata::rt::error_string(e)); std::exit(1); }
        return;
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    // STRATA_SCORES_THREAD: 1 = on (gfx1100, gfx12), 0 = off, unset = on for gfx12 only (gfx1100: off, nothing measured here)
    const int thread_env=dispatch_policy.thread;
    // The bound is the ACTUAL live extent. A reserved 256K context never enables this by itself.
    // STRATA_HALO_Q4 (exact and fast form): the same kernel on the Strix Halo (gfx1151) from qsa_halo_scores_min() blocks;
    // with the switch off (or another card) halo is false and the condition is the old one.
    const bool halo = thread_env != 0 && qsa_halo_mode() != 0;
    if (thread_env != 0 && active_blocks >= (halo ? qsa_halo_scores_min() : 16385) && active_blocks <= max_blocks && nq >= 64 &&
        (halo || scores_thread_arch() == 2 || (thread_env == 1 && scores_thread_arch() == 1))) {
        static thread_local bool logged = false;
        if (!logged && (thread_env == -1 || dispatch_policy.log_thread)) {
            std::fprintf(stderr, "qsa exact thread: the prompt's block scorer runs as the four-lanes-per-query kernel (nq=%lld active_blocks=%lld "
                                 "capacity=%lld; the same scores bit for bit; STRATA_SCORES_THREAD=0 turns it off)\n",
                         (long long)nq, (long long)active_blocks, (long long)max_blocks);
            logged = true;
        }
        const strata::rt::Dim3 tgrid((unsigned)((reach + TS_BR - 1) / TS_BR), (unsigned)((nq + TS_Q - 1) / TS_Q));
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_thread_kernel"), ::strata::rt::to_dim3((tgrid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream)stream), pooled, q_idx, steps, nq,
                                                                         max_blocks, reach, scores);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_tail_kernel"), ::strata::rt::to_dim3(((unsigned)nq)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream)stream), dead, q_idx, steps,
                                                                            max_blocks, scores);
        const strata::rt::Error error = strata::rt::last_error();
        if (error != strata::rt::Ok) {
            std::fprintf(stderr, "qsa exact thread: %s\n", strata::rt::error_string(error));
            std::exit(1);
        }
        return;
    }
    const strata::rt::Dim3 grid((unsigned) ((reach + SCORE_WARPS - 1) / SCORE_WARPS), (unsigned) nq);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_block_scores_kernel_v0), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), pooled, dead, q_idx, steps, max_blocks,
                                                                              scores);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) { std::fprintf(stderr, "qsa_block_scores: %s\n", strata::rt::error_string(e)); std::exit(1); }
}

bool qsa_block_scores_rows(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return true;
    const int max_rows = false ? 8 : 4;
    if (nq > max_rows || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return false;
    strata::rt::Stream st = (strata::rt::Stream) stream;
    const int n = (int) nq;
    if (n == 1)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_rows_kernel"), ::strata::rt::to_dim3((256)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 2)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_rows_kernel"), ::strata::rt::to_dim3((256)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 3)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_rows_kernel"), ::strata::rt::to_dim3((256)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 4)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_rows_kernel"), ::strata::rt::to_dim3((256)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 5)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_rows_smem_kernel"), ::strata::rt::to_dim3((256)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 6)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_rows_smem_kernel"), ::strata::rt::to_dim3((256)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 7)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_rows_smem_kernel"), ::strata::rt::to_dim3((256)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), pooled, dead, q_idx, steps, n, max_blocks, scores);
    else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_rows_smem_kernel"), ::strata::rt::to_dim3((256)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)(st), pooled, dead, q_idx, steps, n, max_blocks, scores);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) { std::fprintf(stderr, "qsa_block_scores rows: %s\n", strata::rt::error_string(e)); std::exit(1); }
    return true;
}

void qsa_block_scores_rows(const QsaScoreRows& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > MQ || rows.n != nq) {
        std::fprintf(stderr, "qsa_block_scores_rows: unsupported geometry\n");
        std::exit(1);
    }
    static const bool early = [] { const char* v = std::getenv("STRATA_QSA_EARLY_EXIT"); return v == nullptr || std::atoi(v) != 0; }();
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_block_scores_multi_kernel_v0), ::strata::rt::to_dim3((256)), ::strata::rt::to_dim3((SCORE_WARPS * 32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), nullptr, nullptr, q_idx, steps, (int) nq,
                                                                                 max_blocks, scores, early, rows);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) { std::fprintf(stderr, "qsa_block_scores_rows: %s\n", strata::rt::error_string(e)); std::exit(1); }
}

bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * TC_QT) return false;
    // AMD: the gfx12 (RDNA4) WMMA scorer, opt-in (STRATA_SELECT_WMMA=1): it selects slightly differently from the warp
    // kernel (254/256 queries the same), so the default keeps the warp kernel; every other target keeps it too (false)
    static const bool wmma_env = [] {
        const char* v = std::getenv("STRATA_SELECT_WMMA");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    // STRATA_HALO_Q4 fast form + STRATA_HALO_Q4_SELECT_WMMA=1 (opt-in; STRATA_SELECT_WMMA unset): the same WMMA scorer on the
    // Strix Halo (not bitwise: a few cells flip at the cut-off).  Off by default: the Halo switch keeps the exact scorer.
    static const bool halo_wmma_sub = [] {
        const char* s = std::getenv("STRATA_HALO_Q4_SELECT_WMMA");
        return std::getenv("STRATA_SELECT_WMMA") == nullptr && s != nullptr && s[0] == '1';
    }();
    const int r9700_sel = (std::getenv("STRATA_SELECT_WMMA") == nullptr && std::getenv("STRATA_SELECT_SIMT") == nullptr && strata::core::r9700_pf_fast())
                              ? strata::core::r9700_pf_sub_int("STRATA_R9700_Q4_PF_SELECT", 2)
                              : ((std::getenv("STRATA_SELECT_WMMA") == nullptr && std::getenv("STRATA_SELECT_SIMT") == nullptr && strata::core::r9700_pf_exact())
                                 ? strata::core::r9700_pf_sub_int("STRATA_R9700_Q4_PF_SELECT", 0) : 0);
    const bool wmma_on = wmma_env || (halo_wmma_sub && qsa_halo_mode() == 2) || (r9700_sel == 2);
    // any HIP card: the FP32 tiled scorer, opt-in as on CUDA (STRATA_SELECT_SIMT=1; another summation order than the
    // warp kernel, so the default keeps the warp kernel).  RX 6900 XT, 256 queries at 128K: 2.71 -> 0.587 ms
    // STRATA_SELECT_SIMT=2 (#2071): block_scores_simt2_kernel, 32 x 128 tiles with the next K chunk in registers (the same
    // bits as =1), as on CUDA.  RX 6900 XT, 2x, 32K / 128K prompt: +1% over =1 (E457)
    // unset: -1.  The community switch (strata/core/amd_community.hpp, STRATA_AMD_COMMUNITY_TUNING, on by default) makes mode 2
    // the default on gfx103x only (RX 6000, where #3073's contributor measured it: 119K prompt -6.5%); any value of the variable wins.
    static const int simt_env = [] {
        const char* v = std::getenv("STRATA_SELECT_SIMT");
        return v == nullptr ? -1 : v[0] == '1' ? 1 : v[0] == '2' ? 2 : 0;
    }();
    static const bool community_on = strata::amd_community::tuning_on();
    const int simt_v = simt_env >= 0 ? simt_env : (r9700_sel == 1 ? 2 : (community_on && sel_gfx103_device() ? 2 : 0));
    // STRATA_SELECT_ALT_MIN_TOKENS=N: the simt / WMMA scorer acts only for a read whose reach is at least N tokens (blocks of R = 4);
    // a shorter one keeps the warp kernel.  On the R9700 (p620) neither scorer gains below ~24K tokens and simt2's values move more
    // there, so the gfx12 default sets it (arch_defaults.cpp); the community simt2 default of gfx103x starts at 28,672 tokens, just under the
    // 31K its contributor measured.  Unset: no limit for a scorer the user asked for.
    static const int64_t alt_min_env = [] {
        const char* v = std::getenv("STRATA_SELECT_ALT_MIN_TOKENS");
        return v != nullptr && v[0] != 0 ? (int64_t) std::atoll(v) : (int64_t) -1;
    }();
    if (simt_v != 0 || wmma_on) {
        const int64_t reach_all = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        const int64_t min_tok = alt_min_env >= 0 ? alt_min_env : (r9700_sel > 0 ? (int64_t) 16384 : (simt_env < 0 && simt_v == 2 ? (int64_t) 28672 : (int64_t) 0));
        if (reach_all * R < min_tok) return false;
    }
    if (simt_v != 0 && !(wmma_on && sel_gfx12_device())) {
        const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        const bool rdna2 = sel_gfx103_device();
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "qsa select: FP32 tiled scorer (STRATA_SELECT_SIMT=%d), tiles %s\n", simt_v,
                         simt_v == 2 ? "simt2 32x128 (#2071)" : rdna2 ? "32/128/16/8 (gfx103x)" : "32/64/32/4");
        if (simt_v == 2) {
            const strata::rt::Dim3 grid((unsigned) ((reach + 127) / 128), (unsigned) ((nq + 31) / 32));
            if (grid.y > 65535) return false;
            strata::dispatch::Stats::get().note("qsa_pf_simt2");
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_simt2_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), pooled, q_idx, steps, nq,
                                                                                       max_blocks, reach, scores);
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_tail_kernel"), ::strata::rt::to_dim3(((unsigned) nq)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), dead, q_idx, steps, max_blocks,
                                                                                    scores);
            const strata::rt::Error e = strata::rt::last_error();
            if (e != strata::rt::Ok) { std::fprintf(stderr, "qsa_block_scores (simt2): %s\n", strata::rt::error_string(e)); std::exit(1); }
            return true;
        }
        strata::dispatch::Stats::get().note("qsa_pf_simt1");
        return block_scores_simt(pooled, dead, q_idx, steps, nq, max_blocks, reach, scores, (strata::rt::Stream) stream, rdna2);
    }
    if (!wmma_on || !sel_gfx12_device()) return false;
    {
        const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        strata::dispatch::Stats::get().note("qsa_pf_wmma");
        int dev = -1;
        const bool dev_ok = (strata::rt::get_device(&dev) == strata::rt::Ok && dev >= 0 && dev < 64);
        if (!dev_ok) (void) strata::rt::last_error();
        const bool r97_on = dev_ok && strata::core::r9700_pf_active(dev);
        static const int sel_f16_env = [] {
            const char* e = std::getenv("STRATA_R9700_Q4_PF_SEL_F16");
            return (e != nullptr && e[0] != '\0') ? std::atoi(e) : -1;
        }();
        const int sel_f16 = r97_on ? (sel_f16_env >= 0 ? sel_f16_env : (strata::core::r9700_pf_fast(dev) ? 1 : 0)) : 0;
        if (sel_f16 == 1) {
            static strata::core::PerDeviceScratch<_Float16> s_pf16;
            const int64_t need = reach * IDX_DIM;
            const int64_t alloc_n = (max_blocks > reach ? max_blocks : reach) * IDX_DIM;
            const auto pf16_res = s_pf16.ensure(
                dev, need, alloc_n,
                [&] { (void) strata::rt::stream_sync((strata::rt::Stream) stream); },
                [](_Float16* p) { (void) strata::rt::free(p); },
                [](_Float16** p, int64_t elems) {
                    if (strata::rt::malloc((void**) p, (size_t) elems * sizeof(_Float16)) == strata::rt::Ok) return true;
                    (void) strata::rt::last_error();
                    return false;
                });
            if (pf16_res.ptr != nullptr) {
                const int64_t nv8 = need / 8;
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("pooled_to_f16_r9700_kernel"), ::strata::rt::to_dim3(((unsigned) ((nv8 + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), pooled, pf16_res.ptr, nv8);
                const int64_t per = (int64_t) 8 * WITER_R97 * 16;
                const strata::rt::Dim3 grid((unsigned) ((nq + WQT_R97 - 1) / WQT_R97), (unsigned) ((reach + per - 1) / per));
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_wmma_f16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), pf16_res.ptr, q_idx, steps, nq, max_blocks, reach, scores);
            } else {
                const int64_t per = (int64_t) 4 * WITER_R97 * 16;
                const strata::rt::Dim3 grid((unsigned) ((nq + WQT - 1) / WQT), (unsigned) ((reach + per - 1) / per));
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_wmma_f16_2s_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), pooled, q_idx, steps, nq, max_blocks, reach, scores);
            }
        } else if (sel_f16 == 2) {
            const int64_t per = (int64_t) 4 * WITER_R97 * 16;
            const strata::rt::Dim3 grid((unsigned) ((nq + WQT - 1) / WQT), (unsigned) ((reach + per - 1) / per));
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_wmma_f16_2s_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), pooled, q_idx, steps, nq, max_blocks, reach, scores);
        } else {
            const int64_t per = (int64_t) 4 * WITER * 16;
            const strata::rt::Dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + WQT - 1) / WQT));
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_wmma_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), pooled, q_idx, steps, nq, max_blocks, reach, scores);
        }
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_tail_kernel"), ::strata::rt::to_dim3(((unsigned) nq)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), dead, q_idx, steps, max_blocks, scores);
        const strata::rt::Error e = strata::rt::last_error();
        if (e != strata::rt::Ok) { std::fprintf(stderr, "qsa_block_scores_tc: %s\n", strata::rt::error_string(e)); std::exit(1); }
        return true;
    }
}

void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        std::exit(1);
    }
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_block_topk_kernel_v0), ::strata::rt::to_dim3(((unsigned) nq)), ::strata::rt::to_dim3((TOPK_T)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), scores, steps, max_blocks, cap, ids);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) { std::fprintf(stderr, "qsa_block_topk: %s\n", strata::rt::error_string(e)); std::exit(1); }
}


bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream) {
    (void) scores; (void) steps; (void) nq; (void) max_blocks; (void) cap; (void) s; (void) ids; (void) stream;
    return false;
}




void qsa_block_topk(const ::strata::scheduler::SelectorOp& dispatch_policy, const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    // keys in registers when every query's blocks fit (contexts up to ~135K cells), else (CUDA) the same threads
    // reading them from memory; the same ids. STRATA_TOPK_OLD=1: the original kernel
    const bool old=dispatch_policy.old;
    if (nq <= 0) return;
    // 寄存器/流式变体按 1024 线程几何设计，仅在 wave64 目标上满足寄存器/块资源约束；
    // 32-lane 目标（warp=32）改用逐位一致的 radix ref 变体（256 线程），避免启动 701。
    static const bool ref_only = [] {
        int dev = 0;
        if (::strata::rt::get_device(&dev) != ::strata::rt::Ok) return false;
        ::strata::rt::DeviceProps p{};
        if (::strata::rt::get_device_properties(&p, dev) != ::strata::rt::Ok) return false;
        return p.warp_size > 0 && p.warp_size < 64;
    }();
    if (ref_only) {
        qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    // the blocks a query can have: the call's active count when the caller knows it (the prompt path), else the capacity.
    // Decode (no count) keeps the capacity rule and the original register width: nothing changes there.
    const bool counted = active_blocks > 0;
    const int64_t reach = counted && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t fit = (int64_t) TK_T * (counted ? TK_PER_MAX : TK_PER);
    // gfx1201: below ~28K cells (7,168 blocks) the 1,024-thread kernel's fixed cost loses to the ref.  STRATA_TOPK_REG_MIN_BLOCKS
    // moves the line (0: the register kernel always); gfx1151's table sets 4096, the crossover with the cooperative scan.
    // STRATA_HALO_Q4 (exact and fast): use 4096 on the Strix Halo when STRATA_TOPK_REG_MIN_BLOCKS is unset (identical IDs).
    const int64_t kRegMinEnv=dispatch_policy.min_blocks;
    const int64_t kRegMinBlocks = kRegMinEnv >= 0 ? kRegMinEnv : ((qsa_halo_mode() != 0 || strata::core::r9700_pf_active()) ? (int64_t) 4096 : (int64_t) 7168);
    const bool too_small = counted && reach < kRegMinBlocks;
    // campaign3: `reach > fit` no longer forces the ref radix - the wide kernel below takes it (same ids).
    if (old || too_small) {
        qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        std::exit(1);
    }
    // Turing prefill (the `counted` bound) above ~90K cells (22,528 blocks): the wide kernel, which reads the keys
    // coalesced, instead of the register kernel's uncoalesced per-thread runs (PR #743: 131K, 1.03 -> 0.75 ms); the
    // same ids.  STRATA_TOPK_STREAM=0 restores the register kernel there.
    // campaign3: on HIP too (was CUDA-only; gfx11 has no sm_90 cluster path and fell to the ref radix past the
    // register kernel's reach - the deep-decode top-k cost).  Same ids as the ref kernel.
    const bool turing_wide=dispatch_policy.stream;
    if (strata::core::r9700_pf_active() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_TOPK_V2", true) && reach >= 4096) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_topk_wide_v2_kernel"), ::strata::rt::to_dim3(((unsigned) nq)), ::strata::rt::to_dim3((W2_T)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), scores, steps, max_blocks, cap, ids);
        const strata::rt::Error e = strata::rt::last_error();
        if (e != strata::rt::Ok) { std::fprintf(stderr, "qsa_block_topk (w2 hip): %s\n", strata::rt::error_string(e)); std::exit(1); }
        return;
    }
    if (reach > fit || (turing_wide && counted && reach > 22528)) {   // past the register kernel's reach, or Turing's band
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_block_topk_wide_kernel_v0<false>), ::strata::rt::to_dim3(((unsigned) nq)), ::strata::rt::to_dim3((TK_T)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), scores, steps, max_blocks, cap, ids);
    } else
    if (reach <= (int64_t) TK_T * TK_PER)
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_block_topk_reg_kernel_v0<TK_PER>), ::strata::rt::to_dim3(((unsigned) nq)), ::strata::rt::to_dim3((TK_T)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), scores, steps, max_blocks, cap, ids);
    else
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_block_topk_reg_kernel_v0<TK_PER_MAX>), ::strata::rt::to_dim3(((unsigned) nq)), ::strata::rt::to_dim3((TK_T)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), scores, steps, max_blocks, cap, ids);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) { std::fprintf(stderr, "qsa_block_topk: %s\n", strata::rt::error_string(e)); std::exit(1); }
}




// ---- STRATA_SELECT_LONG (verify.cpp, opt-in): the decode select past ~64K cells.  On HIP these are the plain calls;
// the scratch is never asked for.
int64_t qsa_topk_multi_scratch_ints(int64_t nq) {
    (void) nq;
    return 0;
}

void qsa_block_topk_long(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks, int32_t* multi_scratch) {
    (void) multi_scratch;
    qsa_block_topk(scores, steps, nq, max_blocks, cap, s, ids, stream, active_blocks);
}

void qsa_block_scores_long(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    qsa_block_scores(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks);
}

// ==== STRATA_SELECT_TWO_PASS (the prompt path's block scores in two precisions; qsa_two_pass.hpp has the bound) ====
// qsa_block_scores_tc computes every block score in 3xTF32.  Here every block is scored once in single-pass TF32
// (S1), a per-block bound eps encloses today's 3xTF32 score S3 in [S1 - eps, S1 + eps], and only the blocks whose
// interval reaches the query's top-k cut-off are scored again, with block_scores_tc_kernel's arithmetic, bit for bit.
// qsa_block_topk then reads a row whose every block lies on the same side of the threshold as in today's row and
// whose blocks at the threshold hold today's exact scores: the same threshold, the same ties, the same cells.  The row
// itself is not today's (kept blocks hold S1), so it is for qsa_block_topk only: nothing else reads m.sel_scores.
namespace {
two_pass::RequestStatus& tp_f16_hip_status() {
    static two_pass::RequestStatus status(std::getenv("STRATA_SELECT_F16_EXACT"), "STRATA_SELECT_F16_EXACT", true);
    return status;
}
}  // namespace
int qsa_two_pass_f16_mode() {
    (void) tp_f16_hip_status().on("HIP");
    return 0;
}
bool qsa_two_pass_f16_on() {   // false; a set switch says once that it is not used here
    return tp_f16_hip_status().on("HIP");
}
bool qsa_two_pass_on() {   // false; a set switch says once that it is not used here
    static two_pass::RequestStatus status_tp(std::getenv("STRATA_SELECT_TWO_PASS"));
    two_pass::RequestStatus& status_f16 = tp_f16_hip_status();
    bool on = false;
    if (status_f16.requested()) on = status_f16.on("HIP") || on;
    if (status_tp.requested()) on = status_tp.on("HIP") || on;
    return on;
}
bool qsa_two_pass_check_on() { return false; }
int64_t qsa_two_pass_min_blocks() { return two_pass::kMinBlocksDefault; }
uint64_t qsa_two_pass_scratch_bytes(int64_t nq_cap, int64_t max_blocks) { return two_pass::layout(nq_cap, max_blocks).total; }
bool qsa_two_pass_keys(const float*, int64_t, int64_t, int64_t, void*, uint64_t, void*) { return false; }
bool qsa_block_scores_two_pass(const float*, const float*, const float*, const int32_t*, int64_t, int64_t, int64_t,
                               const QsaShapes&, float*, void*, uint64_t, void*, int64_t, const scheduler::SelectorOp&) { return false; }
bool qsa_block_topk_two_pass(const float*, const int32_t*, int64_t, int64_t, int64_t, int64_t, const QsaShapes&,
                             int32_t*, void*, uint64_t, void*) { return false; }
void qsa_two_pass_check(const float*, const int32_t*, const float*, const int32_t*, const int32_t*, int64_t, int64_t,
                        int64_t, int64_t, void*, void*) {}
bool qsa_two_pass_stats(unsigned long long*, bool, void*) { return false; }

// =================================================================================================
// PR 3.2 (STRATA_QSA_LSA_SCAN): LSA (arXiv:2610.42147) Zero-Materialization 3-Pass QSA Indexer
// =================================================================================================
namespace {

constexpr int kLsaShortlistCap = 4096;   // 4096 * 8 B = 32 KiB/query shortlist (vs 1.05 MiB/query full score row at 1M!)
constexpr int kLsaSampleCap = 10240;     // 10240 * 4 B = 40 KiB SMEM: EXACT 32-bit order keys (0 quantization widening!)
constexpr int kLsaSampleStride = 23;   // prime stride + stratified jitter prevents periodic aliasing
constexpr float kLsaSafetyDelta = 1e-4f;

inline bool lsa_env_truthy(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] && v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
}





// Pass 1: Floyd-Rivest stride-24 register/SMEM exact 32-bit histogram -> conservative threshold theta[qi] (0 HBM score writes!)


// Pass 2 (Exact / Pre-sm80 / HIP): Exact FP32 warp dot products filtering score >= theta[qi] in registers




// STRATA_R9700_Q4 (gfx1201): Fused FP16 WMMA shortlist scan (0 HBM score matrix writes! 25x less VRAM traffic at 128K!).
// Exact 32,768 B LDS -> 2 CTAs/CU, 8 B-waves x 2 Q-tiles, filters score >= theta[qi] in registers via 16-lane ballot.



// STRATA_R9700_Q4 (gfx1201): 2x-BW FP16-score QSA selection (HALVES 257.7 GB -> 128.8 GB HBM traffic at 128K!).
// All QSA scores are >= 0.0f, so IEEE-754 non-negative FP16 bits (0x0000..0x7bff) are strictly monotonic unsigned ints!




// Tail block (dead) gets 0x7c00 (+inf FP16) so it always ranks #1, matching +1e9f in FP32.


// 4-CTA/CU 256-thread FP16-score top-k: reads uint4 (8 FP16 scores/load, 2x less HBM read than FP32 topk_v2!),
// 1024-bin 10-bit histogram (4 KB LDS, zero-bin register accumulator), 1-pass 32-bin resolve, 100% exact tie-break!
struct alignas(16) H16TopkSmem {
    union {
        int hist[4][996];                    // 15,936 B (0x7c00 >> 5 = 992 < 996; total LDS = 16,128 B <= 16,384 B -> 4 CTAs/CU!)
        struct {
            uint16_t ckey[2048];             //  4,096 B (full 15-bit key)
            int32_t  cidx[2048];             //  8,192 B
            uint32_t win[640];               //  2,560 B
        } p2;
    } u;
};



// without full sort (SORT_OUT=false in fast mode; SORT_OUT=true in exact mode sorts only the <=513 winning block IDs).


// On-GPU exact fallback (0 D2H sync, 0 score matrix): only runs for queries where fail[qi] != 0


struct LsaDevBuf {
    void* ptr = nullptr;
    uint64_t bytes = 0;
};
LsaDevBuf g_lsa_buf[64];

void* lsa_get_scratch(int dev, uint64_t need) {
    if (dev < 0 || dev >= 64) return nullptr;
    if (g_lsa_buf[dev].bytes >= need && g_lsa_buf[dev].ptr) return g_lsa_buf[dev].ptr;
    if (g_lsa_buf[dev].ptr) {
        strata::rt::free(g_lsa_buf[dev].ptr);
        g_lsa_buf[dev].ptr = nullptr;
        g_lsa_buf[dev].bytes = 0;
    }
    if (strata::rt::malloc(&g_lsa_buf[dev].ptr, (size_t) need) != strata::rt::Ok) {
        strata::rt::last_error();
        g_lsa_buf[dev].ptr = nullptr;
        return nullptr;
    }
    g_lsa_buf[dev].bytes = need;
    return g_lsa_buf[dev].ptr;
}

}  // namespace

bool qsa_lsa_scan_enabled() {
    const char* v = std::getenv("STRATA_QSA_LSA_SCAN");
    if (v && v[0]) return lsa_env_truthy("STRATA_QSA_LSA_SCAN");
    if (strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_LSA", true)) return true;
    return lsa_env_truthy("STRATA_Q4_ARCH") || lsa_env_truthy("STRATA_Q4_ARCH_EXACT");
}

bool qsa_lsa_exact_mode() {
    return lsa_env_truthy("STRATA_EXACT") || lsa_env_truthy("STRATA_Q4_ARCH_EXACT") ||
           lsa_env_truthy("STRATA_QSA_LSA_SCAN_EXACT");
}

int64_t qsa_lsa_min_blocks() {
    const char* v = std::getenv("STRATA_QSA_LSA_MIN_TOK");
    const int64_t dflt_tok = (strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_LSA", true)) ? 2048 : 65536;
    int64_t min_tok = (v && v[0]) ? (int64_t) std::atoll(v) : dflt_tok;
    if (min_tok < 2048) min_tok = 2048;
    return (min_tok + R - 1) / R;
}

int64_t qsa_lsa_bucket_blocks(int64_t n_kv, int64_t max_blocks) {
    if (max_blocks <= 0) return 1;
    int64_t need = (n_kv >> 2) + 1;
    if (need < 1) need = 1;
    if (need >= max_blocks) return max_blocks;
    if (need <= 256) return max_blocks < 256 ? max_blocks : 256;
    int64_t p = 256;
    while ((p << 1) <= need) p <<= 1;
    const int64_t step = p >> 3;   // 0.125 * 2^e -> 1.000, 1.125, 1.250, ..., 2.000 * 2^e
    int64_t bucket = ((need + step - 1) / step) * step;
    if (bucket > max_blocks) bucket = max_blocks;
    return bucket;
}

uint64_t qsa_lsa_scratch_bytes(int64_t nq) {
    if (nq <= 0) return 0;
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    return al16((uint64_t) nq * kLsaShortlistCap * sizeof(uint64_t)) +
           al16((uint64_t) nq * sizeof(float)) +
           al16((uint64_t) nq * sizeof(int32_t)) +
           al16((uint64_t) nq * sizeof(int32_t));
}

bool qsa_block_select_lsa(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                          int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids,
                          void* stream, int64_t active_blocks, void* scratch, uint64_t scratch_bytes,
                          int64_t pooled_prep_blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        cap < qsa_selection_width(kTopkMaxCells, s) || !pooled || !dead || !q_idx || !steps || !ids) {
        return false;
    }
    const int64_t reach = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    // STRATA_R9700_Q4 (gfx1201): 2x-BW FP16-score WMMA + 4-CTA/CU FP16 top-k (halves 257 GB -> 128 GB at 128K!).
    // Reuses caller's sel_scores buffer as uint16_t[nq, max_blocks] (half its FP32 size -> 0 extra VRAM!).
    if (!qsa_lsa_exact_mode() && sel_gfx12_device() && strata::core::r9700_pf_fast() &&
        strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_SEL_H16", true) &&
        scratch != nullptr && scratch_bytes >= (uint64_t) nq * (uint64_t) ((reach + 7) & ~7) * sizeof(uint16_t)) {
        const int64_t sc_ld = (reach + 7) & ~7;
        int h16_dev = -1;
        if (strata::rt::get_device(&h16_dev) != strata::rt::Ok) { (void) strata::rt::last_error(); h16_dev = -1; }
        static strata::core::PerDeviceScratch<_Float16> s_h16_pf;
        const int64_t conv_blocks = pooled_prep_blocks > reach ? pooled_prep_blocks : reach;
        const int64_t need_f16 = conv_blocks * IDX_DIM;
        const int64_t alloc_f16 = (max_blocks > conv_blocks ? max_blocks : conv_blocks) * IDX_DIM;
        strata::rt::Stream st = (strata::rt::Stream) stream;
        const auto h16_res = s_h16_pf.ensure(
            h16_dev, need_f16, alloc_f16,
            [&] { (void) strata::rt::stream_sync(st); },
            [](_Float16* p) { (void) strata::rt::free(p); },
            [](_Float16** p, int64_t elems) {
                if (strata::rt::malloc((void**) p, (size_t) elems * sizeof(_Float16)) == strata::rt::Ok) return true;
                (void) strata::rt::last_error();
                return false;
            });
        if (h16_res.ptr != nullptr) {
            if (pooled_prep_blocks >= 0 || h16_res.allocated) {
                const int64_t nv8 = need_f16 / 8;
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("pooled_to_f16_r9700_kernel"), ::strata::rt::to_dim3(((unsigned) ((nv8 + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), pooled, h16_res.ptr, nv8);
            }
            const int64_t per = (int64_t) 8 * WITER_R97 * 16;
            const strata::rt::Dim3 grid((unsigned) ((nq + WQT_R97 - 1) / WQT_R97), (unsigned) ((reach + per - 1) / per));
            uint16_t* h16_sc = reinterpret_cast<uint16_t*>(scratch);
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_scores_wmma_h16_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), h16_res.ptr, q_idx, steps, nq, sc_ld, reach, h16_sc);
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("block_topk_wide_h16_r9700_kernel"), ::strata::rt::to_dim3(((unsigned) nq)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), h16_sc, steps, sc_ld, cap, ids);
            const strata::rt::Error e = strata::rt::last_error();
            if (e != strata::rt::Ok) { std::fprintf(stderr, "qsa_block_select_h16_r9700: %s\n", strata::rt::error_string(e)); std::exit(1); }
            return true;
        }
    }
    const uint64_t need = qsa_lsa_scratch_bytes(nq);
    uint8_t* base = nullptr;
    if (scratch && scratch_bytes >= need) {
        base = static_cast<uint8_t*>(scratch);
    } else {
        int dev = 0;
        if (strata::rt::get_device(&dev) != strata::rt::Ok) { strata::rt::last_error(); return false; }
        base = static_cast<uint8_t*>(lsa_get_scratch(dev, need));
        if (!base) return false;
    }
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    uint64_t* d_shortlist = reinterpret_cast<uint64_t*>(base);
    base += al16((uint64_t) nq * kLsaShortlistCap * sizeof(uint64_t));
    float* d_theta = reinterpret_cast<float*>(base);
    base += al16((uint64_t) nq * sizeof(float));
    int32_t* d_cnt = reinterpret_cast<int32_t*>(base);
    base += al16((uint64_t) nq * sizeof(int32_t));
    int32_t* d_fail = reinterpret_cast<int32_t*>(base);

    strata::rt::Stream st = (strata::rt::Stream) stream;
    const bool exact = qsa_lsa_exact_mode();
    const int target_cands = exact ? 1024 : 896;

    // Pass 1: Floyd-Rivest stride-24 register/SMEM threshold estimation (0 HBM score writes!)
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_qsa_sample_threshold"), ::strata::rt::to_dim3(((unsigned) nq)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), pooled, q_idx, steps, max_blocks, target_cands, d_theta, d_cnt, d_fail);

    // Pass 2: Tiled scan filtering score >= theta_i - 1e-4 in registers -> global shortlist
    bool use_tc = false;
    bool hip_wmma_used = false;
    if (!exact && nq >= 8 && sel_gfx12_device() && strata::core::r9700_pf_fast()) {
        int lsa_dev = -1;
        if (strata::rt::get_device(&lsa_dev) != strata::rt::Ok) { (void) strata::rt::last_error(); lsa_dev = -1; }
        static strata::core::PerDeviceScratch<_Float16> s_lsa_pf16;
        const int64_t need_f16 = reach * IDX_DIM;
        const int64_t alloc_f16 = (max_blocks > reach ? max_blocks : reach) * IDX_DIM;
        const auto lsa_res = s_lsa_pf16.ensure(
            lsa_dev, need_f16, alloc_f16,
            [&] { (void) strata::rt::stream_sync(st); },
            [](_Float16* p) { (void) strata::rt::free(p); },
            [](_Float16** p, int64_t elems) {
                if (strata::rt::malloc((void**) p, (size_t) elems * sizeof(_Float16)) == strata::rt::Ok) return true;
                (void) strata::rt::last_error();
                return false;
            });
        if (lsa_res.ptr != nullptr) {
            const int64_t nv8 = need_f16 / 8;
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("pooled_to_f16_r9700_kernel"), ::strata::rt::to_dim3(((unsigned) ((nv8 + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), pooled, lsa_res.ptr, nv8);
            const int64_t per = (int64_t) 8 * WITER_R97 * 16;
            const strata::rt::Dim3 grid((unsigned) ((nq + WQT_R97 - 1) / WQT_R97), (unsigned) ((reach + per - 1) / per));
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_qsa_wmma_shortlist_r9700"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), lsa_res.ptr, dead, q_idx, steps, nq, max_blocks, reach, d_theta, d_shortlist, d_cnt);
            hip_wmma_used = true;
        }
    }
    if (!hip_wmma_used) {
        const strata::rt::Dim3 grid((unsigned) ((reach + 255) / 256), (unsigned) nq);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_qsa_fp32_shortlist"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), pooled, dead, q_idx, steps, nq, max_blocks, reach, d_theta, d_shortlist, d_cnt);
    }

    // Pass 3: 4-pass 8-bit radix cutoff on packed (ordered_fp32(score) << 32) | (~block_id)
    if (exact || hip_wmma_used) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_qsa_radix64_expand"), ::strata::rt::to_dim3(((unsigned) nq)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), d_shortlist, d_cnt, steps, cap, ids, d_fail);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_qsa_radix64_expand"), ::strata::rt::to_dim3(((unsigned) nq)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), d_shortlist, d_cnt, steps, cap, ids, d_fail);
    }

    // Automatic on-GPU fallback for any query that overflowed/underflowed shortlist (0 D2H sync!)
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_qsa_lsa_fallback"), ::strata::rt::to_dim3(((unsigned) nq)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), pooled, dead, q_idx, steps, max_blocks, cap, d_fail, ids);

    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "qsa_block_select_lsa: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    return true;
}

// =================================================================================================
// PR 3.3 (--qsa-lsa / STRATA_QSA_WARD_LSA): Opt-in Semantic Mutual-NN Ward Clustering
// =================================================================================================
namespace {

std::atomic<int> g_ward_lsa_override{-1};   // -1 = env, 0 = off, 1 = on (--qsa-lsa)





// Parallel Mutual-Nearest-Neighbor Ward Clustering of one 512-token window (128 4-token blocks -> 64 BF16 centroids,
// max 8 blocks/centroid). Window 0 pins the first 4 sink blocks (0..3) as exact unmerged singletons.
// Grid: (n_windows), Block: 128 threads (1 thread per initial block).



// Score exact recent tail blocks (cw*128 .. n_bid) per query (<= 256 blocks -> <10 us, 1 CTA per query)


// Generic warp fallback scorer (HIP / pre-sm80 / small nq < 8): scores centroids + exact recent tail


constexpr int kWardTkT = 512;
constexpr int kWardTkWarps = kWardTkT / 32;
constexpr int kWardTkBins = 4096;
constexpr int kWardTkMaxCand = 2048;
constexpr int kWardTkMaxWin = 1024;

union WardTkSmem {
    int hist[kWardTkBins];
    struct {
        uint32_t ckey[kWardTkMaxCand];
        int32_t  cidx[kWardTkMaxCand];
    } c;
};



// 2-pass 512-thread 12-bit + SMEM candidate radix select over Ward centroids + exact tail blocks, expanding winners.
// Zero item_weights HBM buffer (reads 1-byte member_cnt directly from L2). Grid: (nq), Block: 512.


struct WardScratchDev {
    void* ptr = nullptr;
    uint64_t bytes = 0;
};
WardScratchDev g_ward_sc[64];

void* ward_get_scratch(int dev, uint64_t need) {
    if (dev < 0 || dev >= 64) return nullptr;
    if (g_ward_sc[dev].bytes >= need && g_ward_sc[dev].ptr) return g_ward_sc[dev].ptr;
    if (g_ward_sc[dev].ptr) {
        strata::rt::free(g_ward_sc[dev].ptr);
        g_ward_sc[dev].ptr = nullptr;
        g_ward_sc[dev].bytes = 0;
    }
    if (strata::rt::malloc(&g_ward_sc[dev].ptr, (size_t) need) != strata::rt::Ok) {
        strata::rt::last_error();
        g_ward_sc[dev].ptr = nullptr;
        return nullptr;
    }
    g_ward_sc[dev].bytes = need;
    return g_ward_sc[dev].ptr;
}

}  // namespace

void qsa_ward_lsa_set(bool on) { g_ward_lsa_override.store(on ? 1 : 0, std::memory_order_release); }

bool qsa_ward_lsa_enabled() {
    // Strictly opt-in ONLY (default OFF even under STRATA_Q4_ARCH=1; disabled in EXACT mode)
    if (lsa_env_truthy("STRATA_EXACT") || lsa_env_truthy("STRATA_Q4_ARCH_EXACT") ||
        lsa_env_truthy("STRATA_QSA_WARD_LSA_EXACT")) {
        return false;
    }
    const int ov = g_ward_lsa_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    return lsa_env_truthy("STRATA_QSA_WARD_LSA");
}

uint64_t qsa_ward_state_bytes(int max_ctx) {
    const int max_pages = max_ctx / R;
    const int max_wins = max_pages / kWardWinBlocks;
    if (max_wins <= 0) return 64;
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    const uint64_t n_cent = (uint64_t) max_wins * kWardCentroids;
    return al16(n_cent * IDX_DIM * sizeof(uint16_t)) +
           al16(n_cent * kWardMaxMembers * sizeof(int32_t)) +
           al16(n_cent * sizeof(uint8_t)) + 16ull;
}

bool qsa_ward_state_assign(int max_ctx, void* base, QsaWardState& out) {
    out = QsaWardState{};
    if (!base) return false;
    const int max_pages = max_ctx / R;
    const int max_wins = max_pages / kWardWinBlocks;
    out.max_wins = max_wins;
    if (max_wins <= 0) {
        out.clustered_wins = reinterpret_cast<int32_t*>(base);
        return true;
    }
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    const uint64_t n_cent = (uint64_t) max_wins * kWardCentroids;
    uint8_t* p = static_cast<uint8_t*>(base);
    out.centroids = reinterpret_cast<uint16_t*>(p); p += al16(n_cent * IDX_DIM * sizeof(uint16_t));
    out.members = reinterpret_cast<int32_t*>(p);    p += al16(n_cent * kWardMaxMembers * sizeof(int32_t));
    out.member_cnt = p;                              p += al16(n_cent * sizeof(uint8_t));
    out.clustered_wins = reinterpret_cast<int32_t*>(p);
    return true;
}

void qsa_ward_state_reset(const QsaWardState& st, void* stream) {
    if (st.clustered_wins) strata::rt::memset_async(st.clustered_wins, 0, sizeof(int32_t), (strata::rt::Stream) stream);
}

void qsa_ward_cluster_range(const float* ix_pooled, int n_blocks_completed, const QsaWardState& st, void* stream) {
    if (!ix_pooled || !st.centroids || !st.clustered_wins || st.max_wins <= 0) return;
    const int want_wins = (n_blocks_completed >= kWardWinBlocks + kWardExactTailBlocks)
                              ? ((n_blocks_completed - kWardExactTailBlocks) / kWardWinBlocks)
                              : 0;
    const int lim = want_wins < st.max_wins ? want_wins : st.max_wins;
    if (lim <= 0) return;
    // Launch across [0..lim-1]; already-clustered windows return on thread 0 in <100 ns (zero D2H sync)
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_qsa_ward_cluster_window"), ::strata::rt::to_dim3(((unsigned) lim)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), ix_pooled, 0, lim, nullptr, st);
}

void qsa_ward_cluster_dev_step(const float* ix_pooled, const int32_t* d_step, const QsaWardState& st, void* stream) {
    if (!ix_pooled || !d_step || !st.centroids || !st.clustered_wins || st.max_wins <= 0) return;
    // Check latest possible window inside graph without host sync; returns immediately if already clustered
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_qsa_ward_cluster_window"), ::strata::rt::to_dim3(((unsigned) st.max_wins)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), ix_pooled, 0, st.max_wins, d_step, st);
}

bool qsa_block_select_ward_lsa(const QsaWardState& ward, const float* ix_pooled, const float* dead,
                               const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                               int64_t cap, const QsaShapes& s, int32_t* ids, void* stream,
                               int64_t active_blocks) {
    if (nq <= 0) return true;
    if (!ward.centroids || !ward.clustered_wins || ward.max_wins <= 0 ||
        s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        cap < qsa_selection_width(kTopkMaxCells, s) || !ix_pooled || !dead || !q_idx || !steps || !ids) {
        return false;
    }
    const int64_t reach = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    if (reach < kWardWinBlocks + kWardExactTailBlocks) return false;
    // Upper bound on items per query: est_wins * 64 + exact tail (approx reach/2 + 256)
    const int64_t est_wins = (reach - kWardExactTailBlocks) / kWardWinBlocks;
    const int64_t max_cent = est_wins * kWardCentroids;
    const int64_t item_stride = max_cent + (reach - est_wins * kWardWinBlocks) + 16;
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    const uint64_t sc_bytes = al16((uint64_t) nq * (uint64_t) item_stride * sizeof(float));
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok) { strata::rt::last_error(); return false; }
    float* d_sc = static_cast<float*>(ward_get_scratch(dev, sc_bytes));
    if (!d_sc) return false;
    strata::rt::Stream st = (strata::rt::Stream) stream;

    bool use_tc = false;
    {
        const strata::rt::Dim3 gscore((unsigned) ((item_stride + 7) / 8), (unsigned) nq);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_qsa_ward_score_items"), ::strata::rt::to_dim3((gscore)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), ward, ix_pooled, dead, q_idx, steps, nq, max_blocks, item_stride, d_sc);
    }
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_qsa_ward_topk_expand"), ::strata::rt::to_dim3(((unsigned) nq)), ::strata::rt::to_dim3((kWardTkT)), (size_t)(0), (::strata::rt::Stream)(st), ward, d_sc, steps, item_stride, cap, ids);

    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "qsa_block_select_ward_lsa: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    return true;
}

// ==== STRATA_E12_DECODE v4 (0-ULP split-plane INT8/FP16 decode QSA 2-kernel pipeline) ====
bool qsa_e12_decode_prepare_scratch(int, void*, int64_t, int64_t) { return true; }
void qsa_e12_decode_release_scratch(int, void*) {}
void* qsa_e12_decode_set_capture_key(void*) { return nullptr; }

// ==== B2: STRATA_SHARED_IDX_POOL=1 (Pooled CoW Paged idx_pooled Readers & Prefill Gather, 0-ULP) ====
void qsa_idx_gather_paged(float*, const float*, const int32_t*, int64_t, const float*, void*) {}
void qsa_block_scores_paged(const ::strata::scheduler::SelectorOp& dispatch_policy, const float* pooled, const float* dead, const int32_t*, const float* q_idx,
                            const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s,
                            float* scores, void* stream, int64_t active_blocks) {
    qsa_block_scores(dispatch_policy, pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks);
}
bool qsa_block_scores_slot_groups_paged(const ::strata::scheduler::SelectorOp& dispatch_policy, const QsaScoreGroups&, const QsaScorePageTables&, const float*,
                                        const int32_t*, int64_t, const QsaShapes&, float*, void*) { return false; }
bool qsa_block_scores_slots_paged(const float* const*, const float* const*, const int32_t* const*, const float*,
                                  const int32_t*, int64_t, int64_t, const QsaShapes&, float*, void*) { return false; }
void qsa_block_scores_rows_paged(const QsaScoreRows& rows, const int32_t* const*, const float* q_idx,
                                 const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s,
                                 float* scores, void* stream) {
    qsa_block_scores_rows(rows, q_idx, steps, nq, max_blocks, s, scores, stream);
}

}  // namespace strata::kernels

// Compatibility overloads for older callers, separate from all launch decisions.
namespace strata::kernels {
void qsa_block_scores(const float* w,const float* d,const float* q,const int32_t* st,int64_t n,int64_t b,
                      const QsaShapes& s,float* out,void* stream,int64_t active) {
    qsa_block_scores(execution::PolicyBinding::get().selector,w,d,q,st,n,b,s,out,stream,active);
}
void qsa_block_topk(const float* in,const int32_t* st,int64_t n,int64_t b,int64_t cap,
                    const QsaShapes& s,int32_t* out,void* stream,int64_t active) {
    qsa_block_topk(execution::PolicyBinding::get().selector,in,st,n,b,cap,s,out,stream,active);
}
bool qsa_block_scores_slot_groups(const QsaScoreGroups& g,const float* q,const int32_t* st,int64_t b,
                                  const QsaShapes& s,float* out,void* stream) {
    return qsa_block_scores_slot_groups(execution::PolicyBinding::get().selector,g,q,st,b,s,out,stream);
}
void qsa_block_scores_paged(const float* w,const float* d,const int32_t* pages,const float* q,const int32_t* st,
                            int64_t n,int64_t b,const QsaShapes& s,float* out,void* stream,int64_t active) {
    qsa_block_scores_paged(execution::PolicyBinding::get().selector,w,d,pages,q,st,n,b,s,out,stream,active);
}
bool qsa_block_scores_slot_groups_paged(const QsaScoreGroups& g,const QsaScorePageTables& pages,const float* q,
                                        const int32_t* st,int64_t b,const QsaShapes& s,float* out,void* stream) {
    return qsa_block_scores_slot_groups_paged(execution::PolicyBinding::get().selector,g,pages,q,st,b,s,out,stream);
}
}
