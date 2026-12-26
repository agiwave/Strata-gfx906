
// ---- begin inlined engine/src/backends/cuda/native_bf16.cuh ----
#pragma once
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/memory/kv_format.hpp"
namespace strata::kv16 {
using memory::KvFormat;



// Keep v3's FP16 MMA instruction and accumulator order for both 16-bit caches.

}

// ---- end inlined engine/src/backends/cuda/native_bf16.cuh ----

#include "strata/core/dispatch_stats.hpp"
// src/kernels/cuda/qsa_decode_attn.cu - see include/strata/kernels/qsa_decode_attn.hpp.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/q4_opt.hpp"   // STRATA_ATTN_PF's gate
#include "strata/core/per_device_flag.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/attn_pre75_pipe.hpp"

#define STRATA_PDL_RESTRICT_SM90 __restrict__
#include "strata/kernels/gfx_arch.hpp"
#include "strata/program/batch_window_planner.hpp"
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int HD = 256;          // head_dim
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;   // query heads per KV head (12 for Flash-Next; 1..16, a multiple of 4)
static_assert(G % 4 == 0 && G <= 16, "qsa_decode_attn: query heads per KV head must be 4, 8, 12 or 16 (float4 probability rows, the 16-lane score reduce)");
static_assert(HD == strata::core::kCompiledGeometry.head_dim && G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv, "qsa_decode_attn is compiled for core/geometry.hpp");
constexpr int CHUNK = 64;        // cells per block
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;




// KV_MODE of the chunk kernels: 0 fp16, 1 int8, 2 q4_0, 3 int8 K with q4_0 V, and (builds with STRATA_KV_FP8 only)
// kKvModeFp8: mode 1's layout holding E4M3 bytes (--kv fp8, kv_fp8.hpp).  The format is a template argument, not a
// branch on QsaAttnPools::fp8 inside the kernel (#8089): with the branch compiled into the int8 kernels, the lane-cell
// one (attn_chunk_kernel<1, true>, and <3, true>) carried an E4M3 decode beside every key and spilled on gfx1100
// (256 VGPRs, 571 spilled, 2,044 B of scratch per lane; without the branch 107 VGPRs, no scratch).  The int8 kernels now carry no FP8 code - the int8
// arithmetic is the same expressions in the same order - and the host launches mode kKvModeFp8 for fp8 pools (with warp
// scoring: the lane-cell form of mode kKvModeFp8 spills by itself).
constexpr int kKvModeFp8 = 5;

// 8 consecutive values of one cell's key or value row for KV head `kvh`, dimensions [d0, d0+8).
// Per-format bodies; `load8` below is the KV_MODE dispatcher. value=false is the K side, true the V side.

// FP8: the bytes are E4M3 (KV_MODE kKvModeFp8), else INT8 codes

// One int8-layout code as a float (before the scale): an E4M3 byte under --kv fp8 (FP8), else an INT8 code




// One cell's G probabilities (G/4 broadcast float4 loads) into the G accumulators: every accumulator takes one fmaf,
// so the sums are the per-head loop's, bit for bit, for any G.


// the q8_v3 kernel's value loop: Flash-Next (12 heads per KV head) keeps the expressions this kernel always had (its device code is
// unchanged); any other G folds the cell with fold_cell.  A template, so the branch not taken is not instantiated (G is not 12 in a
// non-Flash-Next build, and the 12-element initialiser below would not compile).



// Exact-intent score reduce-scatter: the same butterfly pairs as twelve warp_sum calls,
// with 16 shuffle exchanges instead of 60. Used only by the opt-in gfx906 INT8
// query-swizzled specialization; softmax, value accumulation and merge are unchanged.



// The chunk kernel's body; `p` is the query's KV pools (the call's one set, or blockIdx.z's slot's set).
// (the body is a device function so the batch window's rows kernel below can run it over each query's own pools without
// the default kernel's signature, or the function-pointer types the pre-sm_75 / HIP selections build, changing)




constexpr int kLegacyAttnSlots = 8;
struct QsaAttnLegacySlots { QsaAttnPools p[kLegacyAttnSlots]; };
static_assert(sizeof(QsaAttnLegacySlots) + 256 <= 4096, "kernel parameter budget");

// Each homogeneous KV mode uses at most five pointers, including its page table.
struct QsaAttnSlotPtrs { const void* k; const void* v; const uint16_t* ks; const uint16_t* vs; const int32_t* pages; };
struct QsaAttnSlotPtrs64 { QsaAttnSlotPtrs p[kQsaAttnMaxSlots]; memory::KvFormat storage; };
static_assert(sizeof(QsaAttnSlotPtrs) == 5 * sizeof(void*), "unexpected pointer layout");
static_assert(sizeof(QsaAttnSlotPtrs64) + 256 <= 3840, "kernel parameter budget");


#define STRATA_ATTN_GRID_CONSTANT const

// The same blocks for queries of different slots: query blockIdx.z reads its own slot's pools, everything else is
// attn_chunk_kernel's batched form (qsa_decode_attn_slots).


// CUDA graph captures the compact descriptor by value, not a borrowed host pointer.



// Graph-capturable indirect slot pools: reads pools_d[blockIdx.z] from device memory (zero host pointers in graph).


// Batch windows: query blockIdx.z attends over its own slot's pools (rows.p[z]); the default kernel otherwise.



// PR #540 (sskver): the same attention with fewer shuffles and less shared-memory traffic, bit for bit the kernel
// above (same operands, same order); +7% prompt speed on a V100, where this kernel reads every prompt chunk.  It
// uses more registers (80 vs 38 on sm_70), so on CUDA it runs on cards below sm_75 only, and exists only in the
// experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON).  HIP: built for wave32 cards (not the gfx906 wave64 backend) and
// run on gfx103x (RDNA2), with 8 cells per step and the butterfly's lane exchanges in registers (DPP / permlanex16)
// instead of ds_bpermute: there the score loop is bound by the LDS pipe (the q reads and ds_bpermute share it), not by
// occupancy - 8 cells per step at 7 waves/SIMD beat 1 cell at 9.  Every other card keeps exactly the kernel above.
// Fork (lab/upsync): built on every CUDA build too, for STRATA_ATTN_DAILY=1 (see daily_attn below).  With NC 2 and
// no DPP it is the Daily's (be4cf1c) attn_chunk_kernel line for line - the same reduce12 scores, the same cell-major
// probabilities and the same four-cell value fold - except that `spt` shares `sq`'s storage here (no arithmetic
// change).  Without the variable nothing selects it on a card at or above sm_75.





// attn_merge_kernel's arithmetic in the same chunk order, with two changes that leave every output bit as it was
// (the Daily's 3effa9d5, from Hardin22; qsa_merge_daily_parity compares the two kernels on the same partials, all four
// KV formats):
//
// (1) Bounded by the width.  The chunk kernel writes m = -FLT_MAX, l = 0 for every chunk with c0 >= step[kStepWidth]
//     (its `n_here <= 0` exit) and the merge skips exactly those, so it can stop at n_act = ceil(width / CHUNK):
//     fmaxf with -FLT_MAX never changes M, and a skipped chunk never touches L or acc.  The drafter's merge walks its
//     whole capacity (--mtp-window 32768: 512 chunks) at every context, where a short context fills one or two.
// (2) Loads batched.  attn_merge_kernel loads part_l / part_acc behind its `m == -FLT_MAX` branch, so the compiler
//     issues each chunk's l and acc loads inside that chunk's branch: a few dependent L2 round trips per chunk.  Here
//     the m, l and acc of U chunks are loaded first, guarded only by the chunk index, then consumed in chunk order.
//     The skip is a select on the loaded m instead of a branch, so the loads cannot move back behind it.  The values
//     selected are the very fmaf's attn_merge_kernel computes (same operands, same order), and a skipped chunk leaves
//     L and acc as they were, as its `continue` does.
constexpr int kMergeU = 16;








// The compat backend can target other architectures. Check the calling thread's current device,
// caching only its last ordinal so a layer split or another thread cannot reuse the wrong answer.
bool query_swizzle_gfx906_device() {
    static thread_local int cached_device = -1;
    static thread_local bool cached_supported = false;
    int device = -1;
    if (strata::rt::get_device(&device) != strata::rt::Ok || device < 0) {
        cached_device = -1;
        cached_supported = false;
        (void) strata::rt::last_error();
        return false;
    }
    if (device != cached_device) {
        cached_device = -1;
        cached_supported = false;
        strata::rt::DeviceProps prop{};
        if (strata::rt::get_device_properties(&prop, device) != strata::rt::Ok) {
            (void) strata::rt::last_error();
            return false;
        }
        cached_supported = gfx_arch_is(prop.gcnArchName, "gfx906") && prop.warpSize == 64;
        cached_device = device;
    }
    return cached_supported;
}

// Fork (lab/upsync): STRATA_ATTN_DAILY=1 runs the Daily's (be4cf1c) decode attention on every CUDA card: the chunk
// pass on PR #540's kernel (attn_chunk_kernel_pre75<M, 2, false>, the Daily's attn_chunk_kernel), bit for bit the
// default kernel's partials.  CUDA only; unset or anything but "1" keeps upstream 0.1.42's kernels.
// STRATA_ATTN_PRE75=0 still turns the chunk kernel off (A/B).
// 147-verify: unset, it is on for a compute capability 12.0 card (sm120_series.hpp; RTX PRO 5000, a 4-token verify round
// -2.6%, bitwise); STRATA_ATTN_DAILY=0 (anything but "1") keeps upstream's kernels there too.
[[maybe_unused]] bool daily_attn() {
    return false;
}

#define STRATA_ATTN_CHUNK_SEL(M, PRE) attn_chunk_kernel<M>
#define STRATA_ATTN_CHUNK(M) attn_chunk_kernel<M>


// S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
bool lane_cell_attn() {
    static const bool on = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    return on;
}

// 0 fp16, 1 int8, 2 q4_0, 3 int8 K with q4_0 V
int attn_kv_mode(const QsaAttnPools& p) {
    return p.k_q4 != nullptr ? 2 : (p.k_q != nullptr && p.v_q4 != nullptr ? 3 : (p.k_q != nullptr ? 1 : 0));
}

// The chunk kernels' KV_MODE for these pools: attn_kv_mode, except kKvModeFp8 for int8-layout pools holding E4M3 bytes
// (#8089: the int8 kernels have no FP8 code).  --kv fp8 and --kv k8v4 are one process-wide choice, so fp8 bytes never
// sit in k8v4 pools; were they ever to, the K side would be misread, so that stops instead.
int attn_kernel_mode(const QsaAttnPools& p) {
    const int m = attn_kv_mode(p);
    if (qsa_pools_fp8(p)) {
        if (m == 1) return kKvModeFp8;
        if (m == 3) {
            std::fprintf(stderr, "qsa_decode_attn: E4M3 (--kv fp8) bytes in k8v4 pools are not supported\n");
            std::exit(1);
        }
    }
    return m;
}

// STRATA_ATTN_MERGE_V2: 1 merges with attn_merge_v2_kernel, 0 with attn_merge_kernel.  Unset it follows
// STRATA_ATTN_DAILY (the Daily had it on by default on NVIDIA), so upstream's merger stays the default.
int attn_merge_v2() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_MERGE_V2");
        return v != nullptr && *v != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    return env >= 0 ? env : (daily_attn() ? 1 : 0);
}

// the merge of `n_q` queries' partials: v2 = 0 attn_merge_kernel, 1 attn_merge_v2_kernel (bitwise the same output)
void launch_merge(int v2, const float* part_acc, const float* part_m, const float* part_l, int n_chunks,
                  const int32_t* steps, float* attn, long long stride, unsigned n_head, unsigned n_q, strata::rt::Stream st) {
    if (v2)
        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("attn_merge_v2_kernel"), strata::rt::Dim3(n_head, n_q), strata::rt::Dim3(HD), 0, st, part_acc, part_m, part_l,
                   n_chunks, steps, attn, stride);
    else
        ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_attn_merge_kernel_v1), strata::rt::Dim3(n_head, n_q), strata::rt::Dim3(HD), 0, st, part_acc, part_m, part_l, n_chunks, attn,
                   stride);
}


// qsa_decode_attn_batch's chunk pass: `n_q` queries' partials into `scratch` (one stride each).  `kernel` < 0 is the
// environment's choice (lane cell, gfx906 swizzle, STRATA_ATTN_DAILY / PR #540); 0 is attn_chunk_kernel and 1 PR #540's
// kernel where it is built (the parity harness: never the environment).
void launch_chunks_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, strata::rt::Stream st, int kernel) {
    // kKvModeFp8 for fp8 pools: the gfx906 swizzle and the Turing q8_v3 kernel below are INT8 only (each is
    // attn_chunk_kernel<1> bit for bit), so fp8 pools take the generic chunk kernel there, with the same output
    const int kv_mode = attn_kernel_mode(pools);
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    // per query: [acc: n_chunks*n_head*HD][m: n_chunks*n_head][l: n_chunks*n_head], all offsets from one stride
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const strata::rt::Dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    // S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
    // (not for fp8 pools: attn_chunk_kernel<kKvModeFp8, true> spills on gfx1100 - 256 VGPRs, 2.7 KB scratch per lane - where
    // the warp-scored kernel takes 39 VGPRs; the lane-cell scores are the warp kernel's bit for bit, so the output is the same)
    const bool lane_cell = kernel < 0 && lane_cell_attn() && kv_mode != kKvModeFp8;
    static const bool query_swizzle = [] {
        const char* v = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    const bool use_query_swizzle = kernel < 0 && query_swizzle && !lane_cell && kv_mode == 1 &&
                                   query_swizzle_gfx906_device();
    static const bool query_swizzle_trace = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE") != nullptr;
    static thread_local bool query_swizzle_said = false;
    if (query_swizzle_trace && !query_swizzle_said) {
        query_swizzle_said = true;
        std::fprintf(stderr, "strata attn-query-swizzle: active=%d nq=%lld cap=%lld kv_mode=%d lane_cell=%d\n",
                     use_query_swizzle, (long long) n_q, (long long) cap, kv_mode, lane_cell);
    }
#define STRATA_ATTN_LC(M) ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_attn_chunk_kernel_v0<M, true>), grid, strata::rt::Dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (lane_cell) {
        if (kv_mode == 3) STRATA_ATTN_LC(3);
        else if (kv_mode == 2) STRATA_ATTN_LC(2);
        else if (kv_mode == 1) STRATA_ATTN_LC(1);
        else STRATA_ATTN_LC(0);
    } else
#undef STRATA_ATTN_LC
    // Opt-in INT8 batched attention: prefill, verification and MTP (including n_q=1).
    // Other pool formats and lane-cell scoring keep their paths; qsa_decode_attn_step is unchanged.
    // A k8v4 model's MTP drafter uses INT8 pools and can therefore take this path.
    if (use_query_swizzle) {
        // use_query_swizzle already requires INT8, warp scoring, and the calling
        // thread's current device to be exactly gfx906 with a 64-lane wavefront.
        static const bool reduce12 = [] {
            const char* v = std::getenv("STRATA_GFX906_ATTN_REDUCE12");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        if (reduce12) {
            ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_attn_chunk_kernel_v0<1, false, true, true>), grid, strata::rt::Dim3(THREADS), 0, st, q, pools, ids, steps,
                       (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            static const bool trace = [] {
                const char* v = std::getenv("STRATA_GFX906_ATTN_REDUCE12_TRACE");
                return v && v[0] == '1' && v[1] == '\0';
            }();
            static thread_local bool said = false;
            if (trace && !said) {
                said = true;
                std::fprintf(stderr, "strata attn-reduce12: selected=1 query_swizzle=1 kv_mode=1 nq=%lld cap=%lld\n",
                             (long long) n_q, (long long) cap);
            }
        } else {
            ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_attn_chunk_kernel_v0<1, false, true>), grid, strata::rt::Dim3(THREADS), 0, st, q, pools, ids, steps,
                       (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        }
    } else
    if (kv_mode == 3)
        ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_attn_chunk_kernel_v0<3>), grid, strata::rt::Dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else if (kv_mode == 2)
        ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_attn_chunk_kernel_v0<2>), grid, strata::rt::Dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else if (kv_mode == 1)
        ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_attn_chunk_kernel_v0<1>), grid, strata::rt::Dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else if (kv_mode == kKvModeFp8)
        ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_attn_chunk_kernel_v0<kKvModeFp8>), grid, strata::rt::Dim3(THREADS), 0, st, q, pools, ids, steps,
                   (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else
        ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_attn_chunk_kernel_v0<0>), grid, strata::rt::Dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
}

// qsa_decode_attn_batch's merge pass over the partials launch_chunks_batch wrote; `v2` names the merge kernel
void launch_merge_batch(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch, float* attn,
                        int64_t n_q, int v2, strata::rt::Stream st) {
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const float* part_acc = scratch;
    const float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    const float* part_l = part_m + (size_t) n_chunks * s.n_head;
    launch_merge(v2, part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head, (unsigned) n_q, st);
}

}  // namespace

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table || n_q > 65535) {
        std::fprintf(stderr, "qsa_decode_attn_batch: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    strata::rt::Stream st = (strata::rt::Stream) stream;
    strata::dispatch::Stats::get().note(pools.k_q?"kv_decode_int8":
        pools.storage==memory::KvFormat::Bf16?"kv_decode_bf16":"kv_decode_fp16");
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, st, -1);
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, attn_merge_v2(), st);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "qsa_decode_attn_batch: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
}

void qsa_decode_attn_batch_gated_q8(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                    const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch,
                                    const float* q_full, void* x_q8_1, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table || !q_full || !x_q8_1 || n_q > 65535) {
        std::fprintf(stderr, "qsa_decode_attn_batch_gated_q8: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    strata::rt::Stream st = (strata::rt::Stream) stream;
    strata::dispatch::Stats::get().note(pools.k_q?"kv_decode_int8":
        pools.storage==memory::KvFormat::Bf16?"kv_decode_bf16":"kv_decode_fp16");
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, st, -1);
    (void) q_full; (void) x_q8_1;
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "qsa_decode_attn_batch_gated_q8: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
}

bool qsa_decode_attn_slots(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if (n_q > kQsaAttnMaxSlots) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_slots: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    static const bool batch64 = [] {
        const char* v = std::getenv("STRATA_QSA_ATTN_BATCH64");
        if (!v || !*v) {
            if (strata::core::r9700_q4_active() || strata::core::kqp_parallel_active() || strata::core::kqp_amd_batch())
                return true;
        }
        return strata::program::batch_window_planner::qsa_attn_batch64_wanted(
            v && v[0] == '1' && v[1] == '\0', strata::program::batch_window_planner::planner_enabled());
    }();
    // The compact descriptor does not carry upstream's optional FP8 flag.
    bool fp8 = false;
    for (int64_t z = 0; z < n_q; ++z) fp8 |= qsa_pools_fp8(pools.p[z]);
    const int group = batch64 && !fp8 ? 64 : kLegacyAttnSlots;
    if (n_q > group) {
        const size_t stride = (size_t) qsa_decode_attn_scratch_floats(cap, s);
        for (int64_t base = 0; base < n_q; base += group) {
            const int count = (int) std::min<int64_t>(group, n_q - base);
            QsaAttnSlotPools sub{};
            for (int i = 0; i < count; ++i) sub.p[i] = pools.p[base + i];
            if (!qsa_decode_attn_slots(q + (size_t)base * s.n_head * HD, sub, ids + (size_t)base * cap,
                    steps + (size_t)base * kStepCount, cap, s, scratch + (size_t)base * stride,
                    attn + (size_t)base * s.n_head * HD, count, stream)) {
                for (int i = 0; i < count; ++i) {
                    const size_t row = (size_t)base + i;
                    qsa_decode_attn_batch(q + row * s.n_head * HD, pools.p[row], ids + row * cap,
                        steps + row * kStepCount, cap, s, scratch + row * stride, attn + row * s.n_head * HD, 1, stream);
                }
            }
        }
        return true;
    }
    const int kv_mode = attn_kernel_mode(pools.p[0]);
    for (int64_t z = 0; z < n_q; ++z) {
        if (!pools.p[z].page_table) {
            std::fprintf(stderr, "qsa_decode_attn_slots: missing page table\n");
            std::exit(1);
        }
        if (attn_kernel_mode(pools.p[z]) != kv_mode) return false;
    }
    const bool lane_cell = lane_cell_attn() && kv_mode != kKvModeFp8;   // fp8: warp scoring (see launch_chunks_batch)
    static const bool query_swizzle = [] {
        const char* v = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    if (query_swizzle && !lane_cell && kv_mode == 1 && query_swizzle_gfx906_device()) return false;
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const bool use64 = batch64 && n_q > kLegacyAttnSlots;
    QsaAttnLegacySlots legacy{};
    QsaAttnSlotPtrs64 compact{};
    compact.storage=pools.p[0].storage;
    for(int64_t i=1;i<n_q;++i)if(pools.p[i].storage!=compact.storage)return false;
    for (int64_t z = 0; z < n_q; ++z) {
        const auto& p = pools.p[z];
        if (!use64) { legacy.p[z] = p; continue; }
        auto& d = compact.p[z];
        d.k = kv_mode == 0 ? (const void*)p.k_pool : kv_mode == 2 ? (const void*)p.k_q4 : (const void*)p.k_q;
        d.v = kv_mode == 0 ? (const void*)p.v_pool
            : (kv_mode == 1 || kv_mode == kKvModeFp8) ? (const void*)p.v_q : (const void*)p.v_q4;
        d.ks = p.k_scale; d.vs = p.v_scale; d.pages = p.page_table;
    }
    const strata::rt::Dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    strata::rt::Stream st = (strata::rt::Stream) stream;
    {
#define STRATA_ATTN_SLOTS(M, LC) do { if (use64) ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("attn_chunk_slots64_kernel"), grid, strata::rt::Dim3(THREADS), 0, st, q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); else ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("attn_chunk_slots_kernel"), grid, strata::rt::Dim3(THREADS), 0, st, q, legacy, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); } while (0)
        if (lane_cell) {
            if (kv_mode == 3) STRATA_ATTN_SLOTS(3, true);
            else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, true);
            else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, true);
            else STRATA_ATTN_SLOTS(0, true);
        } else {
            if (kv_mode == 3) STRATA_ATTN_SLOTS(3, false);
            else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, false);
            else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, false);
            else if (kv_mode == kKvModeFp8) STRATA_ATTN_SLOTS(kKvModeFp8, false);
            else STRATA_ATTN_SLOTS(0, false);
        }
#undef STRATA_ATTN_SLOTS
    }
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "qsa_decode_attn_slots: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    return true;
}

bool qsa_decode_attn_slots_indirect(const float* q, const QsaAttnPools* pools_d, int kv_mode, bool fp8,
                                    const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s,
                                    float* scratch, float* attn, int64_t n_q, void* stream) {
    (void) q; (void) pools_d; (void) kv_mode; (void) fp8; (void) ids; (void) steps;
    (void) cap; (void) s; (void) scratch; (void) attn; (void) n_q; (void) stream;
    return false;
}

void qsa_decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    const QsaAttnPools& pools = rows.p[0];
    if (rows.n != n_q || n_q > kAttnRowsMax || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 ||
        !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kernel_mode(pools);
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const strata::rt::Dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    strata::rt::Stream st = (strata::rt::Stream) stream;
    // The plain kernel is what qsa_decode_attn_batch runs unless one of its variants is on (lane-cell scoring, the
    // pre-sm_75 / gfx103x kernel, the gfx906 swizzle): there each row goes through that call, one launch per row.
    static const bool lane_cell_rows = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    bool per_row = lane_cell_rows;
    for (int64_t r = 0; !per_row && r < n_q; ++r) {
        if (!rows.p[r].page_table || attn_kernel_mode(rows.p[r]) != kv_mode) per_row = true;
    }
    per_row = true;
    if (per_row) {
        for (int64_t r = 0; r < n_q; ++r)
            qsa_decode_attn_batch(q + (size_t) r * s.n_head * HD, rows.p[r], ids + (size_t) r * cap,
                                  steps + (size_t) r * kStepCount, cap, s, scratch + (size_t) r * stride,
                                  attn + (size_t) r * s.n_head * HD, 1, stream);
        return;
    }
    {
#define STRATA_ATTN_ROWS(M) ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("attn_chunk_rows_kernel"), grid, strata::rt::Dim3(THREADS), 0, st, q, rows, ids, steps, (int) s.n_head_kv, \
        (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
        if (kv_mode == 3) STRATA_ATTN_ROWS(3);
        else if (kv_mode == 2) STRATA_ATTN_ROWS(2);
        else if (kv_mode == 1) STRATA_ATTN_ROWS(1);
        else if (kv_mode == kKvModeFp8) STRATA_ATTN_ROWS(kKvModeFp8);
        else STRATA_ATTN_ROWS(0);
#undef STRATA_ATTN_ROWS
    }
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
}

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    const int64_t chunks = (cap + CHUNK - 1) / CHUNK;
    return (uint64_t) chunks * (uint64_t) s.n_head * (HD + 2) + 64;
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !step ||
        !pools.page_table) {
        std::fprintf(stderr, "qsa_decode_attn: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kv_mode(pools);
    if (kv_mode == 3 ? (!pools.k_scale || !pools.v_q4)
                     : (kv_mode == 2 ? (!pools.v_q4) : (kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                                                                     : (!pools.k_pool || !pools.v_pool)))) {
        std::fprintf(stderr, "qsa_decode_attn: incomplete KV pools\n");
        std::exit(1);
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const strata::rt::Dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv);
    strata::rt::Stream st = (strata::rt::Stream) stream;
    const int kmode = attn_kernel_mode(pools);   // kKvModeFp8 for fp8 pools (never the INT8-only q8_v3 kernel)
    if (kv_mode == 3)
        ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_attn_chunk_kernel_v0<3>), grid, strata::rt::Dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 2)
        ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_attn_chunk_kernel_v0<2>), grid, strata::rt::Dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kmode == 1)
        ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_attn_chunk_kernel_v0<1>), grid, strata::rt::Dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kmode == kKvModeFp8)
        ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_attn_chunk_kernel_v0<kKvModeFp8>), grid, strata::rt::Dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else
        ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_attn_chunk_kernel_v0<0>), grid, strata::rt::Dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, step, attn, 0, (unsigned) s.n_head, 1u, st);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "qsa_decode_attn: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
}

bool qsa_decode_attn_pf_built() {
    return false;
}
// qsa_merge_daily_parity: qsa_decode_attn_batch's two passes apart, the chunk kernel and the merge named by the
// arguments (never the environment), so the Daily's kernels and upstream's can be run on the same inputs and the
// outputs compared bit for bit.  The engine never calls these.
void qsa_decode_attn_chunks_only(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, int daily_chunk,
                                 void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        !q || !ids || !steps || !pools.page_table || daily_chunk < 0 || daily_chunk > 2 ||
        (daily_chunk == 2 && (!qsa_decode_attn_pf_built() || pools.k_q == nullptr || pools.k_q4 != nullptr || pools.v_q4 != nullptr))) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, (strata::rt::Stream) stream, daily_chunk);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
}

void qsa_decode_attn_merge_only(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch,
                                float* attn, int64_t n_q, int v2, void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        (v2 != 0 && v2 != 1) || !steps || !attn) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, v2, (strata::rt::Stream) stream);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
}


bool qsa_prompt_attn_rx6700_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                  int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) stream;
    return false;
}

namespace {

constexpr int kVerifyShareMax = 32;
constexpr int kVerifyMGrp = 2;   // 2 verify rows/CTA for scalar path; 4 verify rows/CTA for FP16 TC INT8 path
constexpr int kVerifyTcMGrp = 4;












}  // namespace

bool qsa_decode_attn_verify_shared(const float* q, const QsaAttnPools& pools, const int32_t* shared_ids,
                                   const int32_t* d_shared_n, const int32_t* steps, int64_t cap, const QsaShapes& s,
                                   float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q < 2 || n_q > kVerifyShareMax || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv ||
        cap <= 0 || !q || !shared_ids || !d_shared_n || !steps || !pools.page_table || !scratch || !attn) {
        return false;
    }
    const int kv_mode = attn_kv_mode(pools);
    if (kv_mode == 3 ? (!pools.k_scale || !pools.v_q4)
                     : (kv_mode == 2 ? (!pools.v_q4) : (kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                                                                     : (!pools.k_pool || !pools.v_pool)))) {
        return false;
    }
    const int kmode = attn_kernel_mode(pools);   // kKvModeFp8 for fp8 pools: the int8 kernel has no FP8 code (#8089)
    const int64_t cap_shared = cap + 16;
    const int n_chunks = (int) ((cap_shared + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap_shared, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const unsigned m_groups = (unsigned) ((n_q + kVerifyMGrp - 1) / kVerifyMGrp);
    const strata::rt::Dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, m_groups);
    strata::rt::Stream st = (strata::rt::Stream) stream;
    if (kv_mode == 3)
        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("attn_verify_shared_chunk_kernel"), grid, strata::rt::Dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    else if (kv_mode == 2)
        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("attn_verify_shared_chunk_kernel"), grid, strata::rt::Dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    else if (kmode == 1) {
        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("attn_verify_shared_chunk_kernel"), grid, strata::rt::Dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    }
    else if (kmode == kKvModeFp8)
        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("attn_verify_shared_chunk_kernel"), grid, strata::rt::Dim3(THREADS), 0, st, q, pools, shared_ids,
                   d_shared_n, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks,
                   (int) n_q, stride);
    else
        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("attn_verify_shared_chunk_kernel"), grid, strata::rt::Dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("attn_verify_shared_merge_kernel"), strata::rt::Dim3((unsigned) s.n_head, (unsigned) n_q), strata::rt::Dim3(HD), 0, st,
               part_acc, part_m, part_l, d_shared_n, n_chunks, attn, stride);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "qsa_decode_attn_verify_shared: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    return true;
}

namespace {

// 4 slots/CTA on q4_lite (G=8 -> 40.5 KiB SMEM, 32 acc regs, STACK:0); 2 slots/CTA on Flash-Next (G=12 -> 30.5 KiB).
constexpr int kCascadeMGrp = (G <= 8) ? 4 : 2;





}  // namespace

bool qsa_decode_attn_slots_cascade(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids,
                                   const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch,
                                   int scratch_slots, float* attn, int64_t n_q, const QsaCascadeDesc* d_cascade,
                                   void* stream) {
    if (n_q < 2 || n_q > kQsaCascadeMaxSlots || scratch_slots < 1 || s.head_dim != HD ||
        s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !q || !ids || !steps || !scratch || !attn || !d_cascade) {
        return false;
    }
    const int kv_mode = attn_kv_mode(pools.p[0]);
    for (int64_t z = 0; z < n_q; ++z) {
        const auto& p = pools.p[z];
        if (qsa_pools_fp8(p) || !p.page_table || attn_kv_mode(p) != kv_mode) return false;
        if (kv_mode == 3 ? (!p.k_scale || !p.v_q4)
                         : (kv_mode == 2 ? (!p.v_q4) : (kv_mode == 1 ? (!p.v_q || !p.k_scale || !p.v_scale)
                                                                     : (!p.k_pool || !p.v_pool)))) {
            return false;
        }
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    QsaAttnLegacySlots legacy{};
    for (int64_t z = 0; z < n_q; ++z) legacy.p[z] = pools.p[z];
    strata::rt::Stream st = (strata::rt::Stream) stream;
    const int grp_cap = scratch_slots < (int) n_q ? scratch_slots : (int) n_q;
    for (int g0 = 0; g0 < (int) n_q; g0 += grp_cap) {
        const int g_n = (g0 + grp_cap <= (int) n_q) ? grp_cap : ((int) n_q - g0);
        const unsigned m_groups = (unsigned) ((g_n + kCascadeMGrp - 1) / kCascadeMGrp);
        const strata::rt::Dim3 pgrid((unsigned) n_chunks, (unsigned) s.n_head_kv, m_groups);
        const strata::rt::Dim3 sgrid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) g_n);
#define STRATA_ATTN_CASCADE_LAUNCH(M)                                                                                  \
    do {                                                                                                               \
        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("attn_cascade_prefix_chunk_kernel"), pgrid, strata::rt::Dim3(THREADS), 0, st, q, pools.p[0], d_cascade,        \
                   (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, g0, g_n, stride); \
        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("attn_cascade_suffix_chunk_kernel"), sgrid, strata::rt::Dim3(THREADS), 0, st, q, legacy, ids, steps,           \
                   d_cascade, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks,        \
                   (int) cap, g0, stride);                                                                             \
    } while (0)
        if (kv_mode == 3) STRATA_ATTN_CASCADE_LAUNCH(3);
        else if (kv_mode == 2) STRATA_ATTN_CASCADE_LAUNCH(2);
        else if (kv_mode == 1) STRATA_ATTN_CASCADE_LAUNCH(1);
        else STRATA_ATTN_CASCADE_LAUNCH(0);
#undef STRATA_ATTN_CASCADE_LAUNCH
        launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps + (size_t) g0 * kStepCount,
                     attn + (size_t) g0 * (size_t) s.n_head * HD, stride, (unsigned) s.n_head, (unsigned) g_n, st);
    }
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "qsa_decode_attn_slots_cascade: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    return true;
}

}  // namespace strata::kernels
