// src/kernels/cuda/fused_gr.cu - see include/strata/kernels/fused_gr.hpp.
#include "strata/core/emulate.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/q4_opt.hpp"
#define STRATA_Q81_FASTMATH_DIV 1   // #3948: the q8_1 tails divide as native_mmvq.cu (--use_fast_math) does, see q8_1_finite.hpp
// #606: q8_1_ds
#include "strata/core/geometry.hpp"
#include "strata/core/bw_dense_defaults.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/host/dense.hpp"
#include <stdexcept>
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/kqp_parallel.hpp"
#if __has_include("strata/core/kqp_cuda.hpp")
#include "strata/core/kqp_cuda.hpp"
#define STRATA_FUSED_GR_HAS_KQP_CUDA 1
#else
#define STRATA_FUSED_GR_HAS_KQP_CUDA 0
#endif
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/gfx_arch.hpp"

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
#include <atomic>
#include <mutex>
#include <type_traits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::kernels {
bool rdna_gr_enabled();
void rdna_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                        unsigned long long* sb = nullptr, int si = 0);
void rdna_gr_init();
void rdna_gr_mark_bad(int dev);
}  // namespace strata::kernels

namespace strata::kernels {
namespace {

constexpr int N = strata::core::kCompiledGeometry.n_embd;         // 2560 in Flash-Next
constexpr int HC = strata::core::kCompiledGeometry.hc;           // streams
constexpr int D = N * HC;       // 10240
constexpr int LR = strata::core::kCompiledGeometry.hc_lr;         // 320
// the latency-hidden norm/up (gr_norm_fast_kernel / gr_up_fast_kernel, STRATA_GR_FAST): gfx906's, built for CUDA too
#define STRATA_GR_FAST_BUILD 1
static_assert(N == strata::core::kCompiledGeometry.n_embd && HC == strata::core::kCompiledGeometry.hc && LR == strata::core::kCompiledGeometry.hc_lr, "fused_gr is compiled for core/geometry.hpp");
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int DOWN_BLOCKS = LR / WARPS;          // 40 blocks of 8 rows; one more for the inject rows
constexpr int UP_COLS = 32;                      // columns d per `up` block (x 4 streams = 128 rows)
constexpr int UP_BLOCKS = N / UP_COLS;           // 80


// warp_sum of 8 independent values at once, token t's total ending in every lane whose bits 4..2 spell t ((lane >> 2) & 7).  The same
// additions as warp_sum(a[t]) in the same order (offset 16, 8, 4, 2, 1; a + b = b + a, so a lane adding its partner's value to its own gets the
// bits the plain butterfly gets): each level only exchanges the half of the values the partner keeps, 4 + 2 + 1 + 1 + 1 shuffles instead of 40.



// 8 bf16 packed in a uint4, unpacked to two float4 once when reused across tokens.
struct Bf16x8 { float4 a, b; };




// 8 bf16 packed in a uint4 against 8 16-byte-aligned floats (same 8-FMA order).


// STRATA_HC_Q8: a weight chunk of 8 values in one uint4 register either way - bf16 (4 words), or Q8 (8 int8 codes in
// .x/.y and the chunk's 32-value block scale in .z), so the kernels keep their register budget.

/// STRATA_HC_REQ8: the chunk at element `e` (a multiple of 8) of a matrix - bf16 `wb`, or (Q8 and `sq` non-null)
/// int8 codes with scales `sq`, packed into the same uint4 register as 8 int8 codes in .x/.y and the 32-value block's
/// scale in .z.  Q8 is a template parameter: the BF16 instantiations compile exactly as before.



// The single-token down kernel keeps the whole normalised hidden row (D floats) in shared memory: static while it fits the
// 48 KB a static allocation may take (Flash-Next: 40 KB), dynamic (opted in at the launch) beyond (hidden 3072 and up).
constexpr bool kDownDynXn = (size_t) D * 4 + 512 > 48 * 1024;




// ================================ plan v0.3 P6: T tokens, one weight read ================================
struct GrMulti {
    FusedGrArgs a[kFusedGrMaxT];
    float* xn;
    int T;
    bool fuse = false;   // gfx906 STRATA_GR_FUSE: transposed down tile and the up kernel finishes the slice sums
};


// S26 STRATA_QFUSE=1: the q8_1 image of `mixed`, written by the up kernels below. A q8_1 block is 32 columns and an
// up block owns UPM_COLS = 16, so the second of the two blocks that own a 32-column group (a per-group counter,
// incremented after the block's writes are fenced, reset by that block for the next launch) reads the 32 values back
// and quantizes them with native_quantize_q8_1_kernel's quantizer: one warp per token, the same XOR-tree max and sum,
// d = amax / 127, roundf(x / d), ds = (d, sum) - the bytes the separate launch writes.
struct GrQ81 { half2 ds; int8_t qs[32]; };
static_assert(2 * 16 == 32, "two up blocks per q8_1 group");


// Step 1 of `gr_down_kernel`, one block per token, same threads and reduction order: rs[t] and xn[t] to global.


// Step 2 of `gr_down_kernel` for T tokens.  One warp per row (so each lane accumulates the same chunks in the
// same order as the single-token kernel); per tile the lane's weight chunks are loaded BEFORE the activation
// tile is staged, so the DRAM and L2 traffic are in flight together.
//
// TILEV = xn floats per token staged at a time.  The tile only changes the staging granularity: the lane's chunk
// order (lane + 32*q within the tile, tiles ascending) is strictly increasing for either value, so the results are
// bitwise identical to `gr_down_kernel` for both.  2560 stages 320 chunks of 8 per tile (10 per lane); cards whose
// opt-in below 8 * 2560 * 4 B slices the tokens - sm_75 (64 KiB) carries 6 tokens of it - run TILEV 1280 instead,
// which fits all eight tokens in one 40 KiB launch and stages 160 chunks of 8 (5 per lane, half the registers held
// for the weight prefetch); smaller tiles raise how many blocks share an SM (the 41-block grid), e.g. three blocks
// of four tokens instead of one on sm_75.


constexpr int UPM_COLS = 16;                      // columns per block (x 4 streams = 64 rows, 8 per warp)
constexpr int UPM_BLOCKS = N / UPM_COLS;          // 160

// `gr_up_kernel` for T tokens: each row of w_up read once; the T dots reduced by xor so every lane holds every
// sum, and lane k runs token k's epilogue - the T epilogues in parallel instead of one after another.


// 149-cuda: the same up projection with one warp per row instead of eight rows per warp.  A block still covers
// all HC streams x a few columns, so the cross-stream sum stays in shared memory, and every row's dot, xor tree
// and epilogue are gr_up_multi_kernel's - bitwise the same outputs.  8 warps cover 2 columns x 4 streams (8
// rows), so the grid grows from UPM_BLOCKS (160) to N/2 (1280): the card's SMs get ~8x the warps, which is what
// this read is short of on a 12.0 card (160 blocks do not fill 192 SMs; measured 2.6 ms per round for 1.26 GB,
// about 0.5 TB/s).  Not used when the S26 q8_1 tail is on (its counter assumes UPM_COLS columns a block).
constexpr int UPW_COLS = 2;
constexpr int UPW_BLOCKS = N / UPW_COLS;

/// STRATA_GR_UP_WIDE: the wide up read.  ON BY DEFAULT on a 12.0 card (sm120_series.hpp; STRATA_SM120_PERF=0 or
/// STRATA_GR_UP_WIDE=0 turns it off, =1 forces it on any card).  Measured on the RTX PRO 5000 (IQ3_S, all experts
/// resident, 5 interleaved pairs of fresh engines): story 197.6 -> 201.3 tok/s (+1.9%), code 243.5 -> 245.1 (+0.7%),
/// the produced token ids identical in 6/6 runs; the isolated read (fused_gr_bench) is bitwise the old kernel's.
bool gr_up_wide_on() {
    // A HIP build never takes it: gfx1200 / gfx1201 report compute capability 12.0 too, and sm120_default() would turn the
    // CUDA-measured kernel on there (unmeasured on AMD).  The persistent HC read is the HIP card's own opt-in.
    return false;
}



// Turing (sm_75): gr_up_multi_kernel's rows, sums and epilogue with the latency taken out of the warp's chain.  A warp's
// 8 rows of w_up are all loaded before any dot (was: one row's load after the previous row's epilogue: ~9k of the
// warp's ~22k cycles were waits on memory, ncu on an RTX 2080 Ti); a token's 8 activations per lane are read from
// shared memory once for the 8 rows; and the 8 rows' xor reductions run interleaved (8 independent shuffles per stage
// instead of one chain of 5 per row).  A row's last 8 chunks (lanes 0-7 of gr_up_multi_kernel) are held 4 rows to a
// uint4 - lane 8 i + j holds chunk 32 + j of row i - and their dot is shuffled to lane j before it is added, so lane j
// still sums its two dots in gr_up_multi_kernel's order.  Every row's lane sums, xor tree and epilogue are
// gr_up_multi_kernel's: the same bits.  STRATA_GR_UP75=0 keeps gr_up_multi_kernel.



// 143-amdk (STRATA_QFUSE_HC): gr_up_multi_kernel with 32 columns a block (512 threads, 80 blocks, the same 8 rows a warp), so a block owns a whole
// q8_1 group of `mixed` and writes its image itself.  STRATA_QFUSE's version (16 columns a block) needs a counter, two fences and a last block
// to finish the group; this one needs none.  Every row's math is gr_up_multi_kernel's.  Needs q8_mixed set for every token.
constexpr int Q32_COLS = 32, Q32_THREADS = 512, Q32_WARPS = Q32_THREADS / 32, Q32_BLOCKS = N / Q32_COLS;




// ================================ hc read v3 (opt-in: STRATA_GR_V3=1) - two kernels, stream-split ================
// The norm kernel runs on only T blocks (~16 us of pure latency per call) and `down` on 41 blocks (~280 GB/s).
// v3: `down` is split over (row group, stream[, column half]) = 164 or 328 blocks; each block stages its slice of
// R' * w_norm for the T tokens, reduces that slice's sum of squares itself, and writes UNSCALED partial dots.  The
// rms scale is per stream, so  w_down . xn = sum_c rs[c] * (w_down[:, c] . (R'[c] * w_norm[c]))  - `up` applies it
// in its prologue (lo, inject, rs).  Same maths, ANOTHER SUMMATION ORDER: not bitwise the default kernels, hence
// opt-in.  Dynamic shared memory is T * (N / S) floats: S (1 or 2 column halves) is the smallest that fits the
// card's opt-in limit at kFusedGrMaxT tokens (Ampere 99 KB: S = 1; Turing / HIP 64 KB: S = 2); a card where
// neither fits keeps the default kernels.
constexpr int PR = LR + HC;                        // partial rows per (token, stream): 320 down + 4 inject

// BW-DENSE (STRATA_GR_V3_PF): the v3 kernels issue their weight loads FIRST, into registers, so the DRAM fetch overlaps the
// prologue (gr_down: staging R / bo / w_norm into shared memory; gr_up: the partial sums -> lo) instead of starting behind it.
// The same loads, the same values, the same arithmetic in the same order: bitwise the kernels without it (gr_v3_screen).
// ld.global.nc as a volatile asm so the compiler cannot sink the load back to its first use, behind the barrier.

constexpr int TQ3 = N / 8 / 32;                    // uint4 weight chunks per lane in one stream's slice (10)

// PF (BW-DENSE, bitwise the PF = 0 kernel): bit 0 issues the staging's loads (R, bo, w_norm of every token) before using any
// of them; bit 1 loads the warp's weight row into registers first. R2V == 1, S == 1 only.
// RB (DF2-MORE, STRATA_GR_V3_PF bit 7 (windows of 5+ rows, 2 rows a warp) / bit 8 (4 rows, any window), R2V > 1 only, bitwise the RB = false kernel): the dot phase loops over the lane's chunks first, then the tokens, then
// the warp's R2V rows, so a token's 8 activations are read from shared memory once for all R2V rows (it was once per row).  Each (row, token) accumulator
// adds the same chunk dots in the same ascending order, then the same warp reduction.


// PF (BW-DENSE, bitwise the PF = 0 kernel): bit 0 issues the loads of the partial sums and of every row's R / w_norm / bo / inj before
// their first use (the in-place store of R in the row loop otherwise ends each row's loads at a full latency); bit 1 loads the
// warp's w_up rows first. S == 1, EXACT_T only.
// PF (BW-DENSE, bitwise the PF = 0 kernel): bit 0 issues the loads of the partial sums and of every row's R / w_norm / bo / inj before
// their first use (the in-place store of R in the row loop otherwise ends each row's loads at a full latency); bit 1 loads the
// warp's w_up rows first. S == 1, EXACT_T only.

// ================================ #315: split / staged - the same arithmetic, split differently ==================
// The multi read's variants beside the plain read (0.1.31's default; not main's opt-in STRATA_GR_V3 read, which sums
// in another order).  Every variant computes each output with exactly the plain read's operations in its order (so
// bitwise the plain read and the single-token read); only who does what, and when, changes.  `fused_gr_check`
// compares them on the card before a verify window uses them (STRATA_HC_SPLIT below).
//  - the norm (split and staged): one block per token AND stream instead of one per token.  Each thread visits
//    exactly the elements, in the order, it visited for that stream in the plain read, so every sum of squares and rs
//    is the same; it stores R' * w_norm and scales it in place, with the plain read's two roundings.
//    Before this scratch reuse, the split norm measured 0.23 ms per 4-token round (96 launches) on an RTX 4080
//    SUPER, compared with 0.58 ms for the plain read's norm.
//  - the down projection, split: the plain read's kernel.
//  - the down projection, staged: the plain read's 8 rows per block and lane order, but the activations arrive by
//    cp.async in half-stream tiles, two in flight, so no thread waits on a chain of loads, and they sit in shared
//    memory as two planes (floats 0-3 and 4-7 of every 8), so a warp's reads hit no bank twice.  The next tile's
//    weights are loaded while the current one is used.  A tile is 160 = 5 x 32 chunks of 8, so a lane still
//    accumulates its chunks lane + 32 q in ascending order, as in the plain read with either tile.  Before sm_80
//    (and on HIP) the staging is a plain copy: the same bits, only not asynchronous.
constexpr int kHcPlain = 1, kHcSplit = 2, kHcStaged = 3;
constexpr int H_TILE = N / 2;                         // staged tile: half a stream = 160 chunks of 8, 5 per lane (1280 for Flash-Next)
constexpr int HQ = H_TILE / 8 / 32;
constexpr int N_HTILES = D / H_TILE;                  // 8
static_assert(N % H_TILE == 0 && N % 512 == 0, "a staged tile never straddles two streams");
static_assert(H_TILE % 256 == 0, "a staged tile holds whole rounds of 32 chunks: the plain read's lane order");



// 143-amdk: gr_norm_split_kernel with the loads of a thread's (at most three) float4 issued together and the scaled
// product written once from registers.  The same elements go through the same operations in the same order (the
// thread's own sum of squares ascends in k; the warp sum, part[] sum and rsqrt are the kernel's), so rs and xn are
// bitwise the same; what goes is the loop's one-iteration-at-a-time loads and the second pass that read xn back from
// global memory (a write, a barrier, a read: two memory latencies).







// `dot8` with its 8 activations as two float4: the same eight fmaf in the same order


// Stage tile `h` of every token into `buf`: [T][2 planes][160 chunks] float4, plane 0 = floats 0-3 of a chunk.





// the current device is Volta (sm_70): the fast norm/up is its default
bool cur_dev_volta() {
    return false;
}

// The tokens a down kernel may carry in one launch on the current card, and the plain read's tile: the plain read
// stages n_tok * TILEV floats ((N / 2) on sm_75, N elsewhere), staged two tiles of n_tok * H_TILE.  The shared-memory
// opt-in is set here once per device (a per-DEVICE setting: a layer split runs these kernels on two cards).
int down_chunk(bool staged, int* tile_out) {
    static bool attr[64] = {};
    static int chunk[64] = {};   // tokens the plain down kernel may carry in one launch on this card
    static int chunk_staged[64] = {};  // the same for staged
    static int tile[64] = {};    // the plain down kernel's TILEV on this card ((N / 2) on sm_75, N elsewhere)
    int dev = 0;
    strata::rt::get_device(&dev);
    if (dev < 0 || dev >= 64) {
        *tile_out = N;
        return kFusedGrMaxT;
    }
    if (!attr[dev]) {
        int optin = 0;
        strata::rt::device_get_attribute(&optin, strata::rt::DeviceAttr::MaxSharedMemoryPerBlockOptin, dev);
        optin = strata::smem_optin_of(optin);   // STRATA_EMULATE_CC (tests only)
        // the down kernel stages n_tok*TILEV floats of dynamic shared memory - 80 KB at the full 8 tokens of the
        // CUDA tile.  sm_75 gets the smaller tile: all eight tokens fit one 40 KiB launch there (no more slicing),
        // the TQ-5 prefetch holds half the registers, and the smaller blocks raise how many of the 41-block grid
        // share an SM.  Cards whose opt-in is still below that (or that report no opt-in at all) slice the tokens;
        // the down kernel's outputs (lo, inject_out) are strictly per-token, so the chunk boundaries are safe, and
        // the up kernel below still sees every token of the batch in one launch.
        const bool small_tile = false;  // gfx906: 64 KiB LDS, the N tile as before (8 tokens slice into launches)
        const int tv = small_tile ? (N / 2) : N;
        tile[dev] = tv;
        int want = (int) (kFusedGrMaxT * tv * sizeof(float));
        if (optin > 0 && want > optin) want = optin;
        if (small_tile) {
            (strata::rt::Ok);
            (strata::rt::Ok);
            (strata::rt::Ok);
        } else {
            (strata::rt::Ok);
            (strata::rt::Ok);
            (strata::rt::Ok);
        }
        auto set_staged_attr = [&](auto kernel, int max_t) {
            int ws = (int) (2 * max_t * H_TILE * sizeof(float));
            if (optin > 0 && ws > optin) ws = optin;
            if (ws > 48 * 1024)
                (strata::rt::Ok);
            (strata::rt::Ok);
        };
        strata::rt::last_error();      // drop any error the attempt left behind
        // The opt-in is a promise a pre-Volta card does not keep: an sm_60 answers 65536 and accepts the
        // cudaFuncSetAttribute for 61440 B, then fails the LAUNCH with "invalid argument".  What such a card
        // will launch is its per-block limit, so the capacity comes from that below sm_70 - the same tokens
        // the "no opt-in" branch assumes, but taken from the attribute that is actually enforced.
        const int usable = optin > 0 ? optin : 48 * 1024;
        const int capacity = usable / (int) (tv * sizeof(float));
        chunk[dev] = capacity < 1 ? 1 : (capacity > kFusedGrMaxT ? kFusedGrMaxT : capacity);
        const int capacity_staged = usable / (int) (2 * H_TILE * sizeof(float));
        chunk_staged[dev] = capacity_staged < 1 ? 1 : (capacity_staged > kFusedGrMaxT ? kFusedGrMaxT : capacity_staged);
        attr[dev] = true;
    }
    *tile_out = tile[dev] ? tile[dev] : N;
    return staged ? chunk_staged[dev] : chunk[dev];
}

// The multi read as `variant` (kHcPlain, kHcSplit or kHcStaged): the norm, the down projection in launches of as
// many tokens as fit the card, the up projection; the profile's stamps after the norm and after the down projection.
// kHcPlain is the default read exactly as before (never main's opt-in STRATA_GR_V3 path, which fused_gr_read_multi
// takes first).
   // below, with the AMD fast path

}  // namespace
static bool gr_fast();
namespace {

bool gr_w64_on();
// STRATA_GR_DOWN_MAX4=1 (opt-in): launches of up to 4 tokens hold 4 tokens' sums per thread instead of kFusedGrMaxT (the
// same bits; checked bitwise on the 5070 for 0.1.40). Default off: a 10-pair interleaved decode A/B on the RTX 5070 (Q2_0,
// default config) did not show the +2.8-3.5% of bench #832 (medians 0.97-0.99 of the off arm).
bool gr_down_max4() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GR_DOWN_MAX4");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

// the split norm with registers (gr_norm_split_fast_kernel): on by default on gfx12; CUDA opt-in (measured on sm_70 only);
// STRATA_GR_NORM_FAST=0 / 1 forces it off / on
bool norm_fast_on() {
    static const int env = [] { const char* e = std::getenv("STRATA_GR_NORM_FAST"); return e != nullptr ? (std::atoi(e) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        strata::rt::DeviceProps p;
        // gfx906: bitwise the same result (the comment above), fewer memory round trips; measured on the MI50
        per_dev[dev] = strata::rt::get_device_properties(&p, dev) == strata::rt::Ok &&
                               (strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) || std::strncmp(p.gcnArchName, "gfx906", 6) == 0)
                           ? 2 : 1;
    }
    return per_dev[dev] == 2;
}

// STRATA_QFUSE_HC_LOCAL=0 puts the atomic-tail up kernel back under STRATA_QFUSE_HC (default: the 32-column kernel)
bool qfuse_hc_local() {
    const char* e = std::getenv("STRATA_QFUSE_HC_LOCAL");
    return e == nullptr || std::atoi(e) != 0;
}
// gr_up75_kernel for 3+ tokens. LR == 320 keeps the existing defaults and STRATA_GR_UP75=0 / 1 override.
// LR == 256 requires an explicit STRATA_GR_UP75 >= 2. An unset value or 0 / 1 keeps the existing kernel.
bool up75_on() {
    if (LR != 320) return false;   // the kernel holds the row's last 8 chunks 4 rows to a uint4: a tail of exactly 8 chunks
    return false;
}
// sm_75 / a 12.0 card: the staged down kernel's tokens per block (gridDim.y = ct / tg), 0 = one block row for all of them.
// STRATA_GR_DOWN_TG=n forces n where it divides the launch (0 = off). Four-token groups require an explicit =4.
int down_tg(int ct) {
    (void) ct;
    return 0;
}
// STRATA_GR_R2 (v3 read, 5..8-token launches; default 2): 0 = the generic kernels as before, 1 / 2 / 4 = the exact-T kernels with that many down
// rows per warp (the same dots in the same order, so the same bits; fewer blocks stage the same activations less often)
static int gr_r2() {
    static const int v = [] { const char* e = std::getenv("STRATA_GR_R2"); return e != nullptr ? std::atoi(e) : 2; }();
    return v == 1 || v == 2 || v == 4 ? v : 0;
}

// v70 = false: never the STRATA_GR_V70 read (fused_gr_selftest's default-read sets)
void launch_multi(const GrMulti& m, int variant, strata::rt::Stream st, unsigned long long* stamp_buf, int stamp_i0,
                  bool v70 = true) {
    const int n_tok = m.T;
    const bool q8w = m.a[0].s_down != nullptr;   // STRATA_HC_REQ8: w_down / w_up hold int8 codes
    // gfx906: the latency-hidden norm/up (STRATA_GR_FAST=0: off) - the same sums in the same order as the kernels
    // they replace (gr_parity checks the multi-token read against single-token calls bitwise)
    const bool fast = gr_fast();
    if (variant >= kHcSplit) {
        if (norm_fast_on())  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_norm_split_fast_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) n_tok, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m);
        else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_norm_split_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) n_tok, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m);
    } else if (fast)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_norm_fast_kernel_v0), ::strata::rt::to_dim3((n_tok)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m);
    else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_norm_multi_kernel"), ::strata::rt::to_dim3((n_tok)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    (void) v70;
    // STRATA_HC_Q8: the staged down kernel reads bf16 only, so Q8 weights take split's down kernel (the plain one)
    const bool staged = variant >= kHcStaged && m.a[0].s_down == nullptr;
    int tv = N;
    const int chunk_tok = down_chunk(staged, &tv);
    // BW-MEASURE: the hyper-connection read's form: var = layout variant (0 plain, 1 split, 2 staged), type = 1 for Q8 weights, n_in = down tile,
    // n_out = tokens a down launch, ncols = tokens
    strata::dispatch::kernel(strata::dispatch::kHc, variant, m.a[0].s_down != nullptr ? 1 : 0, tv, chunk_tok, n_tok);
    const size_t per_tok = (staged ? (size_t) 2 * H_TILE : (size_t) tv) * sizeof(float);
    static const bool no_multi_gr = [] {
        const char* no = std::getenv("STRATA_NO_MULTI_GR");
        return no != nullptr && no[0] != '\0' && no[0] != '0';
    }();
    const bool exact_t = !no_multi_gr;
    for (int c0 = 0; c0 < n_tok; c0 += chunk_tok) {
        const int ct = n_tok - c0 < chunk_tok ? n_tok - c0 : chunk_tok;
        GrMulti c{};
        if (ct == n_tok) {
            c = m;
        } else {
            c.xn = m.xn + (size_t) c0 * D;
            c.T = ct;
            for (int k = 0; k < ct; ++k) c.a[k] = m.a[c0 + k];
        }
        const size_t smem = (size_t) ct * per_tok;
        // #443, STRATA_GR_DOWN_MAX4: launches of up to 4 tokens hold 4 tokens' sums per thread instead of
        // kFusedGrMaxT - the same tile, block size, accumulation order and plain/split/staged path, so the same bits
        // (decided once per device: this runs per layer when decode is not captured)
        const bool max4 = ct <= 4 && gr_down_max4();
        if (staged) {
            const bool w64 = gr_w64_on() && !q8w && ct >= 1 && ct <= kFusedGrMaxT;
            if (w64) {
                const size_t sm_w = (size_t) ct * H_TILE * sizeof(float);
                const unsigned grid_w = unsigned((LR + HC + 3) / 4);
                switch (ct) {
                    case 1:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_wave64_kernel"), ::strata::rt::to_dim3((grid_w)), ::strata::rt::to_dim3((THREADS)), (size_t)(sm_w), (::strata::rt::Stream)(st), c); break;
                    case 2:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_wave64_kernel"), ::strata::rt::to_dim3((grid_w)), ::strata::rt::to_dim3((THREADS)), (size_t)(sm_w), (::strata::rt::Stream)(st), c); break;
                    case 3:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_wave64_kernel"), ::strata::rt::to_dim3((grid_w)), ::strata::rt::to_dim3((THREADS)), (size_t)(sm_w), (::strata::rt::Stream)(st), c); break;
                    case 4:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_wave64_kernel"), ::strata::rt::to_dim3((grid_w)), ::strata::rt::to_dim3((THREADS)), (size_t)(sm_w), (::strata::rt::Stream)(st), c); break;
                    case 5:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_wave64_kernel"), ::strata::rt::to_dim3((grid_w)), ::strata::rt::to_dim3((THREADS)), (size_t)(sm_w), (::strata::rt::Stream)(st), c); break;
                    case 6:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_wave64_kernel"), ::strata::rt::to_dim3((grid_w)), ::strata::rt::to_dim3((THREADS)), (size_t)(sm_w), (::strata::rt::Stream)(st), c); break;
                    case 7:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_wave64_kernel"), ::strata::rt::to_dim3((grid_w)), ::strata::rt::to_dim3((THREADS)), (size_t)(sm_w), (::strata::rt::Stream)(st), c); break;
                    default:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_wave64_kernel"), ::strata::rt::to_dim3((grid_w)), ::strata::rt::to_dim3((THREADS)), (size_t)(sm_w), (::strata::rt::Stream)(st), c); break;
                }
            } else
            // #783 PR-g (stuchapin909): a launch of exactly ct <= 6 tokens is its own instantiation, the loop bounds
            // are compile-time (the same sums in the same order); STRATA_NO_MULTI_GR=1 keeps the generic kernels
            {
            const int tg = down_tg(ct);
            if (exact_t && tg > 0 && tg < ct) {
                const strata::rt::Dim3 grid(DOWN_BLOCKS + 1, (unsigned) (ct / tg));
                const size_t sm_g = (size_t) tg * per_tok;
                if (tg == 1)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_staged_kernel_v0<1, true>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(sm_g), (::strata::rt::Stream)(st), c);
                else if (tg == 2)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_staged_kernel_v0<2, true>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(sm_g), (::strata::rt::Stream)(st), c);
                else if (tg == 3)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_staged_kernel_v0<3, true>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(sm_g), (::strata::rt::Stream)(st), c);
                else  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_staged_kernel_v0<4, true>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((THREADS)), (size_t)(sm_g), (::strata::rt::Stream)(st), c);
            } else
            if (exact_t && ct == 1)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_staged_kernel_v0<1, true>), ::strata::rt::to_dim3((DOWN_BLOCKS + 1)), ::strata::rt::to_dim3((THREADS)), (size_t)(smem), (::strata::rt::Stream)(st), c);
            else if (exact_t && ct == 2)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_staged_kernel_v0<2, true>), ::strata::rt::to_dim3((DOWN_BLOCKS + 1)), ::strata::rt::to_dim3((THREADS)), (size_t)(smem), (::strata::rt::Stream)(st), c);
            else if (exact_t && ct == 3)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_staged_kernel_v0<3, true>), ::strata::rt::to_dim3((DOWN_BLOCKS + 1)), ::strata::rt::to_dim3((THREADS)), (size_t)(smem), (::strata::rt::Stream)(st), c);
            else if (exact_t && ct == 4)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_staged_kernel_v0<4, true>), ::strata::rt::to_dim3((DOWN_BLOCKS + 1)), ::strata::rt::to_dim3((THREADS)), (size_t)(smem), (::strata::rt::Stream)(st), c);
            else if (exact_t && ct == 5)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_staged_kernel_v0<5, true>), ::strata::rt::to_dim3((DOWN_BLOCKS + 1)), ::strata::rt::to_dim3((THREADS)), (size_t)(smem), (::strata::rt::Stream)(st), c);
            else if (exact_t && ct == 6)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_staged_kernel_v0<6, true>), ::strata::rt::to_dim3((DOWN_BLOCKS + 1)), ::strata::rt::to_dim3((THREADS)), (size_t)(smem), (::strata::rt::Stream)(st), c);
            else if (max4)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_staged_kernel_v0<4>), ::strata::rt::to_dim3((DOWN_BLOCKS + 1)), ::strata::rt::to_dim3((THREADS)), (size_t)(smem), (::strata::rt::Stream)(st), c);
            else  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_staged_kernel_v0<>), ::strata::rt::to_dim3((DOWN_BLOCKS + 1)), ::strata::rt::to_dim3((THREADS)), (size_t)(smem), (::strata::rt::Stream)(st), c);
            }
        } else if (tv == (N / 2)) {
            if (q8w) {   // STRATA_HC_REQ8
                if (max4)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_multi_kernel_v0<(N / 2), 4, true>), ::strata::rt::to_dim3((DOWN_BLOCKS + 1)), ::strata::rt::to_dim3((THREADS)), (size_t)(smem), (::strata::rt::Stream)(st), c);
                else  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_multi_kernel_v0<(N / 2), kFusedGrMaxT, true>), ::strata::rt::to_dim3((DOWN_BLOCKS + 1)), ::strata::rt::to_dim3((THREADS)), (size_t)(smem), (::strata::rt::Stream)(st), c);
            } else if (max4)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_multi_kernel_v0<(N / 2), 4>), ::strata::rt::to_dim3((DOWN_BLOCKS + 1)), ::strata::rt::to_dim3((THREADS)), (size_t)(smem), (::strata::rt::Stream)(st), c);
            else  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_multi_kernel_v0<(N / 2)>), ::strata::rt::to_dim3((DOWN_BLOCKS + 1)), ::strata::rt::to_dim3((THREADS)), (size_t)(smem), (::strata::rt::Stream)(st), c);
        } else {
            if (q8w) {   // STRATA_HC_REQ8
                if (max4)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_multi_kernel_v0<N, 4, true>), ::strata::rt::to_dim3((DOWN_BLOCKS + 1)), ::strata::rt::to_dim3((THREADS)), (size_t)(smem), (::strata::rt::Stream)(st), c);
                else  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_multi_kernel_v0<N, kFusedGrMaxT, true>), ::strata::rt::to_dim3((DOWN_BLOCKS + 1)), ::strata::rt::to_dim3((THREADS)), (size_t)(smem), (::strata::rt::Stream)(st), c);
            } else if (max4)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_multi_kernel_v0<N, 4>), ::strata::rt::to_dim3((DOWN_BLOCKS + 1)), ::strata::rt::to_dim3((THREADS)), (size_t)(smem), (::strata::rt::Stream)(st), c);
            else  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_multi_kernel_v0<N>), ::strata::rt::to_dim3((DOWN_BLOCKS + 1)), ::strata::rt::to_dim3((THREADS)), (size_t)(smem), (::strata::rt::Stream)(st), c);
        }
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    // 149-cuda: the wide up read (test arm; STRATA_GR_UP_WIDE=1).  The q8_1 tail of S26 needs the 16-column
    // blocks, so the wide kernel is only used when no q8_1 image is written.
    if (!q8w && m.a[0].q8_mixed == nullptr && gr_up_wide_on()) {
        switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
            case 1:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_wide_kernel"), ::strata::rt::to_dim3((UPW_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
            case 2:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_wide_kernel"), ::strata::rt::to_dim3((UPW_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
            case 3:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_wide_kernel"), ::strata::rt::to_dim3((UPW_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
            case 4:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_wide_kernel"), ::strata::rt::to_dim3((UPW_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
            case 5:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_wide_kernel"), ::strata::rt::to_dim3((UPW_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
            case 6:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_wide_kernel"), ::strata::rt::to_dim3((UPW_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
            default:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_wide_kernel"), ::strata::rt::to_dim3((UPW_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
        }
    } else
    if (fast && !q8w)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_up_fast_kernel_v0), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m);
    else
    if (q8w) {   // STRATA_HC_REQ8: the up kernel on int8 rows
        switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
            case 1:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_multi_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
            case 2:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_multi_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
            case 3:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_multi_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
            case 4:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_multi_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
            case 5:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_multi_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
            case 6:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_multi_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
            default:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_multi_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
        }
    } else if (n_tok >= 3 && up75_on()) {   // T 1-2: gr_up_multi_kernel is as fast or faster (fused_gr_bench, cold)
        if constexpr (LR == 256) {
            switch (no_multi_gr ? 0 : n_tok) {
                case 1:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up75_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
                case 2:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up75_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
                case 3:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up75_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
                case 4:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up75_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
                case 5:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up75_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
                case 6:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up75_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
                case 7:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up75_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
                case 8:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up75_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
                default:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up75_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
            }
        } else {
            switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
                case 1:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up75_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
                case 2:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up75_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
                case 3:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up75_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
                case 4:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up75_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
                case 5:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up75_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
                case 6:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up75_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
                default:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up75_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
            }
        }
    } else
    switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
        case 1:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_multi_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
        case 2:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_multi_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
        case 3:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_multi_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
        case 4:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_multi_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
        case 5:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_multi_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
        case 6:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_multi_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
        default:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_multi_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
    }
}

/// STRATA_HC_SPLIT: unset or 2 = the newest the check accepts (staged), 1 = at most split, 0 = the plain read
int env_variant() {
    const char* e = std::getenv("STRATA_HC_SPLIT");
    if (e == nullptr || e[0] == '\0') return kHcStaged;
    if (e[0] == '0') return kHcPlain;
    if (e[0] == '1') return kHcSplit;
    return kHcStaged;
}

// per device: the variant `fused_gr_check` chose (0 = not checked yet)
std::atomic<int> g_variant[64];


// ---- AMD fast path (STRATA_GR_FAST, default 1; 0 = the old kernels): the same arithmetic per value in the same order, latency
// hidden.  gr_norm: one block per token (as before) but a thread's 10 float4 of R / bo / w_norm are loaded
// before any is used, and xn stays in registers until rs is known (was: store, then re-read the 40 KB).
// gr_up: a warp's 8 rows of w_up and their epilogue inputs are loaded before the dots (was: one row's load chain
// after another).
constexpr int NQ = D / (THREADS * 4);   // 10 float4 per thread
static_assert(D % (THREADS * 4) == 0, "whole float4 per thread");

// gr_up: 8 lanes per row instead of a 32-lane warp.  Lane j holds the old lanes j, j+8, j+16, j+24 (and chunk
// 32+j, the old lane j's second chunk): the xor tree's stages 16 and 8 are its own adds (a + b == b + a), stages
// 4, 2, 1 are shuffles inside the 8 - the same tree, bitwise the same sum, 3 shuffles a token instead of 5 and no
// idle lanes on the tail chunks.  A block's 64 rows are 2 passes of 32 groups, their weights loaded up front.

// ---- AMD: `gr_down_multi` split along K (the slice sums live here; gr_up_fast_kernel finishes them).
constexpr int GS_SL = 2048;                   // K per slice
constexpr int GS_S = D / GS_SL;               // slices (4 at hidden 2048, 5 at 2560)
constexpr int GS_ROWS = LR + HC;              // down rows, then the inject rows
constexpr int GS_WAVES = 8;
static_assert(D % GS_SL == 0 && GS_SL == 64 * 8 * 4, "a lane takes 4 chunks of 8 per slice");
// the slice sums: a module-scope device array is per device by construction, and needs no allocation during a
// graph capture



// ---- AMD: `gr_down_multi` split along K.  The CUDA kernel is one warp per row of w_down (LR + HC rows), 41
// blocks: on a 60-CU gfx906 that left most of the card idle and read the matrix at ~100 GB/s.  Here a block
// is 8 wavefronts = 8 rows of one K-slice of 2048 (the slice of every token's xn staged in LDS once), and the up
// kernel adds the slice sums in a fixed order and runs the epilogue.  A token's result does not depend on how many
// tokens share the window (each column is reduced on its own).
// Transposed tile layout (element e of chunk j at q*512 + e*64 + lane, q = j/64, lane = j%64): every lane's
// dword read runs across consecutive LDS banks, unlike the 32-byte stride of the plain tile.





// gfx906 down projection on wave64: the generic staged kernel gives each row a 32-lane warp and 8 rows a block
// (33 blocks on 60 CUs, 132 of 240 SIMDs busy) and its HIP cp_async16 is a synchronous copy, so the "prefetch"
// stalls.  Here one 64-lane wavefront takes one row (260 wavefronts), 4 rows a block (65 blocks), and the next
// token tile is loaded into registers while the current one is computed.  The accumulation order differs from the
// 32-lane staged kernel (like STRATA_GR_SPLIT's K slices).

bool gr_w64_on() {
    // Measured on MI50 (gfx906): the 64-lane-per-row down kernel is SLOWER than gr_down_staged_kernel
    // (GDN hc0 down 1.06 -> 1.23 ms/window, hc1 1.03 -> 1.14, total 23.3 -> 24.2 ms/window).
    // Kept only behind the env var for further experiments; off by default.
    static const bool on = [] { const char* e = std::getenv("STRATA_GR_W64"); return e != nullptr && std::atoi(e) != 0; }();
    return on;
}

// ================================ S23 experiment (STRATA_HC_Q8=1): the read with the GGUF's Q8_0 projections ======
// The pack holds the hyper-connection projections as BF16 (iq_pack.py --compat-bf16 rounds the GGUF's Q8_0 values to
// BF16: 1.20 GiB per verify step); this read takes the Q8_0 bytes as stored (0.65 GiB - and the GGUF's own values,
// not a rounding of them).  The layout is the stream split of the v3 read above, at 4 chunks per stream: `down` runs
// on (10 groups of 32 rows + the inject rows) x 16 chunks of 640 columns = 176 blocks, each staging its chunk of
// R' * w_norm (unscaled) for the T tokens and writing the chunk's partial dots and sums of squares; `up` sums them
// per stream in a fixed order, applies rs, SwiGLU-free silu, and runs the default epilogue.  Another summation order
// and other weights than the default read: an output-changing step (measured, quality-checked).
constexpr int Q8B = 34;                             // Q8_0 block: fp16 d + 32 int8
constexpr int Q8_RPW = 4;                           // down rows per warp
constexpr int Q8_RG = LR / (WARPS * Q8_RPW);        // 10 row groups (+1: the inject rows)
// the chunk width: the largest multiple of 128 up to 1024 that divides n_embd (Flash-Next's 2560: 640, as before; q4_lite's 2048: 1024; 3072: 1024;
// 4096: 1024: at most 16 chunks of the scratch's room), so a stream is a whole number of chunks and no column of D is left out (a fixed 640 left D % 640 columns unread at 2048/3072/4096)
constexpr int q8_chunk_cols(int n) { int best = 128; for (int k = 128; k <= 1024; k += 128) if (n % k == 0) best = k; return best; }
constexpr int Q8_KC = q8_chunk_cols(N), Q8_NKC = D / Q8_KC;      // 16 chunks, 4 per stream in Flash-Next
static_assert(N % Q8_KC == 0 && D % Q8_KC == 0, "fused_gr Q8_0 read: n_embd must be a multiple of 128 (chunks of the largest such width <= 1024)");
static_assert(LR % (WARPS * 4) == 0, "fused_gr Q8_0 read: hc_lr must be a multiple of 32");
constexpr int Q8_CPS = N / Q8_KC;                   // chunks per stream
constexpr int Q8_UPS = (LR + 127) / 128;            // steps of 128 values along an up row: 3 up to hc_lr 384 (Flash-Next 320), 4 for 512 (a fixed 3 dropped columns 384-511)
constexpr int Q8_SPB = Q8_KC / 128;                 // 5 steps of 4 Q8_0 blocks (8 lanes x 4 values each)





// Locked FP32 sum-of-squares contraction order matching gr_down_q8_fast_kernel's reference NVVM order:
// prevents CUDA 13.x / cross-toolkit FMA re-association drift (1-2 ULP) in RMS norm rs[c].


// gr_down_q8_fast_kernel (the sm_80+ default decode down kernel) takes the locked order only where it fixes something: NVVM of CUDA 13.2 / 13.3 flips
// its <T=1, RPW=1, PFS> instantiation by 1 ULP against the T=2..8 ones (#9141 8f9a4a31). On CUDA 13.0 (the release cuda13 packages) and 12.9 (cuda12) the
// lock changes the default greedy output instead (z440 sm_86, CUDA 13.0: main route MTP K=2 decode ids differ from v0.2.31, MTP acceptance 0.947 -> 0.932),
// so those toolkits and HIP keep the released order, unchanged.
#define STRATA_GR_FAST_SSP_LOCKED 0

// On sm_89 before CUDA 13.2, the released one-row read rounds x*x first.
// Match it for two-row decode and the corresponding FAST and SoA128 reads.
static constexpr bool GR_SSP_X_FIRST = false;

// the released order (0.1.75.1 .. 0.1.79): the plain sum, which NVVM contracts into the `ssp[k] +=` at the call site







// STRATA_HC_Q8 on HIP gfx12: gr_up_q8_kernel with 32 columns / 512 threads a block, so a block owns a whole q8_1 group
// (STRATA_QFUSE_HC: no counter, no fence; the same arithmetic per value as gr_up_q8_kernel)




// S26 STRATA_TSUM=1: gr_down_q8_kernel / gr_up_q8_kernel with each row's T per-token warp sums (and the sums of
// squares) as one transposed butterfly (s26_tsum.cuh): bitwise the same values (S26 ws4 harness, every output equal,
// T 1-4: 1.00 / 1.03 / 1.03 / 1.15x per read). PF (all rows' weights in registers before the part / lo phase) was
// slower (0.92-1.03x) and is off.
// gr_down_q8_kernel / gr_up_q8_kernel with every per-token warp sum done as one transposed butterfly per row (tsum)












// Clean-room MIT sm_80+ INT8 Tensor Core Q8_0 hyper-connection read (STRATA_HC_Q8_TC, default ON on sm_80+ CUDA when
// STRATA_HC_Q8=1; =0 disables). Quantizes the block's smem activations to int8 + per-32 FP32 scale on the fly and runs
// mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 across all T<=8 tokens simultaneously (zero spills, 6-15 KB smem).
#define STRATA_GR_Q8_TC_SM80 0


// Clean-room MIT sm_80+ BF16 Tensor Core Q8_0 hyper-connection read (STRATA_HC_Q8_BF16TC, default ON on sm_80+ CUDA
// when STRATA_HC_Q8=1; =0 disables). Every int8 weight in [-128..127] is bit-exact in BF16 (8-bit significand), and
// BF16 activations preserve full FP32 exponent range (zero outlier clipping on R*w_norm and 320-dim SiLU(lo)).
// Coalesced warp-wide weight loads into smem + mma.m16n8k16.f32.bf16.bf16.f32 across all T<=8 tokens simultaneously.






constexpr int UP8_COLS = 8;
constexpr int UP8_BLOCKS = N / UP8_COLS;   // 320 CTAs (full wave saturation on 110-SM Blackwell & 82-SM 3090!)



static bool hc_q8_sm120_q4_opt() {
    return false;
}

// Bit-exact Q8_0 down kernel for q4_lite sm_120 (Q8_KC=1024, Q8_NKC=8, Q8_SPB=8):
// - loads w_norm once (m.a[k].w_norm == m.a[0].w_norm) instead of T times
// - stages PFS in <=4-token chunks to eliminate register spills across T=1..8
// - computes ssp/tsum/red only on rg == 0
// - T<=2 uses RPW=1 (264 CTAs) to saturate 170 SMs; T>=3 uses RPW=2 + STREAM_W (136 CTAs, zero spills)


// Mid kernel for T>=3: 1 CTA per token reduces part + ssg once globally -> rsS, lo_q, lo_d, inject_out


// Up 8-col INT8 TC kernel for q4_lite: T-sized smem + warp-shuffle 4-stream reduction (no g_out smem, 1 fewer barrier)


// =================================================================================================
// w4-hc-t8-fast: 0-ULP bit-exact q4_lite sm_120 fast Q8_0 HC up/mid path (STRATA_HC_Q8_FAST=1
// default on sm_120, =0 base, =2 fast without DSM cluster). Zero changes on flash_next or HIP.
//   - Keeps base gr_down_q8_q4_kernel untouched (fastest at T=8 and 0-ULP bit-exact ssg/part).
//   - gr_mid_q8_tc_q4_fast_kernel<T>: pdl_trigger() at entry so gr_up's 256 CTAs launch early and
//     hide all 80 gr_mid launches behind GDDR7 cp.async.cg weight DMA.
//   - gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, CLUSTER_Q8>: cp.async.cg weight prefetch BEFORE
//     pdl_wait(), unrolled (b_even, b_odd) 32-bit aligned SMEM + __funnelshift_r INT8 TC MMA,
//     and 4-CTA DSM cluster Q8_1 epilogue unioned into sw (0 extra SMEM <= 16 KiB, 0 atomics,
//     0 __threadfence(), 0 volatile DRAM readback, 0-ULP bitwise identical to gr_up_q8_tc_q4_8_kernel).
//   - Does NOT call pdl_trigger() at gr_up entry (avoids premature GDN/QSA stall on T=8).
// =================================================================================================


// =================================================================================================
// K1 + K1b (opt-in STRATA_HC_SOA128=1, CUDA sm_80+ q4_lite):
// Warp-coalesced 16B SoA LDG.128 HC Q8_0 down + 512-CTA UP_COLS=4 SoA16 direct-to-MMA up.
// Warp-coalesced uint4 loader + warp-broadcast scale inspired by PcificLtd/perence V17 (MIT).
// 0-ULP bitwise identical to gr_down_q8_fast_kernel + gr_up_q8_tc_kernel (origin/main default).
// =================================================================================================

static int hc_q8_tc_mode() {
    return 0;
}

static bool hc_q8_sm80_fast() {
    return false;
}


static int hc_q8_bf16tc_mode() {
    return 0;
}

// STRATA_GR_DOWN_RPW=1|2|4 (default 1 for T = 1, 4 for windows; the variable sets every T): rows per warp of the down kernel; fewer rows per warp = more blocks (the T = 1 decode read runs 72 blocks on a 170-SM card).  The per-row arithmetic does not depend on it.
// STRATA_GR_DOWN_NOSPILL=1 (opt-in, default 0, CUDA only): zero-spill 0-ULP per-T schedule when STRATA_GR_DOWN_RPW is unset (T=1 orig rpw=1, T=2 nospill rpw=1 prefetch, T=3..7 orig rpw=2, T=8 nospill rpw=2 streaming; STACK:0 LOCAL:0 on sm_86 and sm_120).
template <int T>
static void launch_down_fast_pfs(const GrMulti& m, float* part, float* ssg, strata::rt::Stream st) {
    static const int rpw_env = [] {
        const char* v = std::getenv("STRATA_GR_DOWN_RPW");
        if (v == nullptr) return -1;
        const int x = std::atoi(v);
        return (x == 1 || x == 2) ? x : 4;
    }();
    const int rpw = (rpw_env > 0) ? rpw_env : (T == 1 ? 1 : 4);
    if (rpw == 2)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_q8_fast_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / (WARPS * 2) + 1, Q8_NKC))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
    else if (rpw == 1)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_q8_fast_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / (WARPS * 1) + 1, Q8_NKC))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
    else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_q8_fast_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / (WARPS * 4) + 1, Q8_NKC))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
}

template <int T> void launch_q8_t(const GrMulti& m, float* part, float* ssg, strata::rt::Stream st, unsigned long long* stamp_buf,
                                  int stamp_i0) {
    // High-wave coalesced INT8 TC path (default on sm_80+ CUDA; STRATA_HC_Q8_TC=0 disables, =1 uses fast down + TC up,
    // =2 uses TC down (336 CTAs, uint2 coalesced) + TC up (320 CTAs, uint4 coalesced)).
    const int tc_mode = hc_q8_tc_mode();
    if constexpr (N == 2048 && HC == 4 && LR == 256) {
        static_assert(!(N == 2048 && HC == 4 && LR == 256) ||
                      ((LR / 32) <= WARPS && PR % 4 == 0 && (Q8_NKC * PR + Q8_NKC + HC + (LR / 32) + LR / 4) <= D),
                      "q4_lite HC Q8 scratch layout exceeds allocation");
        const bool q4_sm80_bin = []() -> bool {
            return false;
        }();
        if (tc_mode == 1 && q4_sm80_bin && (reinterpret_cast<uintptr_t>(ssg) & 15u) == 0 && hc_q8_sm120_q4_opt()) {
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            if constexpr (T <= 2) {
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_q8_q4_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / WARPS + 1, Q8_NKC))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
            } else {
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_q8_q4_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / (WARPS * 2) + 1, Q8_NKC))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
            }
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            if constexpr (T <= 2) {
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_q8_tc_q4_8_kernel"), ::strata::rt::to_dim3((UP8_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
            } else {
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_mid_q8_tc_q4_kernel"), ::strata::rt::to_dim3((T)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_q8_tc_q4_8_kernel"), ::strata::rt::to_dim3((UP8_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
            }
            return;
        }
    }
    if (tc_mode >= 1 && (LR % 32 == 0) && ((Q8_KC / 32) % 2 == 0) && ((LR / 32) % 2 == 0)) {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        if (tc_mode >= 2) {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_q8_tc_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / 16 + 1, Q8_NKC))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
        } else {
            launch_down_fast_pfs<T>(m, part, ssg, st);
        }
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_q8_tc_kernel"), ::strata::rt::to_dim3((UP8_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
        return;
    }
    // Default on sm_80+ CUDA: exact-FP32 gr_down_q8_fast<T, 4, true> (fastest at T=1..8) + BF16 Tensor Core
    // gr_up_q8_bf16tc_kernel (full FP32 exponent range on SiLU(lo), bit-exact int8->bf16 LUT, coalesced weights;
    // STRATA_HC_Q8_BF16TC=0 falls back to scalar gr_up_q8_fast, =2 also uses BF16 TC for down).
    const int bf_mode = hc_q8_bf16tc_mode();
    if (bf_mode >= 1 && (LR % 32 == 0) && ((Q8_KC / 32) % 2 == 0) && ((LR / 32) % 2 == 0)) {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        if (bf_mode >= 2) {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_q8_bf16tc_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / 32 + 1, Q8_NKC))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
        } else {
            launch_down_fast_pfs<T>(m, part, ssg, st);
        }
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_q8_bf16tc_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
        return;
    }
    // On CUDA sm_80+, default to the exact-FP32-activation gr_down_q8_fast_kernel<T, 4, true> + gr_up_q8_fast_kernel
    // (transposed butterfly + prefetched Q8_0 weights; beats BF16 HC across T=1..8 with 0 KLD loss on force_check.py).
    static const int ts_env = [] { const char* v = std::getenv("STRATA_TSUM"); return v ? std::atoi(v) : -1; }();
    static const int pfs_env = [] { const char* v = std::getenv("STRATA_GR_Q8_PFS"); return v ? std::atoi(v) : -1; }();
    static const int down_mode = [] {
        const char* v = std::getenv("STRATA_GR_Q8_DOWN_MODE");
        const int x = v ? std::atoi(v) : 0;
        return (x == 1 || x == 2) ? x : 0;
    }();
    static const int up_cols = [] {
        const char* v = std::getenv("STRATA_GR_Q8_UP_COLS");
        const int x = v ? std::atoi(v) : 0;
        return (x == 16 || x == 8 || x == 4 || x == 2) ? x : 0;
    }();
    static const int up_mode = [] {
        const char* v = std::getenv("STRATA_GR_Q8_UP_MODE");
        return (v && std::atoi(v) == 2) ? 2 : 1;
    }();
    const bool ts = (ts_env >= 0) ? (ts_env != 0) : hc_q8_sm80_fast();
    const bool pfs = (pfs_env >= 0) ? (pfs_env != 0) : hc_q8_sm80_fast();
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    if (ts && pfs) launch_down_fast_pfs<T>(m, part, ssg, st);
    else if (ts) {
        if (down_mode == 1)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_q8_sm70_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / (WARPS * 4) + 1, Q8_NKC))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
        else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_q8_fast_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / (WARPS * 4) + 1, Q8_NKC))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
    } else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_q8_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(Q8_RG + 1, Q8_NKC))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    if (ts) {
        if (up_cols != 0 && (up_cols == UPM_COLS || m.a[0].q8_mixed == nullptr)) {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_mid_q8_kernel"), ::strata::rt::to_dim3((T)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
            switch (up_cols) {
                case 16:
                     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_q8_split_kernel"), ::strata::rt::to_dim3((N / 16)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m);
                    break;
                case 8:   ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_q8_split_kernel"), ::strata::rt::to_dim3((N / 8)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
                case 4:   ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_q8_split_kernel"), ::strata::rt::to_dim3((N / 4)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
                case 2:   ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_q8_split_kernel"), ::strata::rt::to_dim3((N / 2)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m); break;
                default:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_q8_fast_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg); break;
            }
        } else {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_q8_fast_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
        }
    } else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_q8_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
}
void launch_q8(const GrMulti& m, float* scratch, strata::rt::Stream st, unsigned long long* stamp_buf, int stamp_i0) {
    float* part = scratch;
    float* ssg = scratch + (size_t) m.T * Q8_NKC * PR;
    switch (m.T) {
        case 1: launch_q8_t<1>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 2: launch_q8_t<2>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 3: launch_q8_t<3>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 4: launch_q8_t<4>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 5: launch_q8_t<5>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 6: launch_q8_t<6>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 7: launch_q8_t<7>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        default: launch_q8_t<8>(m, part, ssg, st, stamp_buf, stamp_i0); break;
    }
}

}  // namespace

int g_gr_fast = -1;   // fused_gr_set_fast (the bench); -1 = STRATA_GR_FAST, else the card's default
static bool gr_fast() {
    static const int env = [] { const char* v = std::getenv("STRATA_GR_FAST"); return v ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (g_gr_fast >= 0) return g_gr_fast != 0;
    if (env >= 0) return env != 0;
    return true;
}
void fused_gr_set_fast(int on) { g_gr_fast = on; }
// STRATA_GR_FUSE=1 (opt-in, with STRATA_GR_SPLIT=1): the transposed down tile and the up kernel's finish of the
// slice sums (one launch fewer).  Default 0 keeps the existing STRATA_GR_SPLIT path unchanged.
static bool gr_fuse_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_GR_FUSE"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}
// STRATA_GR_W9=1 (opt-in, with STRATA_GR_SPLIT=1): the K-split down in 9-wave blocks (29 blocks a slice at LR 256,
// 116 blocks total, one 2-block/CU wave instead of 132 blocks with a 12-block tail).
static bool gr_w9_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_GR_W9"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}

// STRATA_GR_V3: the stream-split hyper-connection read (gr_down_v3_kernel / gr_up_v3_kernel).  Another summation order than the default
// read (~1e-7; a greedy tie can flip, so the answers are not byte-identical to 0.2.6's).  0.2.7: ON by default on a compute capability 12.0
// card (RTX 50 / RTX PRO Blackwell: sm120_series.hpp, STRATA_SM120_PERF=0 turns the set off) with more than 13 GiB of memory, discrete;
// measured on the RTX PRO 5000 72 GB with every expert resident: code decode 245.1 -> 248.1 tok/s (+1.2%, identical tokens), a story prompt
// +6.4% (tokens changed, not a claim), held-out document prompt +4.3%, with STRATA_PROMPT_ATTN_IMMA=1 +1.5% decode / +1.6-1.8% prompt together,
// 5 pairs.  NOT a default elsewhere: it measured -3.0% / -5.9% on 2x RTX A4000 (sm_86) and +1.0% / -3.4% on an RTX 3060 (sm_86), and a 12 GB
// sm_120 card (RTX 5070: streams most experts, the read is a small share of its window) is unmeasured.  STRATA_GR_V3=0 / 1 forces it off / on
// on any card; never in a HIP build (gfx12 reports compute capability 12.0 too).  Decided per card, first asked in fused_gr_check (before any
// graph capture).
static bool gr_v3_default_on(int dev) {
    (void) dev;
    return false;
}


// BW-DENSE STRATA_GR_V3_PF: the v3 read's load-ordering variants, bitwise the kernels without them (gr_v3_screen: 0 differing, T 1-8).
// Bits 0-1 gr_down (1 = the staging's loads of every token in flight together, 2 = weight prefetch), bits 2-3 gr_up (1 = partial sums and
// per-row inputs loaded before use, 2 = weight prefetch), bits 4-5 gr_down rows a warp 2 / 4 (T <= 4).  Measured on the RTX PRO 5000 (cold
// weights, 16 sets, read = down + up): 5 (= down 1, up 1) is 4-8% faster at T 1-8 (T4 26.45 -> 24.90 us); weight prefetch and 2 / 4 rows a
// warp are slower (2 = +17% at T4) and stay off.  Default: 5 on a compute capability 12.0 card, 0 elsewhere (unmeasured there);
// STRATA_GR_V3_PF=0 restores the plain kernels, any value forces that mask.
static int v3_pf_mask() {
    static const int env = [] { const char* e = std::getenv("STRATA_GR_V3_PF"); return e != nullptr ? std::atoi(e) : -1; }();
    if (env >= 0) return env;
    return 0;
}
static int g_v3_pf_force = -1;   // fused_gr_v3_pf (tests, benchmarks): the mask for every read; -1 = STRATA_GR_V3_PF
// A kernel's dynamic shared memory opt-in (and its carveout) belongs to the DEVICE it is set on, not to the process: a layer split or a tensor-parallel run launches the
// same kernel on several cards, and a process-wide `static const bool once` set it on the first card that got there only.  The second card then launched past the
// 48 KB default and failed ("invalid argument", reported inside a graph capture as "operation failed due to a previous error during capture", 0 tokens).
// `done` is one flag per device; the first launch on each device sets the attributes (under a mutex: two cards' threads may arrive together).
template <class F>
static void set_attr_once_per_device(bool (&done)[64], F&& set) {
    static std::mutex mu;
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok || dev < 0 || dev >= 64) { (void) strata::rt::last_error(); set(); return; }
    std::lock_guard<std::mutex> lk(mu);
    if (!done[dev]) {
        set();
        done[dev] = true;
    }
}
template <int K, int PF>
static void gr_down_pf_launch(const GrMulti& m, float* part, float* ssg, strata::rt::Stream st) {
    constexpr size_t sm = (size_t) K * N * sizeof(float);
    static bool done[64] = {};
    set_attr_once_per_device(done, [] {
        (strata::rt::Ok);
        (strata::rt::Ok);
    });
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / WARPS + 1, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(sm), (::strata::rt::Stream)(st), m, part, ssg);
}
template <int PF>
static bool gr_down_pf_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, strata::rt::Stream st) {
    switch (n_tok) {
    case 1: gr_down_pf_launch<1, PF>(m, part, ssg, st); return true;
    case 2: gr_down_pf_launch<2, PF>(m, part, ssg, st); return true;
    case 3: gr_down_pf_launch<3, PF>(m, part, ssg, st); return true;
    case 4: gr_down_pf_launch<4, PF>(m, part, ssg, st); return true;
    case 5: gr_down_pf_launch<5, PF>(m, part, ssg, st); return true;
    case 6: gr_down_pf_launch<6, PF>(m, part, ssg, st); return true;
    case 7: if (kFusedGrMaxT >= 7) { gr_down_pf_launch<7, PF>(m, part, ssg, st); return true; } return false;
    case 8: if (kFusedGrMaxT >= 8) { gr_down_pf_launch<8, PF>(m, part, ssg, st); return true; } return false;
    default: return false;
    }
}
// the exact-T down kernels of 1..4 tokens with R2V rows a warp (2 or 4: half / a quarter of the blocks, each staging the stream's
// activations once for R2V times the rows; the same dots)
template <int K, int R2V>
static void gr_down_r2_launch(const GrMulti& m, float* part, float* ssg, strata::rt::Stream st) {
    constexpr size_t sm = (size_t) K * N * sizeof(float);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / (WARPS * R2V) + 1, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(sm), (::strata::rt::Stream)(st), m, part, ssg);
}
// the same with the register-blocked dot phase (RB, STRATA_GR_V3_PF bit 7): its shared memory opt-in is set on first use
template <int K, int R2V>
static void gr_down_rb_launch(const GrMulti& m, float* part, float* ssg, strata::rt::Stream st) {
    constexpr size_t sm = (size_t) K * N * sizeof(float);
    static bool done[64] = {};
    set_attr_once_per_device(done, [] {
        (strata::rt::Ok);
        (strata::rt::Ok);
    });
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / (WARPS * R2V) + 1, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(sm), (::strata::rt::Stream)(st), m, part, ssg);
}
template <int R2V>
static bool gr_down_rb_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, strata::rt::Stream st) {
    switch (n_tok) {
    case 1: gr_down_rb_launch<1, R2V>(m, part, ssg, st); return true;
    case 2: gr_down_rb_launch<2, R2V>(m, part, ssg, st); return true;
    case 3: gr_down_rb_launch<3, R2V>(m, part, ssg, st); return true;
    case 4: gr_down_rb_launch<4, R2V>(m, part, ssg, st); return true;
    case 5: gr_down_rb_launch<5, R2V>(m, part, ssg, st); return true;
    case 6: gr_down_rb_launch<6, R2V>(m, part, ssg, st); return true;
    case 7: if (kFusedGrMaxT >= 7) { gr_down_rb_launch<7, R2V>(m, part, ssg, st); return true; } return false;
    case 8: if (kFusedGrMaxT >= 8) { gr_down_rb_launch<8, R2V>(m, part, ssg, st); return true; } return false;
    default: return false;
    }
}
template <int R2V>
static bool gr_down_r2_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, strata::rt::Stream st) {
    switch (n_tok) {
    case 1: gr_down_r2_launch<1, R2V>(m, part, ssg, st); return true;
    case 2: gr_down_r2_launch<2, R2V>(m, part, ssg, st); return true;
    case 3: gr_down_r2_launch<3, R2V>(m, part, ssg, st); return true;
    case 4: gr_down_r2_launch<4, R2V>(m, part, ssg, st); return true;
    default: return false;
    }
}
static bool gr_down_pf_dispatch(int pf, int n_tok, const GrMulti& m, float* part, float* ssg, strata::rt::Stream st) {
    switch (pf & 3) {
    case 1: return gr_down_pf_dispatch_k<1>(n_tok, m, part, ssg, st);
    case 2: return gr_down_pf_dispatch_k<2>(n_tok, m, part, ssg, st);
    case 3: return gr_down_pf_dispatch_k<3>(n_tok, m, part, ssg, st);
    default: return false;
    }
}
template <int PF>
static bool gr_up_pf_dispatch_k(int n_tok, const GrMulti& m, const float* part, const float* ssg, strata::rt::Stream st) {
#define GR_UP_PF(K) case K:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_v3_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg); return true;
    switch (n_tok) {
    GR_UP_PF(1) GR_UP_PF(2) GR_UP_PF(3) GR_UP_PF(4) GR_UP_PF(5) GR_UP_PF(6)
    case 7: if (kFusedGrMaxT >= 7) {  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_v3_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg); return true; } return false;
    case 8: if (kFusedGrMaxT >= 8) {  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_v3_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg); return true; } return false;
    default: return false;
    }
#undef GR_UP_PF
}
static bool gr_up_pf_dispatch(int pf, int n_tok, const GrMulti& m, const float* part, const float* ssg, strata::rt::Stream st) {
    switch (pf & 3) {
    case 1: return gr_up_pf_dispatch_k<1>(n_tok, m, part, ssg, st);
    case 2: return gr_up_pf_dispatch_k<2>(n_tok, m, part, ssg, st);
    case 3: return gr_up_pf_dispatch_k<3>(n_tok, m, part, ssg, st);
    default: return false;
    }
}

// ================================ SM80+ Native BF16 Tensor Core Hyper-Connection Read v3 (STRATA_HC_BF16TC) ================
// Keeps 100% native BF16 weights (w_down, w_up, w_inject) with ZERO weight quantization while saturating sm_86 HBM:
//   1. gr_down_bf16_tc_native_kernel: fuses norm + down + inject with 64 rows/CTA -> (LR/64 + 1) x (D/512) = 5 x 16 = 80 CTAs
//      (97.6% 1-wave fit on 82-SM RTX 3090, cutting redundant R/w_norm reads 9x -> 5x) + software-pipelined 128-bit uint4 loads
//      into bank-conflict-free 36-dword-strided smem + mma.m16n8k16.
//   2. gr_part_reduce_bf16_kernel: T-block epilogue reducing part[] ONCE (eliminates 128x redundant 133 KB part reads).
//   3. gr_up_bf16_tc_native_kernel: 128 CTAs reading 4 KB lo_bf + software-pipelined 128-bit uint4 w_up -> mma.m16n8k16 +
//      fused R-apply + sigmoid + stream mean + gr_q8_tail (STRATA_QFUSE=1).
// Opt-in via STRATA_HC_BF16TC=1 (default off to preserve bitwise gr_parity).
constexpr int BF_KC = (N % 512 == 0) ? 512 : Q8_KC;
constexpr int BF_NB = BF_KC / 32;
constexpr int BF_CPS = N / BF_KC;
constexpr int BF_NKC = D / BF_KC;
constexpr int BF_RG64 = LR / 64;
constexpr int BF_SW_STRIDE = 36;   // 32 uint32s (64 BF16) + 4 pad -> 16B aligned & gcd(36,32)=4 => 0 bank conflicts







static bool hc_bf16tc_native_on() {
    return false;
}

template <int T>
static void launch_bf16tc_native_t(const GrMulti& m, float* part, float* ssg, strata::rt::Stream st,
                                   unsigned long long* stamp_buf, int stamp_i0) {
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_bf16_tc_native_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(BF_RG64 + 1, BF_NKC))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_part_reduce_bf16_kernel"), ::strata::rt::to_dim3((T)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_bf16_tc_native_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m);
}

static void launch_bf16tc_native(const GrMulti& m, float* xn_scratch, strata::rt::Stream st,
                                 unsigned long long* stamp_buf, int stamp_i0) {
    float* part = xn_scratch;
    float* ssg = xn_scratch + (size_t) m.T * BF_NKC * PR;
    strata::dispatch::kernel(strata::dispatch::kHc, 40, 0, N, LR, m.T);
    switch (m.T) {
        case 1: launch_bf16tc_native_t<1>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 2: launch_bf16tc_native_t<2>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 3: launch_bf16tc_native_t<3>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 4: launch_bf16tc_native_t<4>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 5: launch_bf16tc_native_t<5>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 6: launch_bf16tc_native_t<6>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 7: launch_bf16tc_native_t<7>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        default: launch_bf16tc_native_t<8>(m, part, ssg, st, stamp_buf, stamp_i0); break;
    }
}

// One read of at most kFusedGrMaxT tokens: the kernels below are built for that many (the instantiations, the shared
// memory, the by-value launch argument), whatever the window is.
static bool fused_gr_read_multi_slice(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                                      unsigned long long* stamp_buf, int stamp_i0) {
    if (n_tok < 1 || n_tok > kFusedGrMaxT || xn_scratch == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments\n");
        std::exit(1);
    }
    GrMulti m;
    for (int t = 0; t < n_tok; ++t) {
        m.a[t] = a[t];
        const FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || !((x.w_down && x.w_up) || (x.q8_down && x.q8_up)) || !x.lo || !x.rs || !x.mixed || ((x.w_inject || x.q8_inject) && !x.inject_out) ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm || x.q8_down != a[0].q8_down ||
            x.q8_up != a[0].q8_up || x.q8_inject != a[0].q8_inject) {
            std::fprintf(stderr, "fused_gr_read_multi: invalid arguments for token %d\n", t);
            std::exit(1);
        }
    }
    // S26 STRATA_QFUSE: every token needs its q8_1 destination; gr_up_q32_kernel / gr_up_q8_q32_kernel own whole 32-col
    // groups and need no atomic counter buffer (q8_cnt is only used when STRATA_QFUSE_HC_LOCAL=0 or STRATA_HC_REQ8)
    const bool q32_no_cnt = false;
    bool q8 = a[0].q8_cnt != nullptr || q32_no_cnt;
    for (int t = 0; t < n_tok; ++t) q8 = q8 && a[t].q8_mixed != nullptr;
    if (!q8)
        for (int t = 0; t < n_tok; ++t) m.a[t].q8_mixed = nullptr;
    m.xn = xn_scratch;
    m.T = n_tok;
    strata::rt::Stream st = (strata::rt::Stream) stream;
    if (a[0].q8_down != nullptr && a[0].q8_up != nullptr) {   // inject: Q8_0 copy, or the BF16 rows
        launch_q8(m, xn_scratch, st, stamp_buf, stamp_i0);   // S23 experiment: STRATA_HC_Q8=1
        const strata::rt::Error eq = strata::rt::last_error();
        if (eq != strata::rt::Ok) {
            std::fprintf(stderr, "fused_gr_read_multi q8: %s\n", strata::rt::error_string(eq));
            std::exit(1);
        }
        return q8;
    }
    if (a[0].s_down == nullptr && a[0].s_up == nullptr && hc_bf16tc_native_on()) {
        launch_bf16tc_native(m, xn_scratch, st, stamp_buf, stamp_i0);
        const strata::rt::Error eb = strata::rt::last_error();
        if (eb != strata::rt::Ok) {
            std::fprintf(stderr, "fused_gr_read_multi bf16tc: %s\n", strata::rt::error_string(eb));
            std::exit(1);
        }
        return q8;
    }
    if (rdna_gr_enabled() && !(q8 && a[0].q8_cnt == nullptr)) {
        rdna_gr_read_multi(m.a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
        const strata::rt::Error er = strata::rt::last_error();
        if (er != strata::rt::Ok) {
            std::fprintf(stderr, "fused_gr_read_multi rdna: %s\n", strata::rt::error_string(er));
            std::exit(1);
        }
        return q8;
    }
    // the two-kernel read above (another summation order): STRATA_GR_V3=0 / 1, unset = gr_v3_default_on (a 12.0 card with > 13 GiB)
    static const int v3_env = [] { const char* v = std::getenv("STRATA_GR_V3"); return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    static int split3[64] = {};   // per device: 0 = not decided yet, 1 / 2 = column halves S, -1 = does not fit
    int dev3 = 0;
    strata::rt::get_device(&dev3);
    const bool v3 = v3_env >= 0 ? v3_env == 1 : gr_v3_default_on(dev3);
    if (v3) {
        if (dev3 >= 0 && dev3 < 64 && split3[dev3] == 0) {
            int optin = 0;
            strata::rt::device_get_attribute(&optin, strata::rt::DeviceAttr::MaxSharedMemoryPerBlockOptin, dev3);
            const int limit = optin > 0 ? optin : 48 * 1024;
            const int need1 = (int) (kFusedGrMaxT * N * sizeof(float)), need6 = (int) (6 * N * sizeof(float)),
                      need5 = (int) (5 * N * sizeof(float)), need2 = need1 / 2;
            int split = -1;
            if (need1 <= limit &&
                (strata::rt::Ok) == strata::rt::Ok &&
                (strata::rt::Ok) == strata::rt::Ok &&
                (strata::rt::Ok) == strata::rt::Ok) {
                if (kFusedGrMaxT >= 8) {   // the exact 7- and 8-token instantiations (STRATA_GR_R2: rows per warp 1 / 2 / 4)
                    const int need7 = (int) (7 * N * sizeof(float)), need8 = (int) (8 * N * sizeof(float));
                    (strata::rt::Ok);
                    (strata::rt::Ok);
                    (strata::rt::Ok);
                    (strata::rt::Ok);
                    (strata::rt::Ok);
                    (strata::rt::Ok);
                    (strata::rt::Ok);
                    (strata::rt::Ok);
                }
                (strata::rt::Ok);
                (strata::rt::Ok);
                (strata::rt::Ok);
                (strata::rt::Ok);
                (strata::rt::Ok);
                (strata::rt::Ok);
                (strata::rt::Ok);
                (strata::rt::Ok);
                split = 1;
            } else if (need2 <= limit)
                // #375 (kenh0u): the S = 2 split (a 64 KB opt-in card: Turing) disagrees with itself in gr_parity
                // (graph replay vs direct call) - such a card keeps the default read until that split is fixed
                std::fprintf(stderr, "strata: STRATA_GR_V3=1 needs the two-half split on this card, which fails its "
                                     "checks (#375): the default read is used\n");
            strata::rt::last_error();   // drop any error the attempts left behind
            split3[dev3] = split;
        }
    }
    const int split = v3 && dev3 >= 0 && dev3 < 64 && a[0].s_down == nullptr && a[0].s_up == nullptr ? split3[dev3] : -1;
    if (split > 0) {   // 2 kernels; scratch = partials + sums of squares
        float* part = xn_scratch;
        float* ssg = xn_scratch + (size_t) n_tok * HC * 2 * PR;   // room for S = 2
        strata::dispatch::kernel(strata::dispatch::kHc, 20 + split, 0, N, LR, n_tok);   // BW-MEASURE: the stream-split (v3) bf16 read; it declines Q8 weights (s_down set)
        const size_t sm = (size_t) n_tok * (N / split) * sizeof(float);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        const int pfm = g_v3_pf_force >= 0 ? g_v3_pf_force : v3_pf_mask();
        if (split == 2)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / WARPS + 1, HC * 2))), ::strata::rt::to_dim3((THREADS)), (size_t)(sm), (::strata::rt::Stream)(st), m, part, ssg);
        else if ((pfm & 128) != 0 && n_tok >= 5 && gr_down_rb_dispatch_k<2>(n_tok, m, part, ssg, st)) {}
        else if ((pfm & 256) != 0 && gr_down_rb_dispatch_k<4>(n_tok, m, part, ssg, st)) {}
        else if (((pfm >> 4) & 3) == 1 && gr_down_r2_dispatch_k<2>(n_tok, m, part, ssg, st)) {}
        else if (((pfm >> 4) & 3) == 2 && gr_down_r2_dispatch_k<4>(n_tok, m, part, ssg, st)) {}
        else if ((pfm & 3) != 0 && gr_down_pf_dispatch(pfm & 3, n_tok, m, part, ssg, st)) {}
        else if (n_tok == 1)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / WARPS + 1, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(sm), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 2)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / WARPS + 1, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(sm), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 3)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / WARPS + 1, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(sm), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 4)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / WARPS + 1, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(sm), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 5 && gr_r2() == 2)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / (WARPS * 2) + 1, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(sm), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 5)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / WARPS + 1, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(sm), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 6 && gr_r2() == 2)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / (WARPS * 2) + 1, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(sm), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 6)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / WARPS + 1, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(sm), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() == 2)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / (WARPS * 2) + 1, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(sm), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() == 4)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / (WARPS * 4) + 1, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(sm), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() == 1)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / WARPS + 1, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(sm), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() == 2)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / (WARPS * 2) + 1, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(sm), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() == 4)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / (WARPS * 4) + 1, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(sm), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() == 1)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / WARPS + 1, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(sm), (::strata::rt::Stream)(st), m, part, ssg);
        else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_v3_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(LR / WARPS + 1, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(sm), (::strata::rt::Stream)(st), m, part, ssg);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
        if (split == 2)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_v3_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
        else if (((pfm >> 2) & 3) != 0 && gr_up_pf_dispatch((pfm >> 2) & 3, n_tok, m, part, ssg, st)) {}
        else if (n_tok == 1)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_v3_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 2)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_v3_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 3)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_v3_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 4)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_v3_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 5)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_v3_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 6)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_v3_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() > 0)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_v3_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() > 0)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_v3_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
        else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_v3_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m, part, ssg);
        const strata::rt::Error e3 = strata::rt::last_error();
        if (e3 != strata::rt::Ok) {
            std::fprintf(stderr, "fused_gr_read_multi v3: %s\n", strata::rt::error_string(e3));
            std::exit(1);
        }
        return false;   // the v3 read: no q8_1 (the caller quantizes)
    }
    // gfx906, opt-in STRATA_GR_SPLIT=1: the latency-hidden norm/up (STRATA_GR_FAST) with the K-split down (~3% faster
    // per verify window).  Its fixed-order finish sums the K slices in another order than the single-token
    // fused_gr_read, so the multi-token read is then no longer bitwise equal to T single-token calls (gr_parity's
    // contract); off by default for that reason.
    static const bool split_on = std::getenv("STRATA_GR_SPLIT") && std::string(std::getenv("STRATA_GR_SPLIT")) == "1";
    if (split_on && a[0].s_down == nullptr) {   // its K-split down reads bf16 rows (not STRATA_HC_REQ8)
        const bool fast = gr_fast();
        // the split fast norm (one block per token x stream, bitwise the same sums) is faster than gr_norm_fast_kernel
        if (fast && norm_fast_on())  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_norm_split_fast_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) n_tok, HC))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m);
        else if (fast)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_norm_fast_kernel_v0), ::strata::rt::to_dim3((n_tok)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m);
        else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_norm_multi_kernel"), ::strata::rt::to_dim3((n_tok)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        const bool fuse = fast && gr_fuse_on();
        m.fuse = fuse;
        const size_t dsm = (size_t) n_tok * GS_SL * sizeof(float);
        if (gr_w9_on()) {
            constexpr int W9B = (GS_ROWS + 9 - 1) / 9;
            if (fuse)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_split_kernel_v0<9, true>), ::strata::rt::to_dim3((strata::rt::Dim3(W9B, GS_S))), ::strata::rt::to_dim3((9 * 64)), (size_t)(dsm), (::strata::rt::Stream)(st), m);
            else  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_split_kernel_v0<9, false>), ::strata::rt::to_dim3((strata::rt::Dim3(W9B, GS_S))), ::strata::rt::to_dim3((9 * 64)), (size_t)(dsm), (::strata::rt::Stream)(st), m);
        } else {
            if (fuse)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_split_kernel_v0<8, true>), ::strata::rt::to_dim3((strata::rt::Dim3(DOWN_BLOCKS + 1, GS_S))), ::strata::rt::to_dim3((8 * 64)), (size_t)(dsm), (::strata::rt::Stream)(st), m);
            else  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_split_kernel_v0<8, false>), ::strata::rt::to_dim3((strata::rt::Dim3(DOWN_BLOCKS + 1, GS_S))), ::strata::rt::to_dim3((8 * 64)), (size_t)(dsm), (::strata::rt::Stream)(st), m);
        }
        if (fuse) {
            // the fast up kernel finishes the slice sums itself (lo / inject_out): one launch fewer
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
             ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_up_fast_kernel_v0), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m);
        } else {
             ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_finish_kernel_v0), ::strata::rt::to_dim3(((unsigned) ((n_tok * GS_ROWS + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), m);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
            if (fast)  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_up_fast_kernel_v0), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m);
            else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_up_multi_kernel"), ::strata::rt::to_dim3((UPM_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), m);
        }
        const strata::rt::Error e = strata::rt::last_error();
        if (e != strata::rt::Ok) {
            std::fprintf(stderr, "fused_gr_read_multi: %s\n", strata::rt::error_string(e));
            std::exit(1);
        }
        return false;   // the gfx906 STRATA_GR_SPLIT read: no q8_1 (the caller quantizes), like the v3 path above
    }
    // the default read (STRATA_GR_V3 unset): v1, or the bitwise-equal v2 / v3 this card's check accepted
    launch_multi(m, fused_gr_variant(), st, stamp_buf, stamp_i0);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "fused_gr_read_multi: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
    return q8;
}

// The multi read for a window of up to kFusedGrWideT tokens.  Up to kFusedGrMaxT tokens it is the read above untouched
// (the same kernels, the same bits).  A wider window (9..16 rows: the batch groups of a four-card split) is read in
// slices of at most kFusedGrMaxT tokens, in order on the stream.  Every token's outputs are strictly its own (no value
// crosses tokens), so the slices are bitwise the one wide read; the cost is the hyper-connection weights read once per
// slice.  The STRATA_QFUSE counters belong to token 0: each slice's first token carries them (the kernels zero them
// again for the next launch); the profile stamps are the first slice's.
void fused_gr_v3_pf(int mask) { g_v3_pf_force = mask; }
// The bench only: registers, spills, shared memory and resident blocks a multiprocessor of the v3 kernels (T = 4) on the current card, one line each.
void fused_gr_v3_print_resources() {
    std::printf("gr_v3 resources: not printed on HIP\n");
    return;
}

// ================================ Single-Pass Wide Q8 Hyper-Connection (T = 9..32) ================================
// Avoids 2x-4x repeated reads of w_down & w_up at T=16..32 by running 1 norm+quant pass, 1 dense_i8_tc_mmvq(Q8_0)
// pass for w_down, 1 dense_i8_tc_mmvq(Q8_0) pass for w_up, and 1 fused mix+Q8_1 pass! (STRATA_HC_WIDE=0 disables.)
namespace {
struct WideGrQ81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(WideGrQ81Block) == 36, "Q8_1 block size");

constexpr int kWideDownKS = 8;

struct WideGrScratch {
    uint8_t* xn_q8 = nullptr;   // kFusedGrWideT * (D / 32) * 36
    uint8_t* lo_q8 = nullptr;   // kFusedGrWideT * (LR / 32) * 36
    float* u_buf = nullptr;     // kFusedGrWideT * D
    float* down_part = nullptr; // kWideDownKS * kFusedGrWideT * LR
    uint32_t* bar = nullptr;    // 64 uint32s (4 cache-line-isolated monotonic barrier counters for fused_gr_coop_r97_kernel)
    uint32_t* bar_exact = nullptr; // 64 uint32s (separate barrier bank for fused_gr_coop_exact_r97_kernel — #10247)
    bool attempted = false;
};
WideGrScratch g_wide_gr_scr[64];

static void wide_gr_ensure_scratch(int dev) {
    if (dev < 0 || dev >= 64) return;
    WideGrScratch& s = g_wide_gr_scr[dev];
    if (s.xn_q8 != nullptr || s.attempted) return;
    s.attempted = true;
    const size_t b_xn = (size_t) kFusedGrWideT * (size_t) (D / 32) * 36u;
    const size_t b_lo = (size_t) kFusedGrWideT * (size_t) (LR / 32) * 36u;
    const size_t b_u  = (size_t) (STRATA_VERIFY_MAX_T > kFusedGrWideT ? STRATA_VERIFY_MAX_T : kFusedGrWideT) * (size_t) D * sizeof(float);
    const size_t b_dp = std::max<size_t>((size_t) kWideDownKS * (size_t) kFusedGrWideT, (size_t) 32u * 16u) * (size_t) (LR + HC) * sizeof(float);
    if (strata::rt::malloc(&s.xn_q8, b_xn) != strata::rt::Ok ||
        strata::rt::malloc(&s.lo_q8, b_lo) != strata::rt::Ok ||
        strata::rt::malloc(&s.u_buf, b_u) != strata::rt::Ok ||
        strata::rt::malloc(&s.down_part, b_dp) != strata::rt::Ok ||
        strata::rt::malloc(&s.bar, 64u * sizeof(uint32_t)) != strata::rt::Ok ||
        strata::rt::malloc(&s.bar_exact, 64u * sizeof(uint32_t)) != strata::rt::Ok) {
        if (s.xn_q8) strata::rt::free(s.xn_q8);
        if (s.lo_q8) strata::rt::free(s.lo_q8);
        if (s.u_buf) strata::rt::free(s.u_buf);
        if (s.down_part) strata::rt::free(s.down_part);
        if (s.bar) strata::rt::free(s.bar);
        if (s.bar_exact) strata::rt::free(s.bar_exact);
        s.xn_q8 = nullptr; s.lo_q8 = nullptr; s.u_buf = nullptr; s.down_part = nullptr; s.bar = nullptr; s.bar_exact = nullptr;
        (void) strata::rt::last_error();
    } else {
        (void) strata::rt::memset(s.bar, 0, 64u * sizeof(uint32_t));
        (void) strata::rt::memset(s.bar_exact, 0, 64u * sizeof(uint32_t));
    }
}

// K-split Coalesced uint4 SMEM INT8 Tensor Core GEMM for HC w_down [LR=256, D=8192] (Q8_0) x xn_q8 [T, D] (Q8_1):
// Launches (LR/16) * 8 = 128 CTAs (256 threads) — reads q8_down ONCE coalesced via uint4 for ALL T <= 64 tokens!











static bool fused_gr_q8_wide(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                             unsigned long long* stamp_buf, int stamp_i0, bool* out_q8) {
    if (!strata::core::r9700_q4_hc_wide() || n_tok < strata::core::r9700_q4_hc_wide_min_t() || n_tok > 64) return false;
    if (a[0].q8_down == nullptr || a[0].q8_up == nullptr || a[0].lo == nullptr ||
        (D % 32) != 0 || (LR % 32) != 0 || (N % 256) != 0 || !dense_i8_tc_supported() || !dense_i8_tc_type_ok(8)) return false;
    const bool apply = a[0].apply;
    const bool has_inj = (a[0].q8_inject != nullptr || a[0].w_inject != nullptr) && a[0].inject_out != nullptr;
    const bool want_q8 = a[0].q8_mixed != nullptr;
    constexpr size_t kQ8RowBytes = (size_t) (N / 32) * 36u;
    for (int t = 0; t < n_tok; ++t) {
        if (a[t].apply != apply || a[t].q8_down != a[0].q8_down || a[t].q8_up != a[0].q8_up ||
            a[t].w_norm != a[0].w_norm || a[t].eps != a[0].eps) return false;
        if (a[t].R != a[0].R + (size_t) t * D || a[t].mixed != a[0].mixed + (size_t) t * N ||
            a[t].lo != a[0].lo + (size_t) t * LR || a[t].rs != a[0].rs + (size_t) t * HC) return false;
        if (apply && (a[t].R_out != a[0].R_out + (size_t) t * D ||
                      a[t].bo_prev != a[0].bo_prev + (size_t) t * N ||
                      a[t].inj_prev != a[0].inj_prev + (size_t) t * HC)) return false;
        if (has_inj && a[t].inject_out != a[0].inject_out + (size_t) t * HC) return false;
        if (want_q8 && a[t].q8_mixed != a[0].q8_mixed + (size_t) t * kQ8RowBytes) return false;
        if (!want_q8 && a[t].q8_mixed != nullptr) return false;
    }
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok || dev < 0 || dev >= 64) return false;
    strata::rt::Stream st = (strata::rt::Stream) stream;
    if (g_wide_gr_scr[dev].xn_q8 == nullptr) {
        strata::rt::CaptureStatus cap_st = strata::rt::CaptureStatusNone;
        if (strata::rt::stream_is_capturing(st, &cap_st) == strata::rt::Ok && cap_st == strata::rt::CaptureStatusNone)
            wide_gr_ensure_scratch(dev);
    }
    WideGrScratch& scr = g_wide_gr_scr[dev];
    if (scr.xn_q8 == nullptr || scr.lo_q8 == nullptr || scr.u_buf == nullptr) return false;
    if (strata::rt::peek_error() != strata::rt::Ok) return false;

    static const int down_ks_env = [] {
        const char* v = std::getenv("STRATA_HC_WIDE_DOWN_KS");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 1;
    }();
    (void) down_ks_env;
    const bool use_down_ks = false;

    auto* xn_q8 = reinterpret_cast<WideGrQ81Block*>(scr.xn_q8);
    auto* lo_q8 = reinterpret_cast<WideGrQ81Block*>(scr.lo_q8);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_wide_norm_q8_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(HC, (unsigned) n_tok))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), a[0].R, a[0].R_out, a[0].bo_prev, a[0].inj_prev, apply, a[0].w_norm, a[0].eps,
        a[0].rs, xn_scratch, xn_q8);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
    {
        if (!dense_i8_tc_mmvq(8, a[0].q8_down, scr.xn_q8, a[0].lo, D, LR, n_tok, stream))
            throw std::runtime_error("fused_gr_q8_wide: dense_i8_tc_mmvq(q8_down) failed after residual update");
    }
    if (has_inj) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_wide_inject_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(HC, (unsigned) n_tok))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), xn_scratch, a[0].q8_inject, a[0].w_inject, a[0].inject_out, n_tok);
    }
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_wide_silu_q8_kernel"), ::strata::rt::to_dim3(((unsigned) n_tok)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), a[0].lo, use_down_ks ? scr.down_part : nullptr, n_tok, lo_q8);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
    if (!dense_i8_tc_mmvq(8, a[0].q8_up, scr.lo_q8, scr.u_buf, LR, D, n_tok, stream))
        throw std::runtime_error("fused_gr_q8_wide: dense_i8_tc_mmvq(q8_up) failed after residual update");
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_wide_mix_q8_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(N / 256, (unsigned) n_tok))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), xn_scratch, scr.u_buf, a[0].mixed, want_q8 ? reinterpret_cast<WideGrQ81Block*>(a[0].q8_mixed) : nullptr);
    if (out_q8) *out_q8 = want_q8;
    return true;
}

}  // namespace





bool gr_pair_image(int device) {
    (void)device;
    return false;
}

bool fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf,
                         int stamp_i0) {
    return fused_gr_read_planned({},a,n_tok,xn_scratch,stream,stamp_buf,stamp_i0);
}

bool fused_gr_read_planned(cuda_provider::GrSchedule schedule,const FusedGrArgs* a,int n_tok,
                          float* xn_scratch,void* stream,unsigned long long* stamp_buf,int stamp_i0) {
    (void)schedule;
    if (n_tok >= strata::core::r9700_q4_hc_wide_min_t() && n_tok <= kFusedGrWideT &&
        a != nullptr && xn_scratch != nullptr && strata::core::r9700_q4_hc_wide()) {
        bool q8_r97 = false;
        if (fused_gr_q8_wide(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, &q8_r97)) return q8_r97;
    }
    if (n_tok <= kFusedGrMaxT) return fused_gr_read_multi_slice(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    if (n_tok > kFusedGrWideT || a == nullptr || xn_scratch == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments (%d tokens)\n", n_tok);
        std::exit(1);
    }
    const bool cuda_kqp_exact = false;
    bool q8 = false;
    if (!cuda_kqp_exact && n_tok <= 64) {
        if (fused_gr_q8_wide(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, &q8)) return q8;
    } else if (!cuda_kqp_exact) {
        // Chunk >64 tokens safely: if c0=0 runs fused_gr_q8_wide(64) (which may apply residual in-place),
        // handle any remaining chunk (including a <= kFusedGrMaxT tail) without ever re-running c0=0.
        bool q8_0 = false;
        if (fused_gr_q8_wide(a, 64, xn_scratch, stream, stamp_buf, stamp_i0, &q8_0)) {
            bool all_q8 = q8_0;
            for (int c0 = 64; c0 < n_tok; c0 += 64) {
                const int ct = n_tok - c0 < 64 ? n_tok - c0 : 64;
                bool q8_s = false;
                if (ct > kFusedGrMaxT && fused_gr_q8_wide(a + c0, ct, xn_scratch + (size_t) c0 * D, stream, nullptr, stamp_i0, &q8_s)) {
                    all_q8 = all_q8 && q8_s;
                } else {
                    for (int k0 = 0; k0 < ct; k0 += kFusedGrMaxT) {
                        const int kt = ct - k0 < kFusedGrMaxT ? ct - k0 : kFusedGrMaxT;
                        FusedGrArgs s[kFusedGrMaxT];
                        for (int k = 0; k < kt; ++k) s[k] = a[c0 + k0 + k];
                        s[0].q8_cnt = a[0].q8_cnt;
                        all_q8 = fused_gr_read_multi_slice(s, kt, xn_scratch + (size_t) (c0 + k0) * D, stream, nullptr, stamp_i0) && all_q8;
                    }
                }
            }
            return all_q8;
        }
    }
    for (int c0 = 0; c0 < n_tok; c0 += kFusedGrMaxT) {
        const int ct = n_tok - c0 < kFusedGrMaxT ? n_tok - c0 : kFusedGrMaxT;
        FusedGrArgs s[kFusedGrMaxT];
        for (int k = 0; k < ct; ++k) s[k] = a[c0 + k];
        s[0].q8_cnt = a[0].q8_cnt;
        q8 = fused_gr_read_multi_slice(s, ct, xn_scratch + (size_t) c0 * D, stream, c0 == 0 ? stamp_buf : nullptr, stamp_i0);
    }
    return q8;
}

// STRATA_HC_Q8 on a bf16 pack: one warp a Q8_0 block, ggml's reference rounding (d = amax / 127 as fp16, q = round(x * (1 / d)))




bool fused_gr_hc_soa128_enabled() {
    return false;
}

bool fused_gr_hc_soa128_repack_inplace(uint8_t* q8_dev, int64_t ne0, int64_t ne1, bool is_up, void* stream) {
    (void) q8_dev; (void) ne0; (void) ne1; (void) is_up; (void) stream;
    return false;
}

void fused_gr_hc_soa128_unregister(const void* q8_dev) {
    (void) q8_dev;
}

void fused_gr_dequant_q8_0(const uint8_t* q8, uint16_t* bf16, int64_t n_blocks, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_dequant_q8_0_kernel"), ::strata::rt::to_dim3(((unsigned) ((n_blocks + 7) / 8))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), q8, bf16, n_blocks);
}

void fused_gr_quantize_q8_0(const uint16_t* bf16, uint8_t* out, int64_t n_blocks, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_quantize_q8_0_kernel"), ::strata::rt::to_dim3(((unsigned) ((n_blocks + 7) / 8))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), bf16, out, n_blocks);
}

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return n_embd == N && hc == HC && hc_lr == LR;
}

void fused_gr_read(const FusedGrArgs& a, void* stream) {
    if (!a.R || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs || !a.mixed ||
        (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev || !a.R_out)) ||
        (a.apply && a.inj_prev == a.inject_out)) {
        std::fprintf(stderr, "fused_gr_read: invalid arguments\n");
        std::exit(1);
    }
    strata::rt::Stream st = (strata::rt::Stream) stream;
    constexpr size_t down_smem = kDownDynXn ? (size_t) D * 4 : 0;
    if (kDownDynXn) {
        static bool done[64] = {};   // the attribute belongs to each device, not the process (a layer split runs this on several cards)
        set_attr_once_per_device(done, [] {
            (strata::rt::Ok);
            (strata::rt::Ok);
        });
    }
    if (a.s_down != nullptr) {   // STRATA_HC_REQ8
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_kernel_v0<true>), ::strata::rt::to_dim3((DOWN_BLOCKS + 1)), ::strata::rt::to_dim3((THREADS)), (size_t)(down_smem), (::strata::rt::Stream)(st), a);
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_up_kernel_v0<true>), ::strata::rt::to_dim3((UP_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), a);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_down_kernel_v0<false>), ::strata::rt::to_dim3((DOWN_BLOCKS + 1)), ::strata::rt::to_dim3((THREADS)), (size_t)(down_smem), (::strata::rt::Stream)(st), a);
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_up_kernel_v0<false>), ::strata::rt::to_dim3((UP_BLOCKS)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), a);
    }
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "fused_gr_read: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
}


namespace {

/// The plain read, split, staged and (for one token) the single-token read on random bf16 weights and random inputs,
/// 1..8 tokens, with and without the pending write; every output of split and staged compared with the plain read's
/// bit for bit (and the plain read's with the single-token read's).  `why[v]` gets the first difference of variant
/// v; false if the check itself could not run.  With `v70` (CUDA, STRATA_GR_V70=1 on a Volta card) the token-split
/// read also runs under each of the three variants and is compared bit for bit with that variant's default read at
/// every token count: *v70 = 2 when all agree, 1 when one differs or the check failed (`v70_why`), 0 when not run.
bool fused_gr_selftest(bool ok_variant[4], std::string why[4], int* v70 = nullptr, std::string* v70_why = nullptr) {
    constexpr int TM = kFusedGrMaxT;
    constexpr int NV = 7;   // sets: 0 = plain, 1 = split, 2 = staged, 3 = single-token, 4..6 = STRATA_GR_V70 under 0..2
    const bool chk70 = false;
    const int nv = chk70 ? NV : 4;                    // the V70 sets only when that read is checked
    if (v70 != nullptr) *v70 = 0;
    std::mt19937 rng(20260930u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_down((size_t) LR * D), h_up((size_t) D * LR), h_inj((size_t) HC * D);
    std::vector<float> h_norm(D), h_R((size_t) TM * D), h_bo((size_t) TM * N), h_ip((size_t) TM * HC);
    for (auto& w : h_down) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_up) w = bf16_from_f32(0.05f * nd(rng));
    for (auto& w : h_inj) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_norm) w = 1.0f + 0.1f * nd(rng);
    for (auto& x : h_R) x = nd(rng);
    for (auto& x : h_bo) x = 0.5f * nd(rng);
    for (auto& x : h_ip) x = 2.0f * nd(rng);
    for (int v = 0; v < 4; ++v) { ok_variant[v] = v == 1; why[v].clear(); }

    const size_t n_set = (size_t) TM * (D + D + LR + HC + HC + N);   // R_out, xn, lo, rs, inject, mixed (floats)
    const size_t bytes = h_down.size() * 2 + h_up.size() * 2 + h_inj.size() * 2 +
                         (h_norm.size() + h_R.size() + h_bo.size() + h_ip.size() + nv * n_set) * 4 + 32 * 256;
    uint8_t* base = nullptr;
    if (strata::rt::malloc((void**) &base, bytes) != strata::rt::Ok) {
        strata::rt::last_error();
        why[0] = "no room for the check (" + std::to_string(bytes >> 20) + " MiB)";
        if (chk70) {
            *v70 = 1;
            if (v70_why != nullptr) *v70_why = "the check could not run (" + why[0] + ")";
        }
        return false;
    }
    size_t off = 0;
    auto take = [&](size_t b) { void* p = base + off; off += (b + 255) / 256 * 256; return p; };
    uint16_t* d_down = (uint16_t*) take(h_down.size() * 2);
    uint16_t* d_up = (uint16_t*) take(h_up.size() * 2);
    uint16_t* d_inj = (uint16_t*) take(h_inj.size() * 2);
    float* d_norm = (float*) take(h_norm.size() * 4);
    float* d_R = (float*) take(h_R.size() * 4);
    float* d_bo = (float*) take(h_bo.size() * 4);
    float* d_ip = (float*) take(h_ip.size() * 4);
    struct Set { float *R_out, *xn, *lo, *rs, *inj, *mixed; } set[NV] = {};
    for (int v = 0; v < nv; ++v) {
        Set& x = set[v];
        x.R_out = (float*) take((size_t) TM * D * 4); x.xn = (float*) take((size_t) TM * D * 4);
        x.lo = (float*) take((size_t) TM * LR * 4); x.rs = (float*) take((size_t) TM * HC * 4);
        x.inj = (float*) take((size_t) TM * HC * 4); x.mixed = (float*) take((size_t) TM * N * 4);
    }
    strata::rt::Stream st = nullptr;
    bool ok = off <= bytes && strata::rt::stream_create(&st, strata::rt::StreamNonBlocking) == strata::rt::Ok &&
              strata::rt::memcpy_async(d_down, h_down.data(), h_down.size() * 2, strata::rt::CopyHostToDevice, st) == strata::rt::Ok &&
              strata::rt::memcpy_async(d_up, h_up.data(), h_up.size() * 2, strata::rt::CopyHostToDevice, st) == strata::rt::Ok &&
              strata::rt::memcpy_async(d_inj, h_inj.data(), h_inj.size() * 2, strata::rt::CopyHostToDevice, st) == strata::rt::Ok &&
              strata::rt::memcpy_async(d_norm, h_norm.data(), h_norm.size() * 4, strata::rt::CopyHostToDevice, st) == strata::rt::Ok &&
              strata::rt::memcpy_async(d_R, h_R.data(), h_R.size() * 4, strata::rt::CopyHostToDevice, st) == strata::rt::Ok &&
              strata::rt::memcpy_async(d_bo, h_bo.data(), h_bo.size() * 4, strata::rt::CopyHostToDevice, st) == strata::rt::Ok &&
              strata::rt::memcpy_async(d_ip, h_ip.data(), h_ip.size() * 4, strata::rt::CopyHostToDevice, st) == strata::rt::Ok;
    if (!ok) why[0] = "setting up the check failed";
    std::vector<float> h1, h2;
    // true when equal; false with the first difference in `w` (or a read-back failure in `ok`)
    auto same = [&](const float* d1, const float* d2, size_t n, const char* what, int T, int apply, std::string& w) {
        h1.resize(n);
        h2.resize(n);
        if (strata::rt::memcpy_async(h1.data(), d1, n * 4, strata::rt::CopyDeviceToHost, st) != strata::rt::Ok ||
            strata::rt::memcpy_async(h2.data(), d2, n * 4, strata::rt::CopyDeviceToHost, st) != strata::rt::Ok ||
            strata::rt::stream_sync(st) != strata::rt::Ok) {
            why[0] = "reading back the check failed";
            ok = false;
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            uint32_t u1, u2;
            std::memcpy(&u1, &h1[i], 4);
            std::memcpy(&u2, &h2[i], 4);
            if (u1 != u2) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "%s differs for %d token(s)%s at %zu (%08x, not %08x)", what, T,
                              apply ? " with the pending write" : "", i, u2, u1);
                w = buf;
                return false;
            }
        }
        return true;
    };
    auto all_same = [&](const Set& s1, const Set& s2, int T, int apply, std::string& w) {
        return same(s1.lo, s2.lo, (size_t) T * LR, "lo", T, apply, w) &&
               same(s1.rs, s2.rs, (size_t) T * HC, "rs", T, apply, w) &&
               same(s1.inj, s2.inj, (size_t) T * HC, "inject", T, apply, w) &&
               same(s1.mixed, s2.mixed, (size_t) T * N, "mixed", T, apply, w) &&
               same(s1.R_out, s2.R_out, (size_t) T * D, "R", T, apply, w);
    };
    ok_variant[2] = ok_variant[3] = ok;
    bool single_ok = ok;
    bool ok70 = ok;
    std::string w70;
    for (int apply = 0; apply < 2 && ok; ++apply) {
        for (int T = 1; T <= TM && ok; ++T) {
            FusedGrArgs a[NV][TM];
            for (int v = 0; v < nv; ++v) {
                const size_t span = (size_t) ((uint8_t*) (set[v].mixed + (size_t) TM * N) - (uint8_t*) set[v].R_out);
                ok = ok && strata::rt::memset_async(set[v].R_out, 0xFF, span, st) == strata::rt::Ok;   // the whole set
                for (int k = 0; k < T; ++k) {
                    FusedGrArgs& x = a[v][k];
                    x.R = d_R + (size_t) k * D; x.R_out = set[v].R_out + (size_t) k * D; x.apply = apply != 0;
                    x.bo_prev = d_bo + (size_t) k * N; x.inj_prev = d_ip + (size_t) k * HC;
                    x.w_norm = d_norm; x.w_down = d_down; x.w_up = d_up; x.w_inject = d_inj; x.eps = 1e-6f;
                    x.lo = set[v].lo + (size_t) k * LR; x.rs = set[v].rs + (size_t) k * HC;
                    x.inject_out = set[v].inj + (size_t) k * HC; x.mixed = set[v].mixed + (size_t) k * N;
                }
            }
            for (int v = 0; v < 3; ++v) {
                GrMulti m;
                for (int k = 0; k < T; ++k) m.a[k] = a[v][k];
                m.xn = set[v].xn;
                m.T = T;
                launch_multi(m, v + 1, st, nullptr, 0, false);   // the default read, never the STRATA_GR_V70 one
            }
            for (int v = 4; v < nv; ++v) {                      // STRATA_GR_V70 under plain / split / staged
                GrMulti m;
                for (int k = 0; k < T; ++k) m.a[k] = a[v][k];
                m.xn = set[v].xn;
                m.T = T;
                launch_multi(m, v - 3, st, nullptr, 0, true);
            }
            if (T == 1) fused_gr_read(a[3][0], st);
            if (strata::rt::last_error() != strata::rt::Ok || strata::rt::stream_sync(st) != strata::rt::Ok) {
                why[0] = "a kernel of the check failed";
                ok = false;
                break;
            }
            if (ok_variant[2] && !all_same(set[0], set[1], T, apply, why[2])) ok_variant[2] = false;
            if (ok && ok_variant[3] && !all_same(set[0], set[2], T, apply, why[3])) ok_variant[3] = false;
            if (ok && T == 1 && single_ok && !all_same(set[3], set[0], T, apply, why[1])) single_ok = false;
            for (int v = 4; v < nv && ok && ok70; ++v)
                if (!all_same(set[v - 4], set[v], T, apply, w70)) {
                    static const char* const vname[3] = {"plain", "split", "staged"};
                    w70 = std::string("under the ") + vname[v - 4] + " read: " + w70;
                    ok70 = false;
                }
        }
    }
    if (chk70) {
        *v70 = ok && ok70 ? 2 : 1;
        if (v70_why != nullptr) *v70_why = ok ? w70 : "the check could not run (" + why[0] + ")";
    }
    if (!single_ok && ok) {                            // the plain read itself disagrees with the single-token read
        why[2] = why[3] = "the plain read differs from the single-token read: " + why[1];
        ok_variant[2] = ok_variant[3] = false;
    }
    if (st != nullptr) {
        strata::rt::stream_sync(st);
        strata::rt::stream_destroy(st);
    }
    strata::rt::free(base);
    strata::rt::last_error();
    if (!ok) ok_variant[2] = ok_variant[3] = false;
    return ok;
}

}  // namespace

namespace {

// HIP, the rdna read enabled (STRATA_GR_RDNA=1 / STRATA_HIP_FAST_DEC=1 on gfx11/gfx12): its down is split-K and folded in
// another order than the plain read, so it cannot be checked bit for bit like the split/staged variants. Checked here with a
// tolerance on 1..4 tokens, the pending write off and on: a direct call, and the same call replayed from a captured graph
// (the way the decode loop runs it), each against the plain read on the same inputs. Returns 2 = passed, 1 = could not run
// (the read stays on, as before), 0 = disagrees (the caller marks the card: the default read runs).
int rdna_gr_check(int dev, std::string* why) {
    constexpr int TM = 4;
    std::mt19937 rng(20261204u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_down((size_t) LR * D), h_up((size_t) D * LR), h_inj((size_t) HC * D);
    std::vector<float> h_norm(D), h_R((size_t) TM * D), h_bo((size_t) TM * N), h_ip((size_t) TM * HC);
    for (auto& w : h_down) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_up) w = bf16_from_f32(0.05f * nd(rng));
    for (auto& w : h_inj) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_norm) w = 1.0f + 0.1f * nd(rng);
    for (auto& x : h_R) x = nd(rng);
    for (auto& x : h_bo) x = 0.5f * nd(rng);
    for (auto& x : h_ip) x = 2.0f * nd(rng);

    const size_t n_set = (size_t) TM * (D + D + LR + HC + HC + N);   // R_out, xn, lo, rs, inject, mixed (floats)
    const size_t bytes = h_down.size() * 2 + h_up.size() * 2 + h_inj.size() * 2 +
                         (h_norm.size() + h_R.size() + h_bo.size() + h_ip.size() + 2 * n_set) * 4 + 32 * 256;
    uint8_t* base = nullptr;
    if (strata::rt::malloc((void**) &base, bytes) != strata::rt::Ok) {
        strata::rt::last_error();
        return 1;
    }
    size_t off = 0;
    auto take = [&](size_t b) { void* p = base + off; off += (b + 255) / 256 * 256; return p; };
    uint16_t* d_down = (uint16_t*) take(h_down.size() * 2);
    uint16_t* d_up = (uint16_t*) take(h_up.size() * 2);
    uint16_t* d_inj = (uint16_t*) take(h_inj.size() * 2);
    float* d_norm = (float*) take(h_norm.size() * 4);
    float* d_R = (float*) take(h_R.size() * 4);
    float* d_bo = (float*) take(h_bo.size() * 4);
    float* d_ip = (float*) take(h_ip.size() * 4);
    struct Set { float *R_out, *xn, *lo, *rs, *inj, *mixed; } set[2] = {};
    for (int v = 0; v < 2; ++v) {
        Set& x = set[v];
        x.R_out = (float*) take((size_t) TM * D * 4); x.xn = (float*) take((size_t) TM * D * 4);
        x.lo = (float*) take((size_t) TM * LR * 4); x.rs = (float*) take((size_t) TM * HC * 4);
        x.inj = (float*) take((size_t) TM * HC * 4); x.mixed = (float*) take((size_t) TM * N * 4);
    }
    strata::rt::Stream st = nullptr;
    const bool setup = off <= bytes && strata::rt::stream_create(&st, strata::rt::StreamNonBlocking) == strata::rt::Ok &&
                       strata::rt::memcpy_async(d_down, h_down.data(), h_down.size() * 2, strata::rt::CopyHostToDevice, st) == strata::rt::Ok &&
                       strata::rt::memcpy_async(d_up, h_up.data(), h_up.size() * 2, strata::rt::CopyHostToDevice, st) == strata::rt::Ok &&
                       strata::rt::memcpy_async(d_inj, h_inj.data(), h_inj.size() * 2, strata::rt::CopyHostToDevice, st) == strata::rt::Ok &&
                       strata::rt::memcpy_async(d_norm, h_norm.data(), h_norm.size() * 4, strata::rt::CopyHostToDevice, st) == strata::rt::Ok &&
                       strata::rt::memcpy_async(d_R, h_R.data(), h_R.size() * 4, strata::rt::CopyHostToDevice, st) == strata::rt::Ok &&
                       strata::rt::memcpy_async(d_bo, h_bo.data(), h_bo.size() * 4, strata::rt::CopyHostToDevice, st) == strata::rt::Ok &&
                       strata::rt::memcpy_async(d_ip, h_ip.data(), h_ip.size() * 4, strata::rt::CopyHostToDevice, st) == strata::rt::Ok;
    int verdict = setup ? 2 : 1;
    if (!setup) *why = "setting up the check failed";
    std::vector<float> h1, h2;
    float worst = 0.0f;
    // 1e-4 relative (1e-4 absolute near zero) on every output; NaN/inf on either side fails
    auto close = [&](const float* d1, const float* d2, size_t n, const char* what, int T, int apply, const char* how) {
        if (!setup) return false;
        h1.resize(n);
        h2.resize(n);
        if (strata::rt::memcpy_async(h1.data(), d1, n * 4, strata::rt::CopyDeviceToHost, st) != strata::rt::Ok ||
            strata::rt::memcpy_async(h2.data(), d2, n * 4, strata::rt::CopyDeviceToHost, st) != strata::rt::Ok ||
            strata::rt::stream_sync(st) != strata::rt::Ok) {
            *why = "reading back the check failed";
            return false;
        }
        float m = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float r = h1[i], p = h2[i];
            if (!std::isfinite(r) || !std::isfinite(p)) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "%s is not finite for %d token(s)%s at %zu (%.9g, not %.9g)%s", what, T,
                              apply ? " with the pending write" : "", i, r, p, how);
                *why = buf;
                return false;
            }
            const float diff = std::fabs(r - p);
            if (diff > m) m = diff;
            if (diff > 1e-4f * std::fmax(1.0f, std::fabs(p))) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "%s differs for %d token(s)%s at %zu (%.9g, not %.9g)%s", what, T,
                              apply ? " with the pending write" : "", i, r, p, how);
                *why = buf;
                return false;
            }
        }
        if (m > worst) worst = m;
        return true;
    };
    for (int apply = 0; apply < 2 && verdict == 2; ++apply) {
        for (int T = 1; T <= TM && verdict == 2; ++T) {
            FusedGrArgs a[2][TM];
            size_t span = 0;
            for (int v = 0; v < 2; ++v) {
                span = (size_t) ((uint8_t*) (set[v].mixed + (size_t) TM * N) - (uint8_t*) set[v].R_out);
                if (strata::rt::memset_async(set[v].R_out, 0xFF, span, st) != strata::rt::Ok) verdict = 0;   // the whole set
                for (int k = 0; k < T; ++k) {
                    FusedGrArgs& x = a[v][k];
                    x.R = d_R + (size_t) k * D; x.R_out = set[v].R_out + (size_t) k * D; x.apply = apply != 0;
                    x.bo_prev = d_bo + (size_t) k * N; x.inj_prev = d_ip + (size_t) k * HC;
                    x.w_norm = d_norm; x.w_down = d_down; x.w_up = d_up; x.w_inject = d_inj; x.eps = 1e-6f;
                    x.lo = set[v].lo + (size_t) k * LR; x.rs = set[v].rs + (size_t) k * HC;
                    x.inject_out = set[v].inj + (size_t) k * HC; x.mixed = set[v].mixed + (size_t) k * N;
                }
            }
            GrMulti m;
            for (int k = 0; k < T; ++k) m.a[k] = a[0][k];
            m.xn = set[0].xn;
            m.T = T;
            launch_multi(m, kHcPlain, st, nullptr, 0, false);
            rdna_gr_read_multi(a[1], T, set[1].xn, st, nullptr, 0);
            if (strata::rt::last_error() != strata::rt::Ok || strata::rt::stream_sync(st) != strata::rt::Ok) {
                if (verdict == 2) *why = "a kernel of the check failed";
                verdict = 0;
                break;
            }
            if (!close(set[1].lo, set[0].lo, (size_t) T * LR, "lo", T, apply, "") ||
                !close(set[1].rs, set[0].rs, (size_t) T * HC, "rs", T, apply, "") ||
                !close(set[1].inj, set[0].inj, (size_t) T * HC, "inject", T, apply, "") ||
                !close(set[1].mixed, set[0].mixed, (size_t) T * N, "mixed", T, apply, "") ||
                (apply != 0 && !close(set[1].R_out, set[0].R_out, (size_t) T * D, "R", T, apply, ""))) {
                verdict = 0;
                break;
            }
            // the same call from a captured graph, the way the decode loop replays it
            strata::rt::Graph g = nullptr;
            strata::rt::GraphExec ge = nullptr;
            bool gok = strata::rt::memset_async(set[1].R_out, 0xFF, span, st) == strata::rt::Ok &&
                       strata::rt::stream_begin_capture(st, strata::rt::CaptureModeThreadLocal) == strata::rt::Ok;
            if (gok) {
                rdna_gr_read_multi(a[1], T, set[1].xn, st, nullptr, 0);
                gok = strata::rt::stream_end_capture(st, &g) == strata::rt::Ok;
            }
            if (gok) gok = strata::rt::graph_instantiate(&ge, g, 0) == strata::rt::Ok;
            if (gok) gok = strata::rt::graph_launch(ge, st) == strata::rt::Ok && strata::rt::stream_sync(st) == strata::rt::Ok;
            if (verdict == 2 && !gok) {
                *why = "capturing the read into a graph failed";
                verdict = 0;
            }
            if (verdict == 2 &&
                (!close(set[1].lo, set[0].lo, (size_t) T * LR, "lo", T, apply, " under the captured graph") ||
                 !close(set[1].rs, set[0].rs, (size_t) T * HC, "rs", T, apply, " under the captured graph") ||
                 !close(set[1].inj, set[0].inj, (size_t) T * HC, "inject", T, apply, " under the captured graph") ||
                 !close(set[1].mixed, set[0].mixed, (size_t) T * N, "mixed", T, apply, " under the captured graph") ||
                 (apply != 0 &&
                  !close(set[1].R_out, set[0].R_out, (size_t) T * D, "R", T, apply, " under the captured graph"))))
                verdict = 0;
            if (ge != nullptr) strata::rt::graph_exec_destroy(ge);
            if (g != nullptr) strata::rt::graph_destroy(g);
            strata::rt::last_error();
        }
    }
    if (st != nullptr) {
        strata::rt::stream_sync(st);
        strata::rt::stream_destroy(st);
    }
    strata::rt::free(base);
    strata::rt::last_error();
    if (verdict == 2)
        std::fprintf(stderr, "strata hc: CUDA%d: the rdna read matches the plain read (1-%d tokens, the pending write off "
                             "and on, a direct call and a captured graph; max diff %.2e)\n", dev, TM, (double) worst);
    return verdict;
}

}  // namespace

int fused_gr_variant() {
    int dev = 0;
    strata::rt::get_device(&dev);
    const int v = dev >= 0 && dev < 64 ? g_variant[dev].load() : 0;
    if (v > 0) return v;
    // not checked on this card: the plain read, unless STRATA_HC_SPLIT names a variant (a test such as gr_parity)
    const char* e = std::getenv("STRATA_HC_SPLIT");
    return e != nullptr && (e[0] == '1' || e[0] == '2') ? env_variant() : kHcPlain;
}

void fused_gr_check() {
    if (kFusedGrWideT > kFusedGrMaxT && ((dense_i8_tc_supported() && dense_i8_tc_type_ok(8)) ||
                                         strata::core::r9700_q4_hc_r97() || strata::core::kqp_amd_dec() ||
                                         strata::core::kqp_parallel_exact()
        )) {
        int _d = 0;
        if (strata::rt::get_device(&_d) == strata::rt::Ok) wide_gr_ensure_scratch(_d);
    }
    int dev = 0;
    strata::rt::get_device(&dev);
    (void) gr_v3_default_on(dev);   // decided here, before any graph capture asks
    rdna_gr_init();                 // HIP, STRATA_GR_FUSED=1: the fused read's barrier word, allocated outside any capture (#6730 / #6760)
    if (dev >= 0 && dev < 64 && rdna_gr_enabled()) {   // the rdna read (STRATA_GR_RDNA / STRATA_HIP_FAST_DEC on gfx11+)
        std::string why;
        const int r = rdna_gr_check(dev, &why);
        if (r == 0) {
            rdna_gr_mark_bad(dev);
            std::fprintf(stderr, "strata hc: CUDA%d: the rdna read differs from the plain read on this card - not used: %s\n",
                         dev, why.c_str());
        } else if (r == 1) {
            std::fprintf(stderr, "strata hc: CUDA%d: the check of the rdna read could not run\n", dev);
        }
    }
    if (dev < 0 || dev >= 64 || g_variant[dev].load() > 0) return;
    const int want = env_variant();
    int v70 = 0;
    std::string why70;
    auto v70_verdict = [] {};
    if (want == kHcPlain) {
        g_variant[dev].store(kHcPlain);
        std::fprintf(stderr, "strata hc: CUDA%d: the hyper-connection read runs as the plain one (STRATA_HC_SPLIT=0)\n",
                     dev);
        return;
    }
    bool okv[4];
    std::string why[4];
    const bool ran = fused_gr_selftest(okv, why, &v70, &why70);
    int use = kHcPlain;
    if (want >= kHcStaged && okv[kHcStaged]) use = kHcStaged;
    else if (okv[kHcSplit]) use = kHcSplit;
    g_variant[dev].store(use);
    if (!ran)
        std::fprintf(stderr, "strata hc: CUDA%d: the check of split/staged could not run (%s)\n", dev, why[0].c_str());
    static const char* const name[4] = {"", "plain", "split", "staged"};
    for (int v = kHcStaged; v >= kHcSplit; --v)
        if (v <= want && !okv[v] && ran)
            std::fprintf(stderr, "strata hc: CUDA%d: the %s read differs from the plain read on this card - not used: "
                                 "%s\n", dev, name[v], why[v].c_str());
    static const char* const what[4] = {
        "", "the plain read (the norm per token, the down projection on 41 blocks)",
        "split (the norm per token and stream, then the plain read's down projection)",
        "staged (the norm per token and stream, the down projection's activations staged ahead by cp.async)"};
    std::fprintf(stderr, "strata hc: CUDA%d: the hyper-connection read runs as %s%s\n", dev, what[use],
                 use >= kHcSplit ? "; checked bit for bit against the plain read on this card (STRATA_HC_SPLIT=1 or 0 "
                                   "for the earlier ones)" : "");
    v70_verdict();
}


namespace {

}  // namespace

void hc_q8_to_bf16(const void* codes, const float* scales, uint16_t* out, long long n, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("hc_q8_bf16_kernel"), ::strata::rt::to_dim3(((unsigned) ((n + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), (const int8_t*) codes, scales, out, n);
}

// ================================== the read as ONE persistent kernel (opt-in STRATA_HC_PERSIST=1, CUDA + HIP) ==============
// 80 blocks that must all be resident (a start-up run per T decides; larger T keep the default read) and two grid
// barriers on an atomic counter.  Block b: (A) stages R' * w_norm for columns [128 b, 128 b + 128) (one stream) and writes
// that slice's sum of squares and the UNSCALED partial dots of the 320 down + 4 inject rows (the v3 identity
// w . xn = sum_c rs[c] (w[:, c] . x'[c])); barrier; (B) rs per stream, then rows (k, r) = b + 80 j reduced to lo / inject;
// barrier; (C) the up projection read straight from VRAM, a thread pair per row, the epilogue as gr_up_kernel.
// ANOTHER SUMMATION ORDER than the default read (not bitwise; the init check bounds the difference).  Only the verifier's hyper-connection reads use it: they run on one stream per card (both pipeline
// verifiers share it), so two of these kernels never wait on each other; the drafter's reads keep the default kernels.
namespace {
namespace hcp {
// CUDA spells the shuffle with an explicit mask; HIP without.  One helper so the kernel body below stays portable.

// Measured on gfx1030 (bench/results/2026-10-12-hc-persist-gfx1030): the gain over the three-kernel read is (1) the down
// projection split by column slices over all 80 blocks (the default read runs 41 blocks staging the activations through
// LDS) and (2) one launch with two grid barriers instead of three launches and the gaps between them.  Prefetching the
// up weights (into registers or by touching them into L2 / Infinity Cache) and the epilogue inputs measured no gain on
// gfx1030 and is gone: the 13 MB are read once from VRAM whichever way.
constexpr int NB = N / 32, SL = D / NB, SPS = N / SL, UPC = N / NB, NR = LR + HC;   // 80 blocks for Flash-Next: 32 up columns a block
static_assert(UPC * HC * 2 == THREADS, "a thread pair per up row");
struct PArgs {
    FusedGrArgs a[kFusedGrMaxT];
    float* part;        // [T][NR][NB]
    float* ssp;         // [T][NB]
    unsigned* bar;      // [0] count, [32] generation, [48] abort (a barrier that timed out)
    unsigned long long timeout_ticks;   // s_memrealtime ticks (100 MHz) a barrier waits before it aborts the read
    double* partd;      // STRATA_HC_PERSIST=3 (a reference only): the partial dots and sums of squares in double
    double* sspd;
};
// Returns false when the read was aborted: a block waited longer than `ticks` (the 80 blocks were not all resident - the
// start-up check finds that out by running every T with a short timeout) or another block aborted.  Then every block
// leaves the kernel; the outputs are not written completely and bar[48] stays set until the host clears the words.

// STRATA_HC_PERSIST=3 (a reference only, slow): every dot and sum accumulated in double


struct DevState {
    float* part = nullptr;
    float* ssp = nullptr;
    double* partd = nullptr;
    double* sspd = nullptr;
    unsigned* bar = nullptr;
    int max_t = 0;      // 0: off on this card
    bool tried = false;
};
DevState g_dev[64];
using KFn = const void*;
template <bool DP>
KFn kernel_t(int T) {
    switch (T) {
        case 1: return nullptr;
        case 2: return nullptr;
        case 3: return nullptr;
        case 4: return nullptr;
        case 5: return nullptr;
        case 6: return nullptr;
        case 7: return nullptr;
        case 8: return nullptr;
    }
    return nullptr;
}
bool dp_on() {
    static const bool dp = [] { const char* v = std::getenv("STRATA_HC_PERSIST"); return v != nullptr && std::atoi(v) == 3; }();
    return dp;
}
KFn kernel_for(int T) { return dp_on() ? kernel_t<true>(T) : kernel_t<false>(T); }
// s_memrealtime runs at 100 MHz on RDNA: a barrier gives up after 2 s in a read (never in a working run; it only turns a
// hang into a wrong read) and after 50 ms in the start-up check (where a timeout means "not resident here")
constexpr unsigned long long kTicksRun = 200000000ULL, kTicksCheck = 5000000ULL;
void launch(const FusedGrArgs* a, int n_tok, const DevState& st, strata::rt::Stream s, unsigned long long ticks) {
    PArgs f;
    for (int t = 0; t < n_tok; ++t) f.a[t] = a[t];
    f.part = st.part; f.ssp = st.ssp; f.bar = st.bar; f.partd = st.partd; f.sspd = st.sspd; f.timeout_ticks = ticks;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kernel_for(n_tok)"), ::strata::rt::to_dim3((NB)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(s), f);
}
bool env_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_PERSIST"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}
}  // namespace hcp
}  // namespace

void fused_gr_persist_init() {
    if (!hcp::env_on()) return;
    int dev = 0;
    strata::rt::get_device(&dev);
    if (dev < 0 || dev >= 64 || hcp::g_dev[dev].tried) return;
    hcp::DevState& st = hcp::g_dev[dev];
    st.tried = true;
    strata::rt::DeviceProps prop{};
    strata::rt::get_device_properties(&prop, dev);
    if (prop.warpSize != 32) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: the kernel is written for 32-lane waves "
                             "(this card runs %d)\n", dev, prop.warpSize);
        return;
    }
    if (strata::kernels::gfx_arch_is_gfx12(prop.gcnArchName) || strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName)) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: gfx11 / gfx12 have no s_memrealtime for the barrier "
                             "timeout (written and measured for gfx1030; an R9700 saw no gain from it, #2226)\n", dev);
        return;
    }
    const int mp = prop.multiProcessorCount;   // only for the confirmation line (WGPs on RDNA)
    bool ok = strata::rt::malloc((void**) &st.part, (size_t) kFusedGrMaxT * hcp::NR * hcp::NB * sizeof(float)) == strata::rt::Ok &&
              strata::rt::malloc((void**) &st.ssp, (size_t) kFusedGrMaxT * hcp::NB * sizeof(float)) == strata::rt::Ok &&
              strata::rt::malloc((void**) &st.bar, 64 * sizeof(unsigned)) == strata::rt::Ok &&
              strata::rt::malloc((void**) &st.partd, (size_t) kFusedGrMaxT * hcp::NR * hcp::NB * sizeof(double)) == strata::rt::Ok &&
              strata::rt::malloc((void**) &st.sspd, (size_t) kFusedGrMaxT * hcp::NB * sizeof(double)) == strata::rt::Ok &&
              strata::rt::memset(st.bar, 0, 64 * sizeof(unsigned)) == strata::rt::Ok;
    if (!ok) {
        strata::rt::last_error();
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: workspace allocation failed\n", dev);
        return;
    }
    // the check: random weights and inputs with the pending write and the inject rows, against the default read; the
    // persistent read sums in another order, so it is bounded, not bitwise.  Every T is RUN with a 50 ms barrier timeout; a
    // timeout means "not resident here" and larger T keep the default read.  No occupancy API in front of it: it promised
    // more than the card holds on 30 WGPs under HSA_CU_MASK (a hang without the timeout) and less than it holds with
    // the HIP 7.1 runtime (1 block per WGP on 40 WGPs, which turned the read off although it runs resident).
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto bf = [](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); };
    const int TM = kFusedGrMaxT;
    std::vector<float> R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC), wn(D);
    for (auto& x : R) x = nd(rng);
    for (auto& x : bo) x = 0.5f * nd(rng);
    for (auto& x : inj) x = nd(rng);
    for (auto& x : wn) x = 1.0f + 0.3f * nd(rng);
    std::vector<uint16_t> wd((size_t) LR * D), wu((size_t) D * LR), wi((size_t) HC * D);
    for (auto& x : wd) x = bf(0.02f * nd(rng));
    for (auto& x : wu) x = bf(0.05f * nd(rng));
    for (auto& x : wi) x = bf(0.02f * nd(rng));
    float *dR, *dbo, *dinj, *dwn, *dxn, *dlo, *drs, *dio, *dmix;
    uint16_t *dwd, *dwu, *dwi;
    strata::rt::malloc((void**) &dR, R.size() * 4); strata::rt::malloc((void**) &dbo, bo.size() * 4);
    strata::rt::malloc((void**) &dinj, inj.size() * 4); strata::rt::malloc((void**) &dwn, wn.size() * 4);
    strata::rt::malloc((void**) &dxn, (size_t) TM * D * 4); strata::rt::malloc((void**) &dlo, (size_t) TM * LR * 4);
    strata::rt::malloc((void**) &drs, (size_t) TM * HC * 4); strata::rt::malloc((void**) &dio, (size_t) TM * HC * 4);
    strata::rt::malloc((void**) &dmix, (size_t) TM * N * 4);
    strata::rt::malloc((void**) &dwd, wd.size() * 2); strata::rt::malloc((void**) &dwu, wu.size() * 2); strata::rt::malloc((void**) &dwi, wi.size() * 2);
    strata::rt::memcpy(dbo, bo.data(), bo.size() * 4, strata::rt::CopyHostToDevice);
    strata::rt::memcpy(dinj, inj.data(), inj.size() * 4, strata::rt::CopyHostToDevice);
    strata::rt::memcpy(dwn, wn.data(), wn.size() * 4, strata::rt::CopyHostToDevice);
    strata::rt::memcpy(dwd, wd.data(), wd.size() * 2, strata::rt::CopyHostToDevice);
    strata::rt::memcpy(dwu, wu.data(), wu.size() * 2, strata::rt::CopyHostToDevice);
    strata::rt::memcpy(dwi, wi.data(), wi.size() * 2, strata::rt::CopyHostToDevice);
    double worst = 0.0;
    int bad_t = 0, timeouts = 0;
    // 0: the read agrees with the default read; 1: a barrier timed out (not resident); 2: wrong or a device error
    auto check = [&](int T) -> int {
        FusedGrArgs a[kFusedGrMaxT];
        for (int t = 0; t < T; ++t) {
            a[t] = FusedGrArgs{};
            a[t].R = dR + (size_t) t * D; a[t].R_out = dR + (size_t) t * D; a[t].apply = true;
            a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
            a[t].w_norm = dwn; a[t].w_down = dwd; a[t].w_up = dwu; a[t].w_inject = dwi; a[t].eps = 1e-6f;
            a[t].lo = dlo + (size_t) t * LR; a[t].rs = drs + (size_t) t * HC;
            a[t].inject_out = dio + (size_t) t * HC; a[t].mixed = dmix + (size_t) t * N;
        }
        std::vector<float> out[2];
        for (int which = 0; which < 2; ++which) {
            strata::rt::memcpy(dR, R.data(), R.size() * 4, strata::rt::CopyHostToDevice);
            strata::rt::memset(dmix, 0xff, (size_t) TM * N * 4);
            strata::rt::memset(dio, 0xff, (size_t) TM * HC * 4);
            strata::rt::device_sync();
            if (which == 0) fused_gr_read_multi(a, T, dxn, nullptr);
            else hcp::launch(a, T, st, nullptr, hcp::kTicksCheck);
            if (strata::rt::device_sync() != strata::rt::Ok) { strata::rt::last_error(); return 2; }
            if (which == 1) {
                unsigned abort_word = 0;
                strata::rt::memcpy(&abort_word, st.bar + 48, sizeof abort_word, strata::rt::CopyDeviceToHost);
                if (abort_word != 0u) {
                    strata::rt::memset(st.bar, 0, 64 * sizeof(unsigned));
                    strata::rt::device_sync();
                    return 1;
                }
            }
            out[which].resize((size_t) T * (N + HC + D));
            strata::rt::memcpy(out[which].data(), dmix, (size_t) T * N * 4, strata::rt::CopyDeviceToHost);
            strata::rt::memcpy(out[which].data() + (size_t) T * N, dio, (size_t) T * HC * 4, strata::rt::CopyDeviceToHost);
            strata::rt::memcpy(out[which].data() + (size_t) T * (N + HC), dR, (size_t) T * D * 4, strata::rt::CopyDeviceToHost);
        }
        double mref = 0.0, md = 0.0;
        bool finite = true;
        for (size_t i = 0; i < out[0].size(); ++i) {
            finite = finite && std::isfinite(out[1][i]);
            mref = std::fmax(mref, std::fabs((double) out[0][i]));
            md = std::fmax(md, std::fabs((double) out[1][i] - out[0][i]));
        }
        const double rel = md / (mref > 0 ? mref : 1.0);
        worst = std::fmax(worst, rel);
        return finite && rel < 1e-4 ? 0 : 2;
    };
    int max_t = 0;
    for (int T = 1; T <= kFusedGrMaxT && ok; ++T) {
        const int r = check(T);
        if (r == 1) ++timeouts; else if (r == 2) { bad_t = T; ok = false; }
        if (r != 0) break;
        max_t = T;
    }
    strata::rt::free(dR); strata::rt::free(dbo); strata::rt::free(dinj); strata::rt::free(dwn); strata::rt::free(dxn); strata::rt::free(dlo); strata::rt::free(drs);
    strata::rt::free(dio); strata::rt::free(dmix); strata::rt::free(dwd); strata::rt::free(dwu); strata::rt::free(dwi);
    strata::rt::memset(st.bar, 0, 64 * sizeof(unsigned));
    strata::rt::device_sync();
    strata::rt::last_error();
    if (!ok) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: the check failed at %d tokens "
                             "(max relative difference %.3g)\n", dev, bad_t, worst);
        return;
    }
    if (max_t == 0) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: %d blocks are not resident at once on %d "
                             "multiprocessors (the check timed out)\n", dev, hcp::NB, mp);
        return;
    }
    st.max_t = max_t;
    std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1: the verifier's hyper-connection read runs as one "
                         "persistent kernel (80 blocks on %d multiprocessors, up to %d tokens; %d token counts timed out in "
                         "the check; checked against the default read, max relative difference %.2g)\n", dev, mp, max_t,
                 timeouts, worst);
}

bool fused_gr_read_persist(const FusedGrArgs* a, int n_tok, void* stream) {
    if (!hcp::env_on() || n_tok < 1) return false;
    int dev = 0;
    strata::rt::get_device(&dev);
    if (dev < 0 || dev >= 64) return false;
    const hcp::DevState& st = hcp::g_dev[dev];
    if (n_tok > st.max_t) return false;
    if (a[0].q8_down != nullptr || a[0].q8_up != nullptr) return false;    // STRATA_HC_Q8: the default read
    if (a[0].s_down != nullptr || a[0].s_up != nullptr) return false;      // #5560 STRATA_HC_REQ8: int8 rows + scales, the default read (it knows them)
    for (int t = 0; t < n_tok; ++t)
        if (a[t].q8_mixed != nullptr) return false;                         // STRATA_QFUSE: the default read
    hcp::launch(a, n_tok, st, (strata::rt::Stream) stream, hcp::kTicksRun);
    return true;
}

}  // namespace strata::kernels



