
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

#include "strata/host/schedule_scope.hpp"
#include "strata/core/dispatch_stats.hpp"
// src/prefill/kernels.cu - see include/strata/prefill/kernels.hpp.
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/qsa_query_rows.hpp"
#include "strata/prefill/gdn_chunk.hpp"
#include "strata/prefill/gdn_probe.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/r9700_q4_pf.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/per_device_flag.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/device_error_exit.hpp"
#include "strata/core/halo_q4.hpp"
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "strata/core/geometry.hpp"

namespace strata::prefill {
namespace {

constexpr int N = strata::core::kCompiledGeometry.n_embd, HC = strata::core::kCompiledGeometry.hc, D = N * HC, LR = strata::core::kCompiledGeometry.hc_lr;
constexpr int KU = strata::core::kCompiledGeometry.n_expert_used;   // routed experts per token (10 for Flash-Next)
constexpr int64_t FFC = strata::core::kCompiledGeometry.n_ff;   // the routed (and shared) expert width: 640 for Flash-Next
constexpr int S = strata::core::kCompiledGeometry.ssm_state_size, HK = strata::core::kCompiledGeometry.ssm_k_heads, HV = strata::core::kCompiledGeometry.ssm_v_heads, C = strata::core::kCompiledGeometry.ssm_conv_channels;




// The BF16 GEMMs' second operand (STRATA_PREFILL_BF16X2): what the BF16 image `hi` left out of f, itself in BF16.
// W.hi + W.lo carries ~16 mantissa bits of the activation - the decode path's FP32 x to within ~1e-5.



// A SwiGLU product for an FP16 GEMM: saturated, so a token with a massive activation cannot turn into inf and then
// NaN in the down projection (decode's q8_1 has room to ~8e6; FP16 ends at 65504).  A NaN stays NaN (fminf/fmaxf
// would make it -65504 and hide where it came from); finite values below 65504 round exactly as before.
// STRATA_F16_RANGE=1 (set_f16_range): what reaches FP16's range on this device - the largest |value| the activation
// images converted (hf_sat is their one funnel) and how many were beyond 65504 or NaN; W and Y are counted in gemm.cu.
// Off, the cost is one flag read per value.  The max is kept as float bits (positive floats order as unsigned ints),
// and a thread takes the atomic only when it beats the value it read, so the atomics stop once the max has settled.






// Turing's FP16 image of the hyper-connection's xn16 (gemm.cu's bf16_to_f16_kernel applied to a BF16 value): the
// writers store what the BF16 tensor-core path would convert, so the GEMM reads it without a conversion pass

// The prompt path's 16-bit activation image for the BF16-weight GEMMs: BF16, or FP16 where the GEMM library is fast
// only in FP16 (prompt_f16() in gemm.cu: rocBLAS on gfx103x).  Set once per device before the first prompt.


// block-wide sum for blockDim.x <= 1024, result broadcast


void check(const char* what) {
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {   // #6054: under --serve an ERR line and an immediate end, not a teardown that can hang
        char name[160];
        std::snprintf(name, sizeof name, "prefill %s", what);
        strata::core::exit_device_error(name, strata::rt::error_string(e));
    }
}
unsigned blocks_for(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }

// ---------------------------------------------------------------- hyper-connection

// F-1: the row scale only (and the BF16 image); gr_mix_r_kernel recomputes r * rs * w itself, in the same order,
// so the FP32 copy of the normalized rows (T x 10240 floats) is neither written nor read



// 0-ULP bit-exact vectorized gr_mix_r (float4 loads, float4/uint2 stores, identical per-lane arithmetic to gr_mix_r_kernel).


// 0-ULP bit-exact 1-CTA-per-token gr_write_norm_rs (+ optional fused moe_combine4):
// Reads bo ONCE (or fuses Dm[slot] + shared*sigm(sg) in exact k=0..KU-1 order), loops c=0..HC-1,
// and uses xs[N] LDS to preserve the exact #6776 scalar sum-of-squares order (d = tid + 256*k) -> 0 ULP!

// F-2: gr_write_kernel for one row (t, c), then gr_norm_rs_kernel's reduction over it with the next half's norm
// weights - the same thread-to-element mapping (256 threads, stride 256) and block_sum, so rs and the BF16 image are
// the same bits, and R is not read back
constexpr int GRW_PER = (N + 255) / 256;
constexpr int GRW_PER4 = ((N / 4) + 255) / 256;

// K9-C2 (STRATA_PF_FUSE_COMBINE_WRITE / STRATA_PF_FUSE_INJECT / STRATA_PF_DM16): 1-block-per-token deterministic HC write + next norm.
// - Reads bo ONCE (instead of HC=4x) when FUSE_COMBINE=false.
// - Fuses moe_combine directly into bo_v[GRW_PER4] registers when FUSE_COMBINE=true (0 bo DRAM traffic; bit-exact
//   with moe_combine4_kernel + gr_write_norm_rs_kernel when DM16=false; halves Dm reads when DM16=true).
// - Fuses next-half HC inject dot product (xn16 @ w_inj^T) when FUSE_INJ=true (0 atomics, 0 memsets, 0 xn16 re-read).
// Reloads xv from xs[N] (already in SMEM for exact scalar ss order) after block_sum to keep regs <= 48 and STACK:0.
// Built on CUDA and on HIP; the HIP launches are R9700-only (STRATA_R9700_Q4=1 on gfx1201), with DM16 and BF16 R16 support.

// S23 (opt-in STRATA_CVEC_FUSE=1): a steered layer's FFN write, its control vector and the next half's norm in one
// pass over R (was gr_write + cvec_apply + gr_norm_rs: three).  The write is gr_write_kernel's, the vector
// cvec_kernel's (the same per-thread dot order over d = tid + 256 k, the same two-level xor reduction), the norm
// gr_norm_rs_kernel's (the same ss order and block_sum): the same bits.













// ---------------------------------------------------------------- GDN


// one thread per channel, walks the chunk; then a second kernel normalises

// C-3: the same 4-tap causal conv, tiled over tokens: thread (c, tile) reads its tile's 3 predecessors from the
// chunk (or the history before it) instead of carrying them - the conv reads inputs, not its own outputs, so the
// tiles are independent. The same expression per element (so the same bits); the history is written afterwards.
constexpr int CONV_TILE = 64;

// Aurora (S23, opt-in STRATA_GDN_CONVL2=1): gdn_conv_tiled_kernel with gdn_l2_kernel folded in.  A block's 128 threads
// are the 128 channels of one head, so for the q / k heads (block < 2 HK) the norm's sum of squares is the block's:
// the same warp_sum, the same four partials added in the same order, the same v * rsqrtf(ss + eps) on the same
// stored value - the same bits, without writing h and reading it back (16 tokens per round).

// STRATA_GDN_CONVL2=2: the conv, SiLU and q / k L2 norm in ONE pass, a warp per (head, run of CONVW_TOK tokens): a lane owns
// four consecutive channels of the head's 128 (a float4 each way), walks the tokens keeping the three previous inputs in
// registers, and the head's sum of squares is one 5-step warp reduction a token - no shared memory, no barrier, h written
// once, normalised.  The conv + SiLU value is the expression of gdn_conv_tiled_kernel (same bits); the sum of squares is
// added in another order than gdn_l2_kernel's (FP32-level difference).  The first three inputs of a run are re-read from
// qkv (L2 hits; 3 / CONVW_TOK extra reads).  Bytes a token: 41 KB read, 41 KB written, against 114 KB for conv + l2.
constexpr int CONVW_TOK = 32;

// the history after the chunk: its last three inputs (the older history where the chunk is shorter than 3)


constexpr int RG = 4, RPG = S / RG;
constexpr int CB = 32, NCB = S / CB;  // value columns per block kernel / blocks per head
// v100/gdn-chunk: Volta-only (sm_70), inside the experimental build.  Main's recurrence kernels above are
// untouched for every other architecture; the chain-split is dispatched only when the device is cc 7.0.


// D-2: the recurrence with the value columns split over 4 blocks per head (4x the blocks of the kernel above, a
// quarter of its threads per __syncthreads), and the output norm - the only step that couples the head's columns -
// in its own kernel. Per column the same arithmetic in the same order (the 4 row-group partial sums added as
// red[0] + red[1] + red[2] + red[3]; the norm's warp sums over the same 32-column warps): the same bits.


// gdn_rec_cols_kernel with the next token's inputs (q/k rows, v, gate, beta) loaded into registers while this token
// computes (software pipelining).  The same arithmetic in the same order: the same bits, and the same CB-column split.
// STRATA_GDN_PIPELINE=0: gdn_rec_cols_kernel.

// v100/gdn-chunk: gdn_rec_cols_pipe_kernel with the two 32-deep FMA chains (k^T W and q^T W) split into 4
// accumulators each.  The chain is the recurrence's per-token floor (a 32-step dependent FFMA chain is ~128
// cycles before the barriers); the split keeps the load pattern, the barriers and the (S, h_v, S) state
// layout untouched.  FP32-level, NOT bit-exact - the four partial sums group the 32 products differently -
// so it is opt-in by measured benefit (STRATA_GDN_REC_WARP=2; gdn_chunk_parity bounds the error).

// Aurora (S23): the recurrence with the column-split grid of gdn_rec_cols_pipe_kernel (four 32-column blocks per value
// head) but FOUR LANES per column, lane g holding the column's state rows 32g .. 32g + 31 in registers - exactly the
// row group the old kernel's thread (col, rg = g) held - so a token needs no __syncthreads: the four kv / o partials
// meet through wave shuffles and are added in the old order red[0] + red[1] + red[2] + red[3] (the same bits;
// tests/hip/gdn_rec_head.cpp).  The q/k rows, v, gate and beta are staged in LDS HT tokens at a time, the next chunk
// loaded into registers while this one computes, and a token's k and q rows are read into registers before its
// products (one LDS latency per token, not one per load).  The old kernels took ~4 barriers per token and ~3.5 us
// per token and layer on the Radeon 8060S; the output norm runs after it in gdn_out_norm_warp_kernel.
// STRATA_GDN_HEAD=0: the old kernels.
constexpr int HT = 4;                           // tokens per staged chunk (LDS ~10 KB: all 192 blocks resident)
constexpr int QCB = 32;                         // columns per block
constexpr int QTH = QCB * 4;                    // threads per block: 4 lanes per column
constexpr int QRS = 36;                         // staged row-group stride (32 rows + 4 pad: the 4 groups' reads
                                                // land in different LDS banks)
constexpr int QPF = HT * 2 * S / 4 / QTH;       // float4 of q/k each thread prefetches per chunk (2)

// Aurora (S23, opt-in STRATA_GDN_PP=1): gdn_rec_quad_kernel with the same arithmetic in the same order, two changes in
// how it is compiled.  (1) The VGPR count: the 32 state-row addresses of the first loads were kept live across the
// whole walk to be reused by the final stores (64 VGPRs, 196 in all = 7 waves a SIMD for the 192 blocks of 4 waves
// that need 9.6): the stores' lane offset goes through an asm so the addresses are made again, 133 VGPRs, all blocks
// resident.  (2) A full chunk's four tokens run with the state alternating between two register sets (the update
// writes the other set), so the compiler emits no 32 register copies after the update.


// Aurora (S23, opt-in STRATA_GDN_PP=2): gdn_rec_quad_kernel with two columns per lane (a wave: 4 row groups x 8 lanes x
// 2 columns = 16 columns; a block of 4 waves 64 columns, 96 blocks).  A lane's two columns share the k / q rows it
// reads from shared memory (half the LDS reads and shuffles per column, the kernel's limit) and give each wave two
// independent dependency chains; the 384 waves fit in one round at 230 VGPRs.  Per column the same arithmetic in
// the same order (the same bits as gdn_rec_quad_kernel).  The store of the state goes through an asm for the reason
// given at gdn_rec_quad_pp_kernel.

// ---- C2: two columns per lane (a wave: 4 row groups x 8 lanes x 2 columns = 16 columns; a block of 4 waves 64
// columns).  A lane's two columns share the k / q rows it reads from LDS (half the LDS reads and shuffles per column
// and two independent dependency chains in each wave).  Per column the same arithmetic in the same order.
constexpr int C2CB = 64;                          // columns per block
constexpr int C2PF = HT * 2 * S / 4 / QTH;        // float4 of q/k each thread prefetches per chunk (2)


// gdn_out_norm_kernel's body over a grid-stride walk of the (token, head) rows: the old kernel launched a 128-thread
// block per row (T * 48 blocks; ~45 GB/s on the 8060S).  The same code per row (the same compiled arithmetic: a wave
// per row with four values per lane rounded differently in its first xor step).

// STRATA_GDN_CHUNKED=1 on the gfx11 matrix cores: the recurrence in chunks of 16 tokens (the WY form of the CUDA
// chunked path above), FP16 operands and FP32 accumulation, the output norm fused.  Per value head, gamma_t the
// gate's sum from the chunk's start to t (inclusive; the code's sg) and S0 the state before the chunk:
//   A[t][i] = beta_t exp(gamma_t - gamma_i) k_t.k_i (i < t),  T = (I + A)^-1,  P[t][i] = exp(gamma_t - gamma_i) q_t.k_i (i <= t),
//   Y = beta (V - exp(gamma) K S0),  D = T Y,  o = exp(gamma) Q S0 + P D,
//   S = exp(gamma_last) S0 + K^T (exp(gamma_last - gamma) D).
// gdn_wmma_prep_kernel computes T and P of every chunk at once (they do not depend on the state); gdn_wmma_scan_kernel
// walks the chunks, a block per value head and a wave per 16 value columns, the state in the waves' WMMA accumulators
// (FP32), each product a 16 x 16 x 16 WMMA: k, q, T, P, D and the state as an operand are rounded to FP16 (relative
// 2^-11), so the output differs from the FP32 kernels by more than their rounding (tests/hip/gdn_chunked.cpp holds it
// to the bounds of its Error::ok).  The norm and the z gate run in the scan.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define STRATA_GDN_WMMA 1   // device pass with the gfx11 WMMA intrinsic (the list of gfx_arch_is_gfx11_wmma)
#endif
constexpr int GW_CK = 16;          // tokens per chunk (a WMMA tile)
constexpr int GW_NW = S / 16;      // the scan's waves per block: one per 16 value columns
constexpr int GW_VPK = HV / HK;    // value heads per key head: the prep's waves per block
constexpr int GW_KP = S + 8;       // the scan's padded FP16 k / q rows
constexpr int GW_AHEAD = 3;        // the scan warms the cache this many chunks ahead
constexpr int64_t kGdnWmmaMin = 64;   // STRATA_GDN_CHUNKED=1 takes prompt chunks of this many tokens and more
// gfx12: the chunked kernels are faster than the sequential ones at every call length from 64 tokens up (1.7x to 2.5x on the
// layer), but the prompt-speed gain depends on the prompt: IQ3_S on an R9700, +3.9% at 4K, +5.0% at 8K (median of 7 pairs: borderline), +6.9% at 16K, +10.1% at
// 32K.  It first started at 12000 tokens for the old +5% bar; the owner then chose every gain (2026-10-30), and the final gate
// with the start at 64 measured +1.7% to +3.2% at 1-3K, +3.5% at 4K, +4.7% at 16K, +6.1% at 32K (20 pairs), KL 0.0025 mean /
// 0.0381 max, 55 of 61 tasks, a 30-minute soak clean.  So gfx12 takes it from the same 64 tokens as gfx11.
constexpr int64_t kGdnW12MinT = kGdnWmmaMin;
// gfx12 (RDNA4) only, STRATA_GDN_CHUNKED unset (owner 11-06, "ok" to a length-gated default): the chunked scan takes prompt chunks of 30,000 tokens or more -
// a long prompt (--prefill auto takes chunks up to 32,768 on gfx12, so a 32K prompt is one chunk of about 31,996-32,087 rows, which is why the line is 30,000 and not 32,000; +6.5% prompt speed at 32K, 3 of 3 rounds).  Shorter chunks keep the kernels they ran.
// STRATA_GDN_CHUNKED=0 turns it off, =1 takes every chunk of 64 tokens or more (the old opt-in), STRATA_GDN_CHUNKED_MIN=N moves the line.
inline int gdn_chunked_env() {   // -1 unset, else the number
    static const int v = [] { const char* e = std::getenv("STRATA_GDN_CHUNKED"); return e == nullptr || e[0] == '\0' ? -1 : std::atoi(e); }();
    return v;
}
inline bool gdn_chunked_auto(int64_t T) {   // unset: only on gfx12, only for long chunks (the caller has checked the device)
    static const int64_t lo_env = [] { const char* e = std::getenv("STRATA_GDN_CHUNKED_MIN"); return e != nullptr && e[0] != '\0' ? (int64_t) std::atoll(e) : (int64_t) -1; }();
    static const bool gfx12_defaults = [] { const char* e = std::getenv("STRATA_GFX12_DEFAULTS"); return !(e != nullptr && e[0] == '0'); }();   // (the gfx12 defaults' one off switch)
    if (gdn_chunked_env() >= 0 || !gfx12_defaults) return false;
    const int64_t lo = lo_env >= 0 ? lo_env : (((strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_GDN", true)) || (strata::core::r9700_pf_exact() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_EXACT_GDN", false))) ? (int64_t) kGdnW12MinT : (int64_t) 30000);
    return T >= lo;
}
typedef _Float16 gw_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 gw_h8 __attribute__((ext_vector_type(8)));
typedef _Float16 gw_h2 __attribute__((ext_vector_type(2)));
typedef float gw_f8 __attribute__((ext_vector_type(8)));
typedef float gw_f4 __attribute__((ext_vector_type(4)));   // (HIP's float4 copies through memcpy, which kept a staged
                                                           // copy in scratch: a store that waits for the load)

// An accumulator tile (lane l: rows 2v + (l >> 4) for v = 0..7, column l & 15) as a B operand (lane l: column l & 15,
// rows 0..15, both halves of the wave alike): pairs of rows rounded to FP16 and packed, the other half's pairs fetched
// across (permlanex16), then interleaved by a byte permute whose selector depends on the lane's half (gw_sel).
struct GwSel { unsigned even, odd; };



// The wave's own LDS writes complete (read back across its lanes).  A gfx11 instruction: gfx12 device passes never run these kernels.

// A barrier over LDS only.  __syncthreads() is a workgroup fence over all memory, which on gfx11 also waits for every
// global load in flight: the scan's loads of the next chunk would have to land before each barrier.


// A block per (key head, chunk) - the grid's x the key head, so the blocks in flight read the same token rows (blocks
// that walked the key heads' slices of far-apart rows took 14 ms against 2.2 ms for 16K tokens on gfx1151) - and a wave per value head of the key head.
// T then P, FP16 row-major (1 KB), at tp[(chunk * HV + value head) * 512].


// A thread's slice of a chunk in the scan (token threadIdx / 16, columns (threadIdx % 16) * 8 .. + 7): k, q and v,
// loaded a chunk ahead, and one word of the chunk's T and P; lanes 0..15 of wave 0 also gate and beta of token l.
// Rows past the end read the last row (finite: their gate and beta become 0 at staging, which keeps them out of the
// state, of the real rows' products and of the output) - no select on the loaded values, which would wait for them.
struct GwChunk {
    gw_f4 k0, k1, q0, q1, v0, v1;
    float g, b;
    unsigned tp;
};

// Brings a later chunk's lines (this block's k, q, v and z rows: 256 lines of 128 bytes, one a thread) into the cache
// with a load whose result is not used, so the real loads of that chunk hit the cache.  An ordinary load: the compiler
// tracks it, and the result is consumed (by an empty asm) one chunk later, after the store of the previous chunk's output
// rows, where the wait for the loads issued before that point also covers it.

// Per chunk: stage it (k / q FP16, k also transposed, v, the gate's running sum, beta, T and P); barrier (1); store
// the previous chunk's output rows (the z gate on its normed output, 16 bytes a thread); X = K S0, QS = Q S0; Y, D,
// o and the wave's sums of o^2; the state update; barrier (2); the norm.  LDS is single-buffered: an array written in
// the staging of chunk c + 1 or after its barrier (2) was last read before that wave reached barrier (1) of c + 1.


// ---- begin inlined engine/src/prefill/gdn_wmma12.inc ----
// Included by kernels.cu right after the gfx11 chunked-GDN kernels (it uses their constants, types and helpers).
//
// STRATA_GDN_CHUNKED=1 on gfx12 (RDNA4: R9700 / 9070 / 9060): the same chunked algorithm as the gfx11 kernels above, on
// the gfx12 matrix cores.  The fragment layout differs from gfx11 (wave32, v_wmma_f32_16x16x16_f16; checked on an R9700 by
// results/gdn/GDN-A/micro/wmma12.cpp): A and B take 8 halves a lane, lane l holding row (A) or column (B) l & 15 and
// k = 8 * (l >> 4) + 0..7; the accumulator lane l holds column l & 15 and rows 8 * (l >> 4) + 0..7.  So an accumulator IS the
// next product's B operand (an FP16 conversion only: no permlane / byte permute as on gfx11), and the row of accumulator
// element v is 8 * hi + v (gfx11: 2 * v + hi).  Everything else (chunk of 16, FP16 operands, FP32 accumulate and state, the
// norm fused, T and P from a prep kernel) is the gfx11 design, so the numerics are the same class (FP16 operands).


// A barrier over LDS only (LB): __syncthreads() is a workgroup fence over all memory, which also waits for the global loads of the
// next chunk that the scan keeps in flight (the same reason gfx11 has gw_lds_barrier).  gfx12: wait for this wave's LDS accesses
// (DScnt), then the barrier; the compiler still waits for each load before its first use.

   // 16 bytes of LDS

// The causal conv + SiLU + q/k L2 norm (gdn_conv_l2_kernel's arithmetic) with the result written as FP16: half the traffic of
// the FP32 h in the conv and in both chunked kernels.  One block per (head of 128 channels, tile of 64 tokens).



// R9700 Phase 15: 1-wave-per-head (32 lanes x 4 ch = 128 ch) vectorized conv1d + SiLU + L2 norm -> FP16.
// 4 heads per 128-thread CTA, float4 global load, uint2 (4x FP16) global store, ZERO barriers, ZERO LDS!


// R9700 Phase 15: 1-wave-per-(qh, ch) GDN chunk prep (4 waves/CTA).
// Computes kk = K*K^T and qk = Q*K^T ONCE per (qh, ch) and reuses them for both V-heads (vpk = 0..GW_VPK-1),
// halving DRAM reads and WMMA ops vs stock gdn_w12_prep_kernel with ZERO workgroup barriers and 0-ULP!


// H16: h is the FP16 conv output of gdn_conv_l2_h16_kernel (the matrix-core operands are FP16 anyway; v keeps 11 bits, the
// same rounding the y operand takes a step later), else the FP32 h of gdn_conv.


// gw_load / gw_touch for the FP16 h (a thread's 8 channels of k, q, v are one 16-byte load each)






// STRATA_R9700_Q4 (gfx1201, fast mode): split each head across NBLK (2 -> 64 blocks = all 64 CUs; 4 -> 128 blocks = 2 CTAs/CU)
// with 1 barrier/chunk, ~17-20 KiB LDS, no z reads in scan, compact gw_h8 register staging, followed by zero-LDS warp4 in-place norm!
template<int NBLK>
struct GwSplitChunk {
    gw_h8 k[NBLK], q[NBLK], v;
    unsigned tp[NBLK];
    float g, b;
};









// ---- end inlined engine/src/prefill/gdn_wmma12.inc ----

// The opt-in chunked recurrence on gfx11 and gfx12 (STRATA_GDN_CHUNKED=1): false (nothing launched) on another part.  y, the
// FP32 scratch of the other kernels (T x 6144 floats), holds T and P (1 KB per chunk and value head: T x 3 KB).
bool gdn_rec_wmma(float* state, const float* h, const float* gate, const float* beta, const float* z, const float* gamma,
                  float eps, float* y, uint16_t* y16, int64_t T, strata::rt::Stream s, int64_t ld16) {
    if (T < kGdnWmmaMin || ld16 % 8 != 0) return false;   // the rows are stored 16 bytes at a time
    // A layer-split worker can change devices: a process-wide answer for the first card can launch a trapping
    // gfx11 kernel on a later gfx12 card.  Cache only the current thread's last device, as properties are not cheap.
    static thread_local int last_device = -1;
    static thread_local bool gfx11 = false, gfx12 = false;
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok) return false;
    if (dev != last_device) {
        strata::rt::DeviceProps p{};
        if (strata::rt::get_device_properties(&p, dev) != strata::rt::Ok) return false;
        gfx11 = strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName);
        gfx12 = strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName);
        last_device = dev;
    }
    if (!gfx11 && !gfx12) return false;
    if (gfx12 && T < kGdnW12MinT) return false;
    const bool halo_chunked = gfx11 && strata::core::halo_q4_fast();
    if (gdn_chunked_env() < 0 && !(gfx12 && gdn_chunked_auto(T)) && !halo_chunked) return false;   // unset: gfx12 long chunks, or Strix Halo STRATA_HALO_Q4=1 fast mode
    const int64_t nch = (T + GW_CK - 1) / GW_CK;
    _Float16* tp = reinterpret_cast<_Float16*>(y);
    if (gfx12) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_w12_prep_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(HK, (unsigned) nch))), ::strata::rt::to_dim3((32 * GW_VPK)), (size_t)(0), (::strata::rt::Stream)(s), h, nullptr, gate, beta, tp, T);
        static const bool lb = [] { const char* v = std::getenv("STRATA_GDN_W12_LB"); return v == nullptr || std::atoi(v) != 0; }();
        if (lb)
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_w12_scan_kernel"), ::strata::rt::to_dim3((HV)), ::strata::rt::to_dim3((GW_NW * 32)), (size_t)(0), (::strata::rt::Stream)(s), state, h, nullptr, gate, beta, z, gamma,
                                                                       reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
        else
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_w12_scan_kernel"), ::strata::rt::to_dim3((HV)), ::strata::rt::to_dim3((GW_NW * 32)), (size_t)(0), (::strata::rt::Stream)(s), state, h, nullptr, gate, beta, z, gamma,
                                                                        reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
        return true;
    }
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_wmma_prep_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(HK, (unsigned) nch))), ::strata::rt::to_dim3((32 * GW_VPK)), (size_t)(0), (::strata::rt::Stream)(s), h, gate, beta, tp, T);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_wmma_scan_kernel"), ::strata::rt::to_dim3((HV)), ::strata::rt::to_dim3((GW_NW * 32)), (size_t)(0), (::strata::rt::Stream)(s), state, h, gate, beta, z, gamma, reinterpret_cast<const unsigned*>(tp),
                                                   eps, y16, T, ld16);
    return true;
}
// STRATA_GDN_CHUNKED=1 on gfx12 with the conv folded in (gdn_wmma12f.inc; STRATA_GDN_FUSE=0 keeps conv and recurrence apart):
// the work of gdn_conv + gdn_recurrence in three launches, no h buffer.  False (nothing launched) when the chunked path or
// the fusion is off, the device is not gfx12, or the call is short / unaligned: the caller then runs the two entry points.
bool gdn_fused_impl(float* history, const float* qkv, const float* conv_w, float* hbuf, float* state, const float* gate,
                    const float* beta, const float* z, const float* gamma, float eps, float l2eps, float* y, uint16_t* y16,
                    int64_t T, void* stream, int64_t ld16, bool* out_bf16, int64_t qkv_ld = 0, int64_t z_ld = 0, bool qkv_bf16 = false, bool z_bf16 = false) {
    static const bool on = [] {
        const char* f = std::getenv("STRATA_GDN_FUSE");
        return gdn_chunked_env() != 0 && (f == nullptr || std::atoi(f) != 0);   // (unset: the length gate below, gfx12 only)
    }();
    if (!on || T < kGdnWmmaMin) return false;
    if (ld16 <= 0) ld16 = (int64_t) HV * S;
    if (ld16 % 8 != 0) return false;
    static thread_local int last_device = -1;
    static thread_local bool gfx12 = false;
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok) return false;
    if (dev != last_device) {
        strata::rt::DeviceProps p{};
        if (strata::rt::get_device_properties(&p, dev) != strata::rt::Ok) return false;
        gfx12 = strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName);
        last_device = dev;
    }
    if (!gfx12 || T < kGdnW12MinT) return false;
    if (gdn_chunked_env() < 0 && !gdn_chunked_auto(T)) return false;   // unset: long chunks only
    strata::rt::Stream s = (strata::rt::Stream) stream;
    const int64_t nch = (T + GW_CK - 1) / GW_CK;
    _Float16* tp = reinterpret_cast<_Float16*>(y);
    _Float16* h16 = reinterpret_cast<_Float16*>(hbuf);   // the FP32 h buffer holds the FP16 one
    static const bool r97_gdn_conv = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_GDN_CONV", false);
    static const bool r97_gdn_prep = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_GDN_PREP", false);
    const int64_t eff_qkv_ld = qkv_ld > 0 ? qkv_ld : (int64_t) C;
    const int64_t eff_z_ld = z_ld > 0 ? z_ld : (int64_t) (HV * S);
    if (qkv_bf16) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_conv_l2_h16_r9700_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(C / 512, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)))), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), history, qkv, conv_w, h16, T, l2eps, eff_qkv_ld);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_conv_hist_bf16_kernel"), ::strata::rt::to_dim3((C / 128)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), history, reinterpret_cast<const uint16_t*>(qkv), T, eff_qkv_ld);
    } else {
        if (strata::core::r9700_pf_fast(dev) && r97_gdn_conv && (C % 512) == 0) {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_conv_l2_h16_r9700_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(C / 512, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)))), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), history, qkv, conv_w, h16, T, l2eps, eff_qkv_ld);
        } else {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_conv_l2_h16_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(C / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)))), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), history, qkv, conv_w, h16, T, l2eps, eff_qkv_ld);
        }
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_conv_hist_kernel_v0), ::strata::rt::to_dim3((C / 128)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), history, qkv, T, eff_qkv_ld);
    }
    if (strata::core::r9700_pf_active(dev) && r97_gdn_prep) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_w12_prep_r9700_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(HK, (unsigned) ((nch + 3) / 4)))), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), nullptr, h16, gate, beta, tp, T);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_w12_prep_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(HK, (unsigned) nch))), ::strata::rt::to_dim3((32 * GW_VPK)), (size_t)(0), (::strata::rt::Stream)(s), nullptr, h16, gate, beta, tp, T);
    }
    static const bool lb = [] { const char* v = std::getenv("STRATA_GDN_W12_LB"); return v == nullptr || std::atoi(v) != 0; }();
    static const int r97_split = [] {
        const char* v = std::getenv("STRATA_R9700_Q4_PF_GDN_SPLIT");
        if (v != nullptr && v[0] != '\0') return std::atoi(v);
        return 2;
    }();
    if (strata::core::r9700_pf_fast(dev) && (r97_split == 2 || r97_split == 4)) {
        if (r97_split == 4) {
            if (lb)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_w12_scan_split_r9700_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(HV, 4))), ::strata::rt::to_dim3(((GW_NW / 4) * 32)), (size_t)(0), (::strata::rt::Stream)(s), state, h16, gate, beta, reinterpret_cast<const unsigned*>(tp), y16, T, ld16);
            else     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_w12_scan_split_r9700_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(HV, 4))), ::strata::rt::to_dim3(((GW_NW / 4) * 32)), (size_t)(0), (::strata::rt::Stream)(s), state, h16, gate, beta, reinterpret_cast<const unsigned*>(tp), y16, T, ld16);
        } else {
            if (lb)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_w12_scan_split_r9700_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(HV, 2))), ::strata::rt::to_dim3(((GW_NW / 2) * 32)), (size_t)(0), (::strata::rt::Stream)(s), state, h16, gate, beta, reinterpret_cast<const unsigned*>(tp), y16, T, ld16);
            else     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_w12_scan_split_r9700_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(HV, 2))), ::strata::rt::to_dim3(((GW_NW / 2) * 32)), (size_t)(0), (::strata::rt::Stream)(s), state, h16, gate, beta, reinterpret_cast<const unsigned*>(tp), y16, T, ld16);
        }
        static const bool r97_y_bf16 = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W16_BF16", false);
        const bool do_bf16 = (out_bf16 != nullptr) && (ld16 == (int64_t) HV * S) && r97_y_bf16;
        if (do_bf16) {
            if (z_bf16)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_out_norm_warp4_h16_inplace_r9700_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(HV / 8, (unsigned) T))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), z, gamma, eps, y16, ld16, eff_z_ld);
            else         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_out_norm_warp4_h16_inplace_r9700_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(HV / 8, (unsigned) T))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), z, gamma, eps, y16, ld16, eff_z_ld);
            *out_bf16 = true;
        } else {
            if (z_bf16)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_out_norm_warp4_h16_inplace_r9700_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(HV / 8, (unsigned) T))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), z, gamma, eps, y16, ld16, eff_z_ld);
            else         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_out_norm_warp4_h16_inplace_r9700_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(HV / 8, (unsigned) T))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), z, gamma, eps, y16, ld16, eff_z_ld);
        }
    } else if (lb)
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_w12_scan_kernel"), ::strata::rt::to_dim3((HV)), ::strata::rt::to_dim3((GW_NW * 32)), (size_t)(0), (::strata::rt::Stream)(s), state, nullptr, h16, gate, beta, z, gamma,
                                                                  reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
    else
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_w12_scan_kernel"), ::strata::rt::to_dim3((HV)), ::strata::rt::to_dim3((GW_NW * 32)), (size_t)(0), (::strata::rt::Stream)(s), state, nullptr, h16, gate, beta, z, gamma,
                                                                   reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
    check("gdn_conv_recurrence_fused");
    return true;
}


// ---------------------------------------------------------------- MoE

// Strata blob: gate/up codes [2 F][E / 4 B], down codes [E][F / 4 B], gate/up scales [2 F][E / 64] f16, down scales [E][F / 64] f16
// (E = N, F = FFC: the compiled geometry's; Flash-Next 2560 and 640: [1280][640 B], [2560][160 B], [1280][40], [2560][10])
constexpr int BLOB_GU_ROWS = 2 * (int) FFC, BLOB_ROW_GU = N / 4, BLOB_ROW_D = (int) FFC / 4, BLOB_SC_GU = N / 64, BLOB_SC_D = (int) FFC / 64;
static_assert(N % 64 == 0 && FFC % 64 == 0, "the Strata Q2 blob holds whole 64-weight blocks");


// The Volta prompt experts (gemm_iq_f16_grouped): SwiGLU of the gate/up product's rows (gate 0..n_ff, up n_ff..2 n_ff,
// or interleaved) to the FP16 input of the down product, saturated as swiglu_il_kernel







// W (X5): four columns per thread, one float4 load per slot; the per-element expression and the k order are unchanged
// (bitwise equal to moe_combine_kernel). Needs 16-byte aligned Dm / shared / bo (N * 4 bytes per row is a multiple of 16).


// moe_combine4_kernel with the expert rows as FP16 (fused::dm_f16_used(): the down kernels wrote 2,560 halves a row): the same fmaf order, the rows
// widened to FP32 first.  Half the bytes of the layer's rows, read once.  (Round 0215, from the Strix dm16 patch.)


// grid (n_u, ceil(N / 256)): one token of the group per block row, its rows summed in order


// ---------------------------------------------------------------- QSA helpers

// TAB (#280, STRATA_ROPE_TABLE=1): the angles from the session's float64 table.  The host launches <false> whenever
// no table applies - the default - so the default kernel is 0.1.31's code exactly (the table read is not in it;
// with it merely skipped at run time, the compiled default path changed its results).

// STRATA_QSA_FUSE_NR (default on, =0 runs the chain below as before): rms_rows_kernel + rope_kernel (+ split_q_kernel for
// the query) in ONE pass over a head's row.  The same arithmetic in the same order as the pair: the sum of squares goes
// through the same block_sum, the scaled value is (s * x) * w as a float (the pair stored it and reloaded it), and a
// rotated pair is rotated with rope_kernel's own expressions.  What changes is the traffic: the q chain read and wrote
// the query heads' rows four times (split, norm read, norm write, rope read/write), this reads the source once and writes
// the result once, and the rope runs in the block that already holds the row instead of 32-thread blocks.
// Idea: halo-box/strix-llama.cpp #213 ("fused RMS norm + multi-section RoPE", MIT, The ggml authors); the kernel is ours.
// in[t * in_ts + h * in_hs + d] -> out[t * out_ts + h * dim + d]; in and out may be the same buffer (a block reads its whole
// row before it writes).  dim <= 256 and >= 64; the first 64 dims are rotated (pair, pair + 32).




// one block per (token, kv head, 64-value group); 64 threads. KV streaming: the pool page only if the block is
// resident (table >= 0), and the host copy and the prompt path's staging pool (both identity layout) when given.





// S23 (opt-in STRATA_HC_UPMIX=1, gfx11): the hyper-connection read's up projection with gr_mix_r as its epilogue.  The
// up GEMM's FP32 output `gated` (T x 10240: 671 MB per 16K chunk) is never written or read back: a block computes a
// tile of 64 tokens x 64 columns for all 4 streams on the matrix cores (BF16 in, FP32 accumulate over K = 320; the
// lo16 and w_up tiles staged in LDS), and each lane already holds the 4 streams' values of its (token, column) - the
// mix (x_c = R * rs * w, sum of x_c * sigmoid(gated_c), / 4) runs in registers, in gr_mix_r_kernel's order.  The
// GEMM sums K in another order than hipBLASLt: rounding-level, hence opt-in and quality-gated.
typedef __bf16 um_b16 __attribute__((ext_vector_type(16)));
typedef float um_f8 __attribute__((ext_vector_type(8)));

constexpr int UM_T = 256, UM_D = 16, UM_LD = LR + 8;   // a block: 256 tokens x 16 columns x the 4 streams

// The FP16 prompt path (g_act_f16, STRATA_HIP_PROMPT_F16=1): lo16 holds FP16 bits, so the same product runs on the FP16 matrix-core
// builtin; the BF16 w_up rows are converted to FP16 while they are staged (bf_to_hf_conv, the conversion the FP16 GEMM route applies;
// a BF16 value is exact in FP16 above 6e-5).  FP32 accumulate, same K order as the BF16 kernel.
typedef _Float16 um_h16 __attribute__((ext_vector_type(16)));


// The block's w_up rows (16 columns x 4 streams x all 320 k) are staged in LDS once; each wave streams its own 16
// tokens' lo16 rows from global memory (every A fragment feeds the 4 streams' WMMAs) - one barrier per block.


// STRATA_R9700_Q4 (gfx1201): RDNA 4 wave32 WMMA fused HC up + gr_mix_r (eliminates 134 MB/sublayer `gated` write+read!).
typedef __bf16   um_b8 __attribute__((ext_vector_type(8)));
typedef _Float16 um_h8 __attribute__((ext_vector_type(8)));






// STRATA_R9700_Q4 (gfx1201): 64-col coalesced fused HC up + gr_mix_r (3 CTAs/CU, 20 KiB LDS, 0 bank conflicts).
// Cuts lo16 global traffic 4x (32 vs 128 N-blocks) and turns scalar 32B R16/mixed_h/mixed16 accesses into
// 100% 128-byte cacheline-coalesced uint4 vector loads & stores with bit-exact FP32 epilogue!




// STRATA_R9700_Q4 (gfx1201): Fused HC down projection + SiLU -> lo16 (BF16/FP16).
// Eliminates FP32 m.lo global write+read and separate gr_silu kernel!
// 128 tokens x 64 output cols per CTA, 256 threads (8 waves = 4 M-waves x 2 N-waves), BK=64:
// sA[128][64] (16 KiB) + sB[64][64] (8 KiB) = 24 KiB LDS -> 2 CTAs/CU, 0 bank conflicts!


bool gr_down_silu_gfx12_launch(const uint16_t* xn16, int64_t ldx, const uint16_t* wd, uint16_t* lo16, int64_t T, void* stream) {
    if (T <= 0 || (LR % 64) != 0 || (D % 64) != 0) return false;
    const strata::rt::Dim3 grid((unsigned) (LR / 64), (unsigned) ((T + 127) / 128));
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_down_silu_gfx12_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), xn16, ldx, wd, lo16, T);
    check("gr_down_silu_gfx12");
    return true;
}

// R9700 (gfx1201): Single-pass HC norm + down + SiLU directly from BF16 R16 + grs + w_norm -> lo16[T, LR].
// BM=64, BN=256, BK=32: 2x4 warps (each warp computes 2x4 = 8 WMMA tiles -> 64 acc VGPRs -> ~120 VGPRs = 3 CTAs/CU!),
// LDS = 20 KiB (3 CTAs/CU!), K-swizzled across CTAs to eliminate unpadded 16KiB-stride R16 GDDR6 channel camping!


bool gr_norm_down_silu_r16_gfx12_launch(const uint16_t* R16, const float* rs, const float* w_norm,
                                        const uint16_t* wd, uint16_t* lo16, int64_t T, void* stream) {
    if (T <= 0 || LR != 256 || (N % 32) != 0) return false;
    const unsigned blocks = (unsigned) ((T + 63) / 64);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_norm_down_silu_r16_kernel"), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R16, rs, w_norm, wd, lo16, T);
    check("gr_norm_down_silu_r16");
    return true;
}
}  // namespace

void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const strata::kernels::KvHostPools* host, const strata::kernels::KvHostPools* stage,
               int64_t ld_kv, memory::KvFormat storage) {
    if (T <= 0) return;
    strata::dispatch::Stats::get().note(!k_pool?"kv_prefill_int8":
        storage==memory::KvFormat::Bf16?"kv_prefill_bf16":"kv_prefill_fp16");
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_prefill_kv_append_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) T, 2, 8))), ::strata::rt::to_dim3((64)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), K, V, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale,
        host ? *host : strata::kernels::KvHostPools{}, stage ? *stage : strata::kernels::KvHostPools{},
        ld_kv > 0 ? ld_kv : 512, storage STRATA_KVF8_ARG);
    check("kv_append");
}
void set_act_f16(bool on) {
    (void) on;   // ACE 内核每次启动按设备/环境决定激活镜像格式（见 ACE 适配器）
}
void set_f16_range(bool on) {
    (void) on;   // FP16 范围统计仅在 ACE 内核诊断路径中启用，宿主侧无需设备符号
}
bool f16_range_read(float& max_abs, unsigned long long& over, bool reset) {
    (void) reset;
    max_abs = 0.0f; over = 0;
    return true;
}
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("to_f16_kernel"), ::strata::rt::to_dim3(((unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, y, n);
    check("to_f16");
}
void round_f16(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("round_f16_kernel"), ::strata::rt::to_dim3(((unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, y, n);
    check("round_f16");
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) {
    if (n <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_to_bf16_kernel_v0), ::strata::rt::to_dim3(((unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, y, ylo, n);
    check("to_bf16");
}

void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream,
             uint16_t* xn16_lo, bool f16img) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_norm_kernel"), ::strata::rt::to_dim3(((unsigned) (T * HC))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, w_norm, eps, xn, xn16, xn16_lo, f16img ? 1 : 0);
    check("gr_norm");
}
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                uint16_t* xn16_lo, int64_t ldx, bool f16img) {
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_norm_rs_kernel_v0), ::strata::rt::to_dim3(((unsigned) (T * HC))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, w_norm, eps, rs, xn16, xn16_lo,
                                                                                ldx > 0 ? ldx : D, f16img ? 1 : 0);
    check("gr_norm_rs");
}
void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    if constexpr ((N & 3) == 0) {
        if (T > 0 && strata::core::r9700_pf_exact() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_EXACT_MIX4", false) &&
            (((uintptr_t) R | (uintptr_t) w_norm | (uintptr_t) gated) & 15u) == 0 &&
            (mixed == nullptr || (((uintptr_t) mixed) & 15u) == 0) &&
            (mixed16 == nullptr || (((uintptr_t) mixed16) & 7u) == 0) &&
            (mixed_h == nullptr || (((uintptr_t) mixed_h) & 7u) == 0) &&
            (mixed16_lo == nullptr || (((uintptr_t) mixed16_lo) & 7u) == 0)) {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_mix_r4_kernel"), ::strata::rt::to_dim3((blocks_for(T * (N / 4)))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, rs, w_norm, gated, mixed, mixed16, T, mixed_h, mixed16_lo);
            check("gr_mix_r4");
            return;
        }
    }
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_mix_r_kernel_v0), ::strata::rt::to_dim3((blocks_for(T * N))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, rs, w_norm, gated, mixed, mixed16, T,
                                                                          mixed_h, mixed16_lo);
    check("gr_mix_r");
}
bool gr_norm_down_silu_r16(const uint16_t* R16, const float* rs, const float* w_norm, const uint16_t* wd,
                           uint16_t* lo16, int64_t T, void* stream) {
    if (!R16 || !rs || !w_norm || !wd || !lo16 || T <= 0 || LR != 256) return false;
    if ((((uintptr_t) R16 | (uintptr_t) wd | (uintptr_t) w_norm) & 15u) != 0) return false;
    if (!strata::core::r9700_pf_fast()) return false;
    return gr_norm_down_silu_r16_gfx12_launch(R16, rs, w_norm, wd, lo16, T, stream);
}
bool gr_down_silu(const uint16_t* xn16, int64_t ldx, const uint16_t* wd, uint16_t* lo16, int64_t T, void* stream) {
    if (strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_HC_DOWN", false)) {
        return gr_down_silu_gfx12_launch(xn16, ldx, wd, lo16, T, stream);
    }
    return false;
}
static int g_uc_swz = -1;   // gr_upmix_swz (tests)
// STRATA_UC_SWZ=1 (opt-in): the grouped block order, on an sm_86 card in the q4_lite build with STRATA_Q4_OPT on
static bool uc_swz_on(int dev) {
    (void) dev;
    return false;
}
bool gr_upmix_swz(int on) {
    int dev = 0;
    g_uc_swz = on;
    return strata::rt::get_device(&dev) == strata::rt::Ok && uc_swz_on(dev);
}
bool gr_upmix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm,
              float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream, bool r16) {
    // per card (#4431): a gfx11 + gfx12 layer split asks this from both; a process-wide answer made by the first card launched the gfx11 kernel on the other
    static strata::core::PerDeviceFlag<> gfx11_dev;
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok) { strata::rt::last_error(); return false; }
    const bool gfx11 = gfx11_dev.get(dev, [](int d) {
        strata::rt::DeviceProps p;
        return strata::rt::get_device_properties(&p, d) == strata::rt::Ok && strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName);
    });
    if (T <= 0) return false;
    if (gfx11) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_upmix_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(N / UM_D, (unsigned) ((T + UM_T - 1) / UM_T)))), ::strata::rt::to_dim3((512)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
        check("gr_upmix");
        return true;
    }
    static strata::core::PerDeviceFlag<> gfx12_dev;
    const bool gfx12 = gfx12_dev.get(dev, [](int d) {
        strata::rt::DeviceProps p;
        return strata::rt::get_device_properties(&p, d) == strata::rt::Ok && strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName);
    });
    if (gfx12 || (strata::core::r9700_pf_fast(dev) && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_UPMIX", true)) || (strata::core::r9700_pf_exact(dev) && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_EXACT_UPMIX", false))) {
        static const bool upmix_d64 = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_UPMIX_D64", false);
        if (upmix_d64) {
            const strata::rt::Dim3 gd64(N / 64, (unsigned) ((T + 63) / 64));
            if (r16)
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_upmix_d64_r9700_kernel"), ::strata::rt::to_dim3((gd64)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
            else
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_upmix_d64_r9700_kernel"), ::strata::rt::to_dim3((gd64)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
            check("gr_upmix_d64_r9700");
            return true;
        }
        if (r16)
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_upmix_gfx12_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(N / UM_D, (unsigned) ((T + UM_T - 1) / UM_T)))), ::strata::rt::to_dim3((512)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
        else
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_upmix_gfx12_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(N / UM_D, (unsigned) ((T + UM_T - 1) / UM_T)))), ::strata::rt::to_dim3((512)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
        check("gr_upmix_gfx12");
        return true;
    }
    return false;
}
bool gr_upmix_r16(const uint16_t* lo16, const uint16_t* w_up, const uint16_t* R16, const float* rs, const float* w_norm,
                  float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    (void) lo16; (void) w_up; (void) R16; (void) rs; (void) w_norm; (void) mixed; (void) mixed16; (void) mixed_h;
    (void) T; (void) stream;
    return false;
}
bool is_gb10_sm121() {
    return false;
}
bool pf_fuse_combine_write_on() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_FUSE_COMBINE_WRITE");
        return v && v[0] ? (v[0] != '0' ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    return (strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_COMB_WR", true)) || (strata::core::r9700_pf_exact() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_EXACT_HC4", true));
}
void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps,
                      float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx, bool f16img, bool r16) {
    if (T <= 0) return;
    const int64_t eff_ldx = ldx ? ldx : D;
    if (r16) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_write_norm_rs_tok_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, nullptr,
            eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f16img ? 1 : 0);
        check("gr_write_norm_rs_r16");
        return;
    }
    if constexpr ((N & 3) == 0) {
        if (strata::core::r9700_pf_exact() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_EXACT_HC4", true) &&
            (eff_ldx & 3) == 0 && (((uintptr_t) R | (uintptr_t) bo | (uintptr_t) w_norm_next) & 15u) == 0 &&
            (xn16 == nullptr || (((uintptr_t) xn16) & 7u) == 0) &&
            (xn16_lo == nullptr || (((uintptr_t) xn16_lo) & 7u) == 0)) {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_write_norm_rs_exact_tok_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next,
                eps, rs, xn16, xn16_lo, eff_ldx, f16img ? 1 : 0);
            check("gr_write_norm_rs_exact_tok");
            return;
        }
    }
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_write_norm_rs_kernel_v0), ::strata::rt::to_dim3(((unsigned) (T * HC))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, bo, inj, inj_ld, w_norm_next, eps,
                                                                                    rs, xn16, xn16_lo, eff_ldx,
                                                                                    f16img ? 1 : 0);
    check("gr_write_norm_rs");
}
bool gr_write_norm_rs_inject(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next,
                             const uint16_t* w_inj_next, float eps, float* rs, uint16_t* xn16, float* inj_next_out,
                             int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx, bool f16img, bool r16) {
    if (T <= 0 || w_inj_next == nullptr || inj_next_out == nullptr || xn16_lo != nullptr) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if constexpr ((N & 3) != 0) return false;
    if ((eff_ldx & 3) != 0 || (((uintptr_t) R) & (r16 ? 7u : 15u)) != 0 ||
        (((uintptr_t) bo | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) xn16 | (uintptr_t) w_inj_next) & 7u) != 0) return false;
    if (r16) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_write_norm_rs_tok_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, f16img ? 1 : 0);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_write_norm_rs_tok_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, bo, nullptr, nullptr, nullptr, nullptr, nullptr, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, f16img ? 1 : 0);
    }
    check("gr_write_norm_rs_inject");
    return true;
}
bool gr_combine_f32_write_norm_rs(float* R, const float* Dm, const int32_t* slot, const float* w, const float* shared,
                                  const float* sg, const float* inj, int64_t inj_ld, const float* w_norm_next,
                                  float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                                  uint16_t* xn16_lo, int64_t ldx, bool f16img, bool dm16, bool r16) {
    if (T <= 0) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if constexpr ((N & 3) != 0) return false;
    if ((eff_ldx & 3) != 0 ||
        (((uintptr_t) R) & (r16 ? 7u : 15u)) != 0 ||
        (((uintptr_t) shared | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) Dm) & (dm16 ? 7u : 15u)) != 0 ||
        (((uintptr_t) xn16) & 7u) != 0 || (xn16_lo != nullptr && (((uintptr_t) xn16_lo) & 7u) != 0)) return false;
    if (r16) {
        if (dm16)
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_write_norm_rs_tok_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
                eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f16img ? 1 : 0);
        else
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_write_norm_rs_tok_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
                eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f16img ? 1 : 0);
    } else if (dm16) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_write_norm_rs_tok_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
            eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f16img ? 1 : 0);
    } else {
        if (strata::core::r9700_pf_exact()) {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_write_norm_rs_exact_tok_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next,
                eps, rs, xn16, xn16_lo, eff_ldx, f16img ? 1 : 0);
        } else
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_write_norm_rs_tok_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, nullptr,
            eps, rs, xn16, xn16_lo, nullptr, eff_ldx, f16img ? 1 : 0);
    }
    check("gr_combine_f32_write_norm_rs");
    return true;
}
bool gr_combine_f32_write_norm_rs_inject(float* R, const float* Dm, const int32_t* slot, const float* w,
                                         const float* shared, const float* sg, const float* inj, int64_t inj_ld,
                                         const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs,
                                         uint16_t* xn16, float* inj_next_out, int64_t T, void* stream,
                                         uint16_t* xn16_lo, int64_t ldx, bool f16img, bool dm16, bool r16) {
    if (T <= 0 || w_inj_next == nullptr || inj_next_out == nullptr || xn16_lo != nullptr) return false;
    const int64_t eff_ldx = ldx ? ldx : D;
    if constexpr ((N & 3) != 0) return false;
    if ((eff_ldx & 3) != 0 ||
        (((uintptr_t) R) & (r16 ? 7u : 15u)) != 0 ||
        (((uintptr_t) shared | (uintptr_t) w_norm_next) & 15u) != 0 ||
        (((uintptr_t) Dm) & (dm16 ? 7u : 15u)) != 0 ||
        (((uintptr_t) xn16 | (uintptr_t) w_inj_next) & 7u) != 0) return false;
    if (r16) {
        if (dm16)
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_write_norm_rs_tok_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
                eps, rs, xn16, nullptr, inj_next_out, eff_ldx, f16img ? 1 : 0);
        else
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_write_norm_rs_tok_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
                eps, rs, xn16, nullptr, inj_next_out, eff_ldx, f16img ? 1 : 0);
    } else if (dm16) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_write_norm_rs_tok_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, f16img ? 1 : 0);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_write_norm_rs_tok_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, nullptr, Dm, slot, w, shared, sg, inj, inj_ld, w_norm_next, w_inj_next,
            eps, rs, xn16, nullptr, inj_next_out, eff_ldx, f16img ? 1 : 0);
    }
    check("gr_combine_f32_write_norm_rs_inject");
    return true;
}
bool gr_combine_f16_write_norm_rs(float* R, const uint16_t* Dm16, const int32_t* slot, const float* w, const float* shared,
                                  const float* sg, const float* inj, int64_t inj_ld, const float* w_norm_next,
                                  float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                                  uint16_t* xn16_lo, int64_t ldx, bool f16img) {
    (void) R; (void) Dm16; (void) slot; (void) w; (void) shared; (void) sg; (void) inj; (void) inj_ld;
    (void) w_norm_next; (void) eps; (void) rs; (void) xn16; (void) T; (void) stream; (void) xn16_lo; (void) ldx; (void) f16img;
    return false;
}
bool gr_combine_f16_write_norm_rs_inject(float* R, const uint16_t* Dm16, const int32_t* slot, const float* w,
                                         const float* shared, const float* sg, const float* inj, int64_t inj_ld,
                                         const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs,
                                         uint16_t* xn16, float* inj_next_out, int64_t T, void* stream,
                                         uint16_t* xn16_lo, int64_t ldx, bool f16img) {
    (void) R; (void) Dm16; (void) slot; (void) w; (void) shared; (void) sg; (void) inj; (void) inj_ld;
    (void) w_norm_next; (void) w_inj_next; (void) eps; (void) rs; (void) xn16; (void) inj_next_out; (void) T;
    (void) stream; (void) xn16_lo; (void) ldx; (void) f16img;
    return false;
}
void gr_f32_to_r16(const float* R, uint16_t* R16, int64_t n, void* stream) {
    (void) R; (void) R16; (void) n; (void) stream;
}
void gr_r16_to_f32(const uint16_t* R16, float* R, int64_t n, void* stream) {
    (void) R16; (void) R; (void) n; (void) stream;
}
void gr_r16_tap_rows(const uint16_t* R16, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream) {
    (void) R16; (void) out; (void) out_stride; (void) n_embd; (void) hc; (void) rows; (void) stream;
}
void gr_norm_rs_r16(const uint16_t* R16, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T,
                    void* stream, int64_t ldx, bool f16img) {
    (void) R16; (void) w_norm; (void) eps; (void) rs; (void) xn16; (void) T; (void) stream; (void) ldx; (void) f16img;
}
void gr_mix_r_r16(const uint16_t* R16, const float* rs, const float* w_norm, const float* gated, float* mixed,
                  uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h) {
    (void) R16; (void) rs; (void) w_norm; (void) gated; (void) mixed; (void) mixed16; (void) T; (void) stream; (void) mixed_h;
}
void gr_write_r16(uint16_t* R16, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
    (void) R16; (void) bo; (void) inj; (void) inj_ld; (void) T; (void) stream;
}
bool gr_write_norm_rs_r16(uint16_t* R16, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next,
                          float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, int64_t ldx) {
    (void) R16; (void) bo; (void) inj; (void) inj_ld; (void) w_norm_next; (void) eps; (void) rs; (void) xn16; (void) T; (void) stream; (void) ldx;
    return false;
}
bool gr_write_norm_rs_r16_inject(uint16_t* R16, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next,
                                 const uint16_t* w_inj_next, float eps, float* rs, uint16_t* xn16, float* inj_next_out,
                                 int64_t T, void* stream, int64_t ldx) {
    (void) R16; (void) bo; (void) inj; (void) inj_ld; (void) w_norm_next; (void) w_inj_next; (void) eps; (void) rs; (void) xn16; (void) inj_next_out; (void) T; (void) stream; (void) ldx;
    return false;
}
bool gr_combine_f32_write_norm_rs_r16(uint16_t* R16, const float* Dm, const int32_t* slot, const float* w, const float* shared,
                                      const float* sg, const float* inj, int64_t inj_ld, const float* w_norm_next,
                                      float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, int64_t ldx) {
    (void) R16; (void) Dm; (void) slot; (void) w; (void) shared; (void) sg; (void) inj; (void) inj_ld; (void) w_norm_next; (void) eps; (void) rs; (void) xn16; (void) T; (void) stream; (void) ldx;
    return false;
}
bool gr_combine_f32_write_norm_rs_r16_inject(uint16_t* R16, const float* Dm, const int32_t* slot, const float* w,
                                             const float* shared, const float* sg, const float* inj, int64_t inj_ld,
                                             const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs,
                                             uint16_t* xn16, float* inj_next_out, int64_t T, void* stream, int64_t ldx) {
    (void) R16; (void) Dm; (void) slot; (void) w; (void) shared; (void) sg; (void) inj; (void) inj_ld; (void) w_norm_next; (void) w_inj_next; (void) eps; (void) rs; (void) xn16; (void) inj_next_out; (void) T; (void) stream; (void) ldx;
    return false;
}
bool gr_combine_f16_write_norm_rs_r16(uint16_t* R16, const uint16_t* Dm16, const int32_t* slot, const float* w, const float* shared,
                                      const float* sg, const float* inj, int64_t inj_ld, const float* w_norm_next,
                                      float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, int64_t ldx) {
    (void) R16; (void) Dm16; (void) slot; (void) w; (void) shared; (void) sg; (void) inj; (void) inj_ld; (void) w_norm_next; (void) eps; (void) rs; (void) xn16; (void) T; (void) stream; (void) ldx;
    return false;
}
bool gr_combine_f16_write_norm_rs_r16_inject(uint16_t* R16, const uint16_t* Dm16, const int32_t* slot, const float* w,
                                             const float* shared, const float* sg, const float* inj, int64_t inj_ld,
                                             const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs,
                                             uint16_t* xn16, float* inj_next_out, int64_t T, void* stream, int64_t ldx) {
    (void) R16; (void) Dm16; (void) slot; (void) w; (void) shared; (void) sg; (void) inj; (void) inj_ld; (void) w_norm_next; (void) w_inj_next; (void) eps; (void) rs; (void) xn16; (void) inj_next_out; (void) T; (void) stream; (void) ldx;
    return false;
}
bool gr_write_norm_rs_r16_inject_xnfp8(uint16_t* R16, const float* bo, const float* inj, int64_t inj_ld,
                                       const float* w_norm_next, const uint16_t* w_inj_next, float eps, float* rs,
                                       uint8_t* xn_fp8, uint8_t* xn_sf, float* inj_next_out, int64_t T, void* stream) {
    (void) R16; (void) bo; (void) inj; (void) inj_ld; (void) w_norm_next; (void) w_inj_next; (void) eps; (void) rs;
    (void) xn_fp8; (void) xn_sf; (void) inj_next_out; (void) T; (void) stream;
    return false;
}
bool gr_combine_f16_write_norm_rs_r16_inject_xnfp8(uint16_t* R16, const uint16_t* Dm16, const int32_t* slot,
                                                   const float* w, const float* shared, const float* sg,
                                                   const float* inj, int64_t inj_ld, const float* w_norm_next,
                                                   const uint16_t* w_inj_next, float eps, float* rs, uint8_t* xn_fp8,
                                                   uint8_t* xn_sf, float* inj_next_out, int64_t T, void* stream) {
    (void) R16; (void) Dm16; (void) slot; (void) w; (void) shared; (void) sg; (void) inj; (void) inj_ld;
    (void) w_norm_next; (void) w_inj_next; (void) eps; (void) rs; (void) xn_fp8; (void) xn_sf; (void) inj_next_out;
    (void) T; (void) stream;
    return false;
}
bool gr_combine_f32_write_norm_rs_r16_inject_xnfp8(uint16_t* R16, const float* Dm, const int32_t* slot,
                                                   const float* w, const float* shared, const float* sg,
                                                   const float* inj, int64_t inj_ld, const float* w_norm_next,
                                                   const uint16_t* w_inj_next, float eps, float* rs, uint8_t* xn_fp8,
                                                   uint8_t* xn_sf, float* inj_next_out, int64_t T, void* stream) {
    (void) R16; (void) Dm; (void) slot; (void) w; (void) shared; (void) sg; (void) inj; (void) inj_ld;
    (void) w_norm_next; (void) w_inj_next; (void) eps; (void) rs; (void) xn_fp8; (void) xn_sf; (void) inj_next_out;
    (void) T; (void) stream;
    return false;
}
void gr_write_cvec_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* v_l,
                           const float* s_l, const int* on, int mode, const float* w_norm_next, float eps, float* rs,
                           uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx, bool f16img) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_write_cvec_norm_rs_kernel"), ::strata::rt::to_dim3(((unsigned) (T * HC))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, bo, inj, inj_ld, v_l, s_l, on, mode, w_norm_next, eps, rs, xn16, xn16_lo, ldx > 0 ? ldx : D, f16img ? 1 : 0);
    check("gr_write_cvec_norm_rs");
}
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo) {
    if (T <= 0) return;
    if constexpr ((LR & 3) == 0) {
        if (!lo16_lo && (((uintptr_t) lo) & 15u) == 0 && (((uintptr_t) lo16) & 7u) == 0) {
            const int64_t n4 = T * (LR / 4);
             ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_silu4_kernel_v0), ::strata::rt::to_dim3((blocks_for(n4))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), reinterpret_cast<const float4*>(lo), reinterpret_cast<uint2*>(lo16), n4);
            check("gr_silu");
            return;
        }
    }
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_silu_kernel"), ::strata::rt::to_dim3((blocks_for(T * LR))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), lo, lo16, lo16_lo, T * LR);
    check("gr_silu");
}
void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
            uint16_t* mixed_h, uint16_t* mixed16_lo) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_mix_kernel"), ::strata::rt::to_dim3((blocks_for(T * N))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), xn, gated, mixed, mixed16, T, mixed_h, mixed16_lo);
    check("gr_mix");
}
void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_write_kernel_v0), ::strata::rt::to_dim3((blocks_for(T * D))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, bo, inj, inj_ld, T);
    check("gr_write");
}
void gr_broadcast(const float* e, float* R, int64_t T, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gr_broadcast_kernel_v0), ::strata::rt::to_dim3((blocks_for(T * D))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), e, R, T);
    check("gr_broadcast");
}
void gr_broadcast_r16(const float* e, uint16_t* R16, int64_t T, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_broadcast_r16_kernel"), ::strata::rt::to_dim3((blocks_for(T * D))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), e, R16, T);
    check("gr_broadcast_r16");
}
void gr_norm_rs_rb16(const uint16_t* R16, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, int64_t ldx, bool f16img) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_norm_rs_rb16_kernel"), ::strata::rt::to_dim3(((unsigned) (T * HC))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R16, w_norm, eps, rs, xn16, ldx ? ldx : D, f16img ? 1 : 0);
    check("gr_norm_rs_rb16");
}
void gr_mix_r_rb16(const uint16_t* R16, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_mix_r_rb16_kernel"), ::strata::rt::to_dim3((blocks_for(T * N))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R16, rs, w_norm, gated, mixed, mixed16, mixed_h, T);
    check("gr_mix_r_rb16");
}
void gr_write_rb16(uint16_t* R16, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gr_write_rb16_kernel"), ::strata::rt::to_dim3((blocks_for(T * D))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R16, bo, inj, inj_ld, T);
    check("gr_write_rb16");
}
void r16_to_f32(const uint16_t* src, float* dst, int64_t n, void* stream) {
    const int64_t n4 = n / 4;
    if (n4 > 0)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("r16_to_f32_kernel"), ::strata::rt::to_dim3((blocks_for(n4))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), src, dst, n4);
    check("r16_to_f32");
}
void f32_to_r16(const float* src, uint16_t* dst, int64_t n, void* stream) {
    const int64_t n4 = n / 4;
    if (n4 > 0)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("f32_to_r16_kernel"), ::strata::rt::to_dim3((blocks_for(n4))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), src, dst, n4);
    check("f32_to_r16");
}
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream) {
    if (T <= 0) return;
    if constexpr ((HV & 3) == 0) {
        /* gates4 ACE 实现按标量 float 访存，不要求 16B 对齐；长提示的分块预填充
         * 缓冲可能只按 4B 对齐，直接启动可避免回退到未实现的 gdn_gates_kernel。 */
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_gates4_kernel_v0), ::strata::rt::to_dim3((blocks_for(T * (HV / 4)))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), reinterpret_cast<const float4*>(ab), reinterpret_cast<const float4*>(dt),
            reinterpret_cast<const float4*>(ssm_a), reinterpret_cast<float4*>(gate),
            reinterpret_cast<float4*>(beta), T);
        check("gdn_gates");
        return;
    }
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_gates_kernel"), ::strata::rt::to_dim3((blocks_for(T * HV))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), ab, dt, ssm_a, gate, beta, T);
    check("gdn_gates");
}
void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream) {
    static const bool serial = std::getenv("STRATA_GDN_CONV_SERIAL") != nullptr;   // the old walk (A/B)
    if (serial || T <= CONV_TILE) {
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_conv_kernel_v0), ::strata::rt::to_dim3((C / 128)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), history, qkv, conv_w, h, T);
    } else {
        static const int env_mode = [] {
            const char* v = std::getenv("STRATA_GDN_CONVL2");
            return v && v[0] ? std::atoi(v) : -1;
        }();
        int fused_mode = env_mode;
        if (fused_mode < 0) {
            fused_mode = 0;
        }
        if (env_mode != 0 && strata::core::r9700_pf_active() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_CONVW", true)) {
            fused_mode = 2;
        }
        const bool fused = fused_mode != 0;
        if (fused_mode >= 2) {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_conv_w_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(C / 128, (unsigned) ((T + 4 * CONVW_TOK - 1) / (4 * CONVW_TOK))))), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), history, qkv, conv_w, h, T, eps);
             ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_conv_hist_kernel_v0), ::strata::rt::to_dim3((C / 128)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), history, qkv, T, (long long) C);
            check("gdn_conv");
            return;
        }
        if (fused) {
             ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_conv_l2_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3(C / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)))), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), history, qkv, conv_w, h, T, eps);
             ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_conv_hist_kernel_v0), ::strata::rt::to_dim3((C / 128)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), history, qkv, T, (long long) C);
            check("gdn_conv");
            return;
        }
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_conv_tiled_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(C / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)))), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), history, qkv, conv_w, h, T);
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_conv_hist_kernel_v0), ::strata::rt::to_dim3((C / 128)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), history, qkv, T, (long long) C);
    }
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_l2_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3(2 * HK, (unsigned) T))), ::strata::rt::to_dim3((S)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), h, eps);
    check("gdn_conv");
}
// The recurrence dispatch, shared by the two entry points below so the state-only form cannot drift from the full
// one.  `with_out` false runs exactly the same kernels minus the output normalization (the CUDA-only KVA path).
static void gdn_recurrence_impl(int variant, float* state, const float* h, const float* gate, const float* beta,
                                const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                                void* stream, int64_t ld16, bool with_out) {
    if (ld16 <= 0) ld16 = (int64_t) HV * S;
    static const bool serial = std::getenv("STRATA_GDN_REC_HEADS") != nullptr;   // the one-block-per-head kernel (A/B)
    if (variant == 0 || variant == 1) {
        // STRATA_GDN_CHUNKED=1 (opt-in): the chunked recurrence on the gfx11 matrix cores, FP16 operands (other bits;
        // a shorter chunk or another part takes the kernels below)
        static const bool chunked = gdn_chunked_env() != 0;   // (unset: gdn_rec_wmma applies the gfx12 length gate)
        // only with the output: the scan fuses the output normalization (it reads z / gamma and writes y16), which the
        // KVA state-only call passes as null - that combination faulted the device ("unspecified launch failure")
        if (chunked && !serial && with_out &&
            gdn_rec_wmma(state, h, gate, beta, z, gamma, eps, y, y16, T, (strata::rt::Stream) stream, ld16)) {
            check("gdn_recurrence (chunked, WMMA)");
            return;
        }
    }
    if (variant == 3) {   // diagnostics: the quad recurrence + the old norm kernel
        if (T > 0) {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_rec_quad_kernel"), ::strata::rt::to_dim3((HV * (S / QCB))), ::strata::rt::to_dim3((QTH)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, gate, beta, y, T);
            if (with_out)
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_out_norm_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) T, HV))), ::strata::rt::to_dim3((S)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), z, gamma, eps, y, y16, ld16);
        }
        return;
    }
    if (variant == 4 || variant == 5) {   // diagnostics: the quad recurrence's PP / two-column kernels + the norm
        if (T > 0) {
            if (variant == 5)
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_rec_quad2c_kernel"), ::strata::rt::to_dim3((HV * (S / C2CB))), ::strata::rt::to_dim3((QTH)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, gate, beta, y, T);
            else
                 ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_rec_quad_pp_kernel_v0), ::strata::rt::to_dim3((HV * (S / QCB))), ::strata::rt::to_dim3((QTH)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, gate, beta, y, T);
            if (with_out)
                 ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_out_norm_loop_kernel_v0<true>), ::strata::rt::to_dim3(((unsigned) std::min<int64_t>(T * HV, 4096))), ::strata::rt::to_dim3((S)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), z, gamma, eps, y, y16, T * HV, ld16);
        }
        check("gdn_recurrence (quad pp)");
        return;
    }
    if (variant == 1) {
        if (T > 0) {
            static const int pp = [] { const char* v = std::getenv("STRATA_GDN_PP"); return v ? std::atoi(v) : 0; }();
            if (pp == 2)
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_rec_quad2c_kernel"), ::strata::rt::to_dim3((HV * (S / C2CB))), ::strata::rt::to_dim3((QTH)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, gate, beta, y, T);
            else if (pp)
                 ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_rec_quad_pp_kernel_v0), ::strata::rt::to_dim3((HV * (S / QCB))), ::strata::rt::to_dim3((QTH)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, gate, beta, y, T);
            else
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_rec_quad_kernel"), ::strata::rt::to_dim3((HV * (S / QCB))), ::strata::rt::to_dim3((QTH)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, gate, beta, y, T);
            static const bool noy = [] { const char* v = std::getenv("STRATA_GDN_NOY"); return v && std::atoi(v) != 0; }();
            if (with_out && noy)
                 ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_out_norm_loop_kernel_v0<false>), ::strata::rt::to_dim3(((unsigned) std::min<int64_t>(T * HV, 4096))), ::strata::rt::to_dim3((S)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), z, gamma, eps, y, y16, T * HV, ld16);
            else if (with_out)
                 ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_out_norm_loop_kernel_v0<true>), ::strata::rt::to_dim3(((unsigned) std::min<int64_t>(T * HV, 4096))), ::strata::rt::to_dim3((S)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), z, gamma, eps, y, y16, T * HV, ld16);
        }
        check("gdn_recurrence (quad)");
        return;
    }
    if ((serial && with_out) || T <= 0 || variant == 2) {   // the fused kernel needs z/gamma: only with the output
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_rec_kernel"), ::strata::rt::to_dim3((HV)), ::strata::rt::to_dim3((strata::rt::Dim3(S, RG))), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, gate, beta, z, gamma, eps, y, y16, T, ld16);
    } else {
        static const bool pipe = [] { const char* v = std::getenv("STRATA_GDN_PIPELINE"); return v == nullptr || std::atoi(v) != 0; }();
        bool normed_any = false;   // the tensor-core scan wrote y16 (the norm kernel below is skipped)
        if (pipe)   // the software-pipelined loads (same bits)
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_rec_cols_pipe_kernel"), ::strata::rt::to_dim3((HV * NCB)), ::strata::rt::to_dim3((strata::rt::Dim3(CB, RG))), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, gate, beta, y, T);
        else
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_rec_cols_kernel"), ::strata::rt::to_dim3((HV * NCB)), ::strata::rt::to_dim3((strata::rt::Dim3(CB, RG))), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, h, gate, beta, y, T);
        if (with_out && !normed_any) {
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_out_norm_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) T, HV))), ::strata::rt::to_dim3((S)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), z, gamma, eps, y, y16, ld16);
        }
    }
    check("gdn_recurrence");
}
void gdn_recurrence_variant(int variant, float* state, const float* h, const float* gate, const float* beta,
                            const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                            void* stream, int64_t ld16) {
    gdn_recurrence_impl(variant, state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16, /*with_out=*/true);
}
void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream, int64_t ld16) {
    // Aurora (S23): four lanes per column + the grid-stride norm, the same bits (tests/hip/gdn_rec_head.cpp);
    // STRATA_GDN_HEAD=1 (on by default on gfx1151; off with STRATA_GDN_HEAD=0 or STRATA_GDN_REC_HEADS) takes them
    // (AMD builds only; the arch defaults set STRATA_GDN_HEAD=1 on gfx1151 and leave other cards on the earlier kernels)
    static const bool head = [] { const char* v = std::getenv("STRATA_GDN_HEAD"); return v != nullptr && std::atoi(v) != 0; }();
    static const bool serial = std::getenv("STRATA_GDN_REC_HEADS") != nullptr;
    gdn_recurrence_impl(head && !serial ? 1 : 0, state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16, true);
}
/// KVA: the same recurrence, bit for bit, without the output normalisation (its readers - the output projection
/// and the gated residual write - have no consumer when only the state advances).  `y` is still the scratch the
/// recurrence kernels write; `z`/`gamma` are not read.
bool gdn_conv_recurrence_fused(float* history, const float* qkv, const float* conv_w, float* hbuf, float* state, const float* gate,
                               const float* beta, const float* z, const float* gamma, float eps, float l2eps, float* y,
                               uint16_t* y16, int64_t T, void* stream, int64_t ld16, bool* out_bf16, int64_t qkv_ld, int64_t z_ld, bool qkv_bf16, bool z_bf16) {
    return gdn_fused_impl(history, qkv, conv_w, hbuf, state, gate, beta, z, gamma, eps, l2eps, y, y16, T, stream, ld16, out_bf16, qkv_ld, z_ld, qkv_bf16, z_bf16);
}
void gdn_recurrence_state_only(float* state, const float* h, const float* gate, const float* beta, float* y,
                               int64_t T, void* stream) {
    static const bool head = [] { const char* v = std::getenv("STRATA_GDN_HEAD"); return v != nullptr && std::atoi(v) != 0; }();
    static const bool serial = std::getenv("STRATA_GDN_REC_HEADS") != nullptr;
    gdn_recurrence_impl(head && !serial ? 1 : 0, state, h, gate, beta, nullptr, nullptr, 0.0f, y, nullptr, T,
                        stream, 0, /*with_out=*/false);
}
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream, int64_t ld) {
    const int64_t stride = ld > 0 ? ld : n_expert;
    if (n_expert == 512)
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_route_kernel_v0<16>), ::strata::rt::to_dim3(((unsigned) ((T + 7) / 8))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), logits, ids, weights, T, stride);
    else if (n_expert == 256)
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_route_kernel_v0<8>), ::strata::rt::to_dim3(((unsigned) ((T + 7) / 8))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), logits, ids, weights, T, stride);
    else
        strata::kernels::router_top10(logits, (int) T, (int) n_expert, KU, ids, weights, stream);
    check("route");
}
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("blob_dequant_kernel"), ::strata::rt::to_dim3((blocks_for((int64_t) BLOB_GU_ROWS * BLOB_ROW_GU + (int64_t) N * BLOB_ROW_D))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), blob, gu16, down16);
    check("blob_dequant");
}
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("blob_dequant_kernel"), ::strata::rt::to_dim3((blocks_for((int64_t) BLOB_GU_ROWS * BLOB_ROW_GU + (int64_t) N * BLOB_ROW_D))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), blob, gu16, down16);
    check("blob_dequant_f16");
}

void fewrows_record(void* rec, const void* blob, int ne, int o0, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("fewrows_record_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), (uint8_t*) rec, (unsigned long long) (uintptr_t) blob, ne, o0);
    check("fewrows_record");
}
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    if (n <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_swiglu_il_kernel_v0), ::strata::rt::to_dim3((blocks_for(n * FFC))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), gu, h16, n);
    check("swiglu_interleaved");
}
void swiglu_split_f16(const float* gu, uint16_t* h16, int64_t rows, int n_ff, bool interleaved, void* stream) {
    if (rows <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("swiglu_split_f16_kernel"), ::strata::rt::to_dim3((blocks_for(rows * n_ff))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), gu, h16, rows, n_ff, interleaved);
    check("swiglu_split_f16");
}
void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream, bool* out_bf16) {
    if (n <= 0) return;
    if constexpr ((FFC & 3) == 0) {
        if ((((uintptr_t) g | (uintptr_t) u) & 15u) == 0 && (((uintptr_t) h16) & 7u) == 0) {
            const int64_t n4 = n * (FFC / 4);
            static const bool r97_sw_bf16 = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W16_BF16", false);
            if (out_bf16 != nullptr && r97_sw_bf16 && strata::core::r9700_pf_fast()) {
                 ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_swiglu_pair4_kernel_v0<true>), ::strata::rt::to_dim3((blocks_for(n4))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), reinterpret_cast<const float4*>(g), reinterpret_cast<const float4*>(u),
                    reinterpret_cast<uint2*>(h16), n4);
                *out_bf16 = true;
                check("swiglu_pair");
                return;
            }
             ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_swiglu_pair4_kernel_v0<false>), ::strata::rt::to_dim3((blocks_for(n4))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), reinterpret_cast<const float4*>(g), reinterpret_cast<const float4*>(u),
                reinterpret_cast<uint2*>(h16), n4);
            check("swiglu_pair");
            return;
        }
    }
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("swiglu_pair_kernel"), ::strata::rt::to_dim3((blocks_for(n * FFC))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), g, u, h16, n);
    check("swiglu_pair");
}
void swiglu_pair_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream, bool* out_bf16,
                             int64_t ld, int64_t off, float* sg_out, int64_t sg_col) {
    if (n <= 0) return;
    const int64_t n4 = n * (FFC / 4);
    const int64_t ld4 = (ld > 0 ? ld : 2 * FFC) / 4;
    const int64_t off4 = off / 4;
    static const bool r97_sw_bf16 = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W16_BF16", false);
    if (out_bf16 != nullptr && r97_sw_bf16 && strata::core::r9700_pf_fast()) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("swiglu_pair4_interleaved_kernel"), ::strata::rt::to_dim3((blocks_for(n4))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), reinterpret_cast<const float4*>(gu), reinterpret_cast<uint2*>(h16), n, ld4, off4, sg_out, sg_col);
        *out_bf16 = true;
        check("swiglu_pair_interleaved");
        return;
    }
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("swiglu_pair4_interleaved_kernel"), ::strata::rt::to_dim3((blocks_for(n4))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), reinterpret_cast<const float4*>(gu), reinterpret_cast<uint2*>(h16), n, ld4, off4, sg_out, sg_col);
    check("swiglu_pair_interleaved");
}
bool bf16_dot_rows(const uint16_t* x16, const uint16_t* w16, float* y, int64_t T, void* stream) {
    (void) x16; (void) w16; (void) y; (void) T; (void) stream;
    return false;
}
namespace {

}  // namespace
namespace {

}  // namespace
void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t n4 = n / 4, b = std::min<int64_t>((n4 + 255) / 256, 4096);
    if (n4 > 0)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("copy_f4_kernel"), ::strata::rt::to_dim3(((unsigned) b)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), (float4*) dst, (const float4*) src, n4);
    if (n % 4) copy_i32((int32_t*) dst + n4 * 4, (const int32_t*) src + n4 * 4, n % 4, stream);
    check("copy_f32_wide");
}
void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t b = (n + 255) / 256;
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_copy_i32_kernel_v0), ::strata::rt::to_dim3(((unsigned) (b < 256 ? b : 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), dst, src, n);
    check("copy_i32");
}
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gather_rows16_kernel_v0), ::strata::rt::to_dim3((blocks_for(n * (width / 8)))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x16, src, dst16, n, width);
    check("gather_rows16");
}
namespace {






}  // namespace
void moe_combine_peer16(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg,
                        const uint16_t* peer16, int64_t rows_local, float* bo, int64_t T, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("moe_combine_peer16_kernel"), ::strata::rt::to_dim3((blocks_for(T * N))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), Dm, slot, w, shared, sg, peer16,
                                                                                      rows_local, bo, T);
    check("moe_combine_peer16");
}
void peer_gather_add(float* sum, const float* rows, int64_t r0, const float* wk, const int32_t* pair, const int32_t* tok,
                     const int32_t* start, const int32_t* list, int64_t n_tok, void* stream) {
    if (n_tok <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("peer_gather_add_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) ((N + 255) / 256), (unsigned) n_tok))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), sum, rows, r0, wk, pair, tok, start, list);
    check("peer_gather_add");
}
void sums_to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("sums_to_f16_kernel"), ::strata::rt::to_dim3((blocks_for(n))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, y, n);
    check("sums_to_f16");
}
void f16_to_f32_wide(float* dst, const uint16_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("f16_to_f32_wide_kernel"), ::strata::rt::to_dim3((blocks_for(n / 8))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), reinterpret_cast<float4*>(dst),
                                                                                    reinterpret_cast<const uint4*>(src), n / 8);
    check("f16_to_f32_wide");
}
void moe_combine_peer(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg,
                      const float* peer, int64_t rows_local, float* bo, int64_t T, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("moe_combine_peer_kernel"), ::strata::rt::to_dim3((blocks_for(T * N))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), Dm, slot, w, shared, sg, peer, rows_local,
                                                                                    bo, T);
    check("moe_combine_peer");
}
void peer_scatter_add(float* sum, const float* rows, const float* wk, const int32_t* pair, int64_t n, void* stream) {
    if (n <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("peer_scatter_add_kernel"), ::strata::rt::to_dim3((blocks_for(n * N))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), sum, rows, wk, pair, n);
    check("peer_scatter_add");
}
void moe_combine(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo,
                 int64_t T, void* stream, const float* row_sd) {
    if (((reinterpret_cast<uintptr_t>(Dm) | reinterpret_cast<uintptr_t>(shared) | reinterpret_cast<uintptr_t>(bo)) & 15) == 0) {
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_moe_combine4_kernel_v0), ::strata::rt::to_dim3((blocks_for(T * (N / 4)))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), Dm, slot, w, reinterpret_cast<const float4*>(shared), sg, reinterpret_cast<float4*>(bo), T, row_sd);
        check("moe_combine");
        return;
    }
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("moe_combine_kernel"), ::strata::rt::to_dim3((blocks_for(T * N))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), Dm, slot, w, shared, sg, bo, T, row_sd);
    check("moe_combine");
}
void moe_combine16(const uint16_t* Dm16, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo, int64_t T,
                   void* stream) {
    if (T <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("moe_combine16_kernel"), ::strata::rt::to_dim3((blocks_for(T * (N / 4)))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), Dm16, slot, w, reinterpret_cast<const float4*>(shared), sg, reinterpret_cast<float4*>(bo), T);
    check("moe_combine16");
}
void moe_shared_init(const float* shared, const float* sg, float* acc, int64_t T, void* stream) {
    if (T <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("moe_shared_init_kernel"), ::strata::rt::to_dim3((blocks_for(T * N))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), shared, sg, acc, T);
    check("moe_shared_init");
}
void moe_scatter_add(const float* Dm, const int32_t* u_tok, const int32_t* u_off, const int32_t* u_rows,
                     const float* u_w, int64_t n_u, float* acc, void* stream) {
    if (n_u <= 0) return;
    const strata::rt::Dim3 grid((unsigned) n_u, (unsigned) ((N + 255) / 256));
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("moe_scatter_add_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), Dm, u_tok, u_off, u_rows, u_w, acc);
    check("moe_scatter_add");
}
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    if (rows <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("rms_rows_kernel"), ::strata::rt::to_dim3(((unsigned) rows)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, w, cols, ld, eps);
    check("rms_rows");
}
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
          const strata::kernels::RopeScaling& scaling, void* stream) {
    // The engine validates the resolved config at startup with the same rule (generate.cpp), so this only
    // fires for a caller that bypassed it; the prompt path has no error return here, so it stops the process.
    if (const char* why = strata::kernels::rope_scaling_invalid(scaling)) {
        std::fprintf(stderr, "prefill rope: invalid rope scaling: %s\n", why);
        std::exit(1);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / 64.0f);
    const strata::kernels::RopeKernelArgs k = scaling.kernel_args(64);   // none: the identity constants
    const strata::kernels::RopeTab rt = strata::kernels::rope_table_for(scaling);
    if (rt.cos != nullptr)
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("rope_kernel"), ::strata::rt::to_dim3(((unsigned) (T * heads))), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, heads, dim, ld, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            strata::kernels::mrope_table(), rt);
    else
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("rope_kernel"), ::strata::rt::to_dim3(((unsigned) (T * heads))), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, heads, dim, ld, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            strata::kernels::mrope_table(), rt);
    check("rope");
}
void rms_rope_rows(const float* in, int64_t in_ts, int64_t in_hs, float* out, int64_t out_ts, const float* w, int64_t T,
                   int64_t heads, int64_t dim, float eps, int64_t pos0, const strata::kernels::RopeScaling& scaling,
                   void* stream) {
    if (T <= 0) return;
    if (dim < 64 || dim > 256) {
        std::fprintf(stderr, "prefill rms_rope_rows: dim %lld is outside 64..256\n", (long long) dim);
        std::exit(1);
    }
    if (const char* why = strata::kernels::rope_scaling_invalid(scaling)) {
        std::fprintf(stderr, "prefill rope: invalid rope scaling: %s\n", why);
        std::exit(1);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / 64.0f);
    const strata::kernels::RopeKernelArgs k = scaling.kernel_args(64);
    const strata::kernels::RopeTab rt = strata::kernels::rope_table_for(scaling);
    if (rt.cos != nullptr)
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_rms_rope_rows_kernel_v0<true>), ::strata::rt::to_dim3(((unsigned) (T * heads))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), in, in_ts, in_hs, out, out_ts, w, heads, dim, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
            k.ext_factor, k.attn_factor, strata::kernels::mrope_table(), rt);
    else
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_rms_rope_rows_kernel_v0<false>), ::strata::rt::to_dim3(((unsigned) (T * heads))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), in, in_ts, in_hs, out, out_ts, w, heads, dim, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
            k.ext_factor, k.attn_factor, strata::kernels::mrope_table(), rt);
    check("rms_rope_rows");
}
void split_q(const float* q_full, float* q, int64_t T, void* stream) {
    const int64_t n = CompiledQsaQueryRows::elements(T);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("split_q_kernel"), ::strata::rt::to_dim3((blocks_for(n))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), q_full, q, n);
    check("split_q");
}
void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream, int64_t ld16) {
    const int64_t n = CompiledQsaQueryRows::elements(T);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gate_attn_kernel_v0), ::strata::rt::to_dim3((blocks_for(n))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), attn, q_full, out16, n,
                                                                      CompiledQsaQueryRows::output_stride(ld16));
    check("gate_attn");
}


namespace {

}  // namespace

void df2_tap_rows_bf16(const uint16_t* src_bf16, float* dst, int64_t dst_stride, int64_t N, int n_rows, void* stream) {
    if (n_rows <= 0 || N <= 0 || (N & 3) != 0) return;
    const int64_t total = (int64_t) n_rows * (N / 4);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("df2_tap_rows_bf16_kernel"), ::strata::rt::to_dim3((blocks_for(total))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), src_bf16, dst, dst_stride, N / 4, n_rows, 1);
    check("df2_tap_rows_bf16");
}

void df2_tap_rows_strided_bf16(const uint16_t* src_bf16, float* dst, int64_t dst_stride, int64_t N, int n_rows,
                               int64_t row_stride, void* stream) {
    if (n_rows <= 0 || N <= 0 || (N & 3) != 0 || row_stride <= 0) return;
    const int64_t total = (int64_t) n_rows * (N / 4);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("df2_tap_rows_bf16_kernel"), ::strata::rt::to_dim3((blocks_for(total))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), src_bf16, dst, dst_stride, N / 4, n_rows, row_stride);
    check("df2_tap_rows_strided_bf16");
}

// ---- begin inlined engine/src/prefill/qsa_attn_r9700.inc ----
// engine/src/prefill/qsa_attn_r9700.inc
// Included inside engine/src/prefill/kernels.cu (under namespace strata::prefill).
// RDNA 4 (gfx1201, Radeon AI PRO R9700, STRATA_R9700_Q4=1) Shared-KV Q_BLK=8 Block-Union WMMA QSA Prompt Attention.
//
// 1. qsa_union_q8_r9700_kernel: O(cap) 1-warp-per-group 8-way sorted block merge (0 B LDS, constant time from 4K to 128K!).
//    Emits compacted ((blk_id << 8) | q_mask) into already-allocated idle m.attn scratch with coalesced 128B warp stores.
// 2. qsa_prompt_attn_q8_r9700_kernel: 256 threads (4 dim-warps x 2 q-groups = 8 queries), WCH=16, 26 KiB LDS,
//    <= 192 VGPRs -> 2 CTAs/CU (8 waves/SIMD), PRIV=0, fused gated BF16 output.

namespace r9700_qsa_pa {

constexpr int PA_HD = 256;
constexpr int PA_G = 8;
constexpr int PA_QBLK = 8;
constexpr int PA_WCH = 16;
constexpr int PA_R = 4;               // idx_block = 4
constexpr int PA_KV_Q8_GRP = 64;
constexpr int PA_U_STRIDE = 4128;     // >= 8 * (2051/4 + 2) = 4112

using pa_h8 = _Float16 __attribute__((ext_vector_type(8)));
using pa_h2 = _Float16 __attribute__((ext_vector_type(2)));
using pa_f8 = float __attribute__((ext_vector_type(8)));







// Kernel 1: O(cap) 1-warp-per-group 8-way sorted block merge (0 B LDS, 8 warps/CTA).


struct SmemPaQ8Tight {
    uint32_t sVt[4][64][4];          //  4,096 B: 4 dim-warps x 64 dims x 4 u32 cells (16B-aligned!)
    float    sPart[4][64][16];       // 16,384 B: 4 dim-warps x 64 rows x 16 cells (separate from sP -> eliminates barrier!)
    union {
        uint32_t sK[4][PA_WCH][16];  //  4,096 B: 4 dim-warps x 16 cells x 64 B
        float    sP[64][16];         //  4,096 B: aliases sK only (sK is dead after QK!)
    } u;
    float    sKs[4][PA_WCH];         //    256 B
    float    sVs[4][PA_WCH];         //    256 B
    float    sQdown[PA_QBLK];        //     32 B
    float    sQup[PA_QBLK];          //     32 B
    int      sNkv[PA_QBLK];          //     32 B
    float    sMrow[64];              //    256 B
    float    sLsum[64];              //    256 B
    float    sAlpha[64];             //    256 B
    int      sCell[PA_WCH];          //     64 B
    uint8_t  sQmask[PA_WCH];         //     16 B
    uint8_t  sValid[PA_WCH];         //     16 B
};




constexpr int PA_QBLK4 = 4;
constexpr int PA_U_STRIDE4 = 2064;    // >= 4 * (2051/4 + 2) = 2056

// Kernel 3: O(cap) 1-warp-per-group 4-way sorted block merge (0 B LDS, 8 warps/CTA).


struct SmemPaQ4Tight {
    uint32_t sVt[4][64][4];          //  4,096 B
    float    sPart[4][32][16];       //  8,192 B (half of Q8 -> 17.0 KiB total -> 3 CTAs/CU!)
    union {
        uint32_t sK[4][PA_WCH][16];  //  4,096 B
        float    sP[32][16];         //  2,048 B
    } u;
    float    sKs[4][PA_WCH];         //    256 B
    float    sVs[4][PA_WCH];         //    256 B
    float    sQdown[PA_QBLK4];       //     16 B
    float    sQup[PA_QBLK4];         //     16 B
    int      sNkv[PA_QBLK4];         //     16 B
    float    sMrow[32];              //    128 B
    float    sLsum[32];              //    128 B
    float    sAlpha[32];             //    128 B
    int      sCell[PA_WCH];          //     64 B
    uint8_t  sQmask[PA_WCH];         //     16 B
    uint8_t  sValid[PA_WCH];         //     16 B
};

// Kernel 4: 3-CTA/CU Shared-KV Q_BLK=4 WMMA QSA Prompt Attention (1 WMMA M-tile/warp -> ~110 VGPRs, PRIV=0).


}  // namespace r9700_qsa_pa

bool qsa_prompt_attn_q8_r9700(const float* q, const strata::kernels::QsaAttnPools& pools, const int32_t* ids,
                              const int32_t* steps, int64_t cap, const strata::kernels::QsaShapes& s,
                              const float* qf, uint16_t* o16, int64_t ld16, int64_t n_q, int64_t max_kv,
                              void* scratch_attn, void* stream) {
    const int pa_q8_max_kv = strata::core::r9700_pf_sub_int("STRATA_R9700_Q4_PF_PA_Q8_MAXKV", 4096);
    if (n_q < 64 || max_kv <= 0 || max_kv > pa_q8_max_kv ||
        qf == nullptr || o16 == nullptr || scratch_attn == nullptr) return false;
    if (strata::kernels::qsa_pools_fp8(pools) || !pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale ||
        pools.k_q4 || pools.v_q4 || !pools.page_table) return false;
    if (s.head_dim != r9700_qsa_pa::PA_HD || s.n_head != s.n_head_kv * r9700_qsa_pa::PA_G ||
        s.idx_block != r9700_qsa_pa::PA_R || ld16 < s.n_head * r9700_qsa_pa::PA_HD || cap > 2056) return false;
    if (!strata::core::r9700_pf_fast() || !strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_Q8", true)) return false;

    const int64_t n_grp = (n_q + r9700_qsa_pa::PA_QBLK - 1) / r9700_qsa_pa::PA_QBLK;
    uint32_t* u_cnt = reinterpret_cast<uint32_t*>(scratch_attn);
    const size_t cnt_words = ((size_t) n_grp + 63u) & ~size_t(63u);
    uint32_t* u_entries = u_cnt + cnt_words;

    strata::rt::Stream st = (strata::rt::Stream) stream;
    const unsigned u_blks = (unsigned) ((n_grp + 7) / 8);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("r9700_qsa_pa::qsa_union_q8_r9700_kernel"), ::strata::rt::to_dim3((u_blks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), ids, steps, cap, n_q, n_grp, u_cnt, u_entries);
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) r9700_qsa_pa::PA_HD);
    const strata::rt::Dim3 grid((unsigned) n_grp, (unsigned) s.n_head_kv);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("r9700_qsa_pa::qsa_prompt_attn_q8_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), q, pools, steps, u_cnt, u_entries, (int) n_q, (int) s.n_head_kv, (int) s.page_size, scale_log2, qf, o16, ld16);
    check("qsa_prompt_attn_q8_r9700");
    return true;
}


bool qsa_prompt_attn_q4_r9700(const float* q, const strata::kernels::QsaAttnPools& pools, const int32_t* ids,
                              const int32_t* steps, int64_t cap, const strata::kernels::QsaShapes& s,
                              const float* qf, uint16_t* o16, int64_t ld16, int64_t n_q, int64_t max_kv,
                              void* scratch_attn, void* stream) {
    const int pa_q4_max_kv = strata::core::r9700_pf_sub_int("STRATA_R9700_Q4_PF_PA_Q4_MAXKV", 4096);
    if (n_q < 64 || max_kv <= 0 || max_kv > pa_q4_max_kv ||
        qf == nullptr || o16 == nullptr || scratch_attn == nullptr) return false;
    if (strata::kernels::qsa_pools_fp8(pools) || !pools.k_q || !pools.v_q || !pools.k_scale || !pools.v_scale ||
        pools.k_q4 || pools.v_q4 || !pools.page_table) return false;
    if (s.head_dim != r9700_qsa_pa::PA_HD || s.n_head != s.n_head_kv * r9700_qsa_pa::PA_G ||
        s.idx_block != r9700_qsa_pa::PA_R || ld16 < s.n_head * r9700_qsa_pa::PA_HD || cap > 2056) return false;
    if (!strata::core::r9700_pf_fast() || !strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_Q4", false)) return false;

    const int64_t n_grp = (n_q + r9700_qsa_pa::PA_QBLK4 - 1) / r9700_qsa_pa::PA_QBLK4;
    uint32_t* u_cnt = reinterpret_cast<uint32_t*>(scratch_attn);
    const size_t cnt_words = ((size_t) n_grp + 63u) & ~size_t(63u);
    uint32_t* u_entries = u_cnt + cnt_words;

    strata::rt::Stream st = (strata::rt::Stream) stream;
    const unsigned u_blks = (unsigned) ((n_grp + 7) / 8);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("r9700_qsa_pa::qsa_union_q4_r9700_kernel"), ::strata::rt::to_dim3((u_blks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), ids, steps, cap, n_q, n_grp, u_cnt, u_entries);
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) r9700_qsa_pa::PA_HD);
    const strata::rt::Dim3 grid((unsigned) n_grp, (unsigned) s.n_head_kv);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("r9700_qsa_pa::qsa_prompt_attn_q4_r9700_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), q, pools, steps, u_cnt, u_entries, (int) n_q, (int) s.n_head_kv, (int) s.page_size, scale_log2, qf, o16, ld16);
    check("qsa_prompt_attn_q4_r9700");
    return true;
}

// ---- end inlined engine/src/prefill/qsa_attn_r9700.inc ----


}  // namespace strata::prefill

