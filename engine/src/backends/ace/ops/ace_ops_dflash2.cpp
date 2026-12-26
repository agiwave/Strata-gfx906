// src/kernels/cuda/dflash2.cu - the small kernels of the DFlash2 drafter.  See include/strata/kernels/dflash2.hpp.
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/dflash2_mask.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/core/kqp_cuda.hpp"
#include "strata/core/per_device_flag.hpp"
#include "strata/core/r9700_q4_draft.hpp"
#include "strata/core/sm120_series.hpp"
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
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

constexpr int HD = kDf2Hd;
inline constexpr bool kDf2PdlPrefetch = false;
#define DF2_PDL_RESTRICT __restrict__
int g_gemm_variant = 0;   // bench only (df2_gemm_variant)
int g_attn_variant = 0;   // bench only (df2_attention_variant)

void check(const char* what) {
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "dflash2 kernel %s: %s\n", what, strata::rt::error_string(e));
        throw std::runtime_error(std::string("dflash2 kernel ") + what + ": " + strata::rt::error_string(e));
    }
}



// Bit-exact Wave32 register-only butterfly reductions via s26ts::xmov (v_permlanex16_b32 + DPP row_xmask on gfx10+,
// __shfl_xor_sync on CUDA / gfx906), eliminating ds_bpermute LDS round-trips across all DFlash2 drafter kernels.












#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
#define STRATA_DF2_WMMA_GFX11 1
#else
#define STRATA_DF2_WMMA_GFX11 0
#endif
#define STRATA_DF2_WMMA_GFX12 0

// ---- the grouped dynamic 2-tap convolution over the block's rows










// one block per (row, head), 128 threads: out = rope(rmsnorm(in) * gamma)




// ---- attention.  grid (query_heads / 4, kDf2MaxChunks), 128 threads.  The 32 queries (4 heads x 8 rows) of a query group share each key tile;
// S = Q K^T in 4 x 4 register tiles (64 threads), the online softmax per query, O += P V in 4 x 8 register tiles (128 threads).
constexpr int AS = 132;   // smem row stride of the Q / K / V tiles (float4 aligned, conflict-free for the 4 x 4 tiles)
constexpr int PS = 36;    // stride of the transposed probabilities P[key][query]


// Wave32 FP16 WMMA DFlash2 attention (gfx1100..gfx1151, STRATA_DFLASH_WMMA=1):
// Stages Q[32][136] and K[32][136] / V^T[128][36] in _Float16 (~24.4 KiB LDS vs ~42 KiB FP32 -> 2x CTA occupancy).
// All 4 Wave32s stay 100% active on S = Q * K^T (2x2 tiles of 16x16x16) and O += P * V (2x8 tiles of 16x16x16)
// via direct __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 (zero rocWMMA dependency).
typedef _Float16 df2_h16 __attribute__((ext_vector_type(16)));
typedef float df2_f8 __attribute__((ext_vector_type(8)));



constexpr int AS_H = 136;   // 16-byte aligned FP16 Q/K stride (272 B)
constexpr int VS_H = 40;    // 16-byte aligned FP16 transposed V[d][t] stride (80 B = 32 keys + 8 pad)
constexpr int PS_H = 40;    // 16-byte aligned FP16 P[q][t] stride (80 B = 32 keys + 8 pad)



typedef _Float16 df2_h8 __attribute__((ext_vector_type(8)));



// Native RDNA4 gfx1201 Wave32 FP16 WMMA DFlash2 attention with optional BF16 KV ring (STRATA_R9700_Q4=1)


static bool df2_attn_wmma_g12_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_DFLASH_WMMA");
        if (v == nullptr || v[0] == '\0') return -1;
        return v[0] != '0' ? 1 : 0;
    }();
    if (env == 0) return false;
    static strata::core::PerDeviceFlag<> g12_dev;
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok) { (void) strata::rt::last_error(); return false; }
    const bool g12 = g12_dev.get(dev, [](int d) {
        strata::rt::DeviceProps p;
        return strata::rt::get_device_properties(&p, d) == strata::rt::Ok && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName);
    });
    if (!g12) return false;
    if (env > 0) return true;
    return strata::core::r9700_q4_draft_part("STRATA_R9700_Q4_DF2_WMMA", true);
}

static bool df2_attn_wmma_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_DFLASH_WMMA");
        if (v == nullptr || v[0] == '\0') return -1;
        return v[0] != '0' ? 1 : 0;
    }();
    if (env == 0) return false;
    static strata::core::PerDeviceFlag<> g11_dev;
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok) { (void) strata::rt::last_error(); return false; }
    const bool g11 = g11_dev.get(dev, [](int d) {
        strata::rt::DeviceProps p;
        return strata::rt::get_device_properties(&p, d) == strata::rt::Ok && strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName);
    });
    if (!g11) return false;
    if (env > 0) return true;
    const char* off11 = std::getenv("STRATA_GFX11_DEFAULTS");
    const char* woff11 = std::getenv("STRATA_GFX11_WMMA_DEFAULTS");
    return !(off11 != nullptr && off11[0] == '0') && !(woff11 != nullptr && woff11[0] == '0');
}

// Clean-room MIT sm_80+ BF16 Tensor Core DFlash2 attention (Ampere RTX 3090 + Blackwell RTX 5090).
// Uses PTX mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 for both S = Q * K^T (all 128 threads active)
// and O = O * corr + P * V, keeping exact FP32 online softmax and full FP32 dynamic range via BF16 operands.
#define STRATA_DF2_TC_SM80 0








// ---- Q8 GEMM for up to 8 activation columns (the drafter's matrices)
//
// Weights are TILED (df2_q8_tile makes them from GGUF Q8_0 blocks): a group of 8 rows is one unit; per 512 values of the reduction axis (a "step",
// 16 Q8 blocks) the group stores the 8 rows' 512 int8 one after the other (4 KB), so a warp that works on a group reads 4 KB contiguous per step
// (lane = block * 2 + half: one 16-byte load per row).  The fp16 block scales follow all the int8 of the matrix, in the same tile order (8 rows x 16
// blocks = 256 bytes a step).  Activations: x_q (int8 [col][n_in]) and x_d (float [col][n_in / 32]); a column's 512 bytes of a step are contiguous.
struct Df2Seg { const int8_t* q; const __half* d; float* y; int n_out; int row0; };
struct Df2Segs { Df2Seg s[3]; int n; };

// The matrix a warp's rows belong to.  Constant indices only: a loop over segs.s[si] makes the by-value parameter struct live in local memory (STACK 104 in the spill guard).




// The same GEMM with R rows a warp instead of 8 (R = 4, 2, 1): a group of 8 rows is shared by 8 / R warps, each reading only its rows' weights.  Every output keeps
// the arithmetic of gemm8_kernel (lane l's partial sums run over the same steps in the same order, the same shuffle tree), so the result is bitwise the same;
// what changes is the number of warps in flight: the small matrices (fc 2560 rows = 320 groups, the 640-row convolution kernels) fill only a third of the
// card with one warp per group, and a warp that waits for its 4 KB step per row stalls the group.


// ---- Q4_0 variant of the same GEMM (opt-in drafter pack, dtype "q4_0"; a weight is 4 bits, the activations stay int8)
//
// Same tiling as the Q8 plane: a group of 8 rows is a unit and a step is 512 values of the reduction axis.  A row's 512 values are 256 bytes in the
// step (2 KB for the group), lane = block * 2 + half takes 8 bytes = 16 values as two words.  Word 0 holds values 0-3 in its four low nibbles and
// 4-7 in its four high nibbles, word 1 holds 8-11 and 12-15, so (w & 0x0F0F0F0F) and ((w >> 4) & 0x0F0F0F0F) are the int8 words dp4a wants, as
// unsigned q = 0..15 (value = (q - 8) * d, ggml Q4_0).  sum((q - 8) x) = sum(q x) - 8 sum(x): the sum of the lane's 16 activations is one more dp4a
// per word and column, shared by the 8 rows.  The fp16 block scales follow the nibble plane (n_out * n_in / 2 bytes) in the Q8 plane's order.


// The Q4_0 GEMM with R rows a warp (R = 4, 2, 1) instead of 8, as gemm_rows_kernel is to gemm8_kernel: a group of 8 rows is shared by 8 / R warps, each reading only its
// rows' nibbles and scales; every output keeps the arithmetic of gemm4_kernel (same steps in the same order per lane, the same xsum and shuffle tree), so the result is bitwise
// the same.  The activations' per-column sum is recomputed by each of the group's warps (4 dp4a a column and step).

// Persistent Q4_0 GEMMs for the drafter's large matrices (variants 50 / 51: the gfx1030 / 1031 / 1032 table of
// df2_q4_auto, or STRATA_DF2_GEMM4=50 / 51).  The block copies the activations (8 x n_in codes and their scales) into
// LDS once, and its warps walk row groups.  The nibbles are made signed (q - 8), so no per-column code sum is needed.
// Per lane, the same integer products are summed in the same order as gemm4_rows_kernel, and the halving butterfly adds
// the same partners as its shuffle tree, so the outputs are bitwise those of variant 21.  gemm4_lds_pf_kernel also
// loads the next row group's weights into registers before it computes the current one (S = n_in / 512, compile-time).






#define STRATA_DF2_G4X 1


// Clean-room MIT sm_80+ INT8 Tensor Core DFlash2 GEMM (Ampere RTX 3090 + Blackwell RTX 5090 / PRO 5000).
// Uses PTX mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 matching DFlash2's exact ncols <= 8 shape:
// each 128-thread CTA owns 16 output rows (two 8-row tiled groups), stages the 512-K activation step in smem (4.5 KB),
// and splits the 16 K-blocks across 4 warps with 16-byte coalesced uint4 loads on Q4_0 weights (exact signed q - 8,
// zero xsum overhead, zero weight smem, zero spills).



// Native RDNA4 gfx1201 Wave32 INT8 WMMA DFlash2 GEMM (STRATA_R9700_Q4=1):
// 128-thread CTA (4 waves) owns 16 output rows x ncols <= MAXC columns, splits 16 K-blocks of 32 across 4 waves,
// unpacks Q4_0 weights directly to signed int8 (q - 8) via df2_u4x4_to_s8x4 (zero xsum overhead, 0 spills).





// Clean-room MIT sm_80+ batched INT8 Tensor Core DFlash2 GEMM for arbitrary ncols (prefill context updates):
// each 128-thread CTA owns 16 output rows x up to 64 columns, reading weights ONCE per 64 tokens (8x fewer weight loads!).


// quantize one 32-block of one row to the planar activation layout (a warp: lane = element)


// rows [ncols][K] -> planar; grid (ceil(K / 32 / 8), ncols), 256 threads (a warp per block)


// RMS norm of row `col` (N values) then the planar quantization of the normalized values; also writes them when xn != null.  One block of 256 per row.


// conv (as conv_kernel, no residual) then the planar quantization: grid (ceil(H / 32 / 8), rows), 256 threads


// h += conv(x) (the finish convolution with its residual), then RMS norm of the new h with `gamma` -> xn (optional) and the planar quantization.
// One block of 1024 threads per row: a warp owns whole 32-blocks (80 of them for 2560, 208 for 6656), so the
// quantization needs no exchange.  The unrolled tile count is DF2_CONV_TILES (7 -> H up to 7168); for the
// original H <= 3072 tiles j=3..6 are skipped by the `blk < nb` guard, so the ss accumulation order and every
// stored value are bitwise identical to the old 3-tile kernel.
#define DF2_CONV_TILES 7

#undef DF2_CONV_TILES

// q and k of the block: per (row, head) RMS norm and rope; blockIdx.y < q_heads is a q head (-> qo, row-major rows), the rest k heads (-> ko)


// the context update's ring write: K norm + rope of (row, head) and the V copy, both into the head-major ring slot pos % slots


// BF16 KV ring write: bit-exact round-to-nearest-even bf16 matching attn_part_tc_kernel's conversion, halving KV ring traffic.





// silu(gate) * up then the planar quantization: grid (ceil(I / 32 / 8), rows), 256 threads


// GGUF Q8_0 blocks (34 bytes: fp16 d, 32 int8) of a [n_out][n_in] matrix -> the tiled qs plane (n_out * n_in bytes) and the tiled d plane; one thread per block


// ggml Q4_0 blocks (18 bytes: fp16 d, 16 bytes with value i in the low nibble of byte i and value i + 16 in the high nibble) of a [n_out][n_in] matrix -> the
// nibble plane (n_out * n_in / 2 bytes, the layout above) and the tiled d plane; one thread per block


// ---- top-16
constexpr int TK_CHUNK_MAX = 4096;






// one value / eight values of a ggml Q4_0 row of 256 (8 blocks of 18 bytes: fp16 d, then 16 bytes with value i in the low nibble of byte i and value i + 16 in the high one)


// ---- the selector's walk: one block of 256 threads (fallback when rows <= 1 or no pair scratch)


// Parallel pair-score precomputation: 1 + (rows - 1) * kDf2TopK blocks compute every possible (position, predecessor)
// score row concurrently in one DRAM round-trip instead of 7 serial codebook gather chains. Bitwise identical to select_kernel.









}  // namespace

void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject, int64_t inj_stride, float* out, int64_t out_stride,
                int rows, int64_t n_embd, int hc, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("tap_gr_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) ((n_embd + 255) / 256), rows))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, R_stride, bo, bo_stride, inject, inj_stride, out,
                                                                                                  out_stride, n_embd, hc);
    check("tap_gr");
}

void df2_conv(const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out, int rows, int H, int group,
              void* stream) {
    const int n = rows * H;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("conv_kernel"), ::strata::rt::to_dim3(((n + 255) / 256)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, dyn, dyn_stride, base, resid, out, rows, H, group);
    check("conv");
}

void df2_rope_table(const int32_t* pos, int rows, float theta, float* table, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("rope_table_kernel"), ::strata::rt::to_dim3((rows)), ::strata::rt::to_dim3((64)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), pos, rows, theta, table);
    check("rope_table");
}

void df2_norm_rope(const float* in, int in_stride, const float* gamma, const int32_t* pos, const float* rope_table, float* out, int slot_mod,
                   int rows, int heads, float eps, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("norm_rope_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(rows, heads))), ::strata::rt::to_dim3((HD)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), in, in_stride, gamma, pos, rope_table, out, slot_mod, heads, eps);
    check("norm_rope");
}

void df2_copy_rows(const float* in, float* out, const int32_t* pos, int slot_mod, int rows, int cols, void* stream) {
    const int n = rows * cols;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("copy_rows_kernel"), ::strata::rt::to_dim3(((n + 255) / 256)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), in, out, pos, slot_mod, rows, cols);
    check("copy_rows");
}

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, float* part, void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch, bool causal) {
    df2_attention(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kDf2Kv * kDf2Gqa, kDf2Kv, part, xq, xd, stream, tag, epoch, causal);
}

bool df2_bf16_ring_supported() {
    if (const char* e = std::getenv("STRATA_DF2_BF16_RING"); e && e[0] == '0') return false;
    // FP32 KV ring (~2 MiB across 5 layers) fits 100% in gfx1201's 64 MiB L3 cache and avoids BF16 unpack ALU.
    const char* e = std::getenv("STRATA_DF2_BF16_RING");
    return (e && e[0] == '1') && df2_attn_wmma_g12_enabled();
}

int df2_attn_part_chunks(int kv_heads) {
    (void) kv_heads;
    return kDf2MaxChunks;
}

bool df2_kv_fuse_supported() {
    return false;
}

void df2_record_kv_all(const Df2KvLayerDesc* layers, int n_layers, int heads, const void* xq, const float* xd,
                       const int32_t* pos, const float* table, int slots, int n_in, int ncols, float eps,
                       bool q4, bool ring_bf16, void* stream, int64_t* tag, const int32_t* epoch) {
    (void) layers; (void) n_layers; (void) heads; (void) xq; (void) xd; (void) pos; (void) table;
    (void) slots; (void) n_in; (void) ncols; (void) eps; (void) q4; (void) ring_bf16; (void) stream; (void) tag; (void) epoch;
    throw std::runtime_error("df2_record_kv_all: unsupported on HIP");
}

void df2_attention_rows(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                        int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream,
                        const int64_t* tag, const int32_t* epoch, bool causal, int block_rows) {
    const int groups = q_heads / 4;
    if (q_heads < 4 || q_heads % 4 || kv_heads < 1 || groups % kv_heads)
        throw std::invalid_argument("df2_attention: each KV head must serve whole groups of four query heads");
    if (block_rows != kDf2Rows && block_rows != kDf2MaxRows)
        throw std::invalid_argument("df2_attention: block_rows must be 8 or 16");
    const int groups_per_kv = groups / kv_heads;
    const int nsplit = block_rows / 8;
    const strata::rt::Dim3 grid(groups * nsplit, kDf2MaxChunks);
    strata::rt::Stream st = (strata::rt::Stream) stream;
    if (block_rows == kDf2Rows && g_attn_variant == 0 && df2_attn_wmma_g12_enabled()) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("attn_part_wmma_gfx12_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(groups, kDf2MaxChunks))), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(st), q, static_cast<const void*>(kring), static_cast<const void*>(vring), kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, tag, epoch, causal);
        check("attn_part_wmma_gfx12");
    } else if (block_rows == kDf2Rows && g_attn_variant == 0 && df2_attn_wmma_enabled()) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("attn_part_wmma_gfx11_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(groups, kDf2MaxChunks))), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(st), q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, tag, epoch, causal);
        check("attn_part_wmma_gfx11");
    } else
    {
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_attn_part_kernel_v0), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(st), q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, g_attn_variant, tag, epoch, causal, block_rows, q_heads);
        check("attn_part");
    }
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_attn_merge_kernel_v0<false>), strata::rt::Dim3(groups * block_rows * 4), strata::rt::Dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd, block_rows);
    check("attn_merge");
}

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch, bool causal) {
    df2_attention_rows(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, q_heads, kv_heads, part, xq, xd, stream, tag, epoch, causal, kDf2Rows);
}

void df2_attention_bf16(const float* q, const uint16_t* kring, const uint16_t* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                        int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream,
                        const int64_t* tag, const int32_t* epoch, bool causal, int max_chunks) {
    const int groups = q_heads / 4;
    if (q_heads < 4 || q_heads % 4 || kv_heads < 1 || groups % kv_heads)
        throw std::invalid_argument("df2_attention_bf16: each KV head must serve whole groups of four query heads");
    const int groups_per_kv = groups / kv_heads;
    const strata::rt::Dim3 grid(groups, kDf2MaxChunks);
    strata::rt::Stream st = (strata::rt::Stream) stream;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("attn_part_wmma_gfx12_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(st), q, static_cast<const void*>(kring), static_cast<const void*>(vring), kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, tag, epoch, causal);
    check("attn_part_wmma_gfx12_bf16");
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_attn_merge_kernel_v0<false>), strata::rt::Dim3(groups * 32), strata::rt::Dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd, kDf2Rows);
    check("attn_merge_bf16");
}

void df2_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn, int rows, int H, int group,
                        float eps, void* xq, float* xd, void* stream, int block_len) {
    if (H > 7 * 1024) throw std::invalid_argument("df2_conv_rms_quant: H too large");
    if (H % 32 || H <= 0) throw std::invalid_argument("df2_conv_rms_quant: H must be a positive multiple of 32");
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_conv_rms_quant_kernel_v0), strata::rt::Dim3(rows), strata::rt::Dim3(1024), 0, (strata::rt::Stream) stream, x, dyn, dyn_stride, base, h, gamma, xn, H, group, eps, static_cast<int8_t*>(xq), xd, block_len);
    check("conv_rms_quant");
}

void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo, float* ko, int rows, int q_heads, int k_heads,
                      float eps, void* stream) {
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_norm_rope_qk_kernel_v0), strata::rt::Dim3(rows, q_heads + k_heads), strata::rt::Dim3(HD), 0, (strata::rt::Stream) stream, q, k, gq, gk, table, qo, ko, q_heads, k_heads, eps);
    check("norm_rope_qk");
}

void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, float* kring, float* vring, int slots, int rows,
                 int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_kv_ring_kernel_v0), strata::rt::Dim3(rows, heads), strata::rt::Dim3(HD), 0, (strata::rt::Stream) stream, kin, vin, gk, pos, table, kring, vring, slots, heads, eps, tag, epoch);
    check("kv_ring");
}

void df2_kv_ring_bf16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring, int slots, int rows,
                      int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
    ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kv_ring_bf16_kernel"), strata::rt::Dim3(rows, heads), strata::rt::Dim3(HD), 0, (strata::rt::Stream) stream, kin, vin, gk, pos, table, kring, vring, slots, heads, eps, tag, epoch);
    check("kv_ring_bf16");
}

void df2_rope_inv(float theta, double* inv, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_rope_inv_kernel_v0), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((64)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), theta, inv);
    check("rope_inv");
}

void df2_rope_table_inv(const int32_t* pos, int rows, const double* inv, float* table, void* stream) {
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_rope_table_inv_kernel_v0), strata::rt::Dim3(rows), strata::rt::Dim3(64), 0, (strata::rt::Stream) stream, pos, rows, inv, table);
    check("rope_table_inv");
}

void df2_iota_pos(int32_t* pos, int32_t pos0, int rows, void* stream) {
    if (rows <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_iota_pos_kernel_v0), ::strata::rt::to_dim3(((rows + 255) / 256)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), pos, pos0, rows);
    check("iota_pos");
}

void df2_gemm_variant(int v) { g_gemm_variant = v; }
void df2_attention_variant(int v) { g_attn_variant = v; }

// The Q4_0 variant by matrix size (rows = all the launch's output rows).  Default 17 (two warps a block, two rows a warp, unroll 2) on non-sm_120 CUDA.
// On sm_120 (RTX 50 / RTX PRO Blackwell, gated on STRATA_SM120_PERF and not STRATA_DEFAULTS=026, strictly excluding sm_121 GB10): 31 (1w x 1r, unroll 1)
// <=3072: v31 (1w x 1r), <=6144: v40, >6144: v45 (1w x 8r) (measured bitwise winners across all 16 Qwen4 & Flash-Next shapes on sm_120).  gfx12 (R9700, gfx1201, p620, 8 columns, cold weights, two bench runs): the same shape with unroll 1
// (26) is 25-45% faster on every matrix of 1000 rows and more (gate+up 56 -> 44.5 us, down 39 -> 23.4, qkv 26.8 -> 21.4, o 23.6 -> 14.9, fc 61.5 -> 35.2, kv 15.2 -> 10.0), and one
// warp a row with unroll 1 (31) is 2x faster on the 256 and 640 row matrices (akp / mkp 12.1 -> 6.3 us, selector 11.1 -> 5.2); all bitwise the same results.
static int df2_q4_auto(int rows, int n_in) {
    // gfx906 (df2bench q4 q4lite, cold): one row a warp (v20) for the <= 1024-row matrices, four rows a warp
    // with unroll 1 (v42) for the large ones (gate+up 12288: 71 vs 92+ us; down/fc 64/103 vs ~100/140 us).
    (void) n_in;
    return rows <= 1024 ? 20 : 42;
    (void) rows;
    (void) n_in;
    return 17;
}
#ifndef DF2_Q4_AUTO
#define DF2_Q4_AUTO(rows) df2_q4_auto(rows, n_in)   // n_in: the calling df2_gemm's input width
#endif

// The Q8_0 variant by matrix size (rows = all the launch's output rows).  On sm_120 (RTX 50 / RTX PRO Blackwell,
// gated on STRATA_SM120_PERF and not STRATA_DEFAULTS=026, strictly excluding sm_121 GB10): eliminate the rows >= 15000
// cliff that dropped Qwen4 gate+up (12288 rows) into legacy gemm8_kernel<4>, and use 1w x 1r (v24/v26) across all
// shapes (0 spill on sm_120, bitwise identical).
static int df2_q8_auto(int rows, int n_in) {
    // gfx906 (df2bench q8 q4lite, cold): one row a warp (v20) everywhere except large-K matrices (down 6144,
    // fc 10240: 19: 67.5/106.4 us vs 20's 104/141.9 us).  The former default (v1, gemm8_kernel<4>) is 118/142 us
    // on gate+up/fc (VGPR 248, one wave a SIMD).
    (void) rows;
    return n_in >= 4096 ? 19 : 20;
    return rows <= 1024  ? 20
         : rows <= 3072  ? 13
         : rows >= 15000 ? 10
                         : (rows % 32 == 0 ? 1 : 2);
}


void df2_slot_gemm(const Df2Mat* mats, int count, Df2Slots slots, int width, int columns, void* stream) {
    Df2Segs weights{};
    weights.n = count;
    int rows = 0;
    for (int index = 0; index < count; ++index) {
        const auto* codes = static_cast<const int8_t*>(mats[index].w);
        weights.s[index] = {codes, reinterpret_cast<const __half*>(codes + mats[index].n_out * width), nullptr, mats[index].n_out, rows};
        rows += mats[index].n_out;
    }
    if (columns == 3)
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm_rows_kernel_slots"), ::strata::rt::to_dim3((rows / 8)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream)stream), weights, slots, width, columns);
    else if (columns == 2)
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm_rows_kernel_slots"), ::strata::rt::to_dim3((rows / 8)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream)stream), weights, slots, width, columns);
    else throw std::invalid_argument("df2_slot_gemm shape");
    check("df2_slot_gemm");
}

void df2_gemm(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream, bool prefer_tc) {
    if (n < 1 || n > 3 || n_in % 512 != 0 || ncols < 1) throw std::invalid_argument("df2_gemm: unsupported shape");
    Df2Segs segs;
    int rows = 0;
    for (int i = 0; i < n; ++i) {
        if (mats[i].n_out % 16 != 0) throw std::invalid_argument("df2_gemm: n_out must be a multiple of 16");
        if (mats[i].q4 != mats[0].q4) throw std::invalid_argument("df2_gemm: one launch, one weight format");
        const int8_t* q = static_cast<const int8_t*>(mats[i].w);
        segs.s[i] = Df2Seg{q, reinterpret_cast<const __half*>(q + (size_t) mats[i].n_out * n_in / (mats[i].q4 ? 2 : 1)), mats[i].y, mats[i].n_out, rows};
        rows += mats[i].n_out;
    }
    segs.n = n;
    const int8_t* xqp = static_cast<const int8_t*>(xq);
    strata::rt::Stream st = (strata::rt::Stream) stream;
    if (ncols > 8) {
        if (g_gemm_variant == 0 && (rows & 15) == 0 &&
            strata::core::r9700_q4_draft_part("STRATA_R9700_Q4_DF2_GEMM_WMMA", true) && df2_attn_wmma_g12_enabled()) {
            if (ncols <= 16) {
                if (mats[0].q4) {
                     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm_tc_gfx12_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) (rows / 16), 1u))), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(st), segs, xqp, xd, n_in, ncols);
                    check("gemm4_tc_gfx12_c16");
                } else {
                     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm_tc_gfx12_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) (rows / 16), 1u))), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(st), segs, xqp, xd, n_in, ncols);
                    check("gemm8_tc_gfx12_c16");
                }
            } else {
                const strata::rt::Dim3 grid((unsigned) (rows / 16), (unsigned) ((ncols + 31) / 32));
                if (mats[0].q4) {
                     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm_tc_gfx12_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(st), segs, xqp, xd, n_in, ncols);
                    check("gemm4_tc_gfx12_c32");
                } else {
                     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm_tc_gfx12_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(st), segs, xqp, xd, n_in, ncols);
                    check("gemm8_tc_gfx12_c32");
                }
            }
            return;
        }
        const int nb = n_in / 32;
        for (int c0 = 0; c0 < ncols; c0 += 8) {
            const int nc = (ncols - c0 < 8) ? (ncols - c0) : 8;
            Df2Mat sub[3];
            for (int i = 0; i < n; ++i) {
                sub[i] = mats[i];
                sub[i].y = mats[i].y + (size_t) c0 * (size_t) mats[i].n_out;
            }
            df2_gemm(sub, n, xqp + (size_t) c0 * (size_t) n_in, xd + (size_t) c0 * (size_t) nb, n_in, nc, stream, prefer_tc);
        }
        return;
    }
    (void) prefer_tc;
    if (mats[0].q4) {   // the Q4_0 pack: 4 warps a block when the rows allow, else 2; the rows-a-warp variants (bitwise the same results) by matrix size
        static const int tune4 = [] { const char* e = std::getenv("STRATA_DF2_GEMM4"); return e ? std::atoi(e) : 0; }();   // 0: the table; 1: 8 rows a warp as before; 10 and up: that variant for every matrix (bench / A/B)
        int v4 = g_gemm_variant != 0 ? g_gemm_variant : tune4 >= 10 ? tune4 : tune4 != 0 ? 1 : DF2_Q4_AUTO(rows);
        if (g_gemm_variant == 0 && tune4 == 0 && df2_attn_wmma_g12_enabled() && (rows % 16) == 0 &&
            strata::core::r9700_q4_draft_part("STRATA_R9700_Q4_DF2_GEMM_WMMA_C8", false)) {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm_tc_gfx12_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) (rows / 16), 1u))), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(st), segs, xqp, xd, n_in, ncols);
            check("gemm4_tc_gfx12_c8");
            return;
        }
        if (g_gemm_variant == 0 && tune4 == 0 && df2_attn_wmma_g12_enabled() && (rows % 4) == 0) {
            // Measured fastest Q4_0 variant on gfx1201 (W=2, R=2, UNR=1: 0 VGPR spills, 1.476ms un-graphed / ~1.0ms graphed).
            v4 = 26;
        }
#define DF2_ROWS4_CASE(V, W, R, U) case V: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm4_rows_kernel"), strata::rt::Dim3((rows / 8) * (8 / R) / W), strata::rt::Dim3(W * 32), 0, st, segs, xqp, xd, n_in, ncols); break;
        // 50 = gemm4_lds_pf_kernel<8, 1, 4> on 120 blocks (n_in 2048 only), 51 = gemm4_lds_kernel<8, 2, 4> on 80 blocks;
        // both hold the activations in LDS (8 x n_in codes + 8 x n_in / 32 scales = 9 x n_in bytes, at most 64 KiB)
        if ((v4 == 50 && n_in == 2048) || (v4 == 51 && n_in % 512 == 0 && (size_t) 9 * n_in <= 65536)) {
            const size_t lds = (size_t) 8 * n_in + (size_t) 8 * (n_in / 32) * 4;
            if (v4 == 50)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm4_lds_pf_kernel"), ::strata::rt::to_dim3((120)), ::strata::rt::to_dim3((256)), (size_t)(lds), (::strata::rt::Stream)(st), segs, xqp, xd, ncols, rows);
            else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm4_lds_kernel"), ::strata::rt::to_dim3((80)), ::strata::rt::to_dim3((256)), (size_t)(lds), (::strata::rt::Stream)(st), segs, xqp, xd, n_in, ncols, rows / 8 * 4);
            check("gemm4_lds");
            return;
        }
        if (v4 == 50 || v4 == 51) v4 = n_in > 4096 ? 26 : 21;   // a shape they do not fit, or a CUDA build: the same results
        switch (v4) {
            DF2_ROWS4_CASE(10, 4, 4, 2)
            DF2_ROWS4_CASE(11, 4, 2, 2)
            DF2_ROWS4_CASE(12, 4, 1, 2)
            DF2_ROWS4_CASE(13, 8, 2, 2)
            DF2_ROWS4_CASE(14, 8, 1, 2)
            DF2_ROWS4_CASE(15, 4, 2, 4)
            DF2_ROWS4_CASE(16, 4, 1, 4)
            DF2_ROWS4_CASE(17, 2, 2, 2)
            DF2_ROWS4_CASE(18, 8, 1, 4)
            DF2_ROWS4_CASE(19, 4, 4, 4)
            DF2_ROWS4_CASE(20, 4, 1, 8)
            DF2_ROWS4_CASE(21, 8, 1, 8)
            DF2_ROWS4_CASE(22, 8, 2, 4)
            DF2_ROWS4_CASE(23, 2, 1, 4)
            DF2_ROWS4_CASE(24, 1, 2, 2)
            DF2_ROWS4_CASE(25, 1, 4, 2)
            DF2_ROWS4_CASE(26, 2, 2, 1)
            DF2_ROWS4_CASE(27, 2, 4, 2)
            DF2_ROWS4_CASE(28, 1, 1, 2)
            DF2_ROWS4_CASE(29, 1, 2, 4)
            DF2_ROWS4_CASE(30, 2, 2, 4)
            DF2_ROWS4_CASE(31, 1, 1, 1)
            DF2_ROWS4_CASE(32, 1, 1, 4)
            DF2_ROWS4_CASE(33, 1, 1, 8)
            DF2_ROWS4_CASE(34, 2, 1, 2)
            DF2_ROWS4_CASE(35, 4, 1, 2)
            DF2_ROWS4_CASE(36, 4, 2, 1)
            DF2_ROWS4_CASE(37, 8, 2, 1)
            DF2_ROWS4_CASE(38, 2, 1, 1)
            DF2_ROWS4_CASE(39, 4, 1, 1)
            DF2_ROWS4_CASE(40, 1, 2, 1)
            DF2_ROWS4_CASE(41, 1, 4, 1)
            DF2_ROWS4_CASE(42, 2, 4, 1)
            DF2_ROWS4_CASE(43, 4, 4, 1)
            DF2_ROWS4_CASE(44, 8, 1, 1)
            DF2_ROWS4_CASE(45, 1, 8, 1)
            case 2: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm4_kernel"), strata::rt::Dim3(rows / 16), strata::rt::Dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
            default: if (rows % 32 == 0) ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm4_kernel"), strata::rt::Dim3(rows / 32), strata::rt::Dim3(128), 0, st, segs, xqp, xd, n_in, ncols);
                     else ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm4_kernel"), strata::rt::Dim3(rows / 16), strata::rt::Dim3(64), 0, st, segs, xqp, xd, n_in, ncols);
                     break;
        }
        check("gemm4");
        return;
    }
    static const int tune = [] { const char* e = std::getenv("STRATA_DF2_GEMM"); return e ? std::atoi(e) : 1; }();   // 1 (default): auto table by matrix size, bitwise the same results; 0: legacy 8 rows a warp (gemm8_kernel); 2..26: force that variant for every matrix
    const int variant = g_gemm_variant != 0       ? g_gemm_variant
                        : tune == 0               ? (rows % 32 == 0 ? 1 : 2)
                        : tune >= 2 && tune <= 26 ? tune
                                                  : df2_q8_auto(rows, n_in);
#define DF2_ROWS_CASE(V, W, R, U) case V: ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gemm_rows_kernel_v0<W, R, U>), strata::rt::Dim3((rows / 8) * (8 / R) / W), strata::rt::Dim3(W * 32), 0, st, segs, xqp, xd, n_in, ncols); break;
    switch (variant) {
        DF2_ROWS_CASE(10, 4, 4, 2)
        DF2_ROWS_CASE(11, 4, 2, 2)
        DF2_ROWS_CASE(12, 4, 1, 2)
        DF2_ROWS_CASE(13, 8, 2, 2)
        DF2_ROWS_CASE(14, 8, 1, 2)
        DF2_ROWS_CASE(15, 4, 2, 4)
        DF2_ROWS_CASE(16, 4, 1, 4)
        DF2_ROWS_CASE(17, 2, 2, 2)
        DF2_ROWS_CASE(18, 8, 1, 4)
        DF2_ROWS_CASE(19, 4, 4, 4)
        DF2_ROWS_CASE(20, 4, 1, 8)
        DF2_ROWS_CASE(21, 8, 1, 8)
        DF2_ROWS_CASE(22, 8, 2, 4)
        DF2_ROWS_CASE(23, 2, 1, 4)
        DF2_ROWS_CASE(24, 1, 1, 2)
        DF2_ROWS_CASE(25, 1, 1, 4)
        DF2_ROWS_CASE(26, 1, 1, 8)
        case 3: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm8_kernel"), strata::rt::Dim3(rows / 16), strata::rt::Dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 4: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm8_kernel"), strata::rt::Dim3(rows / 8), strata::rt::Dim3(32), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 5: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm8_kernel"), strata::rt::Dim3(rows / 16), strata::rt::Dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 6: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm8_kernel"), strata::rt::Dim3(rows / 16), strata::rt::Dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 7: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm8_kernel"), strata::rt::Dim3(rows / 32), strata::rt::Dim3(128), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 8: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm8_kernel"), strata::rt::Dim3(rows / 64), strata::rt::Dim3(256), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 9: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm8_kernel"), strata::rt::Dim3(rows / 32), strata::rt::Dim3(128), 0, st, segs, xqp, xd, n_in, ncols); break;
        case 2: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm8_kernel"), strata::rt::Dim3(rows / 16), strata::rt::Dim3(64), 0, st, segs, xqp, xd, n_in, ncols); break;   // 16 rows a block: every n_out is a multiple of 16
        default: ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gemm8_kernel"), strata::rt::Dim3(rows / 32), strata::rt::Dim3(128), 0, st, segs, xqp, xd, n_in, ncols); break;
    }
    check("gemm8");
}

void df2_q4_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("q4_tile_kernel"), ::strata::rt::to_dim3(((unsigned) ((count + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), static_cast<const uint8_t*>(blocks), static_cast<uint8_t*>(qs),
                                                                                         static_cast<__half*>(dpl), n_in, count);
    check("q4_tile");
}

void df2_quant_rows(const float* x, int K, int ncols, void* xq, float* xd, void* stream) {
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_quant_rows_kernel_v0), strata::rt::Dim3((K / 32 + 7) / 8, ncols), strata::rt::Dim3(256), 0, (strata::rt::Stream) stream, x, K, static_cast<int8_t*>(xq), xd);
    check("quant_rows");
}

void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq, float* xd, void* stream) {
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_rms_quant_kernel_v0), strata::rt::Dim3(rows), strata::rt::Dim3(256), 0, (strata::rt::Stream) stream, h, gamma, xn, N, eps, static_cast<int8_t*>(xq), xd);
    check("rms_quant");
}

void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group, void* xq, float* xd, void* stream, int block_len) {
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_conv_quant_kernel_v0), strata::rt::Dim3((H / 32 + 7) / 8, rows), strata::rt::Dim3(256), 0, (strata::rt::Stream) stream, x, dyn, dyn_stride, base, H, group, static_cast<int8_t*>(xq), xd, block_len);
    check("conv_quant");
}

void df2_swiglu_quant(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* stream) {
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_swiglu_quant_kernel_v0), strata::rt::Dim3((I / 32 + 7) / 8, rows), strata::rt::Dim3(256), 0, (strata::rt::Stream) stream, gate, up, I, static_cast<int8_t*>(xq), xd);
    check("swiglu_quant");
}

void df2_q8_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_q8_tile_kernel_v0), ::strata::rt::to_dim3(((unsigned) ((count + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), static_cast<const uint8_t*>(blocks), static_cast<int8_t*>(qs),
                                                                                      static_cast<__half*>(dpl), n_in, count);
    check("q8_tile");
}

void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream) {
    if ((n + kDf2TopBlocks - 1) / kDf2TopBlocks > TK_CHUNK_MAX) throw std::invalid_argument("df2_topk: too many logits per row");
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) rows * kDf2TopBlocks * kDf2TopK);
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_topk_part_kernel_v0), strata::rt::Dim3(rows, kDf2TopBlocks), strata::rt::Dim3(256), 0, (strata::rt::Stream) stream, logits, n, cval, cidx);
    check("topk_part");
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_topk_merge_kernel_v0), strata::rt::Dim3(rows), strata::rt::Dim3(256), 0, (strata::rt::Stream) stream, cval, cidx, idx_map, val, tok);
    check("topk_merge");
}

void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4) {
    df2_select(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob, stream, cb_q4, nullptr);
}

void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4, float* pair_scratch) {
    if (rank != 256) throw std::invalid_argument("df2_select: the selector rank must be 256");
    strata::rt::Stream st = (strata::rt::Stream) stream;
    if (pair_scratch != nullptr && rows > 1) {
        const int nblocks = 1 + (rows - 1) * kDf2TopK;
        if (cb_q4) ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_select_pair_kernel_v0<true>), strata::rt::Dim3(nblocks), strata::rt::Dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch);
        else ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_select_pair_kernel_v0<false>), strata::rt::Dim3(nblocks), strata::rt::Dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch);
        check("select_pair");
        ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_select_walk_kernel_v0), strata::rt::Dim3(1), strata::rt::Dim3(32), 0, st, pair_scratch, tok, rows, out_tok, out_prob);
        check("select_walk");
        return;
    }
    if (cb_q4) ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("select_kernel"), strata::rt::Dim3(1), strata::rt::Dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob);
    else ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("select_kernel"), strata::rt::Dim3(1), strata::rt::Dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob);
    check("select");
}

void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_tap_rows_kernel_v0), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) ((n_embd + 255) / 256), rows))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, out, out_stride, n_embd, hc);
    check("tap_rows");
}


// ============================================================================
// R9700 Bayes-Optimal T <= 16 DFlash2 Tree Selector (rows in [1, 14], budget <= 16)
// Provably maximizes E[C] = 1 + sum_{u=1..N-1} reach(u) across arbitrary 1-block (wide)
// or 2-block chained (deep + forked) DFlash2 candidate sets!
// ============================================================================
namespace {
constexpr int kDf2Tree16MaxN = 32;
constexpr int kDf2Tree16Frontier = 192;






}  // namespace

void df2_select_tree16(const float* hp, const float* unary, const int32_t* tok,
                       const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows, int max_nodes,
                       const int32_t* anchor_tok, int32_t* out_tok, int32_t* out_parent,
                       int32_t* out_depth, uint32_t* out_anc, float* out_reach,
                       void* stream, bool q4_cb, const float* log_z_tail) {
    if (rank != 256) throw std::invalid_argument("df2_select_tree16: selector rank must be 256");
    if (rows < 1 || rows > 15) throw std::invalid_argument("df2_select_tree16: rows must be in [1, 15]");
    if (q4_cb) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("df2_select_tree16_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), hp, unary, tok, pred_cb, succ_cb, rank, rows, max_nodes,
            anchor_tok, out_tok, out_parent, out_depth, out_anc, out_reach, log_z_tail);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("df2_select_tree16_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), hp, unary, tok, pred_cb, succ_cb, rank, rows, max_nodes,
            anchor_tok, out_tok, out_parent, out_depth, out_anc, out_reach, log_z_tail);
    }
    check("df2_select_tree16");
}

// ============================================================================
// R9700 Addition 1: 128K QSA-Sparse Drafter KV Pool & Eagle-3 Feature Adapter
// ============================================================================
namespace {

















struct Df2PoolPtrs {
    const uint16_t* kp[8];
    const uint16_t* vp[8];
};







}  // namespace

void df2_tap_rows_strided(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, int stride, void* stream) {
    if (rows <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("tap_rows_strided_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) ((n_embd + 255) / 256), (unsigned) rows))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), R, out, out_stride, n_embd, hc, stride);
    check("tap_rows_strided");
}

void df2_iota_pos_strided(int32_t* pos, int32_t* slot_ids, int32_t pos0, int stride, int32_t slot0, int pool_cap, int rows, void* stream) {
    if (rows <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("iota_pos_strided_kernel"), ::strata::rt::to_dim3(((rows + 255) / 256)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), pos, slot_ids, pos0, stride, slot0, pool_cap, rows);
    check("iota_pos_strided");
}

void df2_kv_pool_write_bf16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const int32_t* slot_ids,
                            const float* table, uint16_t* kpool, uint16_t* vpool, int pool_cap, int rows, int heads, float eps,
                            int32_t* pos_to_slot, int pos_map_cap, void* stream) {
    if (rows <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kv_pool_write_bf16_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) rows, (unsigned) heads))), ::strata::rt::to_dim3((HD)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), kin, vin, gk, pos, slot_ids, table, kpool, vpool, pool_cap, heads, eps, pos_to_slot, pos_map_cap);
    check("kv_pool_write_bf16");
}

void df2_kv_ring_bf16_dual(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table,
                           uint16_t* kring, uint16_t* vring, int ring_slots,
                           uint16_t* kpool, uint16_t* vpool, int pool_cap, const int32_t* long_slot0,
                           int32_t* pos_to_slot, int pos_map_cap,
                           int rows, int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
    if (rows <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kv_ring_bf16_dual_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) rows, (unsigned) heads))), ::strata::rt::to_dim3((HD)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), kin, vin, gk, pos, table, kring, vring, ring_slots, kpool, vpool, pool_cap, long_slot0,
        pos_to_slot, pos_map_cap, heads, eps, tag, epoch);
    check("kv_ring_bf16_dual");
}

void df2_build_sparse_slots(const int32_t* qsa_sel_row, int sel_cap, const int32_t* pos_to_slot, int pos_map_cap,
                            const int32_t* anchor_pos, int local_keep, int max_long, int stride,
                            int32_t* out_slots, int32_t* out_nlong, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("build_sparse_slots_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), qsa_sel_row, sel_cap, pos_to_slot, pos_map_cap, anchor_pos, local_keep, max_long, stride, out_slots, out_nlong);
    check("build_sparse_slots");
}

void df2_gather_rope_sparse_kv(uint16_t* const* kpool_ptrs, uint16_t* const* vpool_ptrs, int pool_cap,
                               const int32_t* sparse_slots, const int32_t* n_long_ptr,
                               const int32_t* anchor_pos, int local_keep, int max_long,
                               const double* rope_inv, uint16_t* ksparse_all, uint16_t* vsparse_all,
                               int n_layers, int kv_heads, void* stream) {
    if (max_long <= 0 || n_layers <= 0 || n_layers > 8) return;
    Df2PoolPtrs ptrs{};
    for (int l = 0; l < n_layers; ++l) {
        ptrs.kp[l] = kpool_ptrs[l];
        ptrs.vp[l] = vpool_ptrs[l];
    }
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gather_rope_sparse_kv_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) max_long, (unsigned) (n_layers * kv_heads)))), ::strata::rt::to_dim3((HD)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), ptrs, pool_cap, sparse_slots, n_long_ptr, anchor_pos, local_keep, max_long, rope_inv,
        ksparse_all, vsparse_all, kv_heads);
    check("gather_rope_sparse_kv");
}

namespace {



}  // namespace

void df2_gather_2br_rows(const float* fn, int n_prefix, int m, int N, float* out, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gather_2br_rows_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) (2 * m)))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), fn, n_prefix, m, N, out);
    check("gather_2br_rows");
}

void df2_mtp_qsa_sparse_ids(int32_t* steps, int n, const int32_t* qsa_sel_row, int sel_cap,
                            int max_sparse, int local_win, int32_t* ids, int64_t ids_stride,
                            const int32_t* floor_cell, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("mtp_qsa_sparse_ids_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(1u, (unsigned) n))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), steps, qsa_sel_row, sel_cap, max_sparse, local_win, ids, (long long) ids_stride, floor_cell);
    check("mtp_qsa_sparse_ids");
}

void df2_attention_bf16_sparse(const float* q, const uint16_t* kring, const uint16_t* vring,
                               const uint16_t* kpool, const uint16_t* vpool, int pool_cap,
                               const int32_t* sparse_slots, const int32_t* n_long_ptr, int local_keep,
                               const float* kdraft, const float* vdraft, const int32_t* n_draft_kv_ptr,
                               const float* kblk, const float* vblk, const int32_t* anchor_pos,
                               int ring_slots, int window, int q_heads, int kv_heads,
                               float* part, void* xq, float* xd, void* stream,
                               const int64_t* tag, const int32_t* epoch, bool causal, int n_branches) {
    const int groups = q_heads / 4;
    if (q_heads < 4 || q_heads % 4 || kv_heads < 1 || groups % kv_heads || n_branches < 1 || n_branches > 2)
        throw std::invalid_argument("df2_attention_bf16_sparse: invalid head geometry");
    const int groups_per_kv = groups / kv_heads;
    const strata::rt::Dim3 grid(groups, kDf2MaxChunks, (unsigned) n_branches);
    strata::rt::Stream st = (strata::rt::Stream) stream;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("attn_part_wmma_gfx12_sparse_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(st), q, kring, vring, kpool, vpool, pool_cap, sparse_slots, n_long_ptr, local_keep,
        kdraft, vdraft, n_draft_kv_ptr, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv,
        part, tag, epoch, causal);
    check("attn_part_wmma_gfx12_sparse");
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("attn_merge_sparse_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) (groups * 32), (unsigned) n_branches))), ::strata::rt::to_dim3((strata::rt::Dim3(HD))), (size_t)(0), (::strata::rt::Stream)(st), part, anchor_pos, n_long_ptr, local_keep, n_draft_kv_ptr, window, static_cast<int8_t*>(xq), xd);
    check("attn_merge_sparse");
}

void df2_eagle_gather_quant(const float* fn, const int32_t* src_row0_ptr, const int32_t* n_prefix_ptr, int N,
                            void* xq, float* xd, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("eagle_gather_quant_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) ((N / 32 + 7) / 8), 4u))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), fn, src_row0_ptr, n_prefix_ptr, N, static_cast<int8_t*>(xq), xd);
    check("eagle_gather_quant");
}

void df2_eagle_inject(float* h, const float* feat, const int32_t* n_prefix_ptr, int N, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("eagle_inject_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) ((N + 255) / 256), 4u))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), h, feat, n_prefix_ptr, N);
    check("eagle_inject");
}


bool df2_head_repack_i8(int head_type, const void* head_w, const int32_t* row_ids, int n_rows, int n_in,
                        int8_t* out_i8, float* out_sc, void* stream) {
    (void) head_type; (void) head_w; (void) row_ids; (void) n_rows; (void) n_in; (void) out_i8; (void) out_sc; (void) stream;
    return false;
}

bool df2_head_i8_mma_topk(const int8_t* w_i8, const float* w_sc, const int32_t* idx_map,
                          int max_rows, const int32_t* n_rows_dev,
                          const float* fn_rows, int n_in, int ndraft,
                          uint32_t* scratch, float* top_val, int32_t* top_tok, void* stream) {
    (void) w_i8; (void) w_sc; (void) idx_map; (void) max_rows; (void) n_rows_dev; (void) fn_rows;
    (void) n_in; (void) ndraft; (void) scratch; (void) top_val; (void) top_tok; (void) stream;
    return false;
}

}  // namespace strata::kernels
