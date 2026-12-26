// src/kernels/cuda/q4s_expert.cu - Q4S (.strata v1.1/v1.2 per-expert S_K + FWHT-128 float activation)
// GPU kernels for CUDA (sm_60..sm_121) and HIP wave32 (gfx1030..gfx1201, gfx1151).
//
// Design invariants:
//   1. 0-ULP bit-identical to strata::q4lite::cpu::expert_forward across all 8 S_K codes (1..8),
//      with S_xd present (trunk layers) and absent (MTP.strata, sxd_off < 0) on the decode/verify
//      and scalar-tiled prefill paths.
//   2. Zero register spills and zero local-memory arrays (STACK == 0, LOCAL == 0 under
//      tools/check_cuda_spills.py on all CUDA architectures): no runtime-indexed local arrays,
//      no __noinline__ device calls, no restrictive minBlocksPerMultiprocessor caps.
//   3. 100% CUDA-Graph and HIP-Graph capturable for q4s_fwht128 and q4s_expert_grouped
//      (zero host sync, zero allocation during launch; q4s_init() called ahead of capture).
//   4. Fast Tensor-Core prefill on CUDA sm_70+ (FP16 hi+lo exact-integer MMA for codes {1,3,4,5,6,7,8},
//      automatic 0-ULP scalar tile-grouped fallback for code 2 S2_K, small batches < 32, sm_60, HIP without WMMA,
//      or STRATA_Q4S_EXACT=1).  HIP gfx11 / gfx12: the same tile on wave32 WMMA (q4s_expert_hip_wmma.inc;
//      STRATA_Q4S_WMMA=0 keeps the scalar tile).

#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/q4s_expert.hpp"
#include "strata/core/q4s_header.hpp"
#include "q4_codec.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::kernels {
namespace {

using strata::core::Q4sBlobHeader;
using strata::core::kQ4sFlagHasSxd;
using strata::core::kQ4sHeaderBytes;
using strata::q4lite::build_e8p_codebook;
using strata::q4lite::code_signed;
using strata::q4lite::kNorm128;
using strata::q4lite::q4_silu;
using strata::q4lite::sb_bytes;
using strata::q4lite::sk_half;

constexpr unsigned kFullMask = 0xFFFFFFFFu;
constexpr int kMaxDevices = 64;

// -----------------------------------------------------------------------------
// Low-level device arithmetic helpers (scalar registers only, zero local arrays)
// -----------------------------------------------------------------------------







// u / 255.0f correctly rounded for all u in [0, 255], matching q4_moe.cu and q4_moe_cpu.cpp.


// Cleanroom IEEE-754 zero-I2F conversion for signed |v| <= 4194303 (2^22 - 1):
// 0x4B400000u is 1.5 * 2^23 = 12582912.0f; avoids quarter-rate I2F stalls on GeForce sm_86/89/120.


// One warp = one 128-element FWHT block (4 consecutive elements per lane).
// Scalar references only (zero local array). 0-ULP identical to strata::q4lite::cpu::fwht128.


// Load shared codebook table for code 1 (S1.5 trits) or code 7 (E8P magnitudes).




// Unpack 8 consecutive weights (8*lane .. 8*lane+7) of a 256-weight superblock into two 4-byte words (w0, w1).
// Signed int8 for codes 1, 7, 8; unsigned raw bits for codes 2..6.


}  // namespace



namespace {

// Runtime-code unpack8 -> (w0, w1, is_signed, half_offset) so decode/scalar kernels stay tiny in I-cache & registers.






// -----------------------------------------------------------------------------
// Kernel 1: FWHT-128 rotation (M rows x K floats, K % 128 == 0)
// -----------------------------------------------------------------------------


// -----------------------------------------------------------------------------
// Kernel 2 & 3: Decode / Verify Grouped Q4S (GU, Act, DN)
// 100% CUDA/HIP Graph capturable, 0-ULP bit-identical, 0 stack / 0 local arrays.
// -----------------------------------------------------------------------------


// Stage 2 for decode / verify: per group g, for e in [grp_start[g], grp_start[g+1]),
// computes a = FWHT128( (silu(gate) * up) / S_xd ) (dividing by 1 when !has_sxd).



// -----------------------------------------------------------------------------
// Prefill kernels: tile builder, parallel Stage 2, 0-ULP scalar tiled fallback,
// and CUDA sm_70+ exact-integer FP16 Tensor-Core kernels.
// -----------------------------------------------------------------------------

constexpr int kScalarTileN = 16;
constexpr int kTcM = 64;
constexpr int kTcN = 32;
constexpr int kTcLd = 72;
constexpr int kTcCl = kTcM + 4;

// Small copy kernel for mapped host -> device group table upload (zero copy-engine stall, zero stack frame).


// Build tile lists for prefill on device (1 block of 256 threads).
// If by_code == false: builds a single unified tile list (tile_n = 16) in slot 0.
// If by_code == true: builds per-code compacted tile lists for c in 1..8 (tile_n = 32 for TC codes {1,3..8},
// tile_n = 16 for code 2 S2_K) at offsets c * tile_stride, with counts in code_ntiles[c].
// Also populates ent_grp[e] = g when ent_grp != nullptr.


// Parallel Stage 2 for prefill: 1 block per entry e in [0, n_entries).


// 0-ULP scalar tile-grouped kernel (weights read once per tile of up to 16 entries).
// Shared-memory accumulators s_acc[4][16][33] (8.25 KiB, zero bank conflicts) -> ZERO local arrays, ~40 regs.


// -----------------------------------------------------------------------------
// CUDA sm_70+ Exact-Integer FP16 Tensor-Core Prefill Kernels (hi + lo split)
// -----------------------------------------------------------------------------

// ---- begin inlined engine/src/kernels/cuda/q4s_expert_hip_wmma.inc ----
// src/kernels/cuda/q4s_expert_hip_wmma.inc - HIP only (included by q4s_expert.cu under STRATA_USE_HIP / __HIPCC__).
//
// The Q4S prompt-expert tile on AMD wave32 WMMA (gfx11: RDNA3 / 3.5, gfx12: RDNA4): the same arithmetic as the CUDA sm_70+
// Tensor-Core kernel k_q4s_tc (64 weight rows x 32 entries per block, weights as exact small integers in fp16, the float
// activations split per 64-group into a power-of-two scaled hi + lo fp16 pair, fp32 group sums scaled by
// D * u / 255 (x 1/2 for the odd-integer codes) and by the group's inverse activation scale).  Like the CUDA kernel it is
// NOT bit-identical to the 0-ULP scalar tile (the group sums are accumulated in a different order); STRATA_Q4S_EXACT=1
// (or STRATA_Q4S_WMMA=0) keeps the scalar tile.  Code 2 (S2_K) always stays on the scalar tile, as on CUDA.
//
// WMMA layout (16x16x16 f16 -> f32, A = the weight tile rows, B = the activation tile tokens):
//   gfx11: a fragment is 16 halves per lane, lane l holds row / token l % 16 (lanes 16..31 repeat 0..15); accumulator
//          element i of lane l is (row 2 i + l / 16, token l % 16).
//   gfx12: a fragment is 8 halves per lane, lane l holds row / token l % 16 and k = 8 (l / 16) .. + 7; accumulator element
//          i of lane l is (row 8 (l / 16) + i, token l % 16).

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) ||        defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define Q4S_HW_GFX11 1
#endif

#if defined(Q4S_HW_GFX12)
typedef _Float16 q4s_wfrag_t __attribute__((ext_vector_type(8)));
#else
typedef _Float16 q4s_wfrag_t __attribute__((ext_vector_type(16)));
#endif
typedef float q4s_wacc_t __attribute__((ext_vector_type(8)));









// 8 weights (w0, w1) -> 8 exact integers as fp16: signed codes q, the others 2 u - (2^bits - 1) (the half offset doubled).


// The activation split (the same numbers as the CUDA k_q4s_split_act): per 64-group, a power of two brings the group
// maximum to [2^10, 2^11); hi = fp16(x sc), lo = fp16(x sc - hi), isc = 1 / sc.  One wave32 per group.


constexpr int kHwNQ = kTcN / 16;   // 16-token WMMA column blocks per tile (2)
constexpr size_t kHwWsBytes = static_cast<size_t>(kTcM) * kTcLd * 2;          // weight tile, fp16
constexpr size_t kHwXBytes = static_cast<size_t>(kTcN) * kTcLd * 2;            // one activation tile, fp16
constexpr size_t kHwSmemBytes = kHwWsBytes + 2 * kHwXBytes + 2048 + kTcN * 4;  // + s_tab (codes 1, 7) + Sx
static_assert(static_cast<size_t>(kTcN) * kTcCl * 4 <= kHwWsBytes, "the epilogue tile Cb must fit in the weight tile");

// grid (ceil(rows / 64), tiles of code C), block 128 = 4 waves x 16 weight rows.  The weights are decoded straight from
// global memory (no staging); the activation tile of the next 64-group is prefetched into registers.


template <int C, bool DN>
void launch_hw_code(const unsigned long long* grp_ptr, const int32_t* grp_start,
                    const int32_t* tile_g, const int32_t* tile_j, const int32_t* code_ntiles,
                    int tile_stride, int max_tiles_tc,
                    const int32_t* ent_dst, const int32_t* ent_tok,
                    const __half* xh, const __half* xl, const float* xs,
                    float* out, int rows, int K,
                    const uint32_t* e8p, const uint32_t* trit, strata::rt::Stream s) {
    const strata::rt::Dim3 grid((rows + kTcM - 1) / kTcM, max_tiles_tc);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_hw"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
        ent_dst, ent_tok, xh, xl, xs, out, rows, K, e8p, trit);
}

// The runtime gate: gfx11 / gfx12 Wave32 INT8 WMMA (or FP16 split if STRATA_Q4S_I8_WMMA=0), and gfx1030/1031/1032
// RDNA2 zero-spill fdot2 prefill. STRATA_Q4S_EXACT=1 or STRATA_Q4S_WMMA=0 keep the scalar tile.


typedef int32_t q4s_i2_t __attribute__((ext_vector_type(2)));
typedef int32_t q4s_i4_t __attribute__((ext_vector_type(4)));
typedef int32_t q4s_i8_t __attribute__((ext_vector_type(8)));
typedef _Float16 q4s_h2_t __attribute__((ext_vector_type(2)));

// Carry-free SWAR decode of 8 weights -> 2 packed uint32 words of signed int8_t.
// Signed codes (1, 7, 8) are already exact signed int8 in w0, w1.
// Unsigned codes (3..6): 2*u - (2^C - 1) fits in [-63, +63]; adding (128 - kC) stays in [65, 191] (zero carry),
// then XOR 0x80 produces exact two's complement signed int8.


// Fused Stage-2 prefill for HIP INT8 WMMA / RDNA2 sdot4: SwiGLU / S_xd -> FWHT-128 -> in-register per-64 INT8 quant
// directly into (xq_dn, xqs_dn), eliminating the FP32 act_scratch round-trip and separate k_q4s_hw_quant_i8 launch.


// Symmetric per-64-group activation quantizer for Wave32 INT8 WMMA: 1 wave32 per 64 floats -> int8[64] + float scale.


#if defined(Q4S_HW_GFX12)
constexpr int kHwI8Ld = 72;   // 18 banks: zero bank conflicts on ds_read_b64 (v2i32) across 16 rows on RDNA4
#else
constexpr int kHwI8Ld = 80;   // 20 banks: zero bank conflicts on ds_read_b128 (v4i32) across 8 rows on RDNA3/3.5
#endif

// 1-pass Wave32 INT8 WMMA Q4S grouped prefill (RDNA4 gfx120x & RDNA3/3.5 gfx11xx):
// TN=64 for large prompts (2x weight/unpack/barrier reuse, 4 WMMAs per weight load) and TN=32 for small prompts.
// Caches per-superblock row scales s_eff[64][4] in LDS (zero global scale loads inside the inner group loop).


template <int C, bool DN>
void launch_hw_i8_code(const unsigned long long* grp_ptr, const int32_t* grp_start,
                       const int32_t* tile_g, const int32_t* tile_j, const int32_t* code_ntiles,
                       int tile_stride, int max_tiles_tc, int tn,
                       const int32_t* ent_dst, const int32_t* ent_tok,
                       const int8_t* xq, const float* xs,
                       float* out, int rows, int K,
                       const uint32_t* e8p, const uint32_t* trit, strata::rt::Stream s) {
    const strata::rt::Dim3 grid((rows + kTcM - 1) / kTcM, max_tiles_tc);
    if (tn == 64) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_hw_i8"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
            ent_dst, ent_tok, xq, xs, out, rows, K, e8p, trit);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_hw_i8"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
            ent_dst, ent_tok, xq, xs, out, rows, K, e8p, trit);
    }
}

// ------------------------------------------------------------------------------------------------
// RDNA4 (gfx1200 / gfx1201) dedicated 128x64 Wave32 INT8 WMMA Q4S grouped prefill:
//   - 256 threads = 8 waves (4 M-warps x 2 N-warps), each warp computes 32x32 (2x2 WMMA tiles)
//   - 2x activation LDS reuse & 2x fewer codebook/activation loads vs 64x64
//   - kHwI8Ld = 72 (18 banks -> 0 bank conflicts on ds_read_b64), s_setprio(1/0) around full k16 loop
//   - Zero-LDS direct coalesced float4 epilogue stores (gfx12 accumulator rows are 8-contiguous!)
// ------------------------------------------------------------------------------------------------


template <int C, bool DN>
void launch_hw_i8_r97_code(const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* tile_g, const int32_t* tile_j, const int32_t* code_ntiles,
                           int tile_stride, int max_tiles_tc, int tn,
                           const int32_t* ent_dst, const int32_t* ent_tok,
                           const int8_t* xq, const float* xs,
                           float* out, int rows, int K,
                           const uint32_t* e8p, const uint32_t* trit, strata::rt::Stream s) {
    if (tn == 64) {
        const strata::rt::Dim3 grid((rows + 127) / 128, max_tiles_tc);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_hw_i8_r97_128x64"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
            ent_dst, ent_tok, xq, xs, out, rows, K, e8p, trit);
    } else {
        const strata::rt::Dim3 grid((rows + kTcM - 1) / kTcM, max_tiles_tc);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_hw_i8"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
            ent_dst, ent_tok, xq, xs, out, rows, K, e8p, trit);
    }
}

// ------------------------------------------------------------------------------------------------
// RDNA4 (gfx1200 / gfx1201) dedicated HIP-Graph-capturable Q4S Decode / Verify Kernels:
//   - TB=8 LDS sdot4 (8 entries staged in 19 KiB LDS, 2 rows/warp = 8 rows/CTA, 128 threads)
//   - Specialized cnt==1 / cnt<=4 / cnt<=8 loops: minimal VGPRs at T=1, 8x weight reuse at T=9..32 & C8..C64
//   - Fused Stage-2 SwiGLU / S_xd -> FWHT-128 -> in-register INT8 quant directly into act_scratch
// ------------------------------------------------------------------------------------------------


// Fused Stage-2 for RDNA4 sdot4 decode/verify: SwiGLU / S_xd -> FWHT-128 -> in-register per-64 INT8 quant into act_scratch.


inline bool q4s_r97_sdot4_env_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q4S_R97_SDOT4");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

// ------------------------------------------------------------------------------------------------
// RDNA2 (gfx1030 / gfx1031 / gfx1032) zero-spill INT8 sdot4 Q4S grouped prefill (64x32 tile, 128 threads, 4x4 reg tile)
// Uses __builtin_amdgcn_sdot4 (4 INT8 MACs/clk = 2x fdot2 throughput, 4x smaller activation buffers, LDS s_eff cache).
// ------------------------------------------------------------------------------------------------
constexpr int kRdna2I8Ld = 68;   // 17 banks (68 bytes = 17 dwords): zero bank conflicts on ds_read_b32 across 16 rows
constexpr size_t kRdna2I8WsB = static_cast<size_t>(kTcM) * kRdna2I8Ld;
constexpr size_t kRdna2I8XsB = static_cast<size_t>(kTcN) * kRdna2I8Ld;
constexpr size_t kRdna2I8SmemB = kRdna2I8WsB + kRdna2I8XsB + 2048 + static_cast<size_t>(kTcM) * 4 * 4 + kTcN * 4;



template <int C, bool DN>
void launch_rdna2_sdot4_code(const unsigned long long* grp_ptr, const int32_t* grp_start,
                             const int32_t* tile_g, const int32_t* tile_j, const int32_t* code_ntiles,
                             int tile_stride, int max_tiles_tc,
                             const int32_t* ent_dst, const int32_t* ent_tok,
                             const int8_t* xq, const float* xs,
                             float* out, int rows, int K,
                             const uint32_t* e8p, const uint32_t* trit, strata::rt::Stream s) {
    const strata::rt::Dim3 grid((rows + kTcM - 1) / kTcM, max_tiles_tc);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_rdna2_sdot4"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
        ent_dst, ent_tok, xq, xs, out, rows, K, e8p, trit);
}

inline bool q4s_rdna2_sdot4_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q4S_RDNA2_SDOT4");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// ------------------------------------------------------------------------------------------------
// RDNA2 (gfx1030 / gfx1031 / gfx1032) zero-spill fdot2 Q4S grouped prefill (64x32 tile, 128 threads, 4x4 reg tile)
// ------------------------------------------------------------------------------------------------


constexpr int kRdna2Ld = 72;   // 144 bytes = 16-byte aligned, bank-conflict-free for fdot2 LDS reads
constexpr size_t kRdna2WsBytes = static_cast<size_t>(kTcM) * kRdna2Ld * 2;
constexpr size_t kRdna2XsBytes = static_cast<size_t>(kTcN) * kRdna2Ld * 2;
constexpr size_t kRdna2SmemBytes = kRdna2WsBytes + kRdna2XsBytes + 2048 + kTcN * 4;



template <int C, bool DN>
void launch_rdna2_fdot2_code(const unsigned long long* grp_ptr, const int32_t* grp_start,
                             const int32_t* tile_g, const int32_t* tile_j, const int32_t* code_ntiles,
                             int tile_stride, int max_tiles_tc,
                             const int32_t* ent_dst, const int32_t* ent_tok,
                             const __half* xh, const float* xs,
                             float* out, int rows, int K,
                             const uint32_t* e8p, const uint32_t* trit, strata::rt::Stream s) {
    const strata::rt::Dim3 grid((rows + kTcM - 1) / kTcM, max_tiles_tc);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_rdna2_fdot2"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
        ent_dst, ent_tok, xh, xs, out, rows, K, e8p, trit);
}

bool q4s_hw_env_off() {
    static const bool off = [] {
        const char* v = std::getenv("STRATA_Q4S_WMMA");
        return v != nullptr && v[0] == '0';
    }();
    return off;
}

bool q4s_hw_i8_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q4S_I8_WMMA");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// Returns: 0 = scalar fallback, 1 = gfx11 (RDNA3/3.5) Wave32 WMMA, 2 = gfx1030/1031/1032 RDNA2, 3 = gfx12 (RDNA4) Wave32 WMMA
int q4s_hw_arch_mode(int dev) {
    static std::atomic<int> cached[kMaxDevices] = {};   // 0 unknown, 1 none, 2 gfx11, 3 rdna2, 4 gfx12
    const int slot = dev & (kMaxDevices - 1);
    int v = cached[slot].load(std::memory_order_acquire);
    if (v == 0) {
        strata::rt::DeviceProps p{};
        int mode = 1;
        if (strata::rt::get_device_properties(&p, dev) == strata::rt::Ok) {
            if (strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName)) {
                mode = 4;
            } else if (strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName)) {
                mode = 2;
            } else if (strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1030") ||
                       strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1031") ||
                       strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1032")) {
                mode = 3;
            }
        } else {
            (void) strata::rt::last_error();
        }
        v = mode;
        cached[slot].store(v, std::memory_order_release);
    }
    return v - 1;
}

bool q4s_hw_arch_ok(int dev) {
    return q4s_hw_arch_mode(dev) != 0;
}

// ---- end inlined engine/src/kernels/cuda/q4s_expert_hip_wmma.inc ----


// -----------------------------------------------------------------------------
// Host-side per-device lookup tables and prefill workspace
// -----------------------------------------------------------------------------

struct Q4sDevTables {
    std::atomic<const uint32_t*> e8p{nullptr};
    std::atomic<const uint32_t*> trit{nullptr};
    std::atomic<int> cc{0};          // major * 10 + minor
    std::atomic<int> max_smem{0};    // opt-in max dynamic SMEM bytes
};

std::mutex g_init_mu;
Q4sDevTables g_dev[kMaxDevices];

bool q4s_force_exact_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q4S_EXACT");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

void get_tables_for_current(int& dev_out, const uint32_t*& e8p_out, const uint32_t*& trit_out) {
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok) dev = 0;
    const int slot = dev & (kMaxDevices - 1);
    const uint32_t* e = g_dev[slot].e8p.load(std::memory_order_acquire);
    const uint32_t* t = g_dev[slot].trit.load(std::memory_order_acquire);
    if (!e || !t) {
        q4s_init(dev);
        e = g_dev[slot].e8p.load(std::memory_order_acquire);
        t = g_dev[slot].trit.load(std::memory_order_acquire);
    }
    dev_out = dev;
    e8p_out = e;
    trit_out = t;
}

// Per-device prefill workspace (allocated lazily on first q4s_prefill_grouped call, never during graph capture).
struct Q4sPrefillWork {
    static constexpr int kRingSlots = 64;
    std::mutex mu;

    // Tile tables
    int32_t* tile_g = nullptr;
    int32_t* tile_j = nullptr;
    int32_t* code_ntiles = nullptr;  // 9 ints
    int32_t* ent_grp = nullptr;
    int tile_stride_cap = 0;
    int ent_grp_cap = 0;

    // Host-table upload ring (mapped pinned host -> device copy via kernel, zero copy-engine stall)
    uint32_t* d_rec = nullptr;
    size_t d_rec_words = 0;
    uint32_t* h_ring[kRingSlots] = {};
    uint32_t* m_ring[kRingSlots] = {};
    strata::rt::Event ev_ring[kRingSlots] = {};
    bool ev_live[kRingSlots] = {};
    size_t ring_words = 0;
    int ring_pos = 0;
    bool ring_mapped_ok = true;

    // (CUDA and HIP: the HIP WMMA tile uses the same split buffers)
    // Pre-split activation buffers for Tensor-Core GU (layer-wide) and DN (per-batch)
    __half* xh_gu = nullptr;
    __half* xl_gu = nullptr;
    float* xs_gu = nullptr;
    size_t gu_cap = 0;

    __half* xh_dn = nullptr;
    __half* xl_dn = nullptr;
    float* xs_dn = nullptr;
    size_t dn_cap = 0;

    // Cached cudaFuncSetAttribute max dynamic SMEM set per (code 1..8, dn 0..1)
    std::atomic<int> smem_set[9][2]{};
    // INT8 TC / Wave32 INT8 WMMA prefill activation buffers (4x smaller than xh+xl)
    int8_t* xq_gu = nullptr;
    float* xqs_gu = nullptr;
    size_t gu_i8_cap = 0;

    int8_t* xq_dn = nullptr;
    float* xqs_dn = nullptr;
    size_t dn_i8_cap = 0;

    std::atomic<int> smem_i8_set[9][2]{};

    bool ensure_tiles(int need_stride, int need_entries) {
        if (need_stride > tile_stride_cap) {
            strata::rt::free(tile_g);
            strata::rt::free(tile_j);
            tile_g = tile_j = nullptr;
            tile_stride_cap = 0;
            const int cap = std::max(need_stride, 256);
            if (strata::rt::malloc(reinterpret_cast<void**>(&tile_g), sizeof(int32_t) * 9 * static_cast<size_t>(cap)) != strata::rt::Ok ||
                strata::rt::malloc(reinterpret_cast<void**>(&tile_j), sizeof(int32_t) * 9 * static_cast<size_t>(cap)) != strata::rt::Ok) {
                strata::rt::free(tile_g); strata::rt::free(tile_j);
                tile_g = tile_j = nullptr;
                (void) strata::rt::last_error();
                return false;
            }
            tile_stride_cap = cap;
        }
        if (!code_ntiles) {
            if (strata::rt::malloc(reinterpret_cast<void**>(&code_ntiles), sizeof(int32_t) * 16) != strata::rt::Ok) {
                code_ntiles = nullptr;
                (void) strata::rt::last_error();
                return false;
            }
        }
        if (need_entries > ent_grp_cap) {
            strata::rt::free(ent_grp);
            ent_grp = nullptr;
            ent_grp_cap = 0;
            const int cap = std::max(need_entries, 1024);
            if (strata::rt::malloc(reinterpret_cast<void**>(&ent_grp), sizeof(int32_t) * static_cast<size_t>(cap)) != strata::rt::Ok) {
                ent_grp = nullptr;
                (void) strata::rt::last_error();
                return false;
            }
            ent_grp_cap = cap;
        }
        return true;
    }

    bool ensure_rec(size_t need_words) {
        if (need_words > d_rec_words) {
            strata::rt::free(d_rec);
            d_rec = nullptr;
            d_rec_words = 0;
            const size_t cap = std::max<size_t>(need_words, 1024);
            if (strata::rt::malloc(reinterpret_cast<void**>(&d_rec), cap * sizeof(uint32_t)) != strata::rt::Ok) {
                d_rec = nullptr;
                (void) strata::rt::last_error();
                return false;
            }
            d_rec_words = cap;
        }
        if (ring_mapped_ok && need_words > ring_words) {
            for (int i = 0; i < kRingSlots; ++i) {
                if (ev_ring[i] && ev_live[i]) strata::rt::event_sync(ev_ring[i]);
                ev_live[i] = false;
                if (h_ring[i]) strata::rt::free_host(h_ring[i]);
                h_ring[i] = m_ring[i] = nullptr;
            }
            ring_words = 0;
            const size_t cap = std::max<size_t>(need_words, 1024);
            bool ok = true;
            for (int i = 0; i < kRingSlots; ++i) {
                if (!ev_ring[i]) {
                    if (strata::rt::event_create_with_flags(&ev_ring[i], strata::rt::EventDisableTiming) != strata::rt::Ok) {
                        ok = false; break;
                    }
                }
                if (strata::rt::host_alloc(reinterpret_cast<void**>(&h_ring[i]), cap * sizeof(uint32_t), strata::rt::HostAllocMapped) != strata::rt::Ok ||
                    strata::rt::host_get_device_pointer(reinterpret_cast<void**>(&m_ring[i]), h_ring[i], 0) != strata::rt::Ok) {
                    ok = false; break;
                }
            }
            if (!ok) {
                for (int i = 0; i < kRingSlots; ++i) {
                    if (h_ring[i]) strata::rt::free_host(h_ring[i]);
                    h_ring[i] = m_ring[i] = nullptr;
                }
                (void) strata::rt::last_error();
                ring_mapped_ok = false;
            } else {
                ring_words = cap;
            }
        }
        return true;
    }

    bool ensure_split_gu(size_t elems) {
        if (elems <= gu_cap && xh_gu && xl_gu && xs_gu) return true;
        strata::rt::free(xh_gu); strata::rt::free(xl_gu); strata::rt::free(xs_gu);
        xh_gu = xl_gu = nullptr; xs_gu = nullptr; gu_cap = 0;
        if (strata::rt::malloc(reinterpret_cast<void**>(&xh_gu), elems * sizeof(__half)) != strata::rt::Ok ||
            strata::rt::malloc(reinterpret_cast<void**>(&xl_gu), elems * sizeof(__half)) != strata::rt::Ok ||
            strata::rt::malloc(reinterpret_cast<void**>(&xs_gu), (elems / 64) * sizeof(float)) != strata::rt::Ok) {
            strata::rt::free(xh_gu); strata::rt::free(xl_gu); strata::rt::free(xs_gu);
            xh_gu = xl_gu = nullptr; xs_gu = nullptr;
            (void) strata::rt::last_error();
            return false;
        }
        gu_cap = elems;
        return true;
    }

    bool ensure_split_dn(size_t elems) {
        if (elems <= dn_cap && xh_dn && xl_dn && xs_dn) return true;
        strata::rt::free(xh_dn); strata::rt::free(xl_dn); strata::rt::free(xs_dn);
        xh_dn = xl_dn = nullptr; xs_dn = nullptr; dn_cap = 0;
        if (strata::rt::malloc(reinterpret_cast<void**>(&xh_dn), elems * sizeof(__half)) != strata::rt::Ok ||
            strata::rt::malloc(reinterpret_cast<void**>(&xl_dn), elems * sizeof(__half)) != strata::rt::Ok ||
            strata::rt::malloc(reinterpret_cast<void**>(&xs_dn), (elems / 64) * sizeof(float)) != strata::rt::Ok) {
            strata::rt::free(xh_dn); strata::rt::free(xl_dn); strata::rt::free(xs_dn);
            xh_dn = xl_dn = nullptr; xs_dn = nullptr;
            (void) strata::rt::last_error();
            return false;
        }
        dn_cap = elems;
        return true;
    }

    bool ensure_i8_gu(size_t elems) {
        if (elems <= gu_i8_cap && xq_gu && xqs_gu) return true;
        strata::rt::free(xq_gu); strata::rt::free(xqs_gu);
        xq_gu = nullptr; xqs_gu = nullptr; gu_i8_cap = 0;
        if (strata::rt::malloc(reinterpret_cast<void**>(&xq_gu), elems * sizeof(int8_t)) != strata::rt::Ok ||
            strata::rt::malloc(reinterpret_cast<void**>(&xqs_gu), (elems / 64) * sizeof(float)) != strata::rt::Ok) {
            strata::rt::free(xq_gu); strata::rt::free(xqs_gu);
            xq_gu = nullptr; xqs_gu = nullptr;
            (void) strata::rt::last_error();
            return false;
        }
        gu_i8_cap = elems;
        return true;
    }

    bool ensure_i8_dn(size_t elems) {
        if (elems <= dn_i8_cap && xq_dn && xqs_dn) return true;
        strata::rt::free(xq_dn); strata::rt::free(xqs_dn);
        xq_dn = nullptr; xqs_dn = nullptr; dn_i8_cap = 0;
        if (strata::rt::malloc(reinterpret_cast<void**>(&xq_dn), elems * sizeof(int8_t)) != strata::rt::Ok ||
            strata::rt::malloc(reinterpret_cast<void**>(&xqs_dn), (elems / 64) * sizeof(float)) != strata::rt::Ok) {
            strata::rt::free(xq_dn); strata::rt::free(xqs_dn);
            xq_dn = nullptr; xqs_dn = nullptr;
            (void) strata::rt::last_error();
            return false;
        }
        dn_i8_cap = elems;
        return true;
    }
};

Q4sPrefillWork g_pf_work[kMaxDevices];


}  // namespace

// -----------------------------------------------------------------------------
// Public API implementations
// -----------------------------------------------------------------------------

bool q4s_init(int device) {
    int cur = 0;
    if (strata::rt::get_device(&cur) != strata::rt::Ok) {
        (void) strata::rt::last_error();
        return false;
    }
    const int dev = (device >= 0) ? device : cur;
    const int slot = dev & (kMaxDevices - 1);
    if (g_dev[slot].e8p.load(std::memory_order_acquire) != nullptr &&
        g_dev[slot].trit.load(std::memory_order_acquire) != nullptr) {
        return true;
    }

    std::lock_guard<std::mutex> lk(g_init_mu);
    if (g_dev[slot].e8p.load(std::memory_order_relaxed) != nullptr &&
        g_dev[slot].trit.load(std::memory_order_relaxed) != nullptr) {
        return true;
    }

    if (dev != cur && strata::rt::set_device(dev) != strata::rt::Ok) {
        (void) strata::rt::last_error();
        return false;
    }

    uint8_t e8p_host[2048];
    build_e8p_codebook(e8p_host);

    uint32_t trit_host[512] = {};
    for (int b = 0; b < 243; ++b) {
        int x = b;
        uint32_t lo = 0;
        for (int j = 0; j < 4; ++j) {
            lo |= static_cast<uint32_t>(((x % 3) - 1) & 0xFF) << (8 * j);
            x /= 3;
        }
        trit_host[2 * b] = lo;
        trit_host[2 * b + 1] = static_cast<uint32_t>(((x % 3) - 1) & 0xFF);
    }

    uint32_t* d_e8p = nullptr;
    uint32_t* d_trit = nullptr;
    bool ok = (strata::rt::malloc(reinterpret_cast<void**>(&d_e8p), 2048) == strata::rt::Ok) &&
              (strata::rt::malloc(reinterpret_cast<void**>(&d_trit), 2048) == strata::rt::Ok) &&
              (strata::rt::memcpy(d_e8p, e8p_host, 2048, strata::rt::CopyHostToDevice) == strata::rt::Ok) &&
              (strata::rt::memcpy(d_trit, trit_host, 2048, strata::rt::CopyHostToDevice) == strata::rt::Ok);

    if (ok) {
        int maj = 0, mnr = 0, max_sm = 49152;
        g_dev[slot].cc.store(maj * 10 + mnr, std::memory_order_relaxed);
        g_dev[slot].max_smem.store(max_sm, std::memory_order_relaxed);
        g_dev[slot].e8p.store(d_e8p, std::memory_order_release);
        g_dev[slot].trit.store(d_trit, std::memory_order_release);
    } else {
        strata::rt::free(d_e8p);
        strata::rt::free(d_trit);
        (void) strata::rt::last_error();
    }

    if (dev != cur) strata::rt::set_device(cur);
    return ok;
}

bool q4s_prefill_tc_available(int device) {
    // HIP: the gfx11 / gfx12 WMMA tile (q4s_expert_hip_wmma.inc); STRATA_Q4S_EXACT=1 or STRATA_Q4S_WMMA=0 keep the scalar tile
    if (q4s_force_exact_env() || q4s_hw_env_off()) return false;
    int dev = device;
    if (dev < 0) {
        if (strata::rt::get_device(&dev) != strata::rt::Ok) {
            (void) strata::rt::last_error();
            return false;
        }
    }
    if (!q4s_init(dev)) return false;
    return q4s_hw_arch_ok(dev);
}

size_t q4s_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff) noexcept {
    const size_t gu = ((static_cast<size_t>(cap_entries) * static_cast<size_t>(2 * n_ff) * sizeof(float)) + 255u) & ~size_t(255);
    const size_t act = ((static_cast<size_t>(cap_entries) * static_cast<size_t>(n_ff) * sizeof(float)) + 255u) & ~size_t(255);
    return gu + act;
}

void q4s_fwht128(const float* x, float* y, int M, int K, void* stream) {
    if (M <= 0 || K <= 0) return;
    const int n128 = M * (K / 128);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_fwht128"), ::strata::rt::to_dim3(((n128 + 3) / 4)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(static_cast<strata::rt::Stream>(stream)), x, y, n128);
}

void q4s_expert_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups_dev,
                        const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                        const float* xr_f32, float* gu_scratch, float* act_scratch, float* out_f32,
                        int n_embd, int n_ff, void* stream, int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    int dev = 0;
    const uint32_t* e8p = nullptr;
    const uint32_t* trit = nullptr;
    get_tables_for_current(dev, e8p, trit);
    (void) dev;

    strata::rt::Stream s = static_cast<strata::rt::Stream>(stream);
    const int gy = static_cast<int>((grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups);
    const int cap_g = static_cast<int>(cap_groups);


    // RDNA4 (gfx12) dedicated HIP-Graph-capturable TB=8 LDS sdot4 decode/verify path (strictly isolated from gfx11/gfx103x).
    if (!q4s_force_exact_env() && q4s_r97_sdot4_env_enabled() && q4s_hw_arch_mode(dev) == 3 &&
        n_embd <= 2048 && n_ff <= 2048 && (n_embd & 255) == 0 && (n_ff & 127) == 0) {
        const size_t dn_xs_off = ((static_cast<size_t>(cap_entries) * static_cast<size_t>(n_ff)) + 255u) & ~size_t(255);
        {
            const strata::rt::Dim3 grid((2 * n_ff + 7) / 8, gy);
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_grouped_sdot4_r97"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups_dev, cap_g, ent_dst, ent_tok,
                xr_f32, 0, gu_scratch, 2 * n_ff, n_embd, e8p, trit);
        }
        {
            const int nwarps = std::min(8, std::max(1, n_ff / 128));
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_grouped_act_i8_r97"), ::strata::rt::to_dim3((gy)), ::strata::rt::to_dim3((nwarps * 32)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups_dev, cap_g, gu_scratch, act_scratch, dn_xs_off, n_ff);
        }
        {
            const strata::rt::Dim3 grid((n_embd + 7) / 8, gy);
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_grouped_sdot4_r97"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups_dev, cap_g, ent_dst, ent_tok,
                act_scratch, dn_xs_off, out_f32, n_embd, n_ff, e8p, trit);
        }
        return;
    }

    // Stage 1: gu = W_gu . xr_f32
    {
        const strata::rt::Dim3 grid((2 * n_ff + 3) / 4, gy);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_grouped_gemv"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups_dev, cap_g, ent_dst, ent_tok,
            xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit);
    }

    // Stage 2: a = FWHT128( (silu(gate) * up) / S_xd )
    {
        const int nwarps = std::min(8, std::max(1, n_ff / 128));
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_grouped_act"), ::strata::rt::to_dim3((gy)), ::strata::rt::to_dim3((nwarps * 32)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups_dev, cap_g, gu_scratch, act_scratch, n_ff);
    }

    // Stage 3: out[ent_dst[e]] = W_dn . a[e]
    {
        const strata::rt::Dim3 grid((n_embd + 3) / 4, gy);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_grouped_gemv"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups_dev, cap_g, ent_dst, ent_tok,
            act_scratch, out_f32, n_embd, n_ff, e8p, trit);
    }
}

void q4s_expert_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups_dev,
                        const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                        const float* xr_f32, void* scratch, float* out_f32,
                        int n_embd, int n_ff, void* stream, int64_t grid_groups) {
    const size_t gu_bytes = ((static_cast<size_t>(cap_entries) * static_cast<size_t>(2 * n_ff) * sizeof(float)) + 255u) & ~size_t(255);
    float* gu_scratch = static_cast<float*>(scratch);
    float* act_scratch = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + gu_bytes);
    q4s_expert_grouped(grp_ptr, grp_start, n_groups_dev, ent_dst, ent_tok, cap_groups, cap_entries,
                       xr_f32, gu_scratch, act_scratch, out_f32, n_embd, n_ff, stream, grid_groups);
}

void q4s_prefill_prep_x(const float* xr_f32, int n_tok, int n_embd, void* stream) {
    if (n_tok <= 0 || n_embd <= 0) return;
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok) return;
    if (!q4s_prefill_tc_available(dev)) return;
    const int hw_mode = q4s_hw_arch_mode(dev);
    Q4sPrefillWork& w = g_pf_work[dev & (kMaxDevices - 1)];
    std::lock_guard<std::mutex> lk(w.mu);
    const size_t elems = static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd);
    const size_t n_groups = elems / 64;
    const unsigned blocks = static_cast<unsigned>((n_groups + 7) / 8);
    if (((hw_mode == 1 || hw_mode == 3) && q4s_hw_i8_enabled()) || (hw_mode == 2 && q4s_rdna2_sdot4_enabled())) {
        if (!w.ensure_i8_gu(elems)) return;
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_hw_quant_i8"), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(static_cast<strata::rt::Stream>(stream)), xr_f32, n_groups, w.xq_gu, w.xqs_gu);
        return;
    }
    if (!w.ensure_split_gu(elems)) return;
    if (hw_mode == 2) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_rdna2_act_f16"), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(static_cast<strata::rt::Stream>(stream)), xr_f32, n_groups, w.xh_gu, w.xs_gu);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_hw_split_act"), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(static_cast<strata::rt::Stream>(stream)), xr_f32, n_groups, w.xh_gu, w.xl_gu, w.xs_gu);
    }
}

void q4s_prefill_grouped(const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* ent_dst, const int32_t* ent_tok,
                         int n_groups, int n_entries, int n_tok,
                         const float* xr_f32, float* gu_scratch, float* act_scratch, float* out_f32,
                         int n_embd, int n_ff, void* stream,
                         uint32_t gu_code_mask, uint32_t dn_code_mask,
                         bool prep_x, bool force_exact) {
    if (n_groups <= 0 || n_entries <= 0) return;

    int dev = 0;
    const uint32_t* e8p = nullptr;
    const uint32_t* trit = nullptr;
    get_tables_for_current(dev, e8p, trit);

    const int slot = dev & (kMaxDevices - 1);
    Q4sPrefillWork& w = g_pf_work[slot];
    strata::rt::Stream s = static_cast<strata::rt::Stream>(stream);

    const int max_tiles_s = n_entries / kScalarTileN + n_groups + 1;
    std::lock_guard<std::mutex> lk(w.mu);
    if (!w.ensure_tiles(max_tiles_s, n_entries)) {
        // Ultra-low-VRAM emergency fallback: use decode grouped kernel (zero extra workspace)
        q4s_expert_grouped(grp_ptr, grp_start, nullptr, ent_dst, ent_tok,
                           n_groups, n_entries, xr_f32, gu_scratch, act_scratch, out_f32,
                           n_embd, n_ff, stream, n_groups);
        return;
    }

    const uint32_t kAllCodesMask = 0x1FEu;  // bits 1..8
    const uint32_t gm = (gu_code_mask & kAllCodesMask) ? (gu_code_mask & kAllCodesMask) : kAllCodesMask;
    const uint32_t dm = (dn_code_mask & kAllCodesMask) ? (dn_code_mask & kAllCodesMask) : kAllCodesMask;

    bool use_tc = false;
    // HIP: gfx12 (RDNA4, mode 3) dedicated 128x64 INT8 WMMA; gfx11 (RDNA3/3.5, mode 1) 64x64/64x32 INT8 WMMA;
    //      gfx1030/1031/1032 (RDNA2, mode 2) INT8 sdot4 (or fdot2 if STRATA_Q4S_RDNA2_SDOT4=0).
    int hip_hw_mode = 0;
    bool hip_use_i8 = false;
    bool hip_use_r2_sdot4 = false;
    if (!force_exact && n_entries >= 32 && q4s_prefill_tc_available(dev)) {
        hip_hw_mode = q4s_hw_arch_mode(dev);
        const size_t gu_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(n_embd);
        const size_t dn_elems = static_cast<size_t>(n_entries) * static_cast<size_t>(n_ff);
        if ((hip_hw_mode == 1 || hip_hw_mode == 3) && q4s_hw_i8_enabled() && w.ensure_i8_gu(gu_elems) && w.ensure_i8_dn(dn_elems)) {
            use_tc = true;
            hip_use_i8 = true;
            if (prep_x) {
                const size_t ng = gu_elems / 64;
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_hw_quant_i8"), ::strata::rt::to_dim3((static_cast<unsigned>((ng + 7) / 8))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), xr_f32, ng, w.xq_gu, w.xqs_gu);
            }
        } else if (hip_hw_mode == 2 && q4s_rdna2_sdot4_enabled() && w.ensure_i8_gu(gu_elems) && w.ensure_i8_dn(dn_elems)) {
            use_tc = true;
            hip_use_r2_sdot4 = true;
            if (prep_x) {
                const size_t ng = gu_elems / 64;
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_hw_quant_i8"), ::strata::rt::to_dim3((static_cast<unsigned>((ng + 7) / 8))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), xr_f32, ng, w.xq_gu, w.xqs_gu);
            }
        } else if (w.ensure_split_gu(gu_elems) && w.ensure_split_dn(dn_elems)) {
            use_tc = true;
            if (prep_x) {
                const size_t ng = gu_elems / 64;
                if (hip_hw_mode == 2) {
                     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_rdna2_act_f16"), ::strata::rt::to_dim3((static_cast<unsigned>((ng + 7) / 8))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), xr_f32, ng, w.xh_gu, w.xs_gu);
                } else {
                     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_hw_split_act"), ::strata::rt::to_dim3((static_cast<unsigned>((ng + 7) / 8))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), xr_f32, ng, w.xh_gu, w.xl_gu, w.xs_gu);
                }
            }
        }
    }

    // ---------------- Stage 1: Gate/Up ----------------
    if (!use_tc) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_build_tiles"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, n_entries, /*is_dn=*/0, /*by_code=*/0,
            max_tiles_s, w.tile_g, w.tile_j, w.code_ntiles, w.ent_grp);
        const strata::rt::Dim3 grid((2 * n_ff + 3) / 4, max_tiles_s);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_scalar_tile"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles,
            ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit);
    } else {
        const int hip_tn = (hip_use_i8 && n_entries >= (hip_hw_mode == 3 ? 512 : 2048)) ? 64 : kTcN;
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_build_tiles"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, n_entries, /*is_dn=*/0, /*by_code=*/1,
            max_tiles_s, w.tile_g, w.tile_j, w.code_ntiles, w.ent_grp, hip_tn);
        const int max_tiles_tc = n_entries / hip_tn + n_groups + 1;
        if (hip_use_i8 && hip_hw_mode == 3) {
#define Q4S_HWI8_R97_GU(CC) \
            if (gm & (1u << CC)) launch_hw_i8_r97_code<CC, false>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, hip_tn, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            Q4S_HWI8_R97_GU(1) Q4S_HWI8_R97_GU(3) Q4S_HWI8_R97_GU(4) Q4S_HWI8_R97_GU(5) Q4S_HWI8_R97_GU(6) Q4S_HWI8_R97_GU(7) Q4S_HWI8_R97_GU(8)
#undef Q4S_HWI8_R97_GU
        } else if (hip_use_i8) {
#define Q4S_HWI8_GU(CC) \
            if (gm & (1u << CC)) launch_hw_i8_code<CC, false>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, hip_tn, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            Q4S_HWI8_GU(1) Q4S_HWI8_GU(3) Q4S_HWI8_GU(4) Q4S_HWI8_GU(5) Q4S_HWI8_GU(6) Q4S_HWI8_GU(7) Q4S_HWI8_GU(8)
#undef Q4S_HWI8_GU
        } else if (hip_use_r2_sdot4) {
#define Q4S_R2I8_GU(CC) \
            if (gm & (1u << CC)) launch_rdna2_sdot4_code<CC, false>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_gu, w.xqs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            Q4S_R2I8_GU(1) Q4S_R2I8_GU(3) Q4S_R2I8_GU(4) Q4S_R2I8_GU(5) Q4S_R2I8_GU(6) Q4S_R2I8_GU(7) Q4S_R2I8_GU(8)
#undef Q4S_R2I8_GU
        } else if (hip_hw_mode == 2) {
#define Q4S_R2_GU(CC) \
            if (gm & (1u << CC)) launch_rdna2_fdot2_code<CC, false>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            Q4S_R2_GU(1) Q4S_R2_GU(3) Q4S_R2_GU(4) Q4S_R2_GU(5) Q4S_R2_GU(6) Q4S_R2_GU(7) Q4S_R2_GU(8)
#undef Q4S_R2_GU
        } else {
#define Q4S_HW_GU(CC) \
            if (gm & (1u << CC)) launch_hw_code<CC, false>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_gu, w.xl_gu, w.xs_gu, gu_scratch, 2 * n_ff, n_embd, e8p, trit, s);
            Q4S_HW_GU(1) Q4S_HW_GU(3) Q4S_HW_GU(4) Q4S_HW_GU(5) Q4S_HW_GU(6) Q4S_HW_GU(7) Q4S_HW_GU(8)
#undef Q4S_HW_GU
        }
        if (gm & (1u << 2)) {
            const strata::rt::Dim3 grid((2 * n_ff + 3) / 4, max_tiles_s);
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_scalar_tile"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, w.tile_g + 2 * max_tiles_s, w.tile_j + 2 * max_tiles_s, w.code_ntiles + 2,
                ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit);
        }
    }

    // ---------------- Stage 2: SwiGLU / S_xd + FWHT-128 (+ fused INT8 quant on HIP when code 2 absent) ----------------
    const bool hip_fused_act_i8 = use_tc && (hip_use_i8 || hip_use_r2_sdot4) && ((dm & (1u << 2)) == 0);
    if (hip_fused_act_i8) {
        const int nwarps = std::min(8, std::max(1, n_ff / 128));
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_prefill_act_i8"), ::strata::rt::to_dim3((n_entries)), ::strata::rt::to_dim3((nwarps * 32)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, w.ent_grp, n_entries, gu_scratch, w.xq_dn, w.xqs_dn, n_ff);
    } else
    {
        const int nwarps = std::min(8, std::max(1, n_ff / 128));
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_prefill_act"), ::strata::rt::to_dim3((n_entries)), ::strata::rt::to_dim3((nwarps * 32)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, w.ent_grp, n_entries, gu_scratch, act_scratch, n_ff);
    }

    // ---------------- Stage 3: Down ----------------
    if (!use_tc) {
        const strata::rt::Dim3 grid((n_embd + 3) / 4, max_tiles_s);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_scalar_tile"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles,
            ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit);
    } else {
        if (!hip_fused_act_i8) {
            const size_t dn_elems = static_cast<size_t>(n_entries) * static_cast<size_t>(n_ff);
            const size_t ng = dn_elems / 64;
            if (hip_use_i8 || hip_use_r2_sdot4) {
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_hw_quant_i8"), ::strata::rt::to_dim3((static_cast<unsigned>((ng + 7) / 8))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), act_scratch, ng, w.xq_dn, w.xqs_dn);
            } else if (hip_hw_mode == 2) {
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_rdna2_act_f16"), ::strata::rt::to_dim3((static_cast<unsigned>((ng + 7) / 8))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), act_scratch, ng, w.xh_dn, w.xs_dn);
            } else {
                 ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_hw_split_act"), ::strata::rt::to_dim3((static_cast<unsigned>((ng + 7) / 8))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), act_scratch, ng, w.xh_dn, w.xl_dn, w.xs_dn);
            }
        }
        const int hip_tn = (hip_use_i8 && n_entries >= (hip_hw_mode == 3 ? 512 : 2048)) ? 64 : kTcN;
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_build_tiles"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, n_entries, /*is_dn=*/1, /*by_code=*/1,
            max_tiles_s, w.tile_g, w.tile_j, w.code_ntiles, nullptr, hip_tn);
        const int max_tiles_tc = n_entries / hip_tn + n_groups + 1;
        if (hip_use_i8 && hip_hw_mode == 3) {
#define Q4S_HWI8_R97_DN(CC) \
            if (dm & (1u << CC)) launch_hw_i8_r97_code<CC, true>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, hip_tn, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            Q4S_HWI8_R97_DN(1) Q4S_HWI8_R97_DN(3) Q4S_HWI8_R97_DN(4) Q4S_HWI8_R97_DN(5) Q4S_HWI8_R97_DN(6) Q4S_HWI8_R97_DN(7) Q4S_HWI8_R97_DN(8)
#undef Q4S_HWI8_R97_DN
        } else if (hip_use_i8) {
#define Q4S_HWI8_DN(CC) \
            if (dm & (1u << CC)) launch_hw_i8_code<CC, true>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, hip_tn, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            Q4S_HWI8_DN(1) Q4S_HWI8_DN(3) Q4S_HWI8_DN(4) Q4S_HWI8_DN(5) Q4S_HWI8_DN(6) Q4S_HWI8_DN(7) Q4S_HWI8_DN(8)
#undef Q4S_HWI8_DN
        } else if (hip_use_r2_sdot4) {
#define Q4S_R2I8_DN(CC) \
            if (dm & (1u << CC)) launch_rdna2_sdot4_code<CC, true>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xq_dn, w.xqs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            Q4S_R2I8_DN(1) Q4S_R2I8_DN(3) Q4S_R2I8_DN(4) Q4S_R2I8_DN(5) Q4S_R2I8_DN(6) Q4S_R2I8_DN(7) Q4S_R2I8_DN(8)
#undef Q4S_R2I8_DN
        } else if (hip_hw_mode == 2) {
#define Q4S_R2_DN(CC) \
            if (dm & (1u << CC)) launch_rdna2_fdot2_code<CC, true>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            Q4S_R2_DN(1) Q4S_R2_DN(3) Q4S_R2_DN(4) Q4S_R2_DN(5) Q4S_R2_DN(6) Q4S_R2_DN(7) Q4S_R2_DN(8)
#undef Q4S_R2_DN
        } else {
#define Q4S_HW_DN(CC) \
            if (dm & (1u << CC)) launch_hw_code<CC, true>(grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles, max_tiles_s, max_tiles_tc, ent_dst, ent_tok, w.xh_dn, w.xl_dn, w.xs_dn, out_f32, n_embd, n_ff, e8p, trit, s);
            Q4S_HW_DN(1) Q4S_HW_DN(3) Q4S_HW_DN(4) Q4S_HW_DN(5) Q4S_HW_DN(6) Q4S_HW_DN(7) Q4S_HW_DN(8)
#undef Q4S_HW_DN
        }
        if (dm & (1u << 2)) {
            const strata::rt::Dim3 grid((n_embd + 3) / 4, max_tiles_s);
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_scalar_tile"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, w.tile_g + 2 * max_tiles_s, w.tile_j + 2 * max_tiles_s, w.code_ntiles + 2,
                ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit);
        }
    }
}

void q4s_prefill_grouped_host(const uint64_t* host_grp_ptr, const int32_t* host_grp_start,
                              const int32_t* ent_dst, const int32_t* ent_tok,
                              int n_groups, int n_entries, int n_tok,
                              const float* xr_f32, float* gu_scratch, float* act_scratch, float* out_f32,
                              int n_embd, int n_ff, void* stream,
                              uint32_t gu_code_mask, uint32_t dn_code_mask,
                              bool prep_x, bool force_exact) {
    if (n_groups <= 0 || n_entries <= 0) return;

    int dev = 0;
    const uint32_t* e8p = nullptr;
    const uint32_t* trit = nullptr;
    get_tables_for_current(dev, e8p, trit);

    Q4sPrefillWork& w = g_pf_work[dev & (kMaxDevices - 1)];
    strata::rt::Stream s = static_cast<strata::rt::Stream>(stream);

    // Pack [grp_ptr (n_groups * u64) | grp_start ((n_groups + 1) * i32)] into u32 words.
    const size_t ptr_words = static_cast<size_t>(n_groups) * 2;
    const size_t start_words = static_cast<size_t>(n_groups) + 1;
    const size_t total_words = ptr_words + start_words;

    unsigned long long* d_ptr = nullptr;
    int32_t* d_start = nullptr;
    {
        std::lock_guard<std::mutex> lk(w.mu);
        if (!w.ensure_rec(total_words)) return;
        d_ptr = reinterpret_cast<unsigned long long*>(w.d_rec);
        d_start = reinterpret_cast<int32_t*>(w.d_rec + ptr_words);
        if (w.ring_mapped_ok) {
            const int ri = w.ring_pos;
            w.ring_pos = (w.ring_pos + 1) & (Q4sPrefillWork::kRingSlots - 1);
            if (w.ev_live[ri]) {
                strata::rt::event_sync(w.ev_ring[ri]);
                w.ev_live[ri] = false;
            }
            std::memcpy(w.h_ring[ri], host_grp_ptr, static_cast<size_t>(n_groups) * sizeof(uint64_t));
            std::memcpy(w.h_ring[ri] + ptr_words, host_grp_start, start_words * sizeof(int32_t));
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_copy_u32"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), w.d_rec, w.m_ring[ri], static_cast<int>(total_words));
            strata::rt::event_record(w.ev_ring[ri], s);
            w.ev_live[ri] = true;
        } else {
            strata::rt::memcpy_async(d_ptr, host_grp_ptr, static_cast<size_t>(n_groups) * sizeof(uint64_t), strata::rt::CopyHostToDevice, s);
            strata::rt::memcpy_async(d_start, host_grp_start, start_words * sizeof(int32_t), strata::rt::CopyHostToDevice, s);
        }
    }

    q4s_prefill_grouped(d_ptr, d_start, ent_dst, ent_tok, n_groups, n_entries, n_tok,
                        xr_f32, gu_scratch, act_scratch, out_f32, n_embd, n_ff, stream,
                        gu_code_mask, dn_code_mask, prep_x, force_exact);
}

}  // namespace strata::kernels
