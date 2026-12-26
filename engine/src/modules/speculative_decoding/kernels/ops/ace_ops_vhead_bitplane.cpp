// src/kernels/cuda/vhead_bitplane.cu - Clean-room MIT exact 2-stage bit-plane LM head (Q8_0, Q6_K, Q4_K, Q5_K).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Derived strictly from NVIDIA PTX ISA mma.sync.aligned.m16n8k32 (sm_80+) and group-wise Cauchy-Schwarz interval
// bounds on exact 4-bit bit-plane decompositions (ALL types packed as 4-bit nibbles -> 254 MiB for 248K x 2048):
//   - Q8_0 (int8 w in [-128..127]): w = 16 * hi4 + 8 + lo_c, hi4 = w >> 4 in [-8..7], lo_c = (w & 15) - 8 in [-8..7].
//   - Q6_K (int6 q in [-32..31]):   32-elem block quantized to centered 4-bit hi4 in [-8..7] with per-32 fp16 scale d32
//                                   (zero offset term, 1 FMA/MMA, full-rate m16n8k32, 254 MiB hi_tiled + 32 MiB d_tiled).
//   - Q4_K / Q5_K:                  32-elem block packed as hi4 in [-8..7] with d_tiled + m_tiled combined offset.
//
// Overflow-free 2-stage tile-bound architecture (zero candidate list, zero atomic contention):
//   - Stage 1 streams ONLY the coalesced 4-bit hi_tiled plane (~half bandwidth) using INT8 Tensor Cores (m16n8k32)
//     across all T = 1..16 tokens simultaneously, computing exact 8-group Cauchy-Schwarz per-tile upper bounds
//     `tile_hi[t][tile] = max_{r in tile} (approx(r, t) + sum_g rho_sb[r][g] * ||x_t[g]||_2)` and tracking the top-1
//     approximate row `d_seed_best[t]` per token.
//   - Seed pass (1 warp/token, ~1.5 us) evaluates the exact dot product of `d_seed_best[t]` and raises `d_max_lo[t]`
//     to `max(d_max_lo[t], exact(seed_row))`, eliminating the winner's `-rad` penalty and cutting the pruning margin 2x.
//   - Stage 2 scans `tile_hi[t][tile] >= d_max_lo[t]` across all SMs (in L2, ~3 us) and evaluates the exact dot
//     product ONLY on the surviving 16-row tiles, reducing the exact argmax via an order-preserving 64-bit atomicMax
//     (lowest row index wins ties). Zero false negatives, 100.000% exact greedy argmax in EXACT=1 & FAST.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/vhead_bitplane.hpp"
#include "strata/core/bw_q4.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/emulate.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {

struct BitplaneHeadHandle {
    int type = 0;            // 8 = Q8_0, 12 = Q4_K, 13 = Q5_K, 14 = Q6_K
    int n_in = 0;
    int n_out = 0;
    int n_tiles = 0;         // (n_out + 15) / 16
    int nb32 = 0;            // n_in / 32
    static constexpr int kMaxT = 16;
    static constexpr int kRhoGroups = 8;
    int rows_cap = kMaxT;    // rows of one pass and of the scratch (vhead_rows_cap at create: 32 on HIP unless the KQP AMD switch is on)
    const void* raw_w = nullptr;
    uint2* hi_tiled = nullptr;      // ALL types: uint2[n_tiles * nb32 * 32] (4-bit nibbles, m16n8k32, 254 MiB @ 248K x 2048)
    uint16_t* d_tiled = nullptr;    // ALL types: uint16_t[n_tiles * nb32 * 16] (31.8 MiB @ 248K x 2048)
    uint16_t* m_tiled = nullptr;    // Q4_K/Q5_K only: uint16_t[n_tiles * nb32 * 16] combined offset
    uint16_t* rho_sb = nullptr;     // uint16_t[n_out * kRhoGroups] fp16 rounded UP exact per-group residual L2 norm (3.8 MiB)
    float* d_x_norm = nullptr;      // [16] total L2 norm (for finiteness check)
    float* d_x_norm_sb = nullptr;   // [16][kRhoGroups] per-group L2 norms
    float* d_x_sum = nullptr;       // [16][nb32]
    int32_t* d_max_lo = nullptr;    // [16] ordered-int32 for atomicMax
    float* d_tile_hi = nullptr;     // [16][n_tiles] (~993 KB for 248K vocab x 16 tokens)
    unsigned long long* d_seed_best = nullptr; // [16] packed (ordered_u32(approx) << 32) | (~row)
    unsigned long long* d_best = nullptr;      // [16] packed (ordered_u32(exact_val) << 32) | (~row)
    size_t total_bytes = 0;
};

namespace {

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ4_K = 12;
constexpr int kTypeQ5_K = 13;
constexpr int kTypeQ6_K = 14;
constexpr float kBoundSafety = 1.005f;
constexpr int kRhoGroups = BitplaneHeadHandle::kRhoGroups;

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

#define STRATA_VHEAD_SM80 0
















// ---- Load-time lossless tiled repack kernels (ALL types -> 4-bit uint2 hi_tiled + 8-group fp16 rho_sb) ----







// Q6_K -> 4-bit nibble uint2 hi_tiled (254 MiB) + per-32 fp16 d_tiled (31.8 MiB) for full-rate m16n8k32!
// Zero offset term (centered round-to-nearest hi4 in [-8..7]) with exact FP64 per-group L2 residual norm.








// ---- Stage 1 Screen: High-occupancy K-chunked INT8 m16n8k32 streaming over 4-bit hi_tiled ----
// MODE: 0 = Q8_0 (k32 + 8*x_sum), 1 = Q6_K (k32, zero-offset!), 2 = Q4_K / Q5_K (k32 + m_tiled * x_sum).


// ---- Exact dot helpers for Seed & Stage 2 ----


// Bit-exact match to native_mmvq.cu vec_dot_q6_K_q8_1 (QI6_K=32, QR6_K=2, VDR_Q6_K=1, exact same lane & FMA order).






// ---- Exact Seed Evaluation: 1 warp per token tightens d_max_lo[t] by eliminating the winner's -rad penalty! ----


// ---- Stage 2 Multi-CTA Exact Tile Refinement (grid = (32, T), 4 warps/CTA = 128 warps/token) ----




int current_cc() {
    return 0;
}

// The rows one argmax pass takes and the scratch is sized for. HIP: the 64-row pass (kMaxT, the 4-tile stage 1) is the
// STRATA_KQP_R9700 / STRATA_KQP_STRIX switch's; with both off a window above 32 rows is split into 32-row passes over 32-row
// scratch, as in 0.2.33, so the default R9700 head runs the kernels and launch shapes it ran before.
int vhead_rows_cap() {
    return BitplaneHeadHandle::kMaxT;
}

}  // namespace

bool vhead_bitplane_supported() {
    return current_cc() >= 80;
}

bool vhead_bitplane_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_VHEAD_BITPLANE");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    if (env == 1) return vhead_bitplane_supported();
    // Auto-enable under STRATA_KQP_R9700=1 or STRATA_KQP_STRIX=1 (0-ULP exact 2-stage WMMA bit-plane argmax).
    if ((strata::core::kqp_r9700_active() || strata::core::kqp_strix_active()) &&
        strata::core::kqp_amd_head() && vhead_bitplane_supported()) {
        return true;
    }
    // Auto-enable under STRATA_R9700_Q4=1 on Radeon AI PRO R9700 (gfx1201, >=30 GiB).
    if (strata::core::r9700_q4_active() && strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_VHEAD", true) &&
        vhead_bitplane_supported()) {
        return true;
    }
    // Auto-enable under STRATA_BW_Q4=1 (when not disabled by STRATA_BW_Q4_BITPLANE=0) on >=28 GiB Blackwell cards.
    if (strata::core::bw_q4_active() && strata::core::bw_q4_sub_enabled("STRATA_BW_Q4_BITPLANE", true) &&
        vhead_bitplane_supported()) {
        const auto prof = strata::core::bw_q4_current_profile();
        return prof.vram_bytes >= 28ULL * strata::core::kBwGiB;
    }
    return false;
}

BitplaneHeadHandle* vhead_bitplane_create(int ggml_type, const void* d_weights, int n_in, int n_out) {
    if (!vhead_bitplane_supported() || d_weights == nullptr || n_in <= 0 || n_out <= 0 || (n_in & 255) != 0)
        return nullptr;
    if (ggml_type != kTypeQ8_0 && ggml_type != kTypeQ4_K && ggml_type != kTypeQ5_K && ggml_type != kTypeQ6_K)
        return nullptr;

    auto* h = new BitplaneHeadHandle();
    h->type = ggml_type;
    h->n_in = n_in;
    h->n_out = n_out;
    h->n_tiles = (n_out + 15) >> 4;
    h->nb32 = n_in >> 5;
    h->raw_w = d_weights;

    const bool has_off = (ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K);
    const size_t hi_bytes = (size_t) h->n_tiles * (size_t) h->nb32 * 32u * sizeof(uint2);
    const size_t d_bytes = (size_t) h->n_tiles * (size_t) h->nb32 * 16u * sizeof(uint16_t);
    const size_t m_bytes = has_off ? d_bytes : 0u;
    const size_t rho_bytes = (size_t) n_out * (size_t) kRhoGroups * sizeof(uint16_t);
    h->rows_cap = vhead_rows_cap();
    const size_t scratch_xnorm = (size_t) h->rows_cap * sizeof(float);
    const size_t scratch_xnorm_sb = (size_t) h->rows_cap * (size_t) kRhoGroups * sizeof(float);
    const size_t scratch_xsum = (size_t) h->rows_cap * (size_t) h->nb32 * sizeof(float);
    const size_t scratch_maxlo = (size_t) h->rows_cap * sizeof(int32_t);
    const size_t scratch_tilehi = (size_t) h->rows_cap * (size_t) h->n_tiles * sizeof(float);
    const size_t scratch_seed = (size_t) h->rows_cap * sizeof(unsigned long long);
    const size_t scratch_best = (size_t) h->rows_cap * sizeof(unsigned long long);

    bool ok = strata::rt::malloc(&h->hi_tiled, hi_bytes) == strata::rt::Ok &&
              strata::rt::malloc(&h->d_tiled, d_bytes) == strata::rt::Ok &&
              (!has_off || strata::rt::malloc(&h->m_tiled, m_bytes) == strata::rt::Ok) &&
              strata::rt::malloc(&h->rho_sb, rho_bytes) == strata::rt::Ok &&
              strata::rt::malloc(&h->d_x_norm, scratch_xnorm) == strata::rt::Ok &&
              strata::rt::malloc(&h->d_x_norm_sb, scratch_xnorm_sb) == strata::rt::Ok &&
              strata::rt::malloc(&h->d_x_sum, scratch_xsum) == strata::rt::Ok &&
              strata::rt::malloc(&h->d_max_lo, scratch_maxlo) == strata::rt::Ok &&
              strata::rt::malloc(&h->d_tile_hi, scratch_tilehi) == strata::rt::Ok &&
              strata::rt::malloc(&h->d_seed_best, scratch_seed) == strata::rt::Ok &&
              strata::rt::malloc(&h->d_best, scratch_best) == strata::rt::Ok;
    if (!ok) {
        (void) strata::rt::last_error();
        vhead_bitplane_destroy(h);
        return nullptr;
    }

    h->total_bytes = hi_bytes + d_bytes + m_bytes + rho_bytes + scratch_xnorm + scratch_xnorm_sb +
                     scratch_xsum + scratch_maxlo + scratch_tilehi + scratch_seed + scratch_best;

    const unsigned grid = (unsigned) ((h->n_tiles + 7) / 8);
    if (strata::rt::device_sync() != strata::rt::Ok) {
        (void) strata::rt::last_error();
        vhead_bitplane_destroy(h);
        return nullptr;
    }
    return h;
}

void vhead_bitplane_destroy(BitplaneHeadHandle* h) {
    if (h == nullptr) return;
    if (h->hi_tiled) strata::rt::free(h->hi_tiled);
    if (h->d_tiled) strata::rt::free(h->d_tiled);
    if (h->m_tiled) strata::rt::free(h->m_tiled);
    if (h->rho_sb) strata::rt::free(h->rho_sb);
    if (h->d_x_norm) strata::rt::free(h->d_x_norm);
    if (h->d_x_norm_sb) strata::rt::free(h->d_x_norm_sb);
    if (h->d_x_sum) strata::rt::free(h->d_x_sum);
    if (h->d_max_lo) strata::rt::free(h->d_max_lo);
    if (h->d_tile_hi) strata::rt::free(h->d_tile_hi);
    if (h->d_seed_best) strata::rt::free(h->d_seed_best);
    if (h->d_best) strata::rt::free(h->d_best);
    delete h;
}

size_t vhead_bitplane_bytes(const BitplaneHeadHandle* h) {
    return h ? h->total_bytes : 0;
}

bool vhead_bitplane_argmax(BitplaneHeadHandle* h, const void* x_q8_1, int T, int32_t* out_tokens, void* stream,
                           uint32_t* out_nonfinite, int nonfinite_stride) {
    if (h == nullptr || x_q8_1 == nullptr || out_tokens == nullptr || T < 1)
        return false;
    if (T > h->rows_cap) {
        const size_t row_bytes = (size_t) (h->n_in >> 5) * sizeof(Q81Block);
        const auto* xb = reinterpret_cast<const uint8_t*>(x_q8_1);
        for (int t0 = 0; t0 < T; t0 += h->rows_cap) {
            const int nt = (T - t0 > h->rows_cap) ? h->rows_cap : (T - t0);
            uint32_t* nf_p = (out_nonfinite != nullptr && nonfinite_stride > 0)
                                 ? (out_nonfinite + (size_t) t0 * (size_t) nonfinite_stride)
                                 : nullptr;
            if (!vhead_bitplane_argmax(h, xb + (size_t) t0 * row_bytes, nt, out_tokens + t0, stream, nf_p, nonfinite_stride))
                return false;
        }
        return true;
    }
    const strata::rt::Stream s = static_cast<strata::rt::Stream>(stream);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const bool is_q6k = (h->type == kTypeQ6_K);
    const bool has_off = (h->type == kTypeQ4_K || h->type == kTypeQ5_K);

     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("vhead_prep_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), xq, h->n_in, T, h->d_x_norm, h->d_x_norm_sb,
                                                   h->d_x_sum, h->d_max_lo, h->d_seed_best, h->d_best);

    const unsigned grid_s1 = (unsigned) ((h->n_tiles + 3) / 4);

    const strata::rt::Dim3 grid_s2(32u, (unsigned) T);
    if (h->type == kTypeQ6_K) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("vhead_eval_seed_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)(s), reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("vhead_stage2_tiles_kernel"), ::strata::rt::to_dim3((grid_s2)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    } else if (h->type == kTypeQ4_K) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("vhead_eval_seed_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)(s), reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("vhead_stage2_tiles_kernel"), ::strata::rt::to_dim3((grid_s2)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    } else if (h->type == kTypeQ5_K) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("vhead_eval_seed_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)(s), reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("vhead_stage2_tiles_kernel"), ::strata::rt::to_dim3((grid_s2)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("vhead_eval_seed_kernel"), ::strata::rt::to_dim3(((unsigned) T)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)(s), reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->d_seed_best, h->d_max_lo, h->d_best);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("vhead_stage2_tiles_kernel"), ::strata::rt::to_dim3((grid_s2)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->n_tiles,
            h->d_max_lo, h->d_tile_hi, h->d_best);
    }
    // 32 threads up to 32 rows, as in 0.2.33
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("vhead_extract_tokens_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3(((T > 32 ? BitplaneHeadHandle::kMaxT : 32))), (size_t)(0), (::strata::rt::Stream)(s), h->d_best, h->d_x_norm, T, out_tokens, out_nonfinite, nonfinite_stride);
    return strata::rt::last_error() == strata::rt::Ok;
}

}  // namespace strata::kernels
