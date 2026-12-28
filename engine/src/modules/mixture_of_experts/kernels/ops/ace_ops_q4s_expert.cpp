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
    (void) xr_f32; (void) n_tok; (void) n_embd; (void) stream;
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

    // ---------------- Stage 1: Gate/Up ----------------
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_build_tiles"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, n_groups, n_entries, /*is_dn=*/0, /*by_code=*/0,
            max_tiles_s, w.tile_g, w.tile_j, w.code_ntiles, w.ent_grp);
        const strata::rt::Dim3 grid((2 * n_ff + 3) / 4, max_tiles_s);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_scalar_tile"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles,
            ent_dst, ent_tok, xr_f32, gu_scratch, 2 * n_ff, n_embd, e8p, trit);

    // ---------------- Stage 2: SwiGLU / S_xd + FWHT-128 (+ fused INT8 quant on HIP when code 2 absent) ----------------
        const int nwarps = std::min(8, std::max(1, n_ff / 128));
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_prefill_act"), ::strata::rt::to_dim3((n_entries)), ::strata::rt::to_dim3((nwarps * 32)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, w.ent_grp, n_entries, gu_scratch, act_scratch, n_ff);

    // ---------------- Stage 3: Down ----------------
        const strata::rt::Dim3 grid_dn((n_embd + 3) / 4, max_tiles_s);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_q4s_scalar_tile"), ::strata::rt::to_dim3((grid_dn)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(s), grp_ptr, grp_start, w.tile_g, w.tile_j, w.code_ntiles,
            ent_dst, ent_tok, act_scratch, out_f32, n_embd, n_ff, e8p, trit);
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
