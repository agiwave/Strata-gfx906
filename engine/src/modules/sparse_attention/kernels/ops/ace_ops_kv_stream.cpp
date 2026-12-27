// src/kernels/cuda/kv_stream.cu - see include/strata/kernels/kv_stream.hpp.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/core/host_ranges.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "kv_stream: %s: %s\n", what, strata::rt::error_string(e));
        std::exit(1);
    }
}

constexpr int RT = 1024;   // the resolve block

// The per-block byte runs of the (up to four) pool arrays: block b of array i is bytes [b * len, (b + 1) * len).
struct Runs {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
};

Runs runs_of(const QsaAttnPools& slots, const KvHostPools& host, int fmt, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    Runs r{};
    if (fmt == kKvHybrid) {   // K8V4: int8 K codes, their scales, rotated q4_0 V
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        const int v = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.k_scale; r.dst[1] = (uint8_t*) slots.k_scale; r.len[1] = scales;
        r.src[2] = (const uint8_t*) host.v_q4;    r.dst[2] = (uint8_t*) slots.v_q4;    r.len[2] = v;
        r.n = 3;
    } else if (fmt == kKvQ4) {
        const int bytes = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q4; r.dst[0] = (uint8_t*) slots.k_q4; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_q4; r.dst[1] = (uint8_t*) slots.v_q4; r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == kKvInt8) {
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.v_q;     r.dst[1] = (uint8_t*) slots.v_q;     r.len[1] = codes;
        r.src[2] = (const uint8_t*) host.k_scale; r.dst[2] = (uint8_t*) slots.k_scale; r.len[2] = scales;
        r.src[3] = (const uint8_t*) host.v_scale; r.dst[3] = (uint8_t*) slots.v_scale; r.len[3] = scales;
        r.n = 4;
    } else {
        const int bytes = rows * (int) s.head_dim * 2;
        r.src[0] = (const uint8_t*) host.k_pool; r.dst[0] = (uint8_t*) slots.k_pool; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_pool; r.dst[1] = (uint8_t*) slots.v_pool; r.len[1] = bytes;
        r.n = 2;
    }
    return r;
}

// Block-wide exclusive prefix sum of one int per thread (RT threads); `total` is the sum over the block.






// Lean per-kernel parameter structs to stay well within CUDA's 4 KB pass-by-value kernel argument limit.
struct KvResolveMapGroups {
    KvStreamMap map[kKvResolveMaxGroups];
    int first[kKvResolveMaxGroups];
    int ntok[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvResolveMapGroups) <= 2048, "sm_86 4KB kernel param limit");

struct KvCopyGroups {
    int32_t* ctl[kKvResolveMaxGroups];
    int32_t* miss_block[kKvResolveMaxGroups];
    int32_t* miss_slot[kKvResolveMaxGroups];
    Runs runs[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvCopyGroups) <= 2048, "sm_86 4KB kernel param limit");

// One block per distinct streamed slot: resolves all ntok[g] contiguous rows of slot g in a single epoch.


// One block-row per distinct streamed slot (blockIdx.y = g): copies that slot's missed blocks from host into VRAM.


// One block per missed block (grid-stride): copy its runs from the host copy into its slot, 16 B per thread.






// ================= STRATA_KV_STREAM_FAST=1 (opt-in, 0-ULP bitwise exact) =================
// Eliminates:
//   1. STACK:88 local-memory spills in copy_kernel / copy_groups_kernel (via compile-time FlatRuns<N_RUNS>).
//   2. 4 serial PCIe round-trips per missed block (issues all N_RUNS array loads concurrently in 1 wave).
//   3. Runtime signed integer divisions (qi[i] / page_size) and 75% idle threads in resolve_body
//      (via 128-bit int4 vectorized page lookup + pow2 bitshifts + redundant slot_stamp write skip).
//   4. Undersized grid launches on wide GPUs (scales copy_x from cached SM count, e.g. 170 on RTX 5090).

bool kv_stream_fast_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_KV_STREAM_FAST");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

int kv_stream_sm_count() {
    static std::atomic<int> sms_of[64]{};
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok || dev < 0 || dev >= 64) {
        strata::rt::last_error();
        return 96;
    }
    int v = sms_of[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int s = 96;
        if (strata::rt::device_get_attribute(&s, strata::rt::DeviceAttr::MultiprocessorCount, dev) != strata::rt::Ok || s <= 0) {
            strata::rt::last_error();
            s = 96;
        }
        v = s;
        sms_of[dev].store(v, std::memory_order_release);
    }
    return v;
}

int pow2_shift(int v) {
    if (v <= 0 || (v & (v - 1)) != 0) return -1;
    int sh = 0;
    while (v > 1) { v >>= 1; ++sh; }
    return sh;
}







template <int N_RUNS>
struct FlatRuns {
    const uint8_t* src[N_RUNS];
    uint8_t* dst[N_RUNS];
    int len[N_RUNS];
};

template <int N_RUNS>
struct KvCopyGroupsFlat {
    const int32_t* ctl[kKvResolveMaxGroups];
    const int32_t* miss_block[kKvResolveMaxGroups];
    const int32_t* miss_slot[kKvResolveMaxGroups];
    FlatRuns<N_RUNS> runs[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvCopyGroupsFlat<4>) <= 2048, "sm_86 4KB kernel param limit");















template <int N_RUNS>
void launch_copy_fast(const KvStreamMap& m, const Runs& r, unsigned grid, strata::rt::Stream cs) {
    FlatRuns<N_RUNS> fr{};
    int max16 = 0;
    for (int a = 0; a < N_RUNS; ++a) {
        fr.src[a] = r.src[a];
        fr.dst[a] = r.dst[a];
        fr.len[a] = r.len[a];
        if ((r.len[a] >> 4) > max16) max16 = r.len[a] >> 4;
    }
    if (max16 <= 128)
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("copy_fast_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(cs), m.ctl, m.miss_block, m.miss_slot, fr);
    else
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("copy_fast_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(cs), m.ctl, m.miss_block, m.miss_slot, fr);
}

template <int N_RUNS>
void launch_copy_groups_fast(const KvCopyGroups& cg, unsigned copy_x, strata::rt::Stream cs) {
    KvCopyGroupsFlat<N_RUNS> fg{};
    fg.ng = cg.ng;
    int max16 = 0;
    for (int i = 0; i < cg.ng; ++i) {
        fg.ctl[i] = cg.ctl[i];
        fg.miss_block[i] = cg.miss_block[i];
        fg.miss_slot[i] = cg.miss_slot[i];
        for (int a = 0; a < N_RUNS; ++a) {
            fg.runs[i].src[a] = cg.runs[i].src[a];
            fg.runs[i].dst[a] = cg.runs[i].dst[a];
            fg.runs[i].len[a] = cg.runs[i].len[a];
            if ((cg.runs[i].len[a] >> 4) > max16) max16 = cg.runs[i].len[a] >> 4;
        }
    }
    const strata::rt::Dim3 grid(copy_x, (unsigned) fg.ng);
    if (max16 <= 128)
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("copy_groups_fast_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(cs), fg);
    else
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("copy_groups_fast_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(cs), fg);
}

}  // namespace

uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvHybrid)
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 +
               rows * kv_q4_bytes_per_head((int) s.head_dim);
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                : rows * (uint64_t) s.head_dim * 2 * 2;
}

void kv_stream_reset(const KvStreamMap& m, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_reset_kernel_v0), ::strata::rt::to_dim3((128)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), m);
    check("reset");
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream) {
    if (n_q <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    // one sweep step looks at RT consecutive slots `(hand + thread) % n_slots`; with fewer slots than RT two
    // threads see the same slot and may both take it for two different misses.  The engine never streams with fewer
    // than qsa_kv_resident_min() / page_size = 5,120 slots, so this is a guard, not a limit.
    if (m.n_slots < RT) {
        std::fprintf(stderr, "kv_stream: %lld slots is fewer than the resolve block (%d): the clock sweep would take a "
                             "slot twice\n", (long long) m.n_slots, RT);
        std::exit(1);
    }
    const strata::rt::Stream cs = (strata::rt::Stream) stream;
    const Runs r = runs_of(slots, host, fmt, s);
    if (kv_stream_fast_enabled()) {
        const int ps = (int) s.page_size;
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("resolve_fast_kernel"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((RT)), (size_t)(0), (::strata::rt::Stream)(cs), m, ids, steps, (int) n_q, (int) cap, pow2_shift(ps), ps);
        check("resolve fast");
        const unsigned grid = (unsigned) std::min(std::max(kv_stream_sm_count(), 96), 256);
        if (r.n == 4) launch_copy_fast<4>(m, r, grid, cs);
        else if (r.n == 3) launch_copy_fast<3>(m, r, grid, cs);
        else if (r.n == 2) launch_copy_fast<2>(m, r, grid, cs);
        else  ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_copy_kernel_v0), ::strata::rt::to_dim3((96)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(cs), m, r);
        check("copy fast");
        return;
    }
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_resolve_kernel_v0), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((RT)), (size_t)(0), (::strata::rt::Stream)(cs), m, ids, steps, (int) n_q, (int) cap, (int) s.page_size);
    check("resolve");
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_copy_kernel_v0), ::strata::rt::to_dim3((96)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(cs), m, r);
    check("copy");
}

void kv_stream_resolve_groups(const KvResolveGroups& g, const int32_t* ids, const int32_t* steps, int64_t cap,
                              const QsaShapes& s, void* stream) {
    if (g.ng <= 0) return;
    if (g.ng > kKvResolveMaxBatchGroups) {
        std::fprintf(stderr, "kv_stream_resolve_groups: ng %d exceeds %d\n", g.ng, kKvResolveMaxBatchGroups);
        std::exit(1);
    }
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream_resolve_groups: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    // Validate every group and enforce cross-slot disjointness across the entire batch before launching any chunk.
    for (int i = 0; i < g.ng; ++i) {
        if (g.ntok[i] < 1 || g.map[i].n_slots < RT || !g.map[i].page_table || !g.map[i].ctl) {
            std::fprintf(stderr, "kv_stream_resolve_groups: invalid group %d (ntok=%d, n_slots=%lld)\n", i, g.ntok[i],
                         (long long) g.map[i].n_slots);
            std::exit(1);
        }
        for (int j = 0; j < i; ++j) {
            if (g.map[i].page_table == g.map[j].page_table || g.map[i].ctl == g.map[j].ctl) {
                std::fprintf(stderr, "kv_stream_resolve_groups: duplicate KvStreamMap between groups %d and %d\n", j, i);
                std::exit(1);
            }
        }
    }
    const strata::rt::Stream cs = (strata::rt::Stream) stream;
    const bool fast_on = kv_stream_fast_enabled();
    const int sms = fast_on ? kv_stream_sm_count() : 96;
    for (int off = 0; off < g.ng; off += kKvResolveMaxGroups) {
        const int n = std::min(kKvResolveMaxGroups, g.ng - off);
        KvResolveMapGroups mg{};
        KvCopyGroups cg{};
        mg.ng = cg.ng = n;
        for (int i = 0; i < n; ++i) {
            const int src = off + i;
            mg.map[i] = g.map[src];
            mg.first[i] = g.first[src];
            mg.ntok[i] = g.ntok[src];
            cg.ctl[i] = g.map[src].ctl;
            cg.miss_block[i] = g.map[src].miss_block;
            cg.miss_slot[i] = g.map[src].miss_slot;
            cg.runs[i] = runs_of(g.slots[src], g.host[src], g.fmt[src], s);
        }
        if (fast_on) {
            const int ps = (int) s.page_size;
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("resolve_groups_fast_kernel"), ::strata::rt::to_dim3(((unsigned) n)), ::strata::rt::to_dim3((RT)), (size_t)(0), (::strata::rt::Stream)(cs), mg, ids, steps, (int) cap, pow2_shift(ps), ps);
            check("resolve groups fast");
            const int n0 = cg.runs[0].n;
            bool same_n = true;
            for (int i = 1; i < n; ++i)
                if (cg.runs[i].n != n0) same_n = false;
            const unsigned copy_x = n <= 1
                ? (unsigned) std::min(std::max(sms, 96), 256)
                : (unsigned) std::min(std::max(64, sms / n), 128);
            if (same_n && n0 == 4) launch_copy_groups_fast<4>(cg, copy_x, cs);
            else if (same_n && n0 == 3) launch_copy_groups_fast<3>(cg, copy_x, cs);
            else if (same_n && n0 == 2) launch_copy_groups_fast<2>(cg, copy_x, cs);
            else  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("copy_groups_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(copy_x, (unsigned) n))), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(cs), cg);
            check("copy groups fast");
        } else {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("resolve_groups_kernel"), ::strata::rt::to_dim3(((unsigned) n)), ::strata::rt::to_dim3((RT)), (size_t)(0), (::strata::rt::Stream)(cs), mg, ids, steps, (int) cap, (int) s.page_size);
            check("resolve groups");
            const unsigned copy_x = n <= 1 ? 96u : (n == 2 ? 48u : 32u);
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("copy_groups_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(copy_x, (unsigned) n))), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(cs), cg);
            check("copy groups");
        }
    }
}

void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream) {
    ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_ring_kernel_v0),
                                ::strata::rt::to_dim3((64)), ::strata::rt::to_dim3((256)),
                                (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream),
                                page_table, n_blocks, n_slots);
    check("ring table");
}

void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream) {
    const Runs r = runs_of(slots, host, fmt, s);
    for (int64_t b = b0; b < b1;) {
        const int64_t sl = b % n_slots, run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        for (int a = 0; a < r.n; ++a)
            if (strata::core::copy_split_async(r.dst[a] + sl * r.len[a], r.src[a] + b * r.len[a],
                                               (size_t) (run * r.len[a]), (strata::rt::Stream) stream) != strata::rt::Ok)
                check("ring restore");
        b += run;
    }
}

void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream) {
    if (n_blocks <= 0) return;
    const Runs r = runs_of(stage, host, fmt, s);
    for (int a = 0; a < r.n; ++a)
        if (strata::core::copy_split_async(r.dst[a], r.src[a], (size_t) (n_blocks * r.len[a]),
                                           (strata::rt::Stream) stream) != strata::rt::Ok)
            check("stage");
}

void kv_unstage_to_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                        const QsaShapes& s, void* stream) {
    if (b1 <= b0) return;
    const Runs r = runs_of(stage, host, fmt, s);   // src: the host copy, dst: the staging pool (identity layout both)
    for (int a = 0; a < r.n; ++a)
        if (strata::core::copy_split_async((void*) (r.src[a] + b0 * r.len[a]), r.dst[a] + b0 * r.len[a],
                                           (size_t) ((b1 - b0) * r.len[a]), (strata::rt::Stream) stream) != strata::rt::Ok)
            check("unstage");
}

KvStreamCounters kv_stream_counters(const KvStreamMap& m) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (m.ctl == nullptr || strata::rt::memcpy(c, m.ctl, sizeof(c), strata::rt::CopyDeviceToHost) != strata::rt::Ok) return r;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    r.overflow_count = (uint32_t) c[3];
    return r;
}

}  // namespace strata::kernels
