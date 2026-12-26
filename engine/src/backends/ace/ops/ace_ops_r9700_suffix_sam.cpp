// src/kernels/cuda/r9700_suffix_sam.cu - R9700 (gfx1201) GPU-resident 128K multi-order
// (16/12/8/5/3/2-gram) recency-ring hash-chain suffix index with multi-branch continuation output.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/r9700_suffix_sam.hpp"

#include <algorithm>
#include <cstring>

namespace strata::kernels {
namespace {

// (a function, not an array: nvcc does not let device code index a host constexpr array)
 constexpr int sam_order(int o) { return o == 0 ? 16 : o == 1 ? 12 : o == 2 ? 8 : o == 3 ? 5 : o == 4 ? 3 : 2; }
static_assert(R9700GpuSuffixSam::kNumOrders == 6, "sam_order holds 6 orders");











// Parallel multi-order hash-chain ingest over [start_pos, end_pos) (one CTA per 256 positions).
// Uses block-local LDS deduplication over immediate 4-token neighbors so adversarial periodic
// streams (e.g. 128K identical tokens) never serialize on a single global atomic address.


// Single-CTA HIP/CUDA-Graph-safe incremental ingest of (*d_keep or max_n) committed tokens (< 10 us).
// Computes all (position, order) hashes in parallel across 64 threads, then links all 6 orders in parallel!


// 1 wave32 (32 threads) per query: evaluates up to 12 hash-chain candidates in parallel across
// orders 16 -> 12 -> 8 -> 5 -> 3 -> 2, returning exact longest suffix match + top-3 distinct
// continuation branches (next_tok, source_pos, count, last_pos, cont_toks[28]).


void launch_wave_ingest(const int32_t* d_ring, int ring_cap, int start_pos, int end_pos,
                        int32_t* d_head, int32_t* d_latest, int32_t* d_prev, strata::rt::Stream s) {
    if (end_pos <= start_pos) return;
    // Chunk into 16,384-token waves so d_head chains naturally stay newest-wave-first while d_latest is exact atomicMax.
    static constexpr int kWaveChunk = 16384;
    for (int p0 = start_pos; p0 < end_pos; p0 += kWaveChunk) {
        const int cnt = std::min(kWaveChunk, end_pos - p0);
        const unsigned grid = static_cast<unsigned>((cnt + 255) / 256);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_r9700_sam_ingest_wave"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), d_ring, ring_cap, p0, cnt, d_head, d_latest, d_prev);
    }
}

}  // namespace

bool R9700GpuSuffixSam::init(int max_ctx, strata::rt::Stream s) {
    destroy();
    ring_cap = std::max(4096, std::min(max_ctx, kDefaultCap));
    ring_len = 0;
    const size_t head_bytes = static_cast<size_t>(kNumOrders) * static_cast<size_t>(kBuckets) * sizeof(int32_t);
    const size_t prev_bytes = static_cast<size_t>(kNumOrders) * static_cast<size_t>(ring_cap) * sizeof(int32_t);
    const bool ok =
        strata::rt::malloc(&d_ring, static_cast<size_t>(ring_cap) * sizeof(int32_t)) == strata::rt::Ok &&
        strata::rt::malloc(&d_head, head_bytes) == strata::rt::Ok &&
        strata::rt::malloc(&d_latest, head_bytes) == strata::rt::Ok &&
        strata::rt::malloc(&d_prev, prev_bytes) == strata::rt::Ok &&
        strata::rt::malloc(&d_ring_len, sizeof(int32_t)) == strata::rt::Ok &&
        strata::rt::malloc(&d_stage, 64 * sizeof(int32_t)) == strata::rt::Ok &&
        strata::rt::host_alloc(&h_stage, 64 * sizeof(int32_t), strata::rt::HostAllocDefault) == strata::rt::Ok &&
        strata::rt::malloc(&d_res, static_cast<size_t>(kMaxBatchQ) * sizeof(R9700GpuSamResult)) == strata::rt::Ok;
    if (!ok) {
        (void) strata::rt::last_error();
        destroy();
        return false;
    }
    reset(s);
    return true;
}

void R9700GpuSuffixSam::reset(strata::rt::Stream s) {
    ring_len = 0;
    const size_t head_bytes = static_cast<size_t>(kNumOrders) * static_cast<size_t>(kBuckets) * sizeof(int32_t);
    if (d_head)     strata::rt::memset_async(d_head, 0xFF, head_bytes, s);
    if (d_latest)   strata::rt::memset_async(d_latest, 0xFF, head_bytes, s);
    if (d_ring_len) strata::rt::memset_async(d_ring_len, 0, sizeof(int32_t), s);
}

void R9700GpuSuffixSam::destroy() {
    if (d_ring)     strata::rt::free(d_ring);
    if (d_head)     strata::rt::free(d_head);
    if (d_latest)   strata::rt::free(d_latest);
    if (d_prev)     strata::rt::free(d_prev);
    if (d_ring_len) strata::rt::free(d_ring_len);
    if (d_stage)    strata::rt::free(d_stage);
    if (h_stage)    strata::rt::free_host(h_stage);
    if (d_res)      strata::rt::free(d_res);
    d_ring = d_head = d_latest = d_prev = d_ring_len = d_stage = h_stage = nullptr;
    d_res = nullptr;
    ring_cap = ring_len = 0;
}

void R9700GpuSuffixSam::ingest_host(const int32_t* h_toks, int n, strata::rt::Stream s) {
    if (!d_ring || !h_toks || n <= 0) return;
    const int avail = std::min(n, ring_cap - ring_len);
    if (avail <= 0) return;
    strata::rt::memcpy_async(d_ring + ring_len, h_toks, static_cast<size_t>(avail) * sizeof(int32_t), strata::rt::CopyHostToDevice, s);
    const int new_len = ring_len + avail;
    const int start_p = std::max(1, ring_len - 1);
    const int end_p   = new_len - 1;
    launch_wave_ingest(d_ring, ring_cap, start_p, end_p, d_head, d_latest, d_prev, s);
    ring_len = new_len;
    if (d_ring_len)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_r9700_sam_set_len"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((1)), (size_t)(0), (::strata::rt::Stream)(s), d_ring_len, ring_len);
}

void R9700GpuSuffixSam::ingest_host_dyn(const int32_t* h_toks, int n, strata::rt::Stream s) {
    if (!d_ring || !d_ring_len || !d_stage || !h_toks || n <= 0) return;
    for (int off = 0; off < n; off += 64) {
        const int nb = std::min(64, n - off);
        const int32_t* src = h_toks + off;
        if (h_stage) {
            std::memcpy(h_stage, src, static_cast<size_t>(nb) * sizeof(int32_t));
            src = h_stage;
        }
        strata::rt::memcpy_async(d_stage, src, static_cast<size_t>(nb) * sizeof(int32_t), strata::rt::CopyHostToDevice, s);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_r9700_sam_ingest_keep"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((64)), (size_t)(0), (::strata::rt::Stream)(s), d_ring, ring_cap, d_ring_len, d_stage, nullptr, nb, d_head, d_latest, d_prev);
    }
}

void R9700GpuSuffixSam::ingest_dev(const int32_t* d_toks, int n, strata::rt::Stream s) {
    if (!d_ring || !d_toks || n <= 0) return;
    const int avail = std::min(n, ring_cap - ring_len);
    if (avail <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_r9700_sam_copy_ring"), ::strata::rt::to_dim3((static_cast<unsigned>((avail + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), d_ring, ring_cap, ring_len, d_toks, avail);
    const int new_len = ring_len + avail;
    const int start_p = std::max(1, ring_len - 1);
    const int end_p   = new_len - 1;
    launch_wave_ingest(d_ring, ring_cap, start_p, end_p, d_head, d_latest, d_prev, s);
    ring_len = new_len;
    if (d_ring_len)  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_r9700_sam_set_len"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((1)), (size_t)(0), (::strata::rt::Stream)(s), d_ring_len, ring_len);
}

void R9700GpuSuffixSam::ingest_dev_keep(const int32_t* d_toks, const int32_t* d_keep, int max_n, strata::rt::Stream s) {
    if (!d_ring || !d_ring_len || !d_toks || !d_keep || max_n <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_r9700_sam_ingest_keep"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((64)), (size_t)(0), (::strata::rt::Stream)(s), d_ring, ring_cap, d_ring_len, d_toks, d_keep, max_n, d_head, d_latest, d_prev);
}

void R9700GpuSuffixSam::query_root_dev(int min_match, int max_cont, R9700GpuSamResult* d_out, strata::rt::Stream s) {
    if (!d_ring || !d_ring_len || !d_out) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_r9700_sam_query_batch"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)(s), d_ring, ring_cap, d_ring_len, d_head, d_latest, d_prev,
        nullptr, nullptr, 0, std::max(2, min_match), std::clamp(max_cont, 1, R9700GpuSamBranch::kMaxCont), d_out);
}

void R9700GpuSuffixSam::query_batch_dev(int n_queries,
                                        const int32_t* d_extra,
                                        const int32_t* d_extra_len,
                                        int extra_stride,
                                        int min_match,
                                        int max_cont,
                                        R9700GpuSamResult* d_out,
                                        strata::rt::Stream s) {
    if (!d_ring || !d_ring_len || !d_out || n_queries <= 0) return;
    const int nq = std::min(n_queries, kMaxBatchQ);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("k_r9700_sam_query_batch"), ::strata::rt::to_dim3((static_cast<unsigned>(nq))), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)(s), d_ring, ring_cap, d_ring_len, d_head, d_latest, d_prev,
        d_extra, d_extra_len, extra_stride,
        std::max(2, min_match), std::clamp(max_cont, 1, R9700GpuSamBranch::kMaxCont), d_out);
}

bool R9700GpuSuffixSam::query_root_host(int min_match, int max_cont, R9700GpuSamResult& h_out, strata::rt::Stream s) {
    if (!d_ring || !d_ring_len || !d_res) return false;
    query_root_dev(min_match, max_cont, d_res, s);
    if (strata::rt::memcpy_async(&h_out, d_res, sizeof(R9700GpuSamResult), strata::rt::CopyDeviceToHost, s) != strata::rt::Ok) {
        (void) strata::rt::last_error();
        return false;
    }
    if (strata::rt::stream_sync(s) != strata::rt::Ok) {
        (void) strata::rt::last_error();
        return false;
    }
    return h_out.n_branches > 0;
}

}  // namespace strata::kernels
