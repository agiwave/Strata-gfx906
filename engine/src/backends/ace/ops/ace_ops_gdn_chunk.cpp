// src/prefill/gdn_chunk.cu - see include/strata/prefill/gdn_chunk.hpp for the math and the contract.
//
// Three kernels, the same three stages as llama.cpp-v100's gdn-chunk-sm70 (cumsum / kkt / fwd), hand-written
// plain CUDA - FP32 throughout, no FP16 staging and no tensor cores yet (the TileLang m8n8k4 output of the
// reference is a later, speed-only step).  What the chunking buys is the shape of the serial chain: T tokens
// become T/64 chunk steps, each step a batch of dense matmuls over 64 tokens instead of one token's rank-1
// update behind two __syncthreads.
//
// Per CTA: one (v head, 32-column slice) of the state, all chunks in order (the state slice lives in
// registers - the chunk-serial scan of the reference's fwd kernel).  The per-chunk 64x64 matrices A and P are
// computed once per (chunk, head) by the kkt kernel and read by the four column slices.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/prefill/gdn_chunk.hpp"
#include "strata/core/emulate.hpp"
#include "strata/prefill/gdn_chunk_layout.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#include "strata/core/geometry.hpp"

namespace strata::prefill {
namespace {

constexpr int S = strata::core::kCompiledGeometry.ssm_state_size, HK = strata::core::kCompiledGeometry.ssm_k_heads, HV = strata::core::kCompiledGeometry.ssm_v_heads, C = strata::core::kCompiledGeometry.ssm_conv_channels;  // as src/prefill/kernels.cu
constexpr int CH = 64;                              // tokens per chunk (the reference's chunk)
constexpr int KKT_SMEM_PADDED_BYTES = (int) strata::prefill::gdn_kkt_smem_bytes(S, strata::prefill::GdnKktLayout::Padded);
constexpr int KKT_SMEM_SWIZZLED_BYTES = (int) strata::prefill::gdn_kkt_smem_bytes(S, strata::prefill::GdnKktLayout::Swizzled);
constexpr int NS = 32;                               // value columns per fwd CTA
constexpr int NSE = S / NS;                          // 4 slices per head
constexpr int SEG = 32;                              // chunks per pipeline segment (sizes the workspace)
// the wmma kernel's dynamic shared memory: Ks/Qs f16, W16 f16, Ug f32 (Gram scratch / U out), As/Ps f16,
// dlt f32 and its f16 image - 84 KB, past the 48 KB default (opt-in), under the 96 KB Volta ceiling
constexpr int WMMA_SMEM = (2 * CH * S + S * NS) * (int) sizeof(__half) + S * NS * (int) sizeof(float) +
                          2 * CH * CH * (int) sizeof(__half) + CH * NS * (int) sizeof(float) +
                          CH * NS * (int) sizeof(__half);

void check(const char* what) {
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "gdn_chunk %s: %s\n", what, strata::rt::error_string(e));
        std::exit(1);
    }
}

// g_cumsum[lt * HV + h] = inclusive cumsum of gate over the segment's tokens (lt = segment-local token).
// One block of 64 per (chunk, head): a Kogge-Stone scan of 64 values, two tokens' worth of nothing.


// Per (chunk, head): the decayed Gram matrices the fwd kernel's solve and output sum read,
//   A[t][s] = beta_t exp(c_t - c_s) (k_t . k_s)  for s < t   (the (I + strict_lower) solve matrix)
//   P[t][s] = exp(c_t - c_s) (q_t . k_s)          for s <= t  (the output sum)
// in f32 (CH x CH per chunk-head; the upper triangle of A and P is never written and never read).  Every
// decay factor is a decay from a LATER token back to an EARLIER one - <= 1 for a real GDN gate - so nothing
// here can overflow, and delta stays O(beta v) in the fwd solve (gdn_chunk.hpp derives the form).


// The chunk-serial scan: one CTA per (v head, 32-column slice), state in registers, all chunks in order.
// Per token: the two row-block reductions (k_t.W_in, q_t.W_in) give u_t and qW_t; the w==0 lane of each
// column solves its delta and writes o.  The A/P tiles are staged to shared memory at the top of each chunk:
// the solve and output sums are serial FMA chains, and a global load inside the chain (L2, ~200 cycles)
// throttles the whole CTA to it.  One __syncthreads per token (the shared dlt row plus the partials), one
// after the token loop (the last dlt row before the state update).


// ---------------------------------------------------------------- wmma (m16n16k16) variant
//
// The FMA scan above is correct but latency-bound: per token it streams k_t and q_t from global into
// dependent FMA chains, and V100 FMA throughput cannot pay for that at this granularity (measured on the
// V100: ~2x slower than the recurrence it was meant to beat).  This variant runs the same math the way
// llama.cpp-v100's gdn-chunk-sm70 does it - q/k/v and the state staged through FP16, the matmuls on the
// FP16 tensor cores with FP32 accumulate, the triangular solve still FMA - and folds the kkt stage's Gram
// matrices into the same CTA (recomputed per column slice, which the tensor cores make cheap).
//
// Per chunk: stage k/q, -> f16; Gram K K^T and Q K^T -> A and P (decay + beta baked); the GEMM
// U = [K; Q] W gives u_t and qW_t for every token at once; the solve and output sums are the FMA scan's;
// W += K^T (delta * decay) on the tensor cores with W itself as the f32 accumulator fragments - the state
// never leaves the registers across chunks.  W's f16 image exists only as the U GEMM's operand.
//
// Precision: the FP16 staging is the reference's "f32 -> f16 暂存" (10-bit mantissa on the operands);
// accumulations, the solve and the state are f32.  FP32-level, not bit-exact - see gdn_chunk_parity.

// The grow-only workspace, one per (thread, device): a layer split runs the chunked recurrence on more than
// one card, and each card's pointers are only valid on that card - a single per-thread buffer would hand a
// second card the first card's pointers.
struct Ws {
    float* A = nullptr;      // [SEG][HV][CH][CH]
    float* P = nullptr;      // [SEG][HV][CH][CH]
    float* gcum = nullptr;   // [SEG*CH][HV]
    size_t cap = 0;          // in chunks
    void ensure(size_t chunks) {
        if (chunks <= cap) return;
        if (A) strata::rt::free(A);
        if (P) strata::rt::free(P);
        if (gcum) strata::rt::free(gcum);
        strata::rt::last_error();   // a free of another device's pointer must not surface in the mallocs below
        cap = chunks;
        const size_t mat = chunks * HV * CH * CH;
        if (strata::rt::malloc((void**) &A, mat * sizeof(float)) != strata::rt::Ok ||
            strata::rt::malloc((void**) &P, mat * sizeof(float)) != strata::rt::Ok ||
            strata::rt::malloc((void**) &gcum, (size_t) chunks * CH * HV * sizeof(float)) != strata::rt::Ok) {
            int dev = 0;
            strata::rt::get_device(&dev);
            size_t fb = 0, tb = 0;
            strata::rt::memory_info(&fb, &tb);
            std::fprintf(stderr, "gdn_chunk: workspace alloc failed (%zu chunks, device %d, %.1f of %.1f MiB free): %s\n",
                         chunks, dev, (double) fb / 1048576.0, (double) tb / 1048576.0,
                         strata::rt::error_string(strata::rt::last_error()));
            std::exit(1);
        }
    }
    ~Ws() {
        // A prompt's stage threads are created per request (std::async in the layer split): without this, each
        // request would leak its device's ~50 MB workspace until the card runs out.
        if (A) strata::rt::free(A);
        if (P) strata::rt::free(P);
        if (gcum) strata::rt::free(gcum);
    }
};

Ws& ws() {
    static thread_local Ws w[8];   // [device]: the cards a layer split can run on in one process
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok) {
        strata::rt::last_error();
        dev = 0;
    }
    if (dev < 0 || dev >= 8) dev = 0;
    return w[dev];
}

int gdn_chunk_cc_of(int dev) {
    // Per DEVICE: a layer split runs on more than one card, and the capability is a card property - a
    // process-global cache would dispatch a second card by the first card's capability.
    static int cc[64] = {};
    if (dev < 0 || dev >= 64) return 0;
    if (cc[dev] == 0) {
        strata::rt::DeviceProps p{};
        if (strata::rt::get_device_properties(&p, dev) != strata::rt::Ok) {
            strata::rt::last_error();
            return 0;
        }
        cc[dev] = strata::cc_of(p.major, p.minor, strata::volta_forever_active());
    }
    return cc[dev];
}

int gdn_chunk_cc() {
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok) {
        strata::rt::last_error();
        return 0;
    }
    return gdn_chunk_cc_of(dev);
}

}  // namespace

bool gdn_chunk_available() {
    return false;  // the chunked path is compiled and dispatched only in the Volta experimental build
}

void gdn_chunk_recurrence(float* state, const float* h, const float* gate, const float* beta, float* oc,
                          int64_t T, void* stream) {
    // HIP: the FP32 chunk scan (cumsum / kkt / fwd kernels, plain float code) runs as it does below sm_70; the wmma variant is CUDA-only
    if (T <= 0) return;
    const int64_t T64 = T - T % CH;
    if (T64 <= 0) return;
    strata::rt::Stream cs = (strata::rt::Stream) stream;
    // the wmma path is the default; STRATA_GDN_CHUNK=2 selects the FP32-only FMA scan (the parity test's
    // oracle - same math, no FP16 staging) and anything below sm_70 has no wmma to use.  Read per call (the
    // tests flip it between launches).
    const char* forced_v = std::getenv("STRATA_GDN_CHUNK");
    const int forced = forced_v && *forced_v ? std::atoi(forced_v) : -1;
    int dev = 0;
    if (strata::rt::get_device(&dev) != strata::rt::Ok) {
        strata::rt::last_error();
        dev = 0;
    }
    const bool wmma_ok = false;
    // The shared-memory opt-in is a property of the DEVICE's context, not the process: a layer split runs
    // this call on more than one card, and each card needs its own cudaFuncSetAttribute before that card's
    // past-48KB launches (a process-global std::call_once left the second card at the 48 KB default, and its
    // first chunked launch failed with "invalid argument").  Per device, once; every attempt clears the
    // runtime error so a refused opt-in cannot surface in a later check() as a spurious failure.
    static std::mutex attr_mu;
    static bool attr_done[64] = {};
    static bool wmma_attr[64] = {};
    {
        std::lock_guard<std::mutex> lk(attr_mu);
        if (dev >= 0 && dev < 64 && !attr_done[dev]) {
            const strata::rt::Error ek = (strata::rt::Ok);
            const strata::rt::Error ew = strata::rt::ErrorInvalid;   // no wmma variant on HIP
            strata::rt::last_error();
            (void) ek;   // a refused opt-in leaves the FMA path's own launch to report it
            wmma_attr[dev] = ew == strata::rt::Ok;
            attr_done[dev] = true;
        }
    }
    const bool use_wmma = wmma_ok && forced != 2 && dev >= 0 && dev < 64 && wmma_attr[dev];
    Ws& w = ws();
    const size_t chunks_total = (size_t) (T64 / CH);
    w.ensure(chunks_total < SEG ? (chunks_total ? chunks_total : 1) : SEG);
    // STRATA_GDN_CHUNK_PROF=1: per-stage milliseconds over the whole call (a dev tool, not a hot path)
    static const bool prof = std::getenv("STRATA_GDN_CHUNK_PROF") != nullptr;
    strata::rt::Event pe0{}, pe1{};
    float ms[3] = {0, 0, 0};
    if (prof) strata::rt::event_create(&pe0), strata::rt::event_create(&pe1);
    for (int64_t t0 = 0; t0 < T64; t0 += (int64_t) SEG * CH) {
        const int64_t left = (T64 - t0) / CH;
        const int nch = (int) (left < SEG ? left : SEG);
        const int ntok = nch * CH;
        if (prof) strata::rt::event_record(pe0, cs);
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_chunk_cumsum_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) nch, HV))), ::strata::rt::to_dim3((CH)), (size_t)(0), (::strata::rt::Stream)(cs), w.gcum, gate + t0 * HV, ntok);
        check("cumsum");
        if (prof) {
            strata::rt::event_record(pe1, cs);
            strata::rt::event_sync(pe1);
            strata::rt::event_elapsed_time(&ms[0], pe0, pe1);
            strata::rt::event_record(pe0, cs);
        }
        if (use_wmma) {
        } else {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_chunk_kkt_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) nch, HV))), ::strata::rt::to_dim3((128)), (size_t)(KKT_SMEM_SWIZZLED_BYTES), (::strata::rt::Stream)(cs), w.A, w.P, h + t0 * C, beta + t0 * HV, w.gcum, nch);
            check("kkt");
        }
        if (prof) {
            strata::rt::event_record(pe1, cs);
            strata::rt::event_sync(pe1);
            strata::rt::event_elapsed_time(&ms[1], pe0, pe1);
            strata::rt::event_record(pe0, cs);
        }
        if (!use_wmma) {
             ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_chunk_fwd_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(NSE, HV))), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(cs), state, oc + t0 * HV * S, h + t0 * C, beta + t0 * HV,
                                                                w.gcum, w.A, w.P, nch);
            check("fwd");
        }
        if (prof) {
            strata::rt::event_record(pe1, cs);
            strata::rt::event_sync(pe1);
            strata::rt::event_elapsed_time(&ms[2], pe0, pe1);
        }
    }
    if (prof) {
        std::printf("gdn_chunk prof T=%lld: cumsum %.3fms stage2 %.3fms stage3 %.3fms\n", (long long) T, ms[0],
                    ms[1], ms[2]);
        strata::rt::event_destroy(pe0);
        strata::rt::event_destroy(pe1);
    }
}

}  // namespace strata::prefill
