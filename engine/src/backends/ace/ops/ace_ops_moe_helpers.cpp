// src/prefill/moe_helpers.cu - see include/strata/prefill/moe_mmq.hpp.  The prompt experts' helpers that need nothing of llama.cpp's
// ggml-cuda: the gathers of expert blobs into group buffers, the SwiGLU passes, the row table and the buffer sizes.  P4-SPLIT: cut
// unchanged from moe_mmq.cu into Strata's own prompt library (strata_pf_own), so that a build without llama.cpp's MMQ keeps them.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/prefill/moe_mmq.hpp"

#include "strata/prefill/moe_fused.hpp"   // kMoeEmbd, kMoeFF: the compiled geometry's widths

#include "strata/quant/types.hpp"   // the block geometry of a type id (Strata's own type table, no ggml)
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::prefill::mmq {
namespace {
void ck(strata::rt::Error e, const char* what) {
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "prefill mmq: %s: %s\n", what, strata::rt::error_string(e));
        std::exit(1);
    }
}

int64_t pad512(int64_t n) { return (n + 511) / 512 * 512; }

// MMQ's q8_1 activation rows, for the buffer sizes: block_q8_1_mmq is 4 scales and 128 int8 values (144 bytes) for 4 x QK8_1 = 128
// values (ggml-cuda/mmq.cuh; moe_mmq.cu checks both numbers against the real struct where it is compiled)
constexpr size_t kQ8_1MmqBytes = 144;
constexpr int kQK8_1 = 32;

// ... plus, in the same launch, the expert's 16-byte NVFP4 tail (tail -> tail_dst) and the zeroed MMQ tails after
// the group's last slot (nz uint4 after ab_dst's and c_dst's copies): one launch per expert instead of a kernel,
// a 16-byte copy and, per group, two memsets.

// copy16_kernel for an MMQ group: blockIdx.y is the expert (first + y); the last one (n - 1) also zeroes nz uint4
// after its gu and d slots, and each copies its NVFP4 tail (tail_off, in uint4; tail_dst null = none)
struct GroupArgs {
    const uint8_t* blob[kGatherGroupMax];
    int64_t up_off, down_off, gu_stride, d_stride, tail_off;   // in uint4
};



// Strata blob: gate/up codes [2 F][E / 4 B], down codes [E][F / 4 B], gate/up scales [2 F][E / 64] f16, down scales
// [E][F / 64] f16 (the layout of prefill/kernels.cu's blob_dequant_kernel; E, F the compiled geometry's: Flash-Next
// [1280][640 B], [2560][160 B], [1280][40], [2560][10]).  A GGUF Q2_0 block is {f16 d; 16 code
// bytes} with the same 2-bit codes in the same order, so a block is a scale and a 16-byte run of codes.
constexpr int Q2_GU_ROWS = fused::kMoeGuRows, Q2_ROW_GU = fused::kMoeEmbd / 4, Q2_ROW_D = fused::kMoeFF / 4, Q2_SC_GU = fused::kMoeEmbd / 64, Q2_SC_D = fused::kMoeFF / 64;
static_assert(fused::kMoeEmbd % 64 == 0 && fused::kMoeFF % 64 == 0, "the Strata Q2 blob holds whole 64-weight blocks");




// swiglu_kernel on the MMQ gate/up output with each expert's gate and up scales applied as it is read: the products
// scale_gu_rows stored, without the pass that stored them





unsigned blocks(int64_t n) { return (unsigned) ((n + 255) / 256); }

}  // namespace

// The block geometry comes from Strata's type table (src/quant/types.cpp): the GGUF format's ids with ggml's sizes, the trellis types
// 144-149 included (128 weights; 34 / 26 / 30 / 42 / 50 / 58 bytes); tests/quant/type_geometry_oracle.cpp checks it against ggml's
// own table.  An id the table does not know has no size here (0): no prompt path reads such a matrix.
size_t matrix_bytes(int t, int64_t rows, int64_t cols) {
    const ::strata::quant::TypeInfo* ti = ::strata::quant::type_info(t);
    if (ti == nullptr) return 0;
    return (size_t) rows * (size_t) (cols / ti->blck) * ti->bytes;
}

size_t q8_bytes(int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) pad512(cols) * kQ8_1MmqBytes / (4 * kQK8_1) + 128 * kQ8_1MmqBytes;
}

void gather_native(const void* gate, const void* up, size_t gu_half_bytes, const void* down, size_t d_bytes,
                   void* gu_dst, void* d_dst, void* stream, const void* tail, void* tail_dst, size_t zero_bytes) {
    const strata::rt::Stream s = (strata::rt::Stream) stream;
    const bool a16 = ((uintptr_t) gate | (uintptr_t) up | (uintptr_t) down | (uintptr_t) gu_dst | (uintptr_t) d_dst |
                      (uintptr_t) tail | (uintptr_t) tail_dst | gu_half_bytes | d_bytes | zero_bytes) % 16 == 0;
    if (a16) {
        const int64_t na = (int64_t) gu_half_bytes / 16, nc = (int64_t) d_bytes / 16, nz = (int64_t) zero_bytes / 16;
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("copy16_kernel"), ::strata::rt::to_dim3((blocks(2 * na + nc + 2 * nz + 1))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), (const uint4*) gate, na, (const uint4*) up, na, (uint4*) gu_dst, (const uint4*) down, nc, (uint4*) d_dst,
            (const uint4*) tail, (uint4*) tail_dst, nz);
    } else {
        if (tail) strata::rt::memcpy_async(tail_dst, tail, 16, strata::rt::CopyDeviceToDevice, s);
        if (zero_bytes) {
            strata::rt::memset_async((uint8_t*) gu_dst + 2 * gu_half_bytes, 0, zero_bytes, s);
            strata::rt::memset_async((uint8_t*) d_dst + d_bytes, 0, zero_bytes, s);
        }
        const int64_t na = (int64_t) gu_half_bytes, nc = (int64_t) d_bytes;
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("copy1_kernel"), ::strata::rt::to_dim3((blocks(2 * na + nc))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), (const uint8_t*) gate, na, (const uint8_t*) up, na,
                                                         (uint8_t*) gu_dst, (const uint8_t*) down, nc, (uint8_t*) d_dst);
    }
    ck(strata::rt::last_error(), "gather_native");
}

bool gather_native_group(const GatherGroup& g, size_t up_off, size_t gu_half_bytes, size_t down_off, size_t d_bytes,
                         void* gu_dst, size_t gu_stride, void* d_dst, size_t d_stride, void* stream, size_t tail_off,
                         void* tail_dst, size_t zero_bytes) {
    if (g.first < 0 || g.n <= g.first || g.n > kGatherGroupMax) return false;
    if (tail_off == 0) tail_dst = nullptr;
    uintptr_t a = (uintptr_t) gu_dst | (uintptr_t) d_dst | up_off | gu_half_bytes | down_off | d_bytes | gu_stride | d_stride |
                  tail_off | (uintptr_t) tail_dst | zero_bytes;
    for (int q = g.first; q < g.n; ++q) a |= (uintptr_t) g.blob[q];
    if (a % 16 != 0) return false;
    GroupArgs ga{};
    for (int q = g.first; q < g.n; ++q) ga.blob[q] = g.blob[q];
    ga.up_off = (int64_t) up_off / 16;
    ga.down_off = (int64_t) down_off / 16;
    ga.gu_stride = (int64_t) gu_stride / 16;
    ga.d_stride = (int64_t) d_stride / 16;
    ga.tail_off = (int64_t) tail_off / 16;
    const int64_t na = (int64_t) gu_half_bytes / 16, nc = (int64_t) d_bytes / 16, nz = (int64_t) zero_bytes / 16;
    const int64_t work = 2 * na + nc + 2 * nz + (tail_dst != nullptr ? 1 : 0);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("copy16_group_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(blocks(work), (unsigned) (g.n - g.first)))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), ga, g.first, g.n, na, nc, nz, (uint4*) gu_dst, (uint4*) d_dst, (uint4*) tail_dst);
    ck(strata::rt::last_error(), "gather_native_group");
    return true;
}

void gather_strata_q2(const uint8_t* blob, void* gu_dst, void* d_dst, void* stream) {
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("strata_q2_kernel"), ::strata::rt::to_dim3((blocks((int64_t) Q2_GU_ROWS * Q2_SC_GU + (int64_t) fused::kMoeEmbd * Q2_SC_D))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), blob, (uint16_t*) gu_dst,
                                                                                         (uint16_t*) d_dst);
    ck(strata::rt::last_error(), "gather_strata_q2");
}

void swiglu_scaled(const float* gu, float* h, int64_t rows, int64_t n_ff, const int32_t* bounds, int n,
                   const float* tails, int64_t row0, void* stream) {
    if (rows <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("swiglu_scaled_kernel"), ::strata::rt::to_dim3((blocks(rows * n_ff))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), gu, h, rows, n_ff, bounds, n, tails, row0);
    ck(strata::rt::last_error(), "swiglu_scaled");
}
void down_row_scales(float* sd, const int32_t* bounds, int n, const float* tails, int64_t nrows, void* stream) {
    if (nrows <= 0 || n <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("down_row_scales_kernel"), ::strata::rt::to_dim3((blocks(nrows))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), sd, bounds, n, tails, nrows);
    ck(strata::rt::last_error(), "down_row_scales");
}

void swiglu(const float* gu, float* h, int64_t rows, int64_t n_ff, bool interleaved, void* stream) {
    if (rows <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("swiglu_kernel"), ::strata::rt::to_dim3((blocks(rows * n_ff))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), gu, h, rows, n_ff, interleaved);
    ck(strata::rt::last_error(), "swiglu");
}

void iota(int32_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_iota_kernel_v0), ::strata::rt::to_dim3((blocks(n))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), dst, n);
    ck(strata::rt::last_error(), "iota");
}

}  // namespace strata::prefill::mmq
