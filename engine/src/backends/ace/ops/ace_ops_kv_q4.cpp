// src/kernels/cuda/kv_q4.cu - see include/strata/kernels/kv_q4.hpp. Q4_0 KV with Walsh-Hadamard rotation
// (from PR #21 by code-martin; KV-streaming integration and the deterministic group maximum added on merge).
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "kv_q4: %s: %s\n", what, strata::rt::error_string(e));
        std::exit(1);
    }
}

// Fast Walsh-Hadamard Transform for N = 256: one warp per row, 8 values per lane in registers.
// Orthonormal (scale 1/sqrt(256) = 1/16), so it is its own inverse.


// One 32-value group in one warp (lane = element), ggml's q4_0: d = (the value of largest |x|) / -8,
// q = clamp(trunc(x / d + 8.5), 0, 15). Returns the scale bits; `byte` is lane t's packed byte for t < 16
// (element t in the low nibble, t + 16 in the high one). Ties in |x| resolve to the larger value in EVERY lane,
// so all lanes agree on d (a plain `a > amax` could leave lanes with opposite signs and one block two scales).




// One block = one 32-value group of one KV head of K (plane 0) or V (plane 1) for token step_idx; 32 threads.


// The prompt path: grid (T, kv_heads, groups), K then V; also into the staging pool (identity layout) when given.


// Gather step[kStepWidth] cells into FP16 scratch (the non-fused attention paths)


void need_256(const QsaShapes& s, const char* what) {
    if (s.head_dim != 256) {
        std::fprintf(stderr, "%s: head_dim must be 256 (the Hadamard transform's size)\n", what);
        std::exit(1);
    }
}

}  // namespace

void fwht256_cuda(const float* src, float* dst, int64_t n_rows, void* stream) {
    if (n_rows <= 0) return;
    const int rows_per_block = 4;
    const int64_t num_blocks = (n_rows + rows_per_block - 1) / rows_per_block;
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("fwht256_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3((unsigned) num_blocks))), ::strata::rt::to_dim3((strata::rt::Dim3(32, rows_per_block))), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), src, dst, n_rows, 1.0f / 16.0f);
    check("fwht256 launch");
}

void kv_append_q4_steps(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                        int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                        void* stream, const KvHostPools* host) {
    if (n_steps <= 0) return;
    need_256(s, "kv_append_q4");
    const int planes = (v_q4 == nullptr || (v_q4 == k_q4 && vcur == kcur)) ? 1 : 2;
    const strata::rt::Dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0), (unsigned) (n_steps * planes));
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kv_append_q4_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), k_q4, v_q4, page_table, step, step_stride, planes, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{});
    check("kv_append_q4 launch");
}

void kv_append_q4_step(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, const int32_t* step,
                       const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host) {
    kv_append_q4_steps(k_q4, v_q4, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}

void kv_append_q4(uint8_t* k_q4, uint8_t* v_q4, const int32_t* page_table, int64_t pos0, int64_t T, const float* K,
                  const float* V, const QsaShapes& s, void* stream, const KvHostPools* host, const KvHostPools* stage) {
    if (T <= 0) return;
    need_256(s, "kv_append_q4");
    const strata::rt::Dim3 grid((unsigned) T, (unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0));
    strata::rt::Stream cs = (strata::rt::Stream) stream;
    const KvHostPools h = host ? *host : KvHostPools{}, st = stage ? *stage : KvHostPools{};
    for (int is_v = 0; is_v < 2; ++is_v)
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kv_append_q4_batch_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)(cs), k_q4, v_q4, page_table, pos0, K, V, (int) s.n_head_kv,
                                                       (int) s.head_dim, (int) s.page_size, is_v, h, st);
    check("kv_append_q4 batch launch");
}

void kv_gather_q4_step(const uint8_t* k_q4, const uint8_t* v_q4, const int32_t* page_table, const int32_t* ids,
                       const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                       uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    const int blocks_per_head = (int) (s.head_dim / QK4_0);
    const int64_t total_blocks = max_ids * s.n_head_kv * blocks_per_head;
    const int rows_per_block = 4;
    const unsigned num_blocks = (unsigned) ((total_blocks + rows_per_block - 1) / rows_per_block);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kv_gather_q4_kernel"), ::strata::rt::to_dim3((strata::rt::Dim3(num_blocks))), ::strata::rt::to_dim3((strata::rt::Dim3(32, rows_per_block))), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), k_q4, v_q4, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch,
        v_scratch);
    check("kv_gather_q4 launch");
}



void kv_append_q4_indirect(const QsaAttnPools* pools_d, const int32_t* steps, int step_stride,
                           const float* kcur, const float* vcur, int cur_stride, int n_tokens,
                           const QsaShapes& s, void* stream) {
    if (n_tokens <= 0 || pools_d == nullptr) return;
    need_256(s, "kv_append_q4_indirect");
    const strata::rt::Dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0), (unsigned) (n_tokens * 2));
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kv_append_q4_indirect_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), pools_d, steps, step_stride, kcur, vcur, cur_stride, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size);
    check("kv_append_q4_indirect launch");
}

}  // namespace strata::kernels
