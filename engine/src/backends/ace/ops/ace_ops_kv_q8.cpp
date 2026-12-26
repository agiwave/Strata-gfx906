// src/kernels/cuda/kv_q8.cu - see include/strata/kernels/kv_q8.hpp.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "kv_q8: %s: %s\n", what, strata::rt::error_string(e));
        std::exit(1);
    }
}

void validate(const QsaShapes& s, const char* what) {
    if (s.head_dim % KV_Q8_GROUP != 0 || s.n_head_kv <= 0 || s.page_size <= 0) {
        std::fprintf(stderr, "kv_q8: %s: head_dim %lld must be a multiple of %d\n", what, (long long) s.head_dim,
                     KV_Q8_GROUP);
        std::exit(1);
    }
}

// One block = one 64-value group of one KV head of K (blockIdx.z = 0) or V (1); 64 threads, one value each.
// MULTI (S26 STRATA_LFUSE): blockIdx.z = 2 * token + (K / V); token j reads step + j * step_stride and its rows at
// kcur / vcur + j * cur_stride - every token's code is the single launch's
// Keep the existing HIP kernel unchanged (including STRATA_KV_FP8); grouped appends are CUDA-only.




// One thread = 4 consecutive values of one cell and head (as the FP16 gather does with uint2).  This is the gather
// the ready-made engine runs; the experimental build's 8-wide kernel is below it.



}  // namespace

void kv_append_q8_step(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                       const int32_t* step, const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                       const KvHostPools* host) {
    validate(s, "kv_append_q8");
    const strata::rt::Dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), 2);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kv_append_q8_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((KV_Q8_GROUP)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{} STRATA_KVF8_ARG3);
    check("kv_append_q8 launch");
}

void kv_append_q8_groups(const KvAppendQ8Groups& groups, const int32_t* step, int step_stride,
                         const float* kcur, const float* vcur, int cur_stride, int n_tok,
                         const QsaShapes& s, void* stream) {
    validate(s, "kv_append_q8 (groups)");
    if (n_tok < 1 || groups.ng < 1 || groups.ng > kKvAppendMaxGroups) return;
    const strata::rt::Dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), (unsigned) (2 * n_tok));
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("kv_append_q8_group_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((KV_Q8_GROUP)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), groups, step, step_stride, kcur, vcur, cur_stride, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size STRATA_KVF8_ARG);
    check("kv_append_q8 (groups) launch");
}

void kv_append_q8_steps(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* page_table,
                        const int32_t* step, int step_stride, const float* kcur, const float* vcur, int cur_stride,
                        int n_tok, const QsaShapes& s, void* stream, const KvHostPools* host) {
    validate(s, "kv_append_q8 (steps)");
    if (n_tok < 1) return;
    const strata::rt::Dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), (unsigned) (2 * n_tok));
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_kv_append_q8_kernel_v0<true>), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((KV_Q8_GROUP)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), k_q, v_q, k_scale, v_scale, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim,
        (int) s.page_size, host ? *host : KvHostPools{}, step_stride, cur_stride STRATA_KVF8_ARG);
    check("kv_append_q8 (steps) launch");
}

void kv_gather_q8_step(const int8_t* k_q, const int8_t* v_q, const uint16_t* k_scale, const uint16_t* v_scale,
                       const int32_t* page_table, const int32_t* ids, const int32_t* step, int64_t max_ids,
                       const QsaShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    validate(s, "kv_gather_q8");
    if (max_ids <= 0) return;
    const long long total = max_ids * s.n_head_kv * (s.head_dim / 4);
    const unsigned blocks = (unsigned) ((total + 255) / 256);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_kv_gather_q8_kernel_v0), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), k_q, v_q, k_scale, v_scale, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        k_scratch, v_scratch STRATA_KVF8_ARG);
    check("kv_gather_q8 launch");
}


void kv_append_q8_indirect(const QsaAttnPools* pools_d, const int32_t* steps, int step_stride,
                           const float* kcur, const float* vcur, int cur_stride, int n_tokens,
                           const QsaShapes& s, void* stream) {
    (void) pools_d; (void) steps; (void) step_stride; (void) kcur; (void) vcur;
    (void) cur_stride; (void) n_tokens; (void) s; (void) stream;
}

}  // namespace strata::kernels
