// Arithmetic adapted from the MIT-licensed pinned ggml CUDA
// moe-weighted-reduction.cu at 3cf03257f219afbe7334045ff7c6a06ac68c627d.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/core/wide_lfuse_16.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/core/geometry.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace strata::kernels {
namespace {
constexpr int KU = strata::core::kCompiledGeometry.n_expert_used;   // 10 for Flash-Next: the combine kernels below are written for exactly this many ranks (<= 16: the hit mask is an int)
static_assert(KU >= 1 && KU <= 16, "native_moe: top-k must be 1..16");
std::atomic<bool> enabled{false};
// GATED (S26 STRATA_LFUSE): `shared` is the shared expert's unscaled output and sg its raw gate logit per token;
// the row is scaled here as shared_expert_multi did (native_scalar_sigmoid_multi_kernel's expression, then one
// rounded multiply = scale_rows_kernel's `out *= g`), then added as before



bool valid_span(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % alignof(float) == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
bool vec4_combine_supported(const float* parts, const float* shared, const float* output, int64_t n_embd, int64_t k) {
    return k == KU && n_embd > 0 && (n_embd & 3) == 0 &&
           (((uintptr_t) parts | (uintptr_t) shared | (uintptr_t) output) & 15u) == 0;
}
template<bool ZADD, bool GATED>
bool launch_selected(bool vector, const float* parts, const float* weights, const float* shared, float* output,
                    int64_t n_embd, int64_t k, int n_tok, strata::rt::Stream s, const float* sg) {
    if (vector) {
        const int64_t n4 = n_embd >> 2;
        ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_combine_k_vec4_v0<ZADD, GATED>), strata::rt::Dim3(unsigned((n4 + 127) / 128), (unsigned) n_tok), strata::rt::Dim3(128), 0, s,
                   reinterpret_cast<const float4*>(parts), weights, reinterpret_cast<const float4*>(shared),
                   reinterpret_cast<float4*>(output), n4, sg);
        return true;
    } else {
        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("combine"), strata::rt::Dim3(unsigned((n_embd + 255) / 256), (unsigned) n_tok), strata::rt::Dim3(256), 0, s,
                   parts, weights, shared, output, n_embd, int(k), sg);
    }
    return false;
}
template<bool ZADD, bool GATED>
bool launch_combine(const float* parts, const float* weights, const float* shared, float* output,
                    int64_t n_embd, int64_t k, int n_tok, strata::rt::Stream s, const float* sg = nullptr) {
    // 0.1.75.1 ran the zero-add / gated combines on the scalar kernel; their vec4 forms are #8211 parts (opt-in, strata/core/nv8211.hpp).
    // Opt-in STRATA_WIDE_LFUSE_16=1 at T=9..16 keeps combine_k_vec4<ZADD,true> so non-nv8211 CUDA / HIP never demote 4x to scalar.
    const bool wide_gated_vec4 =
        strata::core::wide_lfuse_16_gated_vec4_allowed(strata::core::wide_lfuse_16_enabled(), GATED, n_tok);
    const bool vector = (vec4_combine_supported(parts, shared, output, n_embd, k) && (!GATED || shared != nullptr) &&
        ((!ZADD && !GATED) || false || wide_gated_vec4));
    return launch_selected<ZADD, GATED>(vector, parts, weights, shared, output, n_embd, k, n_tok, s, sg);
}
}
void native_moe_combine_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_moe_combine_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_moe_combine(const float* parts, const float* weights, const float* shared,
                        float* output, int64_t n_embd, int64_t k, void* stream) {
    if (!stream || n_embd <= 0 || n_embd > std::numeric_limits<int>::max() || k < 1 || k > 15)
        throw std::invalid_argument("native MoE combine requires a stream, positive width and 1..15 experts");
    const size_t row_bytes = size_t(n_embd) * sizeof(float);
    const size_t part_bytes = row_bytes * size_t(k), weight_bytes = size_t(k) * sizeof(float);
    if (!valid_span(parts, part_bytes) || !valid_span(weights, weight_bytes) || !valid_span(output, row_bytes)
            || (shared && !valid_span(shared, row_bytes))
            || overlap(output, row_bytes, parts, part_bytes)
            || overlap(output, row_bytes, weights, weight_bytes)
            || (shared && overlap(output, row_bytes, shared, row_bytes)))
        throw std::invalid_argument("native MoE combine requires aligned spans and disjoint output");
    if (shared != nullptr) {
        launch_combine<false, false>(parts, weights, shared, output, n_embd, k, 1, static_cast<strata::rt::Stream>(stream));
    } else {
        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("combine"), strata::rt::Dim3(unsigned((n_embd + 255) / 256)), strata::rt::Dim3(256), 0,
                   static_cast<strata::rt::Stream>(stream), parts, weights, shared, output, n_embd, int(k), nullptr);
    }
    const auto error = strata::rt::last_error();
    if (error != strata::rt::Ok) throw std::runtime_error(strata::rt::error_string(error));
}
bool native_moe_combine_hits_supported(const float* parts, const float* shared, const float* output, int64_t n_embd, int64_t k, int n_tok) {
    return shared != nullptr && n_tok >= 1 && n_tok <= kVerifyMaxT &&
           vec4_combine_supported(parts, shared, output, n_embd, k);
}
void native_moe_combine_multi_hits_added(const float* parts, const float* hits, const int32_t* dst, const int32_t* count,
                                         const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k,
                                         int n_tok, void* stream) {
    if (!stream || !native_moe_combine_hits_supported(parts, shared, output, n_embd, k, n_tok) || ((uintptr_t) hits & 15u) != 0)
        throw std::invalid_argument("native MoE combine (hits added) requires k = 10, aligned spans, 1..8 tokens (16 in a wide build)");
    const int64_t n4 = n_embd >> 2;
    ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("combine_k10_vec4_hits"), strata::rt::Dim3(unsigned((n4 + 127) / 128), (unsigned) n_tok), strata::rt::Dim3(128), 0,
               static_cast<strata::rt::Stream>(stream), reinterpret_cast<const float4*>(parts),
               reinterpret_cast<const float4*>(hits), dst, count, weights, reinterpret_cast<const float4*>(shared),
               reinterpret_cast<float4*>(output), n4);
    const auto error = strata::rt::last_error();
    if (error != strata::rt::Ok) throw std::runtime_error(strata::rt::error_string(error));
}
void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                              int64_t n_embd, int64_t k, int n_tok, void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1)
        throw std::invalid_argument("native MoE combine (multi) requires a stream, width, 1..15 experts, tokens");
    if (shared != nullptr) {
        launch_combine<false, false>(parts, weights, shared, output, n_embd, k, n_tok, static_cast<strata::rt::Stream>(stream));
    } else {
        ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("combine"), strata::rt::Dim3(unsigned((n_embd + 255) / 256), (unsigned) n_tok), strata::rt::Dim3(256), 0,
                   static_cast<strata::rt::Stream>(stream), parts, weights, shared, output, n_embd, int(k), nullptr);
    }
    const auto error = strata::rt::last_error();
    if (error != strata::rt::Ok) throw std::runtime_error(strata::rt::error_string(error));
}
void native_moe_combine_multi_hits_gated(const float* hits, const float* weights, const float* shared,
                                         const float* shared_gate, float* output, int64_t n_embd, int64_t k, int n_tok,
                                         void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1 || !shared || !shared_gate)
        throw std::invalid_argument("native MoE combine (hits, gated) requires a stream, width, 1..15 experts, tokens");
    launch_combine<true, true>(hits, weights, shared, output, n_embd, k, n_tok, static_cast<strata::rt::Stream>(stream), shared_gate);
    const auto error = strata::rt::last_error();
    if (error != strata::rt::Ok) throw std::runtime_error(strata::rt::error_string(error));
}
void native_moe_combine_multi_hits(const float* hits, const float* weights, const float* shared, float* output,
                                   int64_t n_embd, int64_t k, int n_tok, void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1)
        throw std::invalid_argument("native MoE combine (hits) requires a stream, width, 1..15 experts, tokens");
    launch_combine<true, false>(hits, weights, shared, output, n_embd, k, n_tok, static_cast<strata::rt::Stream>(stream));
    const auto error = strata::rt::last_error();
    if (error != strata::rt::Ok) throw std::runtime_error(strata::rt::error_string(error));
}
}

