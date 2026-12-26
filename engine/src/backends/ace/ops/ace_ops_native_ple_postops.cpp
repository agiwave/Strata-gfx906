// Arithmetic adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// src/models/qwen4exp.cpp and ggml-cuda/{reduce_rows.cuh,sumrows.cu,unary.cu}.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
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
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/tree_verify_kernels.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/window_limits.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {
constexpr int N = strata::core::kCompiledGeometry.n_embd, H = strata::core::kCompiledGeometry.hc, D = N * H, HISTORY = 9;
static_assert(N == strata::core::kCompiledGeometry.n_embd && H == strata::core::kCompiledGeometry.hc, "native_ple_postops is compiled for core/geometry.hpp");




// ---- the batch: T tokens, the same arithmetic per element as the kernels above
// weighted_rms_norm (native_gr_norm.cu) with the gamma row repeating every H rows (one token's H groups)


// rms_rep_kernel with the column count as a RUN-TIME divisor, as weighted_rms_norm<1024> (native_gr_rms_norm_weighted,
// the per-token path) divides: under --use_fast_math a division by the constant N may become a multiplication by its
// rounded reciprocal, which is not bitwise the run-time division.


// the dilated conv (taps 9, 6, 3 tokens back and this one) and the residual; a tap before the chunk reads the history

// the history after the chunk: the last nine normalized rows (older ones from the history when T < 9)


// history_batch_kernel that also writes the history after each of the T tokens (`snap`, T x 9 x 10240): pure copies,
// the values T history advances (ple_history_advance) leave


constexpr int kPleTreeMaxT = 32;







struct PleSlotHistories { float* p[kWindowMaxT]; int group[kWindowMaxT]; };

#define STRATA_PLE_GRID_CONSTANT const

// One thread owns one channel of a slot. Proposals of the same slot advance its history in row order;
// different slots and channels are independent. This also avoids a device-side pointer-array upload.


struct Span { const void* p; size_t bytes; size_t alignment; };
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<uintptr_t>(a.p), y = reinterpret_cast<uintptr_t>(b.p);
    return x < y + b.bytes && y < x + a.bytes;
}
void validate(Span span) {
    const auto p = reinterpret_cast<uintptr_t>(span.p);
    if (!p || p % span.alignment || p > std::numeric_limits<uintptr_t>::max() - span.bytes)
        throw std::invalid_argument("native PLE postops require nonnull aligned bounded spans");
}
void launch_check() {
    const auto error = strata::rt::last_error();
    if (error != strata::rt::Ok) throw std::runtime_error(std::string("native PLE postops launch: ") + strata::rt::error_string(error));
}
} // namespace

void native_ple_postops(const float* projected_key, const float* hidden,
                        const float* value, const float* history,
                        const PleWeights& w, const NativePlePostopsBuffers& b, void* stream) {
    if (!stream) throw std::invalid_argument("native PLE postops require an explicit stream");
    const Span inputs[] = {{projected_key,D*4,4}, {hidden,D*4,4}, {value,N*4,4},
        {history,HISTORY*D*4,4}, {w.norm_key,D*4,4}, {w.norm_query,D*4,4},
        {w.norm_conv,D*4,4}, {w.conv1d_f16,4*D*2,2}};
    const Span outputs[] = {{b.key,D*4,4}, {b.query,D*4,4}, {b.gate,H*4,4},
        {b.gated,D*4,4}, {b.normalized,D*4,4}, {b.conv,D*4,4}, {b.result,D*4,4}};
    for (const auto& span : inputs) validate(span);
    for (const auto& span : outputs) validate(span);
    for (size_t i = 0; i < 7; ++i) {
        for (size_t j = 0; j < 8; ++j)
            if (!(i == 6 && j == 1 && b.result == hidden) && overlaps(outputs[i], inputs[j]))
                throw std::invalid_argument("native PLE postops output overlaps an input or weight");
        for (size_t j = i + 1; j < 7; ++j)
            if (!(i == 1 && j == 4 && b.query == b.normalized) && overlaps(outputs[i], outputs[j]))
                throw std::invalid_argument("native PLE postops writable spans overlap");
    }
    if (N == 2048 && H == 4 && D == 8192) {
        auto st = static_cast<strata::rt::Stream>(stream);
        ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_ple_postops_fused_kernel_v0),
                                    strata::rt::Dim3(4), strata::rt::Dim3(1024), 0, st,
                                    projected_key, hidden, value, history,
                                    w.norm_key, w.norm_query, w.norm_conv, w.conv1d_f16,
                                    b.key, b.query, b.gate, b.gated, b.normalized, b.conv, b.result,
                                    N, NG_RMS_EPS, 1.0f / std::sqrt(float(N)));
        launch_check();
        return;
    }
    native_gr_rms_norm_weighted(projected_key,w.norm_key,b.key,N,H,NG_RMS_EPS,stream);
    native_gr_rms_norm_weighted(hidden,w.norm_query,b.query,N,H,NG_RMS_EPS,stream);
    auto st = static_cast<strata::rt::Stream>(stream);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gate_kernel_v0), ::strata::rt::to_dim3((H)), ::strata::rt::to_dim3((512)), (size_t)(0), (::strata::rt::Stream)(st), b.key,b.query,b.gate,1.0f / std::sqrt(float(N)));
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_broadcast_kernel_v0), ::strata::rt::to_dim3((D/256)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), value,b.gate,b.gated);
    launch_check();
    native_gr_rms_norm_weighted(b.gated,w.norm_conv,b.normalized,N,H,NG_RMS_EPS,stream);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_conv_residual_kernel_v0), ::strata::rt::to_dim3((D/256)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), history,b.normalized,w.conv1d_f16,hidden,b.gated,b.conv,b.result);
    launch_check();
}

void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream) {
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gated || !gate)
        throw std::invalid_argument("native PLE postops batch: null input or empty batch");
    auto st = static_cast<strata::rt::Stream>(stream);
    const unsigned rows = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_rms_rep_kernel_v0), ::strata::rt::to_dim3((rows)), ::strata::rt::to_dim3((1024)), (size_t)(0), (::strata::rt::Stream)(st), key, w.norm_key, key);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_rms_rep_kernel_v0), ::strata::rt::to_dim3((rows)), ::strata::rt::to_dim3((1024)), (size_t)(0), (::strata::rt::Stream)(st), hidden, w.norm_query, query_norm);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gate_kernel_v0), ::strata::rt::to_dim3((rows)), ::strata::rt::to_dim3((512)), (size_t)(0), (::strata::rt::Stream)(st), key, query_norm, gate, 1.0f / std::sqrt(float(N)));
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_broadcast_batch_kernel_v0), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), value, gate, gated, T);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_rms_rep_kernel_v0), ::strata::rt::to_dim3((rows)), ::strata::rt::to_dim3((1024)), (size_t)(0), (::strata::rt::Stream)(st), gated, w.norm_conv, query_norm);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_conv_residual_batch_kernel_v0), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), history, query_norm, w.conv1d_f16, hidden, gated, T);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_history_batch_kernel_v0), ::strata::rt::to_dim3((D / 256)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), history, query_norm, T);
    launch_check();
}

void native_ple_postops_batch_snap(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                   float* query_norm, float* gated, float* gate, int T, float* snap, void* stream) {
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gated || !gate || !snap)
        throw std::invalid_argument("native PLE postops batch (snapshots): null input or empty batch");
    auto st = static_cast<strata::rt::Stream>(stream);
    const unsigned rows = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("rms_rep_rt_kernel"), ::strata::rt::to_dim3((rows)), ::strata::rt::to_dim3((1024)), (size_t)(0), (::strata::rt::Stream)(st), key, w.norm_key, key, N, NG_RMS_EPS);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("rms_rep_rt_kernel"), ::strata::rt::to_dim3((rows)), ::strata::rt::to_dim3((1024)), (size_t)(0), (::strata::rt::Stream)(st), hidden, w.norm_query, query_norm, N, NG_RMS_EPS);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gate_kernel_v0), ::strata::rt::to_dim3((rows)), ::strata::rt::to_dim3((512)), (size_t)(0), (::strata::rt::Stream)(st), key, query_norm, gate, 1.0f / std::sqrt(float(N)));
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_broadcast_batch_kernel_v0), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), value, gate, gated, T);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("rms_rep_rt_kernel"), ::strata::rt::to_dim3((rows)), ::strata::rt::to_dim3((1024)), (size_t)(0), (::strata::rt::Stream)(st), gated, w.norm_conv, query_norm, N, NG_RMS_EPS);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_conv_residual_batch_kernel_v0), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), history, query_norm, w.conv1d_f16, hidden, gated, T);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("history_batch_snap_kernel"), ::strata::rt::to_dim3((D / 256)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), history, query_norm, T, snap);
    launch_check();
}

void native_ple_postops_tree_snap(float* key, float* hidden, const float* value,
                                  const float* history, const PleWeights& w,
                                  float* query_norm, float* gated, float* gate,
                                  int T, const int32_t* d_parent, float* snap, void* stream) {
    if (!stream || T <= 0 || T > kPleTreeMaxT || !key || !hidden || !value || !history ||
        !query_norm || !gated || !gate || !d_parent || !snap) {
        throw std::invalid_argument("native PLE postops tree (snapshots): invalid arguments");
    }
    auto st = static_cast<strata::rt::Stream>(stream);
    const unsigned rows = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("rms_rep_rt_kernel"), ::strata::rt::to_dim3((rows)), ::strata::rt::to_dim3((1024)), (size_t)(0), (::strata::rt::Stream)(st), key, w.norm_key, key, N, NG_RMS_EPS);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("rms_rep_rt_kernel"), ::strata::rt::to_dim3((rows)), ::strata::rt::to_dim3((1024)), (size_t)(0), (::strata::rt::Stream)(st), hidden, w.norm_query, query_norm, N, NG_RMS_EPS);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gate_kernel_v0), ::strata::rt::to_dim3((rows)), ::strata::rt::to_dim3((512)), (size_t)(0), (::strata::rt::Stream)(st), key, query_norm, gate, 1.0f / std::sqrt(float(N)));
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_broadcast_batch_kernel_v0), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), value, gate, gated, T);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("rms_rep_rt_kernel"), ::strata::rt::to_dim3((rows)), ::strata::rt::to_dim3((1024)), (size_t)(0), (::strata::rt::Stream)(st), gated, w.norm_conv, query_norm, N, NG_RMS_EPS);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("conv_residual_tree_kernel"), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), history, query_norm, w.conv1d_f16, hidden, gated, T, d_parent);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("history_tree_snap_kernel"), ::strata::rt::to_dim3((unsigned((D + 255) / 256))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), history, query_norm, T, d_parent, snap);
    launch_check();
}

void native_ple_postops_slot_batch(float* key, float* hidden, const float* value, float* const* histories,
                                   const PleWeights& w, float* query_norm, float* gated, float* gate, int T,
                                   float* snap, void* stream) {
    if (!stream || T <= 0 || T > kWindowMaxT || !key || !hidden || !value || !histories || !query_norm || !gated || !gate)
        throw std::invalid_argument("native PLE slot batch: null input or invalid batch");
    PleSlotHistories hs{};
    int groups = 0;
    for (int t = 0; t < T; ++t) {
        if (!histories[t]) throw std::invalid_argument("native PLE slot batch: null history");
        int group = 0;
        while (group < groups && hs.p[group] != histories[t]) ++group;
        if (group == groups) hs.p[groups++] = histories[t];
        hs.group[t] = group;
    }
    auto st = static_cast<strata::rt::Stream>(stream);
    const unsigned rows = unsigned(T) * H;
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("rms_rep_rt_kernel"), ::strata::rt::to_dim3((rows)), ::strata::rt::to_dim3((1024)), (size_t)(0), (::strata::rt::Stream)(st), key, w.norm_key, key, N, NG_RMS_EPS);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("rms_rep_rt_kernel"), ::strata::rt::to_dim3((rows)), ::strata::rt::to_dim3((1024)), (size_t)(0), (::strata::rt::Stream)(st), hidden, w.norm_query, query_norm, N, NG_RMS_EPS);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gate_kernel_v0), ::strata::rt::to_dim3((rows)), ::strata::rt::to_dim3((512)), (size_t)(0), (::strata::rt::Stream)(st), key, query_norm, gate, 1.0f / std::sqrt(float(N)));
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_broadcast_batch_kernel_v0), ::strata::rt::to_dim3((blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), value, gate, gated, T);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("rms_rep_rt_kernel"), ::strata::rt::to_dim3((rows)), ::strata::rt::to_dim3((1024)), (size_t)(0), (::strata::rt::Stream)(st), gated, w.norm_conv, query_norm, N, NG_RMS_EPS);
    const unsigned slot_blocks = unsigned((size_t(groups) * D + 255) / 256);
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("postops_slots_kernel"), ::strata::rt::to_dim3((slot_blocks)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(st), hs, query_norm, w.conv1d_f16, hidden, gated, T, groups, snap);
    launch_check();
}
} // namespace strata::kernels
