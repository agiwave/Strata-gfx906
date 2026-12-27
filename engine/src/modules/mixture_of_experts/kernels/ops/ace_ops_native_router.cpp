// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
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
#include "strata/kernels/native_router.hpp"
#include <atomic>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};




// The same contract for other (experts, top-k) shapes - Qwen3.6-35B-A3B's 256 / 8 - one warp per token, n_tok tokens
// (8 per block).  The 512 / 10 path keeps its own kernels above (the Flash-Next bits), this template is only used
// for the other shapes.

// qwen4-opt (alesha-pro/Strata 0d42d69f1a): the 256 / 8 router of the q4_lite shape without the full softmax.  Top-K on the logits (exp is monotonic, the 1 / sum
// over all experts cancels in the renormalisation), then the softmax of the K selected logits only: 8 expf instead of 256.  The same experts as route_topk, the
// weights within fp32 rounding of it.  A separate kernel: route_topk (Qwen3.6, the Coder) keeps its bits.
// order-preserving float -> uint key: the comparison `route_key(a) > route_key(b)` is exactly `a > b` for finite
// floats and +-INF (and -0.0 == +0.0), so the top-k search is an integer max with one compare instead of a float
// compare + branch.  NaN is mapped to -FLT_MAX before the key, as the float path did.



// gfx906 (wave64): one wavefront per token, 4 experts a lane and 2 wavefronts a token in a 64 x 4 block.  The
// selection math is the 32-lane kernel's (key compare, smallest id wins a tie, same expf / sum); verified
// bitwise equal (ids and fp32 weights, all 256-expert rows, with NaN, -0.0, ties) against the 32-lane kernel:
// 5.87 us against 8.32 us per 8192-row launch and 2.5x the wavefronts busy on a 1-token decode.

bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}
void native_router_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_router_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream) {
    if (!stream || !valid(logits, 512 * 4) || !valid(ids, 10 * 4) || !valid(weights, 10 * 4)
        || overlap(logits, 512 * 4, ids, 10 * 4) || overlap(logits, 512 * 4, weights, 10 * 4)
        || overlap(ids, 10 * 4, weights, 10 * 4))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("route"), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((strata::rt::Dim3(32, 8))), (size_t)(0), (::strata::rt::Stream)(static_cast<strata::rt::Stream>(stream)), logits, ids, weights);
    const auto error = strata::rt::last_error();
    if (error != strata::rt::Ok) throw std::runtime_error(strata::rt::error_string(error));
}
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 512 * 4) || !valid(ids, (size_t) n_tok * 10 * 4) ||
        !valid(weights, (size_t) n_tok * 10 * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,512]/[n,10] buffers");
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("route_multi"), ::strata::rt::to_dim3(((unsigned) ((n_tok + 7) / 8))), ::strata::rt::to_dim3((strata::rt::Dim3(32, 8))), (size_t)(0), (::strata::rt::Stream)(static_cast<strata::rt::Stream>(stream)), logits, ids, weights, n_tok);
    const auto error = strata::rt::last_error();
    if (error != strata::rt::Ok) throw std::runtime_error(strata::rt::error_string(error));
}
bool native_router_topk_supported(int n_expert, int k) { return (n_expert == 512 && k == 10) || (n_expert == 256 && k == 8); }
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream) {
    if (n_expert == 512 && k == 10) {   // Flash-Next: the pinned kernels above, unchanged
        if (n_tok == 1) native_router_top10(logits, ids, weights, stream);
        else native_router_top10_multi(logits, ids, weights, n_tok, stream);
        return;
    }
    if (!stream || n_tok < 1 || !native_router_topk_supported(n_expert, k) ||
        !valid(logits, (size_t) n_tok * n_expert * 4) || !valid(ids, (size_t) n_tok * k * 4) ||
        !valid(weights, (size_t) n_tok * k * 4))
        throw std::invalid_argument("native_router_topk: a stream, a supported (experts, k) and aligned buffers");
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("route_topk"), ::strata::rt::to_dim3(((unsigned) ((n_tok + 7) / 8))), ::strata::rt::to_dim3((strata::rt::Dim3(32, 8))), (size_t)(0), (::strata::rt::Stream)(static_cast<strata::rt::Stream>(stream)), logits, ids, weights, n_tok);
    const auto error = strata::rt::last_error();
    if (error != strata::rt::Ok) throw std::runtime_error(strata::rt::error_string(error));
}
void native_router_topk_logits(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 256 * 4) || !valid(ids, (size_t) n_tok * 8 * 4) ||
        !valid(weights, (size_t) n_tok * 8 * 4))
        throw std::invalid_argument("native_router_topk_logits: a stream and aligned [n,256] / [n,8] buffers");
    int cur = 0;
    ::strata::rt::DeviceProps props{};
    ::strata::rt::get_device(&cur);
    ::strata::rt::get_device_properties(&props, cur);
    const unsigned lanes = props.warp_size >= 64 ? 64u : 32u;
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_route_topk_logits_w64_v0<256, 8>), ::strata::rt::to_dim3(((unsigned) ((n_tok + 3) / 4))), ::strata::rt::to_dim3((strata::rt::Dim3(lanes, n_tok < 4 ? n_tok : 4))), (size_t)(0), (::strata::rt::Stream)(static_cast<strata::rt::Stream>(stream)), logits, ids, weights, n_tok);
    const auto error = strata::rt::last_error();
    if (error != strata::rt::Ok) throw std::runtime_error(strata::rt::error_string(error));
}

// STRATA_ROUTE_RESIDENT (EXPERIMENTAL, opt-in, changes the output): residency-biased routing for 512 x 10.
// After the top-10: for the ranks lo..hi a non-resident expert is replaced by the best resident expert not already
// picked when its logit is within `margin` of the replaced one; the weights are then the softmax of the selected
// logits (the router's renormalisation).  Tokens without a swap keep the router's exact bits.
// stats (device, 4 x uint64): [0] tail entries seen, [1] swaps, [2] non-resident entries before, [3] after.
//
// One warp per token.  This used to be one THREAD per token scanning all 512 experts (4 ranks x 512 x 12 scalar
// ops on up to 6 threads): 45 us per layer, 2.2 ms of a 19.4 ms window, which is exactly what the option saved in
// PCIe experts (~2.4 ms) - the swap cost as much as the misses it removed.  The ranks are still visited in order
// (a swap changes the set already picked), but the scan is coalesced (lane j reads f = j, j + 32, ...) and reduced
// within the warp.  The bits are unchanged: a strictly greater logit wins, the smallest expert index breaks ties,
// and the softmax is the same expression.

void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream) {
    if (!stream || n_tok < 1 || !res_layer) throw std::invalid_argument("native_route_resident: bad arguments");
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("route_resident_k"), ::strata::rt::to_dim3(((unsigned) n_tok)), ::strata::rt::to_dim3((32)), (size_t)(0), (::strata::rt::Stream)(static_cast<strata::rt::Stream>(stream)), logits, ids, weights, res_layer, n_tok, margin, rank_lo, rank_hi, stats);
    const auto error = strata::rt::last_error();
    if (error != strata::rt::Ok) throw std::runtime_error(strata::rt::error_string(error));
}
}
