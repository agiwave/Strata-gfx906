// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// src/models/qwen4exp.cpp; ggml/src/ggml-cuda/{set-rows.cu,norm.cu,rope.cu}.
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
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/e12_decode_contract.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/qsa_batch_check.hpp"
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
constexpr int D = 128, R = 4, ROT = 64, THREADS = 256;
static_assert(D == strata::core::kCompiledGeometry.idx_key_dim && R == strata::core::kCompiledGeometry.idx_block && ROT == strata::core::kCompiledGeometry.n_rot,
              "native_qsa_indexer is compiled for core/geometry.hpp");


// TAB (#280, STRATA_ROPE_TABLE=1): the angles from the session's float64 table.  The host launches <false> whenever
// no table applies - the default - so the default kernel is 0.1.31's code exactly (the table read is not in it;
// with it merely skipped at run time, the compiled default path changed its results).






// engine-latency: the commit's appends of several QSA layers in one launch, one block per layer (blockIdx.x); each block
// first restores its layer's tail from the window's snapshot (the commit's copy_from_mapped), then runs append's body

// ---- C-2: the batched append.  The pooled key of a completed block b (its last cell pos = 4b+3), computed with
// the single append's arithmetic: keys rounded through F16, summed tail[0]+tail[1]+tail[2]+incoming in that order,
// the RMS norm, gamma, the rotation at pos_base + 4b.  `k(j)` is the key of the block's cell j: a row of this batch
// (cell >= p0) or the tail the previous batch left (cell < p0).  Only the batch's last completed block writes the
// spare after it (every earlier one's is overwritten by the next block in order).


// cell 0 of a sequence: the spare (every gather index names cell 0), written to pooled[0] and dead


// the tail after the batch: slot s holds the key of the batch's last cell with cell % 4 == s (s < 3), if any

struct Span { const void* p; std::size_t n; };
void validate(Span s) {
    const auto p = reinterpret_cast<std::uintptr_t>(s.p);
    if (!p || p % 4 || s.n > UINTPTR_MAX - p)
        throw std::invalid_argument("native QSA indexer requires aligned bounded spans");
}
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.p), y = reinterpret_cast<std::uintptr_t>(b.p);
    return x < y + b.n && y < x + a.n;
}




} // namespace

void native_qsa_indexer_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_qsa_indexer_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_qsa_indexer_append_steps(const float* raw, const int32_t* relative_pos_device,
                                     int pos_stride, int n_steps, int32_t pos_base,
                                     const float* gamma, float epsilon, const QsaIndexerBuffers& b,
                                     const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream) {
    if (n_steps <= 0) return;
    if (!stream || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 || pos_base % R ||
        int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer requires fixed geometry, aligned position base, positive capacity/epsilon, valid frequency/scaling and explicit stream");
    const std::size_t pos_span = (n_steps == 1 || pos_stride <= 0) ? 4 : (std::size_t(n_steps - 1) * pos_stride + 1) * 4;
    const std::size_t pooled_rows = (b.page_table != nullptr && b.pooled_pages > 0) ? (std::size_t) b.pooled_pages : std::size_t(max_cells / R + 1);
    const Span spans[] = {{raw,std::size_t(n_steps)*D*4},{relative_pos_device,pos_span},{gamma,D*4},{b.tail,(R-1)*D*4},
        {b.dead,D*4},{b.pooled,pooled_rows*D*4},{b.block_pos,4}};
    for (const auto& span : spans) validate(span);
    if (b.page_table != nullptr) validate({b.page_table, std::size_t((max_cells + R - 1) / R) * 4});
    for (int i = 0; i < 7; ++i) for (int j = i + 1; j < 7; ++j)
        if (overlaps(spans[i], spans[j])) throw std::invalid_argument("native QSA indexer buffers overlap");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);   // none: the identity constants
    const RopeTab rt = rope_table_for(scaling);
    if (rt.cos != nullptr)
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_append_v0<true>), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(static_cast<strata::rt::Stream>(stream)), raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
            b.tail,b.dead,b.pooled,b.block_pos,int(max_cells),theta_scale,k.freq_scale,
            k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mrope_table(),rt);
    else
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_append_v0<false>), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(static_cast<strata::rt::Stream>(stream)), raw,relative_pos_device,pos_stride,n_steps,pos_base,gamma,epsilon,
            b.tail,b.dead,b.pooled,b.block_pos,int(max_cells),theta_scale,k.freq_scale,
            k.corr_low,k.corr_high,k.ext_factor,k.attn_factor,mrope_table(),rt);
    const auto error = strata::rt::last_error();
    if (error != strata::rt::Ok) throw std::runtime_error(strata::rt::error_string(error));
}

void native_qsa_indexer_append_groups(const float* raw, const int32_t* pos, int pos_stride,
                                      const float* gamma, float epsilon, const QsaIndexerAppendGroups& groups,
                                      const QsaShapes& s, const RopeScaling& scaling, void* stream) {
    if (groups.ng < 1) return;
    if (!stream || groups.ng > QsaIndexerAppendGroups::kMax || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        !std::isfinite(epsilon) || epsilon <= 0.0f || rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer (groups): bad geometry, group count or parameters");
    bool any_paged = false;
    for (int i = 0; i < groups.ng; ++i) {
        const auto& g = groups.group[i];
        if (g.first < 0 || g.ntok < 1 || g.max_cells < 1 || g.max_cells > INT32_MAX)
            throw std::invalid_argument("native QSA indexer (groups): bad row range or capacity");
        const int32_t* gpos = g.pos_ptr != nullptr ? g.pos_ptr : (pos != nullptr ? pos + (size_t) g.first * pos_stride : nullptr);
        const int gstride = g.pos_ptr != nullptr ? 1 : pos_stride;
        if (gpos == nullptr || (g.ntok > 1 && gstride <= 0))
            throw std::invalid_argument("native QSA indexer (groups): missing positions");
        const std::size_t prows = (g.buffers.page_table != nullptr && g.buffers.pooled_pages > 0)
            ? (std::size_t) g.buffers.pooled_pages : size_t(g.max_cells / R + 1);
        const Span spans[] = {{raw + (size_t) g.first * D, (size_t) g.ntok * D * 4},
            {gpos, (size_t(g.ntok - 1) * gstride + 1) * 4},
            {gamma, D * 4}, {g.buffers.tail, (R - 1) * D * 4}, {g.buffers.dead, D * 4},
            {g.buffers.pooled, prows * D * 4}, {g.buffers.block_pos, 4}};
        for (const auto& span : spans) validate(span);
        if (g.buffers.page_table != nullptr) {
            validate({g.buffers.page_table, size_t((g.max_cells + R - 1) / R) * 4});
            any_paged = true;
        }
        for (int a = 0; a < 7; ++a) for (int b = a + 1; b < 7; ++b)
            if (overlaps(spans[a], spans[b])) throw std::invalid_argument("native QSA indexer buffers overlap");
        if (g.tail_src != nullptr) {
            const Span ts{g.tail_src, (R - 1) * D * 4};
            validate(ts);
            for (int a = 0; a < 7; ++a)
                if (overlaps(ts, spans[a])) throw std::invalid_argument("native QSA indexer tail_src overlaps buffers");
        }
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const strata::rt::Stream st = static_cast<strata::rt::Stream>(stream);
    (void) any_paged;
    if (rt.cos != nullptr)
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("append_groups"), ::strata::rt::to_dim3(((unsigned) groups.ng)), ::strata::rt::to_dim3(((unsigned) THREADS)), (size_t)(0), (::strata::rt::Stream)(st), raw, pos, pos_stride, gamma, epsilon, groups, theta_scale,
            k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    else
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("append_groups"), ::strata::rt::to_dim3(((unsigned) groups.ng)), ::strata::rt::to_dim3(((unsigned) THREADS)), (size_t)(0), (::strata::rt::Stream)(st), raw, pos, pos_stride, gamma, epsilon, groups, theta_scale,
            k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    const auto error = strata::rt::last_error();
    if (error != strata::rt::Ok) throw std::runtime_error(strata::rt::error_string(error));
}

void native_qsa_indexer_commit_groups(const float* raw, const float* gamma, float epsilon,
                                      const QsaIndexerCommitGroups& groups, const QsaShapes& s,
                                      const RopeScaling& scaling, void* stream) {
    if (groups.ng < 1) return;
    if (!stream || groups.ng > QsaIndexerCommitGroups::kMax || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        !std::isfinite(epsilon) || epsilon <= 0.0f || rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer (commit groups): bad geometry, group count or parameters");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const strata::rt::Stream st = static_cast<strata::rt::Stream>(stream);
    if (rt.cos != nullptr)
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("commit_groups_kernel"), ::strata::rt::to_dim3(((unsigned) groups.ng)), ::strata::rt::to_dim3(((unsigned) THREADS)), (size_t)(0), (::strata::rt::Stream)(st), raw, gamma, epsilon, groups, theta_scale,
            k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    else
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("commit_groups_kernel"), ::strata::rt::to_dim3(((unsigned) groups.ng)), ::strata::rt::to_dim3(((unsigned) THREADS)), (size_t)(0), (::strata::rt::Stream)(st), raw, gamma, epsilon, groups, theta_scale,
            k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    const auto error = strata::rt::last_error();
    if (error != strata::rt::Ok) throw std::runtime_error(strata::rt::error_string(error));
}

void native_qsa_indexer_append_steps_layers(const float* raw0, int64_t raw_stride, const int32_t* relative_pos_device,
                                            int pos_stride, int n_steps, int32_t pos_base, float epsilon,
                                            const QsaIndexerLayers& layers, int n_layers, const QsaShapes& s,
                                            int64_t max_cells, const RopeScaling& scaling, void* stream) {
    if (n_steps <= 0 || n_layers <= 0) return;
    if (!stream || n_layers > QsaIndexerLayers::kMax || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 || pos_base % R ||
        int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument("native QSA indexer (layers): bad geometry, layer count or parameters");
    bool any_paged = false;
    for (int i = 0; i < n_layers; ++i) {   // the per-layer append's span checks, layer by layer
        const std::size_t pos_span = (n_steps == 1 || pos_stride <= 0) ? 4 : (std::size_t(n_steps - 1) * pos_stride + 1) * 4;
        const std::size_t prows = (layers.page_table[i] != nullptr && layers.pooled_pages[i] > 0)
            ? (std::size_t) layers.pooled_pages[i] : std::size_t(max_cells / R + 1);
        const Span spans[] = {{raw0 + (std::size_t) i * (std::size_t) raw_stride, std::size_t(n_steps)*D*4},
            {relative_pos_device,pos_span},{layers.gamma[i],D*4},{layers.tail[i],(R-1)*D*4},{layers.dead[i],D*4},
            {layers.pooled[i],prows*D*4},{layers.block_pos[i],4}};
        for (const auto& span : spans) validate(span);
        if (layers.page_table[i] != nullptr) {
            validate({layers.page_table[i], std::size_t((max_cells + R - 1) / R) * 4});
            any_paged = true;
        }
        for (int a = 0; a < 7; ++a) for (int b = a + 1; b < 7; ++b)
            if (overlaps(spans[a], spans[b])) throw std::invalid_argument("native QSA indexer buffers overlap");
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const strata::rt::Stream st = static_cast<strata::rt::Stream>(stream);
    (void) any_paged;
    if (rt.cos != nullptr)
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_append_layers_v0<true>), ::strata::rt::to_dim3((n_layers)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
            pos_base, epsilon, layers, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
            k.attn_factor, mrope_table(), rt);
    else
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_append_layers_v0<false>), ::strata::rt::to_dim3((n_layers)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), raw0, (long long) raw_stride, relative_pos_device, pos_stride, n_steps,
            pos_base, epsilon, layers, int(max_cells), theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor,
            k.attn_factor, mrope_table(), rt);
    const auto error = strata::rt::last_error();
    if (error != strata::rt::Ok) throw std::runtime_error(strata::rt::error_string(error));
}

void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device, int32_t pos_base,
                               const float* gamma, float epsilon, const QsaIndexerBuffers& b,
                               const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream) {
    native_qsa_indexer_append_steps(raw, relative_pos_device, 0, 1, pos_base, gamma, epsilon, b, s, max_cells, scaling, stream);
}
void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma,
                                     float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     const RopeScaling& scaling, void* stream) {
    if (n <= 0) return;
    {   // #5822: the failed predicate and its values, not one text for seven causes (qsa_batch_check.hpp)
        QsaBatchArgs ca;
        ca.has_stream = stream != nullptr;
        ca.idx_dim = s.idx_dim; ca.idx_block = s.idx_block; ca.n_rot = s.n_rot;
        ca.want_dim = D; ca.want_block = R; ca.want_rot = ROT;
        ca.n = n; ca.p0 = p0; ca.max_cells = max_cells; ca.pos_base = pos_base; ca.epsilon = epsilon;
        ca.rope_problem = rope_scaling_invalid(scaling);
        const std::string why = qsa_batch_problem(ca);
        if (!why.empty()) throw std::invalid_argument(why);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);   // none: the identity constants
    const float fsf = k.freq_scale, cl = k.corr_low, ch = k.corr_high, ef = k.ext_factor, ms = k.attn_factor;
    const strata::rt::Stream st = static_cast<strata::rt::Stream>(stream);
    const int32_t* mtab = mrope_table();
    const RopeTab rt = rope_table_for(scaling);
    if (p0 == 0) {
        if (rt.cos != nullptr)
             ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_append_first_v0<true>), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                      fsf, cl, ch, ef, ms, mtab, rt);
        else
             ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_append_first_v0<false>), ::strata::rt::to_dim3((1)), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), raw, gamma, epsilon, b.dead, b.pooled, theta_scale,
                                                       fsf, cl, ch, ef, ms, mtab, rt);
    }
    // completed blocks: those whose last cell (4b+3) lies in [p0, p0 + n)
    const int64_t first = p0 <= R - 1 ? 0 : (p0 - (R - 1) + R - 1) / R;       // the smallest b with 4b+3 >= p0
    const int64_t hi = p0 + n - 1 >= R - 1 ? (p0 + n - 1 - (R - 1)) / R : -1;   // the largest b with 4b+3 <= p0+n-1
    if (hi >= first && rt.cos != nullptr)
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_append_blocks_v0<true>), ::strata::rt::to_dim3(((unsigned) (hi - first + 1))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), raw, n, p0, pos_base, gamma, epsilon,
            b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt);
    else if (hi >= first)
         ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_append_blocks_v0<false>), ::strata::rt::to_dim3(((unsigned) (hi - first + 1))), ::strata::rt::to_dim3((THREADS)), (size_t)(0), (::strata::rt::Stream)(st), raw, n, p0, pos_base, gamma, epsilon,
            b.tail, b.dead, b.pooled, b.block_pos, first, hi, theta_scale, fsf, cl, ch, ef, ms, mtab, rt);
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_append_tail_v0), ::strata::rt::to_dim3((R - 1)), ::strata::rt::to_dim3((D)), (size_t)(0), (::strata::rt::Stream)(st), raw, n, p0, b.tail);
    const auto error = strata::rt::last_error();
    if (error != strata::rt::Ok) throw std::runtime_error(strata::rt::error_string(error));
}
void native_qsa_tree_intra_block_scores(const float* idx_tail, const float* idx_raw, const float* gamma,
                                        float epsilon, const float* q_idx, const int32_t* step_in,
                                        const int32_t* step_sel, const uint32_t* d_anc_mask, int T,
                                        int64_t max_blocks, const QsaShapes& s, const RopeScaling& scaling,
                                        float* scores, void* stream) {
    if (T <= 0 || T > 32 || max_blocks <= 0) return;
    if (s.idx_dim != D || s.idx_block != R || s.idx_n_head != 4 || s.n_rot != ROT)
        throw std::invalid_argument("native_qsa_tree_intra_block_scores: unsupported QSA shape");
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / ROT);
    const RopeKernelArgs k = scaling.kernel_args(ROT);
    const RopeTab rt = rope_table_for(scaling);
    const strata::rt::Stream st = static_cast<strata::rt::Stream>(stream);
    // Max completed intra-window blocks across depth < T is ceil((3 + T) / 4).
    const unsigned max_intra_b = (unsigned) ((3 + T + 3) / 4);
    const strata::rt::Dim3 grid((unsigned) T, max_intra_b, 1u);
    if (rt.cos != nullptr) {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("tree_intra_block_scores_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(st), idx_tail, idx_raw, gamma, epsilon, q_idx, step_in, step_sel, d_anc_mask, max_blocks,
            theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            mrope_table(), rt, scores);
    } else {
         ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("tree_intra_block_scores_kernel"), ::strata::rt::to_dim3((grid)), ::strata::rt::to_dim3((128)), (size_t)(0), (::strata::rt::Stream)(st), idx_tail, idx_raw, gamma, epsilon, q_idx, step_in, step_sel, d_anc_mask, max_blocks,
            theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            mrope_table(), rt, scores);
    }
    const auto error = strata::rt::last_error();
    if (error != strata::rt::Ok) throw std::runtime_error(strata::rt::error_string(error));
}


namespace {
struct E12ShadowEntry {
    const float* pooled = nullptr;
    E12PooledShadow shadow{};
};
struct E12ShadowRegistry {
    std::mutex mu;
    std::vector<E12ShadowEntry> entries;
};
E12ShadowRegistry& e12_shadow_registry() {
    static E12ShadowRegistry* reg = new E12ShadowRegistry;
    return *reg;
}
} // namespace

void e12_decode_register_pooled(const float* pooled, int8_t* q8, uint32_t* meta, int64_t rows, bool host_fp32) {
    if (pooled == nullptr || q8 == nullptr || meta == nullptr || rows <= 0) return;
    E12ShadowRegistry& reg = e12_shadow_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (auto& e : reg.entries) {
        if (e.pooled == pooled) {
            e.shadow = {q8, meta, rows, host_fp32};
            return;
        }
    }
    reg.entries.push_back({pooled, {q8, meta, rows, host_fp32}});
}

void e12_decode_unregister_pooled(const float* pooled) {
    if (pooled == nullptr) return;
    E12ShadowRegistry& reg = e12_shadow_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (std::size_t i = 0; i < reg.entries.size(); ++i) {
        if (reg.entries[i].pooled == pooled) {
            reg.entries[i] = reg.entries.back();
            reg.entries.pop_back();
            return;
        }
    }
}

bool e12_decode_lookup_pooled(const float* pooled, E12PooledShadow& out) {
    if (pooled == nullptr) return false;
    E12ShadowRegistry& reg = e12_shadow_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (const auto& e : reg.entries) {
        if (e.pooled == pooled) {
            out = e.shadow;
            return out.q8 != nullptr && out.meta != nullptr && out.rows > 0;
        }
    }
    return false;
}

void e12_decode_quantize_pooled_rows(const float* pooled, int8_t* q8, uint32_t* meta,
                                     int64_t row_begin, int64_t row_count, void* stream) {
    (void) pooled; (void) q8; (void) meta; (void) row_begin; (void) row_count; (void) stream;
}

void e12_decode_zero_pooled(float* pooled, int8_t* q8, uint32_t* meta, int64_t rows, void* stream) {
    (void) pooled; (void) q8; (void) meta; (void) rows; (void) stream;
}
} // namespace strata::kernels
