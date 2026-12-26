// src/modules/sparse_attention/block.cpp
#include "block.hpp"

#include "../gemm/projection.hpp"
#include "strata/core/kv_host_dma.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_flash_attn.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qsa_two_pass.hpp"
#include "strata/platform/runtime.hpp"
#include "strata/prefill/kernels.hpp"

#include <algorithm>
#include <exception>
#include <cstdlib>

namespace strata::sparse_attention {
using namespace strata::gemm;
using strata::compute::BlockStage;
namespace {

constexpr float kEps = 1e-6f;
constexpr int64_t kZv = strata::core::kCompiledGeometry.ssm_value_dim;
constexpr int kHeadDim = (int) strata::core::kCompiledGeometry.head_dim;
constexpr int kNKv = (int) strata::core::kCompiledGeometry.n_head_kv;
constexpr int kNHead = (int) strata::core::kCompiledGeometry.n_head;
constexpr int kQW = kNHead * kHeadDim;
constexpr int kQFull = 2 * kQW;
constexpr int kKvW = kNKv * kHeadDim;
constexpr int kIdxQHeads = (int) strata::core::kCompiledGeometry.idx_q_heads;
constexpr int kIdxK = (int) strata::core::kCompiledGeometry.idx_key_dim;
constexpr int kIdxQW = kIdxQHeads * kIdxK;

const core::WeightRef* need_weight(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}

}  // namespace

bool qsa_fuse_gate() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_QSA_FUSE_GATE");
        return !(e != nullptr && e[0] == '0');
    }();
    return v;
}

bool qsa_fuse_nr() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_QSA_FUSE_NR");
        return !(e != nullptr && e[0] == '0');
    }();
    return v;
}

strata::kernels::QsaAttnPools pools_of(const strata::kernels::KvHostPools& h, const int32_t* table,
                                       memory::KvFormat storage) {
    strata::kernels::QsaAttnPools p;
    p.storage = storage;
    p.k_pool = h.k_pool;
    p.v_pool = h.v_pool;
    p.k_q = h.k_q;
    p.v_q = h.v_q;
    p.k_scale = h.k_scale;
    p.v_scale = h.v_scale;
    p.k_q4 = h.k_q4;
    p.v_q4 = h.v_q4;
    p.page_table = table;
    return p;
}

namespace {
uint64_t qsa_dump_stride(const core::ModelGeometry& g) {
    const uint64_t nvk = (uint64_t) g.n_head_kv * g.head_dim;
    return (uint64_t) 2 * g.n_embd + (uint64_t) 2 * g.hc + (uint64_t) g.n_head * g.head_dim + 5 * nvk + 8;
}
void dump_slot(float* dump, const core::ModelGeometry& g, int64_t layer, const float* src, uint64_t off,
               uint64_t n, void* stream) {
    if (dump == nullptr || src == nullptr || n == 0) return;
    strata::rt::memcpy_async(dump + (size_t) layer * qsa_dump_stride(g) + off, src, n * sizeof(float),
                             strata::rt::CopyDeviceToHost, (strata::rt::Stream) stream);
}
}  // namespace

bool qsa_decode_mixer(const QsaDecodeArgs& args, std::string& err) {
    using core::LayerView;
    using core::WeightRef;
    using core::WeightKind;
    const core::WeightTable& tables = args.tables;
    const core::ModelGeometry& g = args.geometry;
    const int64_t layer = args.layer;
    const int64_t pos = args.pos;
    const int32_t pos_base = args.pos_base;
    const core::QsaState& st = args.state;
    const core::QsaBuffers& b = args.buffers;
    const float* x = args.x;
    float* out = args.out;
    void* stream = args.stream;
    float* dump = args.dump;
    constexpr float RMS_EPS = 1e-6f;
    auto project_bf16 = [&](const float* x_, const uint16_t* x_bf16, const uint16_t* weights, float* y,
                            int64_t n_in, int64_t n_out, bool split, void* s) {
        using namespace strata::kernels;
        if (args.policy.native_bf16_projections) bf16_gemv_fp32_mmvf(x_, weights, y, n_in, n_out, s);
        else if (split) bf16_gemv_split(x_bf16, weights, y, n_in, n_out, 32, s);
        else bf16_gemv(x_bf16, weights, y, n_in, n_out, s);
    };

    using namespace strata::kernels;    const QsaShapes s = qsa_shapes(g);    const LayerView v(tables, layer);    const int64_t n_kv = pos + 1;    /* P7 audit: RoPE reads cos/sin row pos_base + pos, and the table holds max_cells rows. */    if ((int64_t) pos_base + pos >= st.max_cells || pos_base < 0) {        err = "qsa_layer: position " + std::to_string((long long) pos_base + pos) + " is outside the RoPE table (" + std::to_string((long long) st.max_cells) + " rows)";        return false;    }    const int64_t cap = qsa_selection_width(kTopkMaxCells, s);
const auto normalize_rotate = [&](float* data, const WeightRef* norm, int rows, int cols) {
    try {
        if (native_qsa_enabled()) native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, RMS_EPS, stream);
        else rms_norm_weighted(data, (const float*) norm->data, rows, cols, RMS_EPS, stream);
        if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), st.pos_dev, stream);
        else {
            if (st.cos_tab == nullptr || st.sin_tab == nullptr) {
                err = v.name("qsa_norm_rope") + ": RoPE table omitted (STRATA_ROPE_TABLE_SKIP=1) on non-native rope path";
                return false;
            }
            rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st.cos_tab, st.sin_tab, st.pos_dev, stream);
        }
        return true;
    } catch (const std::exception& error) {
        err = v.name("qsa_norm_rope") + ": " + error.what();
        return false;
    }
};
// ---- resolve every tensor by name, and REFUSE rather than reading a null.  `check_layer` has already
// asserted the shapes at load time; a missing name here is a wiring mistake.
struct Req { const char* suf; };    const WeightRef* w_idxk = v.get("indexer.k_proj.weight");    const WeightRef* w_attnq = v.get("attn_q.weight");    const WeightRef* w_attnk = v.get("attn_k.weight");    const WeightRef* w_attnv = v.get("attn_v.weight");    const WeightRef* w_attno = v.get("attn_output.weight");    const WeightRef* w_idxq = v.get("indexer.q_proj.weight");    const WeightRef* w_qn = v.get("attn_q_norm.weight");    const WeightRef* w_kn = v.get("attn_k_norm.weight");    const WeightRef* w_iqn = v.get("indexer.q_norm.weight");    const WeightRef* w_ikn = v.get("indexer.k_norm.weight");    const char* missing = !w_idxk ? "indexer.k_proj.weight" : !w_attnq ? "attn_q.weight"                          : !w_attnk ? "attn_k.weight" : !w_attnv ? "attn_v.weight"                          : !w_attno ? "attn_output.weight" : !w_idxq ? "indexer.q_proj.weight"                          : !w_qn ? "attn_q_norm.weight" : !w_kn ? "attn_k_norm.weight"                          : !w_iqn ? "indexer.q_norm.weight" : !w_ikn ? "indexer.k_norm.weight" : nullptr;    if (missing) { err = v.name(missing) + " is missing"; return false; }    if (pos < 0 || pos >= st.max_cells) {        err = "qsa_layer: pos " + std::to_string(pos) + " is outside the state's 0.." +              std::to_string(st.max_cells - 1);        return false;    }
// THE TWO BF16 PROJECTIONS: the arena holds them re-rounded to 2 B/elem, which is what `bf16_gemv` wants.
// Reading one as f32 would walk 2x its length inside the arena without faulting.
if (w_idxk->kind != WeightKind::Bf16InF32 || w_idxq->kind != WeightKind::Bf16InF32) {        err = v.name("indexer.*_proj.weight") + " must be engine form 1 (bf16); they are " +              std::to_string((int) w_idxk->kind) + " and " + std::to_string((int) w_idxq->kind);        return false;    }
// ---- 1. the three activation formats, once each
bool images_fused = false;
if (!images_fused) {
    if (!w_attnk->native_data || !w_attnv->native_data || !w_attnq->native_data) {
        quantize_q8_K(x, b.x_q8k, g.n_embd, stream);
        quantize_q8_0(x, b.x_q8_0, g.n_embd, stream);
    }
    if (!args.policy.native_bf16_projections) f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);
}
// ---- 2. the step state: ONE H2D carries every per-token count the kernels need.  Nothing below passes a
// per-token scalar as an argument, which is what keeps this layer capturable.
//
// THE SOURCES ARE `st.host_step`/`st.host_pos`, WHICH LIVE AS LONG AS THE STATE DOES.  A stack array or a
// local vector here would be captured as a dangling POINTER and replayed as garbage - see the note in
// `layer.hpp`.  That is a silent failure, not a fault: the copy succeeds, the counts are wrong, and the
// token that comes out is plausible.
{        qsa_step_fill(st.host_step, pos, s);        for (int64_t h = 0; h < g.n_head; ++h) st.host_pos[h] = (int32_t) (pos_base + pos);
        int32_t* m_step = nullptr;
        int32_t* m_pos = nullptr;
        if (args.policy.publish_kernel && strata::rt::host_get_device_pointer((void**) &m_step, st.host_step, 0) == strata::rt::Ok &&
            strata::rt::host_get_device_pointer((void**) &m_pos, st.host_pos, 0) == strata::rt::Ok) {
            strata::kernels::copy_i32_from_mapped(st.step, m_step, strata::kernels::kStepCount, stream);
            strata::kernels::copy_i32_from_mapped(st.pos_dev, m_pos, g.n_head, stream);
        } else
        if (strata::rt::memcpy_async(st.step, st.host_step, qsa_step_bytes(), strata::rt::CopyHostToDevice,                            (strata::rt::Stream) stream) != strata::rt::Ok ||            strata::rt::memcpy_async(st.pos_dev, st.host_pos, (size_t) g.n_head * 4, strata::rt::CopyHostToDevice,                            (strata::rt::Stream) stream) != strata::rt::Ok) {            err = "qsa_layer: the step-state upload failed";            return false;        }    }
// ---- 3. the indexer's RAW key (and, with the V100 switch, its QUERY in the same kernel; was two launches)
bool idx_pair = false;
if (!idx_pair)
    project_bf16(x, b.x_bf16, (const uint16_t*) w_idxk->data, b.idx_raw, g.n_embd, g.idx_key_dim, false, stream);
// ---- 4. K and V, in Q8_K, then norm and rotate K only
SForm f_k, f_v, f_o, f_q;    if (!sform_of(*w_attnk, f_k, v.name("attn_k.weight"), err)) return false;    if (!sform_of(*w_attnv, f_v, v.name("attn_v.weight"), err)) return false;    if (!sform_of(*w_attno, f_o, v.name("attn_output.weight"), err)) return false;    if (!sform_of(*w_attnq, f_q, v.name("attn_q.weight"), err)) return false;    Planes p_k, p_v, p_o, p_q;    if (!plane_ptrs(*w_attnk, v.name("attn_k.weight"), p_k, err)) return false;    if (!plane_ptrs(*w_attnv, v.name("attn_v.weight"), p_v, err)) return false;    if (!plane_ptrs(*w_attno, v.name("attn_output.weight"), p_o, err)) return false;    if (!plane_ptrs(*w_attnq, v.name("attn_q.weight"), p_q, err)) return false;
// k and v, with the activation THIS layer's tensors ask for.  Both are K-quants in every QSA layer of this
// artifact, but the dispatch is here for the same reason it is in `gdn_layer`: the pack decides per tensor,
// and "it happens to be uniform here" is the assumption that was wrong for `attn_q`.
if (!gemv_quantized(*w_attnk, p_k, f_k, b.x_q8_0, b.x_q8k, b.kcur, g.n_embd, g.n_head_kv * g.head_dim,                        v.name("attn_k.weight"), stream, err, x)) return false;
    if (!gemv_quantized(*w_attnv, p_v, f_v, b.x_q8_0, b.x_q8k, b.vcur, g.n_embd, g.n_head_kv * g.head_dim,                        v.name("attn_v.weight"), stream, err, x, w_attnk->native_data && w_attnv->native_data)) return false;    dump_slot(dump, g, layer, b.vcur,                            (uint64_t) 2 * g.n_embd + 2 * g.hc + (uint64_t) g.n_head * g.head_dim,                            (uint64_t) g.n_head_kv * g.head_dim, stream);
    if (!normalize_rotate(b.kcur, w_kn, (int) g.n_head_kv, (int) g.head_dim)) return false;
// ---- 5. into the cache, and the indexer's append (which pools AND rotates on a block completion).
// EVERY ENTRY POINT FROM HERE ON IS THE CAPTURABLE ONE: the per-token counts come from `st.step` and every
// launch is sized from a capacity in `st`/`b`, so this sequence can be captured and replayed.  The
// host-scalar wrappers would be correct here today and silently wrong in a graph.
if (st.kv_hybrid) {
    // K8V4: only V is rotated (kv_q4.hpp's H); the scores pair unrotated q with unrotated INT8 K, and the
    // output - a mix of rotated values - is rotated back after attention. Each append/gather call folds the
    // unused half's lanes onto the used pool (a bit-identical duplicate write), so no kernel variants exist.
    // Streamed (--kv-resident), each half also writes its part of the host copy (kv_hybrid_*_half).
    strata::kernels::fwht256_inplace_cuda(b.vcur, g.n_head_kv, stream);
    const strata::kernels::KvHostPools hk = strata::kernels::kv_hybrid_k_half(st.host),
                                       hv = strata::kernels::kv_hybrid_v_half(st.host);
    const bool mirror = st.host.present();
    kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, st.step, b.kcur, b.kcur, s, stream,
                      mirror ? &hk : nullptr);
    strata::kernels::kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, st.step, b.vcur, b.vcur, s, stream,
                                       mirror ? &hv : nullptr);
} else {
if (st.kv_rot) {   // rotated K and V (kv_q4.hpp): Q4_0, and INT8 with STRATA_KV_ROT=1
    strata::kernels::fwht256_inplace_cuda(b.kcur, g.n_head_kv, stream);
    strata::kernels::fwht256_inplace_cuda(b.vcur, g.n_head_kv, stream);
}
if (st.kv_q4) {
    strata::kernels::kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, st.step, b.kcur, b.vcur, s, stream, &st.host);
} else if (st.kv_int8) kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, st.step, b.kcur, b.vcur, s, stream, &st.host);    else kv_append_step(st.k_pool, st.v_pool, st.page_table, st.step, b.kcur, b.vcur, s, stream, &st.host, st.storage); } /* not K8V4 */    {        const uint64_t nvk = (uint64_t) g.n_head_kv * g.head_dim;        const uint64_t base = (uint64_t) 2 * g.n_embd + 2 * g.hc + (uint64_t) g.n_head * g.head_dim + 2 * nvk + 8;        if (!st.kv_int8 && !st.kv_hybrid) dump_slot(dump, g, layer, (const float*) st.k_pool, base, nvk / 2, stream);        if (!st.kv_int8 && !st.kv_hybrid) dump_slot(dump, g, layer, (const float*) st.v_pool, base + nvk / 2, nvk / 2, stream);        dump_slot(dump, g, layer, b.vcur, base + nvk, nvk, stream);        dump_slot(dump, g, layer, b.kcur, base + 2 * nvk, nvk, stream);    }    {        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos,
                                   st.idx_pooled_shared ? st.page_table : nullptr,
                                   (st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
                                       ? st.shared_kv->arena->total_pages : 0};        if (native_qsa_indexer_enabled()) {
    try {
        native_qsa_indexer_append(b.idx_raw, st.step + kStepPos, pos_base,
            (const float*) w_ikn->data, RMS_EPS, ib, s, st.max_cells, rope_scaling(), stream);
    } catch (const std::exception& error) { err = v.name("native_indexer") + ": " + error.what(); return false; }
} else {
    if (st.cos_tab == nullptr || st.sin_tab == nullptr) {
        err = v.name("indexer_key_append") + ": RoPE table omitted (STRATA_ROPE_TABLE_SKIP=1) on non-native indexer path";
        return false;
    }
    indexer_key_append(b.idx_raw, st.pos_dev, pos_base, (const float*) w_ikn->data, RMS_EPS, ib, s,
                       st.cos_tab, st.sin_tab, stream);
}    }
// ---- 6. the query projection, and the HALF-SPLIT into q and gate.
//
// **`attn_q` IS *NOT* ALWAYS Q2_0.**  It is Q2_0 on TWO of the twelve QSA layers, Q3_K on six and IQ4_XS on
// four, and this line used to call `s2_gemv_q8` unconditionally - so TEN of the twelve layers decoded an
// S4 code plane with a Q8_0 activation.  Both are "a quantized activation", both produce a plausible
// vector, and the difference is 0.6-1.4%.
if (!gemv_quantized(*w_attnq, p_q, f_q, b.x_q8_0, b.x_q8k, b.q_full, g.n_embd, g.n_head * 2 * g.head_dim,                        v.name("attn_q.weight"), stream, err, x, w_attnv->native_data && w_attnq->native_data)) return false;
// `per_head[:, :head_dim]` - the FIRST half of each head's 2*head_dim block, copied out contiguously so
// the norm and the rotation see whole rows.  A 2-D copy is a memcpy node, which captures (`pinned_capture`
// case A) and needs no kernel.
if (strata::rt::memcpy2d_async(b.qcur, (size_t) g.head_dim * 4, b.q_full, (size_t) g.head_dim * 2 * 4,                          (size_t) g.head_dim * 4, (size_t) g.n_head, strata::rt::CopyDeviceToDevice,                          (strata::rt::Stream) stream) != strata::rt::Ok) {        err = "qsa_layer: the q/gate split failed";        return false;    }    if (!normalize_rotate(b.qcur, w_qn, (int) g.n_head, (int) g.head_dim)) return false;
// ---- 7. the indexer's query: with the V100 switch it was projected at step 3 (paired with the raw key);
// the trunk projects it here.  Either way, norm and rotate it now.
if (!idx_pair) project_bf16(x, b.x_bf16, (const uint16_t*) w_idxq->data, b.q_idx, g.n_embd, g.idx_q_heads * g.idx_key_dim,
             false, stream);
if (!normalize_rotate(b.q_idx, w_iqn, (int) g.idx_q_heads, (int) g.idx_key_dim)) return false;
// ---- 8. score, select, gather, attend.  `max_blocks` and `cap` are CAPACITIES from the state, not this
// token's counts: a grid or a shared-memory size that follows the sequence length is baked into a captured
// graph, and the kernels guard for the surplus.    const
int64_t max_blocks = (st.max_cells / s.idx_block) + 2;
    if (args.policy.fast_select || st.idx_pooled_shared) {
        // Plan v0.3 P7: block-level FP32 scores and a radix selection over blocks (qsa_select.hpp).
        if (st.idx_pooled_shared) {
            qsa_block_scores_paged(st.idx_pooled, st.idx_dead, st.page_table, b.q_idx, st.step, 1, max_blocks, s,
                                   b.cell_scores, stream);
        } else {
            qsa_block_scores(st.idx_pooled, st.idx_dead, b.q_idx, st.step, 1, max_blocks, s, b.cell_scores, stream);
        }
        qsa_block_topk(b.cell_scores, st.step, 1, max_blocks, cap, s, b.ids, stream);
    } else {
    qsa_index_step(st.idx_pooled, b.q_idx, nullptr, s, st.step, max_blocks, b.cell_scores, stream);    topk_512_step(b.cell_scores, s, cap, st.step, b.ids, stream);
    }
    // KV streaming: every block the selection names is made resident before anything reads it
    qsa_kv_resolve(st, g, b.ids, st.step, 1, cap, stream);
    if (st.kv_rot) strata::kernels::fwht256_inplace_cuda(b.qcur, g.n_head, stream);   // <Hq, Hk> = <q, k>
    if (args.policy.fast_attn && !args.policy.native_flash_attn_short && dump == nullptr) {
        const strata::kernels::QsaAttnPools pools = qsa_attn_pools(st);
        strata::kernels::qsa_decode_attn_step(b.qcur, pools, b.ids, st.step, cap, s, b.attn_scratch, b.attn, stream);
    } else {
    if (st.kv_hybrid) {
        kv_gather_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, b.ids, st.step, cap, s,
                          b.k_scratch, b.k_scratch, stream);
        strata::kernels::kv_gather_q4_step(st.v_q4, st.v_q4, st.page_table, b.ids, st.step, cap, s,
                                           b.v_scratch, b.v_scratch, stream);
    }
    else if (st.kv_q4) strata::kernels::kv_gather_q4_step(st.k_q4, st.v_q4, st.page_table, b.ids, st.step, cap, s, b.k_scratch, b.v_scratch, stream);
    else if (st.kv_int8) kv_gather_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, b.ids, st.step, cap, s,                                 b.k_scratch, b.v_scratch, stream);
    else kv_gather_step(st.k_pool, st.v_pool, st.page_table, b.ids, st.step, cap, s, b.k_scratch, b.v_scratch,                   stream);
    if (args.policy.native_flash_attn_short) {
    if (st.max_cells < 1 || st.max_cells > 256 || !st.attention_status || !st.host_step) {
        err = v.name("native_flash_attn") + ": short adapter requires context <=256 and persistent status storage";
        return false;
    }
    try {
        native_flash_attn_short_step(b.qcur, b.k_scratch, b.v_scratch, st.step, cap,
            (int) st.max_cells, s, b.attn, st.attention_status, nullptr, stream);
    } catch (const std::exception& error) { err = v.name("native_flash_attn") + ": " + error.what(); return false; }
    if (strata::rt::memcpy_async(st.host_step + kStepCount, st.attention_status, sizeof(int32_t),
                        strata::rt::CopyDeviceToHost, (strata::rt::Stream) stream) != strata::rt::Ok) {
        err = v.name("native_flash_attn") + ": status readback failed"; return false;
    }
} else qsa_attend_step(b.qcur, b.k_scratch, b.v_scratch, st.step, cap, s, b.attn, nullptr, stream);
    }
    if (st.kv_rot || st.kv_hybrid) strata::kernels::fwht256_inplace_cuda(b.attn, g.n_head, stream);   // the output back: H is self-inverse
    dump_slot(dump, g, layer, b.attn, (uint64_t) 2 * g.n_embd + 2 * g.hc,                            (uint64_t) g.n_head * g.head_dim, stream);    {        const uint64_t vs = (uint64_t) 2 * g.n_embd + 2 * g.hc + (uint64_t) g.n_head * g.head_dim +                            (uint64_t) 2 * g.n_head_kv * g.head_dim;        dump_slot(dump, g, layer, (const float*) b.v_scratch, vs,                            (uint64_t) g.n_head_kv * g.head_dim / 2, stream);        dump_slot(dump, g, layer, (const float*) b.ids, vs + (uint64_t) g.n_head_kv * g.head_dim / 2, 4, stream);        dump_slot(dump, g, layer, (const float*) st.step,                            vs + (uint64_t) g.n_head_kv * g.head_dim / 2 + 4, 4, stream);    }
// ---- 9. Gate the attention output before its projection. Native CUDA keeps F32
// sigmoid/multiply arithmetic and uses Q8_1 for the native quantized projection.
// The canonical fallback retains its prior FP64 gate and Q8_K projection.
try {
    if (native_qsa_enabled()) native_qsa_gate_apply(b.attn, b.q_full, b.attn32, (int) g.n_head, (int) g.head_dim, stream);
    else qsa_gate_apply_f32(b.attn, b.q_full, s, b.attn32, stream);
} catch (const std::exception& error) { err = v.name("qsa_gate") + ": " + error.what(); return false; }
    if (!w_attno->native_data) quantize_q8_K(b.attn32, b.attn_q8k, g.n_head * g.head_dim, stream);
    if (w_attno->native_data) {
    if (!gemv_quantized(*w_attno, p_o, f_o, nullptr, b.attn_q8k, out,
        g.n_head * g.head_dim, g.n_embd, v.name("attn_output.weight"), stream, err, b.attn32)) return false;
} else {
    s_gemv_q8k_split(b.attn_q8k, p_o.codes, p_o.scales, p_o.offset, out,
                    g.n_head * g.head_dim, g.n_embd, f_o, stream);
}    return true;}
bool qsa_prefill_mixer(const QsaMixerArgs& args) {
    const core::LayerView& v = args.v;
    const core::QsaState& st = args.st;
    const strata::kernels::QsaShapes& s = args.s;
    const strata::rt::Stream cs = (strata::rt::Stream) args.stream;
    const int64_t n = args.n;
    const int64_t p0 = args.p0;
    const core::WeightRef *wq = need_weight(v, "attn_q.weight", *args.err),
                          *wk = need_weight(v, "attn_k.weight", *args.err),
                          *wv = need_weight(v, "attn_v.weight", *args.err),
                          *wo = need_weight(v, "attn_output.weight", *args.err),
                          *wik = need_weight(v, "indexer.k_proj.weight", *args.err),
                          *wiq = need_weight(v, "indexer.q_proj.weight", *args.err),
                          *wqn = need_weight(v, "attn_q_norm.weight", *args.err),
                          *wkn = need_weight(v, "attn_k_norm.weight", *args.err),
                          *wiqn = need_weight(v, "indexer.q_norm.weight", *args.err),
                          *wikn = need_weight(v, "indexer.k_norm.weight", *args.err);
    if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
    args.timing.mark(BlockStage::Qsa);
    const uint16_t* proj_bf16 = args.proj_x_bf16 ? args.mixed_bf : nullptr;
    if (!native_proj(args.gemm, wk, args.mixed_h, args.Kc, n, v.name("attn_k.weight"), *args.err, 0, 0,
                     proj_bf16)) return false;
    if (!native_proj(args.gemm, wv, args.mixed_h, args.Vc, n, v.name("attn_v.weight"), *args.err, 0, 0,
                     proj_bf16)) return false;
    if (!native_proj(args.gemm, wq, args.mixed_h, args.Qf, n, v.name("attn_q.weight"), *args.err, 0, 0,
                     proj_bf16)) return false;
    if (!bf16_proj(args.gemm, wik, args.mixed_bf, args.idx_raw, n, v.name("indexer.k_proj.weight"), *args.err, 0,
                   args.mixed_bf_lo)) return false;
    if (!bf16_proj(args.gemm, wiq, args.mixed_bf, args.q_idx, n, v.name("indexer.q_proj.weight"), *args.err, 0,
                   args.mixed_bf_lo)) return false;
    if (qsa_fuse_nr()) {
        strata::prefill::rms_rope_rows(args.Kc, kKvW, kHeadDim, args.Kc, kKvW, (const float*) wkn->data, n, kNKv,
                                       kHeadDim, kEps, p0, strata::kernels::rope_scaling(), cs);
    } else {
        strata::prefill::rms_rows(args.Kc, (const float*) wkn->data, n * 2, 256, 256, kEps, cs);
        strata::prefill::rope(args.Kc, n, kNKv, kHeadDim, kKvW, p0, strata::kernels::rope_scaling(), cs);
    }
    const bool staged = st.kv_mode == 1;
    if (staged) {
        args.timing.mark(BlockStage::KvStage);
        strata::kernels::kv_stage_from_host(pools_of(*args.stage, args.ident_table, st.storage), st.host,
                                            core::qsa_kv_format(st), (p0 + s.page_size - 1) / s.page_size, s, cs);
        args.timing.mark(BlockStage::Qsa);
    }
    const bool host_by_dma = core::kv_host_dma_use(args.kv_host_dma, staged, args.stage->present());
    const strata::kernels::KvHostPools* host_w = host_by_dma ? nullptr : &st.host;
    if (st.kv_hybrid) {
        strata::kernels::fwht256_inplace_cuda(args.Vc, n * 2, cs);
        const strata::kernels::KvHostPools hk = strata::kernels::kv_hybrid_k_half(st.host),
                                           hv = strata::kernels::kv_hybrid_v_half(st.host),
                                           sk = strata::kernels::kv_hybrid_k_half(*args.stage),
                                           sv = strata::kernels::kv_hybrid_v_half(*args.stage);
        const bool mirror = st.host.present() && (!args.mirror_exclude_dma || !host_by_dma);
        strata::prefill::kv_append(args.Kc, args.Kc, n, p0, st.page_table, s.page_size, nullptr, nullptr, st.k_q,
                                   st.k_q, st.k_scale, st.k_scale, cs, mirror ? &hk : nullptr,
                                   staged ? &sk : nullptr);
        strata::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, n, args.Vc, args.Vc, s, cs,
                                      mirror ? &hv : nullptr, staged ? &sv : nullptr);
        if (args.unstage_hybrid && host_by_dma)
            strata::kernels::kv_unstage_to_host(pools_of(*args.stage, args.ident_table, st.storage), st.host,
                                                core::qsa_kv_format(st), p0 / s.page_size,
                                                (p0 + n + s.page_size - 1) / s.page_size, s, cs);
    } else {
        if (st.kv_rot) {
            strata::kernels::fwht256_inplace_cuda(args.Kc, n * 2, cs);
            strata::kernels::fwht256_inplace_cuda(args.Vc, n * 2, cs);
        }
        if (st.kv_q4)
            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, n, args.Kc, args.Vc, s, cs, host_w,
                                          staged ? args.stage : nullptr);
        else
            strata::prefill::kv_append(args.Kc, args.Vc, n, p0, st.page_table, s.page_size,
                                       st.kv_int8 ? nullptr : st.k_pool, st.kv_int8 ? nullptr : st.v_pool, st.k_q,
                                       st.v_q, st.k_scale, st.v_scale, cs, host_w, staged ? args.stage : nullptr, 0,
                                       st.storage);
        if (host_by_dma)
            strata::kernels::kv_unstage_to_host(pools_of(*args.stage, args.ident_table, st.storage), st.host,
                                                core::qsa_kv_format(st), p0 / s.page_size,
                                                (p0 + n + s.page_size - 1) / s.page_size, s, cs);
    }
    auto norm_q_idx = [&]() {
        if (qsa_fuse_nr()) {
            strata::prefill::rms_rope_rows(args.q_idx, kIdxQW, kIdxK, args.q_idx, kIdxQW,
                                           (const float*) wiqn->data, n, kIdxQHeads, kIdxK, kEps, p0,
                                           strata::kernels::rope_scaling(), cs);
        } else {
            strata::prefill::rms_rows(args.q_idx, (const float*) wiqn->data, n * kIdxQHeads, kIdxK, kIdxK, kEps, cs);
            strata::prefill::rope(args.q_idx, n, kIdxQHeads, kIdxK, kIdxQW, p0, strata::kernels::rope_scaling(), cs);
        }
    };
    if (qsa_fuse_nr()) {
        strata::prefill::rms_rope_rows(args.Qf, kQFull, 2 * kHeadDim, args.q, kQW, (const float*) wqn->data, n,
                                       kNHead, kHeadDim, kEps, p0, strata::kernels::rope_scaling(), cs);
        if (!args.q_idx_after_rot) norm_q_idx();
    } else {
        strata::prefill::split_q(args.Qf, args.q, n, cs);
        strata::prefill::rms_rows(args.q, (const float*) wqn->data, n * kNHead, kHeadDim, kHeadDim, kEps, cs);
        strata::prefill::rope(args.q, n, kNHead, kHeadDim, kQW, p0, strata::kernels::rope_scaling(), cs);
        if (!args.q_idx_after_rot) norm_q_idx();
    }
    if (st.kv_rot) strata::kernels::fwht256_inplace_cuda(args.q, n * kNHead, cs);
    if (args.q_idx_after_rot) norm_q_idx();
    const strata::kernels::QsaIndexerBuffers ib{
        st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos,
        (args.allow_shared_index && st.idx_pooled_shared) ? st.page_table : nullptr,
        (args.allow_shared_index && st.idx_pooled_shared && st.shared_kv && st.shared_kv->arena)
            ? st.shared_kv->arena->total_pages : 0};
    args.timing.mark(BlockStage::QsaIdx);
    try {
        if (!args.per_token_idx) {
            strata::kernels::native_qsa_indexer_append_batch(args.idx_raw, n, p0, 0, (const float*) wikn->data, kEps,
                                                             ib, s, args.max_cells, strata::kernels::rope_scaling(),
                                                             cs);
        } else {
            for (int64_t t = 0; t < n; ++t) {
                const int32_t* step_t = args.steps_dev + t * strata::kernels::kStepCount;
                strata::kernels::native_qsa_indexer_append(args.idx_raw + t * kIdxK,
                                                           step_t + strata::kernels::kStepPos, 0,
                                                           (const float*) wikn->data, kEps, ib, s, args.max_cells,
                                                           strata::kernels::rope_scaling(), cs);
            }
        }
    } catch (const std::exception& e) {
        *args.err = std::string("prefill indexer: ") + e.what();
        return false;
    }
    args.timing.mark(BlockStage::QsaSel);
    const bool tp_on = (!args.allow_shared_index || !st.idx_pooled_shared) && strata::kernels::qsa_two_pass_on();
    const int64_t tp_min = strata::kernels::qsa_two_pass_min_blocks();
    const uint64_t tp_bytes = (uint64_t) args.max_rows * kZv * sizeof(float);
    const int64_t tp_nbid =
        (int64_t) args.steps_host[(size_t) ((n - 1) * strata::kernels::kStepCount + strata::kernels::kStepNBid)];
    const bool tp_ok = tp_on && tp_nbid + 1 >= tp_min &&
                       strata::kernels::qsa_two_pass_keys(st.idx_pooled, tp_nbid, args.sel_batch, args.max_blocks,
                                                          args.attn, tp_bytes, cs);
    for (int64_t q0 = 0; q0 < n; q0 += args.sel_batch) {
        const int64_t nb = std::min(args.sel_batch, n - q0);
        const int32_t* steps0 = args.steps_dev + q0 * strata::kernels::kStepCount;
        const int64_t active =
            (int64_t) args.steps_host[(size_t) ((q0 + nb - 1) * strata::kernels::kStepCount +
                                                strata::kernels::kStepNBid)] + 1;
        if (args.allow_shared_index && st.idx_pooled_shared) {
            strata::kernels::qsa_block_scores_paged(args.selector_op, st.idx_pooled, st.idx_dead, st.page_table,
                                                    args.q_idx + q0 * kIdxQW, steps0, nb, args.max_blocks, s,
                                                    args.sel_scores, cs, active);
        } else {
            const bool tp_call = tp_ok && !args.old_sel && active >= tp_min &&
                                 strata::kernels::qsa_block_scores_two_pass(
                                     st.idx_pooled, st.idx_dead, args.q_idx + q0 * kIdxQW, steps0, nb,
                                     args.sel_batch, args.max_blocks, s, args.sel_scores, args.attn, tp_bytes, cs,
                                     active, args.selector_op);
            if (!tp_call && (args.old_sel || !strata::kernels::qsa_block_scores_tc(
                                                   st.idx_pooled, st.idx_dead, args.q_idx + q0 * kIdxQW, steps0,
                                                   nb, args.max_blocks, s, args.sel_scores, cs, active))) {
                strata::kernels::qsa_block_scores(args.selector_op, st.idx_pooled, st.idx_dead,
                                                  args.q_idx + q0 * kIdxQW, steps0, nb, args.max_blocks, s,
                                                  args.sel_scores, cs, active);
            }
        }
        strata::kernels::qsa_block_topk(args.selector_op, args.sel_scores, steps0, nb, args.max_blocks, args.cap, s,
                                         args.sel_ids + q0 * args.cap, cs, active);
    }
    const strata::kernels::QsaAttnPools pools =
        staged ? pools_of(*args.stage, args.ident_table, st.storage) : core::qsa_attn_pools(st);
    args.timing.mark(BlockStage::QsaAttn);
    bool qsa_o_bf16 = false;
    const bool gated =
        !args.old_attn && !st.kv_rot && !st.kv_hybrid && qsa_fuse_gate() &&
        strata::kernels::qsa_prompt_attn_batch_gated(args.q, pools, args.sel_ids, args.steps_dev, args.cap, s,
                                                     args.Qf, args.attn_h, args.ld_a > 0 ? args.ld_a : kZv, n, cs,
                                                     args.allow_o_bf16 ? &qsa_o_bf16 : nullptr);
    if (!gated && (args.old_attn || !strata::kernels::qsa_prompt_attn_batch(
                                         args.q, pools, args.sel_ids, args.steps_dev, args.cap, s, args.attn, n,
                                         cs))) {
        for (int64_t q0 = 0; q0 < n; q0 += args.attn_batch) {
            const int64_t nb = std::min(args.attn_batch, n - q0);
            strata::kernels::qsa_decode_attn_batch(
                args.q + q0 * kQW, pools, args.sel_ids + q0 * args.cap,
                args.steps_dev + q0 * strata::kernels::kStepCount, args.cap, s, args.attn_scratch,
                args.attn + q0 * kQW, nb, cs);
        }
    }
    if (st.kv_rot || st.kv_hybrid) strata::kernels::fwht256_inplace_cuda(args.attn, n * kNHead, cs);
    args.timing.mark(BlockStage::Qsa);
    if (!gated) strata::prefill::gate_attn(args.attn, args.Qf, args.attn_h, n, cs, args.ld_a);
    if (!native_proj(args.gemm, wo, args.attn_h, args.bo, n, v.name("attn_output.weight"), *args.err, 0, args.ld_a,
                     (args.allow_o_bf16 && qsa_o_bf16) ? args.attn_h : nullptr)) return false;
    return true;
}

}  // namespace strata::sparse_attention
