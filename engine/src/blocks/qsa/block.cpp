// src/blocks/qsa/block.cpp - 见 include/strata/blocks/qsa/block.hpp。
#include "strata/blocks/qsa/block.hpp"

#include "strata/blocks/projection.hpp"
#include "strata/core/kv_host_dma.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/kv_q4.hpp"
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

namespace strata::blocks {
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

}  // namespace strata::blocks
