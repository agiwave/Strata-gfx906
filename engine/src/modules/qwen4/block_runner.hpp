// include/strata/exec/block_runner.hpp - 统一的块执行入口。
//
// BlockRunner 把“模型拓扑 + 一个 SessionState + 权重表”绑定在一起，负责按层选择该层的 QSA/GDN 状态切片，
// 再由图节点驱动的阶段计划调用 core 层的块组合（block_layer_pre/post/block）。执行器（session/prefill/verify…）
// 只描述轮次与策略，不再各自重复层索引、QSA 状态选择、GDN 状态指针定位与阶段掩码推导。
#pragma once

#include "strata/compute/op_binding.hpp"
#include "strata/compute/plan.hpp"
#include "strata/core/geometry.hpp"
#include "session.hpp"
#include "layer.hpp"
#include "strata/core/weights.hpp"
#include "strata/graph/graph.hpp"
#include "strata/model/model.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::exec {

/// 一层由图节点推导出的可执行阶段集合：pre/post 阶段位来自该层 OpNode 与其计算块绑定，
/// has_external 标记该层存在由执行器外部（专家池等）承接的算子，has_ple 标记层首 PLE 更新。
struct LayerStagePlan {
    compute::StageMask pre = 0;
    compute::StageMask post = 0;
    bool has_ple = false;
    bool has_external = false;
    bool valid = false;
};

/// 扫描编译图中 `blk.<layer>.*` 的算子节点，按算子种类与绑定推导该层 pre/post 阶段掩码。
/// 纯宿主计算，无设备访问；未知算子或空层返回 `valid == false`。
inline LayerStagePlan plan_layer_stages(const graph::CompiledGraph& graph, int64_t layer) {
    using graph::OpKind;
    LayerStagePlan plan;
    plan.valid = true;
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    std::uint32_t shared_slot = 0;
    for (const graph::OpNode& op : graph.ops) {
        if (op.kind == OpKind::SharedExpert && op.name.rfind(prefix, 0) == 0 && !op.writes.empty()) {
            shared_slot = op.writes.front().id;
            break;
        }
    }
    for (const graph::OpNode& op : graph.ops) {
        if (op.name.rfind(prefix, 0) != 0) continue;
        if (!compute::has_op_binding(op.kind)) {
            plan.valid = false;
            continue;
        }
        const compute::OpBinding& binding = compute::op_binding(op.kind);
        if (binding.placement == compute::OpPlacement::External) plan.has_external = true;
        switch (op.kind) {
        case OpKind::PleUpdate:
            plan.has_ple = true;
            break;
        case OpKind::GrRead:
            if (op.name.find(".gr_read.attn") != std::string::npos)
                plan.pre |= compute::stage_bit(compute::LayerStage::GrAttnRead);
            else
                plan.pre |= compute::stage_bit(compute::LayerStage::GrFfnRead);
            break;
        case OpKind::GdnMixer:
        case OpKind::QsaMixer:
            plan.pre |= compute::stage_bit(compute::LayerStage::Mixer);
            break;
        case OpKind::GrWrite:
            if (op.name.find(".gr_write.attn") != std::string::npos)
                plan.pre |= compute::stage_bit(compute::LayerStage::GrAttnWrite);
            else
                plan.post |= compute::stage_bit(compute::LayerStage::GrFfnWrite);
            break;
        case OpKind::Router:
            plan.pre |= compute::stage_bit(compute::LayerStage::Router);
            break;
        case OpKind::SharedExpert: {
            bool read_by_moe = false;
            for (const graph::OpNode& other : graph.ops) {
                if (other.kind != OpKind::MoeFfn || other.name.rfind(prefix, 0) != 0) continue;
                for (const graph::TensorSlot& slot : other.reads)
                    if (shared_slot != 0 && slot.id == shared_slot) read_by_moe = true;
            }
            // shared_early: 共享专家随 FFN front/router 一起在 pre 阶段执行；否则留到 post 与 combine 合并。
            if (read_by_moe)
                plan.pre |= compute::stage_bit(compute::LayerStage::Router);
            else
                plan.post |= compute::stage_bit(compute::LayerStage::Combine);
            break;
        }
        case OpKind::MoeFfn:
            plan.has_external = true;
            break;
        case OpKind::MoeCombine:
            plan.post |= compute::stage_bit(compute::LayerStage::Combine);
            break;
        case OpKind::Ffn:
            plan.pre |= compute::stage_bit(compute::LayerStage::Router);
            break;
        case OpKind::Count:
            plan.valid = false;
            break;
        }
    }
    if (plan.pre == 0 && plan.post == 0) plan.valid = false;
    return plan;
}

class BlockRunner {
public:
    BlockRunner(const core::WeightTable& tables, const core::ModelGeometry& geometry,
                const model::ModelTopology& topology, core::SessionState& state)
        : tables_(tables), geometry_(geometry), topology_(topology), state_(state) {
        model_graph_ = graph::build_model_graph(topology_.spec(), core::layer_shared_early());
        std::string why;
        graph_ok_ = !model_graph_.empty() && graph::validate(model_graph_, &why) &&
                    compute::validate_op_bindings(model_graph_, &why);
        plans_.reserve(static_cast<std::size_t>(topology_.layers() > 0 ? topology_.layers() : 0));
        for (int64_t l = 0; l < topology_.layers(); ++l) {
            LayerStagePlan plan = plan_layer_stages(model_graph_, l);
            if (!graph_ok_) plan.valid = false;
            plans_.push_back(plan);
        }
    }

    /// 整模型规范计算图（每个节点都带计算块绑定）。
    const graph::CompiledGraph& graph() const noexcept { return model_graph_; }
    bool graph_valid() const noexcept { return graph_ok_; }
    /// `layer` 的图驱动阶段计划；越界或图无效返回 nullptr。
    const LayerStagePlan* stage_plan(int64_t layer) const noexcept {
        if (layer < 0 || static_cast<std::size_t>(layer) >= plans_.size()) return nullptr;
        const LayerStagePlan& plan = plans_[static_cast<std::size_t>(layer)];
        return plan.valid ? &plan : nullptr;
    }

    /// Points the shared GDN buffers at `layer`'s own recurrent/conv state slice (QSA layers are a no-op).
    void point_gdn_state(int64_t layer) const {
        const model::LayerSlot slot = topology_.layer(layer);
        if (slot.is_qsa()) return;
        const model::StateSchema schema = model::state_schema_from_geometry(geometry_);
        state_.gdn.state = state_.gdn_state + static_cast<size_t>(slot.state_ord - state_.gdn_ord0) * schema.recurrent_layer_floats();
        state_.gdn.conv_state = state_.gdn.state + schema.recurrent_floats;
    }

    /// The QSA state owned by `layer`, or the session's primary state for non-QSA layers (shared token staging).
    core::QsaState& qsa_state(int64_t layer) const {
        const model::LayerSlot slot = topology_.layer(layer);
        return slot.is_paged_kv() ? state_.qsa_states[slot.state_ord] : state_.qsa_states[state_.qsa_primary()];
    }

    bool pre(int64_t layer, int64_t pos, int32_t pos_base, void* stream, std::string& err,
             int half = 0, int stage_prefix = 0) const {
        point_gdn_state(layer);
        compute::StageMask mask = compute::pre_stage_mask(half, stage_prefix);
        if (const LayerStagePlan* plan = stage_plan(layer)) {
            mask &= plan->pre;
            if (mask == 0) return true;
        }
        return core::block_layer_pre(tables_, geometry_, layer, pos, pos_base, state_.gdn, qsa_state(layer),
                                     state_.qsa_bufs, state_.moe, state_.k, state_.block, stream, err, state_.db,
                                     state_.ple.ready() ? &state_.ple : nullptr, half, stage_prefix, mask);
    }

    bool post(int64_t layer, const float* parts, void* stream, std::string& err) const {
        compute::StageMask mask = compute::kPostStageMask;
        if (const LayerStagePlan* plan = stage_plan(layer)) {
            mask &= plan->post;
            if (mask == 0) return true;
        }
        return core::block_layer_post(tables_, geometry_, layer, state_.k, state_.moe, state_.block, parts, stream,
                                      err, mask);
    }

    bool block(int64_t layer, int64_t pos, int32_t pos_base, const float* parts, void* stream,
               std::string& err) const {
        point_gdn_state(layer);
        compute::StageMask pre_mask = compute::kPreStageMask;
        compute::StageMask post_mask = compute::kPostStageMask;
        if (const LayerStagePlan* plan = stage_plan(layer)) {
            pre_mask &= plan->pre;
            post_mask &= plan->post;
        }
        if (pre_mask != 0 &&
            !core::block_layer_pre(tables_, geometry_, layer, pos, pos_base, state_.gdn, qsa_state(layer),
                                   state_.qsa_bufs, state_.moe, state_.k, state_.block, stream, err, nullptr,
                                   state_.ple.ready() ? &state_.ple : nullptr, 0, 0, pre_mask))
            return false;
        if (post_mask == 0) return true;
        return core::block_layer_post(tables_, geometry_, layer, state_.k, state_.moe, state_.block, parts, stream,
                                      err, post_mask);
    }

private:
    const core::WeightTable& tables_;
    const core::ModelGeometry& geometry_;
    const model::ModelTopology& topology_;
    core::SessionState& state_;
    graph::CompiledGraph model_graph_;
    std::vector<LayerStagePlan> plans_;
    bool graph_ok_ = false;
};

}  // namespace strata::exec
