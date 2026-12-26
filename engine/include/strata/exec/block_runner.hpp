// include/strata/exec/block_runner.hpp - 统一的块执行入口。
//
// BlockRunner 把“模型拓扑 + 一个 SessionState + 权重表”绑定在一起，负责按层选择该层的 QSA/GDN 状态切片，
// 再调用 core 层的块组合（block_layer_pre/post/block）。执行器（session/prefill/verify…）只描述轮次与策略，
// 不再各自重复层索引、QSA 状态选择与 GDN 状态指针定位。
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/core/session.hpp"
#include "strata/core/weights.hpp"
#include "strata/model/model.hpp"

#include <cstdint>
#include <string>

namespace strata::exec {

class BlockRunner {
public:
    BlockRunner(const core::WeightTable& tables, const core::ModelGeometry& geometry,
                const model::ModelTopology& topology, core::SessionState& state) noexcept
        : tables_(tables), geometry_(geometry), topology_(topology), state_(state) {}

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
        return core::block_layer_pre(tables_, geometry_, layer, pos, pos_base, state_.gdn, qsa_state(layer),
                                     state_.qsa_bufs, state_.moe, state_.k, state_.block, stream, err, state_.db,
                                     state_.ple.ready() ? &state_.ple : nullptr, half, stage_prefix);
    }

    bool post(int64_t layer, const float* parts, void* stream, std::string& err) const {
        return core::block_layer_post(tables_, geometry_, layer, state_.k, state_.moe, state_.block, parts, stream,
                                      err);
    }

    bool block(int64_t layer, int64_t pos, int32_t pos_base, const float* parts, void* stream,
               std::string& err) const {
        point_gdn_state(layer);
        return core::block_layer(tables_, geometry_, layer, pos, pos_base, state_.gdn, qsa_state(layer),
                                 state_.qsa_bufs, state_.moe, state_.k, state_.block, parts, stream, err, nullptr,
                                 state_.ple.ready() ? &state_.ple : nullptr);
    }

private:
    const core::WeightTable& tables_;
    const core::ModelGeometry& geometry_;
    const model::ModelTopology& topology_;
    core::SessionState& state_;
};

}  // namespace strata::exec
