// src/model/model.cpp - 见 include/strata/model/model.hpp。
#include "strata/model/model.hpp"

#include "strata/core/geometry.hpp"

namespace strata::model {

LayerSpec ModelSpec::layer_spec(int64_t index) const noexcept {
    if (!per_layer.empty() && index >= 0 && static_cast<std::size_t>(index) < per_layer.size())
        return per_layer[static_cast<std::size_t>(index)];
    return default_layer;
}

ModelSpec model_spec_from_geometry(const strata::core::ModelGeometry& g, const std::vector<int64_t>& ple_layers) {
    ModelSpec spec;
    spec.layers = g.n_layers > 0 ? g.n_layers : 0;
    spec.hidden = g.n_embd;
    spec.vocab = g.n_vocab;
    spec.experts = g.n_expert;
    spec.experts_used = g.n_expert_used;
    const int64_t interval = g.qsa_interval > 0 ? g.qsa_interval : 1;
    spec.per_layer.resize(static_cast<std::size_t>(spec.layers));
    for (int64_t l = 0; l < spec.layers; ++l) {
        LayerSpec ls;
        const bool qsa = (l % interval == interval - 1);
        // Full-attention layers follow the geometry's stride pattern; all others use recurrent state.
        ls.mixer = qsa ? MixerKind::Qsa : MixerKind::Gdn;
        ls.state = qsa ? StateKind::PagedKv : StateKind::Recurrent;
        for (int64_t ple : ple_layers) {
            if (ple == l) ls.hooks |= hook_bit(LayerHook::Ple);
        }
        spec.per_layer[static_cast<std::size_t>(l)] = ls;
    }
    if (spec.layers == 0) spec.per_layer.clear();
    return spec;
}

ModelTopology::ModelTopology(const ModelSpec& spec) : spec_(spec) {
    if (spec_.layers < 0) spec_.layers = 0;
    const auto n = static_cast<std::size_t>(spec_.layers);
    prefix_recurrent_.assign(n + 1, 0);
    prefix_paged_.assign(n + 1, 0);
    prefix_qsa_.assign(n + 1, 0);
    for (int64_t l = 0; l < spec_.layers; ++l) {
        const LayerSpec ls = spec_.layer_spec(l);
        const auto i = static_cast<std::size_t>(l);
        prefix_recurrent_[i + 1] = prefix_recurrent_[i] + (ls.state == StateKind::Recurrent ? 1 : 0);
        prefix_paged_[i + 1] = prefix_paged_[i] + (ls.state == StateKind::PagedKv ? 1 : 0);
        prefix_qsa_[i + 1] = prefix_qsa_[i] + (ls.mixer == MixerKind::Qsa ? 1 : 0);
    }
}

int64_t ModelTopology::layers(StateKind kind) const noexcept {
    switch (kind) {
    case StateKind::Recurrent: return prefix_recurrent_.empty() ? 0 : prefix_recurrent_.back();
    case StateKind::PagedKv: return prefix_paged_.empty() ? 0 : prefix_paged_.back();
    case StateKind::None:
        return prefix_recurrent_.empty() ? 0
                                         : spec_.layers - prefix_recurrent_.back() - prefix_paged_.back();
    }
    return 0;
}

int64_t ModelTopology::layers(MixerKind kind) const noexcept {
    const int64_t qsa = prefix_qsa_.empty() ? 0 : prefix_qsa_.back();
    return kind == MixerKind::Qsa ? qsa : spec_.layers - qsa;
}

int64_t ModelTopology::count_before(int64_t layer, StateKind kind) const noexcept {
    if (layer <= 0 || spec_.layers <= 0) return 0;
    if (layer > spec_.layers) layer = spec_.layers;
    const auto i = static_cast<std::size_t>(layer);
    switch (kind) {
    case StateKind::Recurrent: return prefix_recurrent_.empty() ? 0 : prefix_recurrent_[i];
    case StateKind::PagedKv: return prefix_paged_.empty() ? 0 : prefix_paged_[i];
    case StateKind::None:
        return prefix_recurrent_.empty() ? 0 : layer - prefix_recurrent_[i] - prefix_paged_[i];
    }
    return 0;
}

int64_t ModelTopology::count_before(int64_t layer, MixerKind kind) const noexcept {
    if (layer <= 0 || spec_.layers <= 0) return 0;
    if (layer > spec_.layers) layer = spec_.layers;
    const auto i = static_cast<std::size_t>(layer);
    const int64_t qsa = prefix_qsa_.empty() ? 0 : prefix_qsa_[i];
    return kind == MixerKind::Qsa ? qsa : layer - qsa;
}

LayerSlot ModelTopology::layer(int64_t index) const noexcept {
    LayerSlot slot;
    slot.layer = index;
    if (index < 0 || index >= spec_.layers) {
        slot.state = StateKind::None;
        return slot;
    }
    const LayerSpec ls = spec_.layer_spec(index);
    slot.state = ls.state;
    slot.mixer = ls.mixer;
    slot.hooks = ls.hooks;
    if (ls.state != StateKind::None) slot.state_ord = count_before(index, ls.state);
    return slot;
}

}  // namespace strata::model
