// include/strata/model/model.hpp - 模型静态语义描述（与设备、内存布局、执行模式无关）。
//
// 这里是模型“是什么”的唯一描述层：
//   * MixerKind / StateKind / LayerHook：层的混合器类型、跨位置状态类型、可选 hook；
//   * LayerSpec / ModelSpec：每层调度与状态语义，以及模型全局维度；
//   * ModelTopology：由 ModelSpec 派生的只读拓扑视图（每层 slot、同类层序号）；
//   * model_spec_from_geometry：过渡期适配器，把现有 ModelGeometry 转成 ModelSpec。
//
// 运行时执行器、内存规划、图构建都只消费这些描述，不再各自解析 geometry 或硬编码层类型。
#pragma once

#include <cstdint>
#include <vector>

namespace strata::core {
struct ModelGeometry;
}

namespace strata::model {

/// 一层的主混合器类型（GDN 线性注意力或 QSA 分页注意力）。
enum class MixerKind : std::uint8_t {
    Gdn = 0,
    Qsa = 1,
};

/// Per-layer state mutated across positions.
enum class StateKind : std::uint8_t {
    None,       ///< no per-position state slot in the scheduler
    Recurrent,  ///< per-layer recurrent state slice (e.g. GDN state + conv history)
    PagedKv,    ///< paged KV cache indexed by sequence position (attention layers)
};

/// Optional hooks scheduled around the standard block stages.
enum class LayerHook : std::uint32_t {
    None = 0,
    Ple = 1u << 0,   ///< PLE residual update before the layer's attention read
};

constexpr std::uint32_t hook_bit(LayerHook hook) noexcept {
    return static_cast<std::uint32_t>(hook);
}

/// Semantic modules a block can be composed of.  A block is the ordered composition of these modules; keeping
/// them as an explicit enum lets executors and graph builders enumerate a layer's work without string matching
/// tensor names or re-deriving feature flags.
enum class ModuleKind : std::uint8_t {
    HyperConnection = 0,   ///< gated residual read/write around each half
    GdnMixer,              ///< GDN linear-attention mixer
    QsaMixer,              ///< QSA paged-attention mixer
    MoeFfn,                ///< routed MoE FFN
    SharedExpert,          ///< shared expert branch inside the FFN half
    PleUpdate,             ///< per-layer embedding residual update
    Count,
};

using ModuleMask = std::uint16_t;

constexpr ModuleMask module_bit(ModuleKind kind) noexcept {
    return static_cast<ModuleMask>(1u << static_cast<unsigned>(kind));
}

struct LayerSpec {
    StateKind state = StateKind::Recurrent;
    MixerKind mixer = MixerKind::Gdn;
    std::uint32_t hooks = 0;   ///< OR of hook_bit(LayerHook)

    bool has_hook(LayerHook hook) const noexcept { return (hooks & hook_bit(hook)) != 0; }
    bool is_qsa() const noexcept { return mixer == MixerKind::Qsa; }
    bool is_gdn() const noexcept { return mixer == MixerKind::Gdn; }
};

/// Static description of a model's per-layer schedule.  Model independent: a dense transformer is every layer
/// PagedKv, a pure SSM is every layer Recurrent, a hybrid lists whatever mixture it uses.
struct ModelSpec {
    int64_t layers = 0;
    std::vector<LayerSpec> per_layer;   ///< when non-empty, per-layer overrides; shorter lists fall back to default_layer
    LayerSpec default_layer{};
    int64_t hidden = 0;
    int64_t vocab = 0;
    int64_t experts = 0;         ///< 0 = dense; >0 = routed MoE with this many experts
    int64_t experts_used = 0;    ///< top-k for MoE models, 0 = dense
    int64_t hc = 0;              ///< hyper-connection stream count, 0 = plain residual
    int64_t hc_lr = 0;           ///< hyper-connection low rank
    bool shared_expert = false;  ///< MoE blocks carry a shared-expert branch

    bool is_moe() const noexcept { return experts > 0 && experts_used > 0; }
    bool has_hyper_connections() const noexcept { return hc > 0; }
    LayerSpec layer_spec(int64_t index) const noexcept;
    MixerKind mixer_kind(int64_t index) const noexcept { return layer_spec(index).mixer; }
};

/// Persistent-state schema, in scalar elements.  This is the single definition of what a layer's state costs;
/// memory planners, session carving and tests all consume it instead of re-deriving arithmetic from geometry.
/// QSA KV/indexer pools are cell-indexed and option-dependent, so they stay owned by the KV store rather than
/// being flattened into a fixed per-layer scalar count.
struct StateSchema {
    int64_t recurrent_floats = 0;      ///< GDN recurrence state (S * v_heads * S)
    int64_t conv_floats = 0;           ///< GDN conv history (conv_channels * (d_conv - 1))

    int64_t recurrent_layer_floats() const noexcept { return recurrent_floats + conv_floats; }
};

/// Adapter: builds a ModelSpec from the engine's current ModelGeometry.  Full-attention layers follow the
/// geometry's `qsa_interval` pattern (`layer % qsa_interval == qsa_interval - 1`); the rest are recurrent.
/// `ple_layers` marks layers carrying the PLE residual hook (pass empty for models without PLE).
ModelSpec model_spec_from_geometry(const strata::core::ModelGeometry& g,
                                   const std::vector<int64_t>& ple_layers = {1});

/// Adapter: persistent-state schema from ModelGeometry.
StateSchema state_schema_from_geometry(const strata::core::ModelGeometry& g);

/// Complete immutable model description: schedule semantics, module features and state schema.
struct ModelDesc {
    ModelSpec spec;
    StateSchema state;
};

ModelDesc model_desc_from_geometry(const strata::core::ModelGeometry& g,
                                   const std::vector<int64_t>& ple_layers = {1});

/// One layer's scheduling slot.  `state_ord` is the GLOBAL ordinal among layers of the same StateKind (counted
/// from layer 0), matching the engine's state-store indexing for slices.
struct LayerSlot {
    int64_t layer = 0;
    StateKind state = StateKind::None;
    MixerKind mixer = MixerKind::Gdn;
    int64_t state_ord = -1;
    std::uint32_t hooks = 0;
    ModuleMask modules = 0;   ///< OR of module_bit(ModuleKind), model features included

    bool has_hook(LayerHook hook) const noexcept { return (hooks & hook_bit(hook)) != 0; }
    bool has_module(ModuleKind kind) const noexcept { return (modules & module_bit(kind)) != 0; }
    bool is_recurrent() const noexcept { return state == StateKind::Recurrent; }
    bool is_paged_kv() const noexcept { return state == StateKind::PagedKv; }
    bool is_qsa() const noexcept { return mixer == MixerKind::Qsa; }
    bool is_gdn() const noexcept { return mixer == MixerKind::Gdn; }
};

/// Allocation-free slot lookup for the geometry adapter's default PLE hook (layer 1).  Equivalent to
/// ModelTopology(model_spec_from_geometry(g)).layer(layer) but safe on per-call hot paths.
LayerSlot layer_slot_from_geometry(const strata::core::ModelGeometry& g, int64_t layer) noexcept;

/// Static layer topology derived once from a ModelSpec.
class ModelTopology {
public:
    ModelTopology() = default;
    explicit ModelTopology(const ModelSpec& spec);

    int64_t layers() const noexcept { return spec_.layers; }
    int64_t layers(StateKind kind) const noexcept;
    int64_t layers(MixerKind kind) const noexcept;
    /// Number of layers of `kind` in [0, layer).
    int64_t count_before(int64_t layer, StateKind kind) const noexcept;
    int64_t count_before(int64_t layer, MixerKind kind) const noexcept;
    LayerSlot layer(int64_t index) const noexcept;
    bool is_qsa(int64_t index) const noexcept { return layer(index).is_qsa(); }
    bool is_gdn(int64_t index) const noexcept { return layer(index).is_gdn(); }

    int64_t experts() const noexcept { return spec_.experts; }
    int64_t experts_used() const noexcept { return spec_.experts_used; }
    int64_t hidden() const noexcept { return spec_.hidden; }
    int64_t vocab() const noexcept { return spec_.vocab; }
    int64_t hc() const noexcept { return spec_.hc; }
    int64_t hc_lr() const noexcept { return spec_.hc_lr; }
    bool is_moe() const noexcept { return spec_.is_moe(); }
    bool has_hyper_connections() const noexcept { return spec_.has_hyper_connections(); }
    const ModelSpec& spec() const noexcept { return spec_; }

private:
    ModelSpec spec_;
    std::vector<int64_t> prefix_recurrent_;   ///< size layers + 1
    std::vector<int64_t> prefix_paged_;       ///< size layers + 1
    std::vector<int64_t> prefix_qsa_;         ///< size layers + 1
};

}  // namespace strata::model
