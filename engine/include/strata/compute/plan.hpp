// include/strata/compute/plan.hpp - host-side scheduling plan for model inference.
//
// The engine has four executors (Prefill, Session/TokenGraph, Verifier, Drafter).  This module owns the
// scheduling facts they share, in a model-independent form, so that none of them has to re-derive them from a
// geometry or a Qwen4 constant:
//
//   * ModelSpec / ModelTopology: per-layer mixer state kind (none / recurrent state / paged KV), optional layer
//     hooks (e.g. PLE), and each layer's global ordinal within its state kind.  Any hybrid or dense model can be
//     described; `model_spec_from_geometry` is only an adapter for the engine's current ModelGeometry.
//   * LayerStage: the canonical block stage order shared by execution, graph capture and timing.
//   * RoundPlan: what one executor round computes (rows, positions, layer range, device), with RowSpan tying every
//     row back to a request and its KV/state slot.
//   * DeviceTopology / plan_tick: expand a batch tick over multiple devices (pipeline layer split or expert
//     parallel) and schedule multiple concurrent requests under shared row budgets.
//
// It is pure host arithmetic: no device calls, no allocation except the vectors a plan returns.
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cstdint>
#include <vector>

namespace strata::compute {

using DeviceId = std::uint32_t;
using RequestId = std::uint64_t;
using SlotId = std::int32_t;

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

struct LayerSpec {
    StateKind state = StateKind::Recurrent;
    std::uint32_t hooks = 0;   ///< OR of hook_bit(LayerHook)

    bool has_hook(LayerHook hook) const noexcept { return (hooks & hook_bit(hook)) != 0; }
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

    bool is_moe() const noexcept { return experts > 0 && experts_used > 0; }
    LayerSpec layer_spec(int64_t index) const noexcept;
};

/// Adapter: builds a ModelSpec from the engine's current ModelGeometry.  Full-attention layers follow the
/// geometry's `qsa_interval` pattern (`layer % qsa_interval == qsa_interval - 1`); the rest are recurrent.
/// `ple_layers` marks layers carrying the PLE residual hook (pass empty for models without PLE).
ModelSpec model_spec_from_geometry(const strata::core::ModelGeometry& g,
                                   const std::vector<int64_t>& ple_layers = {1});

/// One layer's scheduling slot.  `state_ord` is the GLOBAL ordinal among layers of the same StateKind (counted
/// from layer 0), matching the engine's state-store indexing for slices.
struct LayerSlot {
    int64_t layer = 0;
    StateKind state = StateKind::None;
    int64_t state_ord = -1;
    std::uint32_t hooks = 0;

    bool has_hook(LayerHook hook) const noexcept { return (hooks & hook_bit(hook)) != 0; }
    bool is_recurrent() const noexcept { return state == StateKind::Recurrent; }
    bool is_paged_kv() const noexcept { return state == StateKind::PagedKv; }
};

/// Static layer topology derived once from a ModelSpec.
class ModelTopology {
public:
    ModelTopology() = default;
    explicit ModelTopology(const ModelSpec& spec);

    int64_t layers() const noexcept { return spec_.layers; }
    int64_t layers(StateKind kind) const noexcept;
    /// Number of layers of `kind` in [0, layer).
    int64_t count_before(int64_t layer, StateKind kind) const noexcept;
    LayerSlot layer(int64_t index) const noexcept;

    int64_t experts() const noexcept { return spec_.experts; }
    int64_t experts_used() const noexcept { return spec_.experts_used; }
    int64_t hidden() const noexcept { return spec_.hidden; }
    int64_t vocab() const noexcept { return spec_.vocab; }
    bool is_moe() const noexcept { return spec_.is_moe(); }

private:
    ModelSpec spec_;
    std::vector<int64_t> prefix_recurrent_;   ///< size layers + 1
    std::vector<int64_t> prefix_paged_;       ///< size layers + 1
};

/// The canonical stage order of one block.  The numeric values are the timing slots used by
/// core::stage_mark_begin/end and block_layer_pre/post.
enum class LayerStage : int {
    GrAttnRead = 0,
    Mixer = 1,
    GrAttnWrite = 2,
    GrFfnRead = 3,
    Router = 4,
    Combine = 5,
    GrFfnWrite = 6,
};

using StageMask = std::uint32_t;

constexpr StageMask stage_bit(LayerStage stage) noexcept {
    return StageMask(1) << static_cast<int>(stage);
}

constexpr StageMask kPreStageMask = stage_bit(LayerStage::GrAttnRead) | stage_bit(LayerStage::Mixer) |
                                    stage_bit(LayerStage::GrAttnWrite) | stage_bit(LayerStage::GrFfnRead) |
                                    stage_bit(LayerStage::Router);
constexpr StageMask kPostStageMask = stage_bit(LayerStage::Combine) | stage_bit(LayerStage::GrFfnWrite);

/// Which pre stages a call runs.
///   stage_prefix > 0: stages 0 .. stage_prefix-1 (clamped to the five pre stages);
///   stage_prefix <= 0: half == 0 runs all five, half == 1 runs the mixer (0..2), half == 2 runs the FFN
///   front and router (3..4), anything else runs none.
constexpr StageMask pre_stage_mask(int half, int stage_prefix) noexcept {
    if (stage_prefix > 0) {
        const int n = stage_prefix > 5 ? 5 : stage_prefix;
        return static_cast<StageMask>((StageMask(1) << n) - 1) & kPreStageMask;
    }
    if (half == 0) return kPreStageMask;
    if (half == 1) return stage_bit(LayerStage::GrAttnRead) | stage_bit(LayerStage::Mixer) |
                           stage_bit(LayerStage::GrAttnWrite);
    if (half == 2) return stage_bit(LayerStage::GrFfnRead) | stage_bit(LayerStage::Router);
    return 0;
}

constexpr StageMask post_stage_mask() noexcept { return kPostStageMask; }

constexpr bool stage_enabled(StageMask mask, LayerStage stage) noexcept {
    return (mask & stage_bit(stage)) != 0;
}

const char* stage_name(LayerStage stage) noexcept;

enum class RoundKind : std::uint8_t { Prefill, Decode, Verify, Draft };

/// One request's contiguous rows inside a round.  `row0` is the offset in the round's row dimension, so a batch
/// round carries several requests with different sequence positions and KV/state slots.
struct RowSpan {
    RequestId request = 0;
    SlotId slot = 0;
    int64_t pos0 = 0;   ///< first sequence position for this request
    int64_t rows = 0;   ///< rows contributed by this request
    int64_t row0 = 0;   ///< first row in the round
};

/// One scheduled inference round on one device: the unit an executor runs on its compute stream.
struct RoundPlan {
    RoundKind kind = RoundKind::Decode;
    DeviceId device = 0;
    int64_t pos0 = 0;   ///< first span's position (and the only position for a single-request round)
    int64_t rows = 0;   ///< total rows across all spans
    int64_t layer_lo = 0;   ///< layer range [layer_lo, layer_hi)
    int64_t layer_hi = 0;
    /// Device dependencies: a pipeline stage waits for the previous shard's output (empty otherwise).
    std::vector<DeviceId> depends_on;
    /// Per-request rows.  Single-request plan helpers also fill one span (request 0, slot 0).
    std::vector<RowSpan> spans;
};

// --- single-request round planners (layer range, rows/positions) ------------------------------------------------

/// Splits [pos0, pos0 + tokens) into prefill chunks of at most `chunk` rows.  A non-positive chunk means one
/// chunk (when tokens > 0).  `layer_hi < 0` resolves to the model's layer count.
std::vector<RoundPlan> plan_prefill_chunks(const ModelSpec& model, int64_t pos0, int64_t tokens, int64_t chunk,
                                           int64_t layer_lo = 0, int64_t layer_hi = -1);

/// A single-token decode round at `pos`.
RoundPlan plan_decode_round(const ModelSpec& model, int64_t pos, int64_t layer_lo = 0, int64_t layer_hi = -1);

/// A verify window for `anchor` plus `draft_tokens` drafts.  Its rows are 1 + drafts, capped at `max_window`.
RoundPlan plan_verify_round(const ModelSpec& model, int64_t anchor_pos, int64_t draft_tokens,
                            int64_t max_window = strata::kernels::kWindowMaxT, int64_t layer_lo = 0,
                            int64_t layer_hi = -1);

/// A draft stage producing `rows` proposed tokens starting at `pos0`.
RoundPlan plan_draft_round(const ModelSpec& model, int64_t pos0, int64_t rows, int64_t layer_lo = 0,
                           int64_t layer_hi = -1);

// --- multi-device placement -------------------------------------------------------------------------------------

enum class DeviceMode : std::uint8_t {
    Single,           ///< one device owns all layers
    Pipeline,         ///< layers split into contiguous shards across devices; shard i waits for shard i-1
    ExpertParallel,   ///< every device runs every layer over its own expert shard; activation exchange is all-gather
};

/// One device's layer coverage.
struct DeviceShard {
    DeviceId device = 0;
    int64_t layer_lo = 0;
    int64_t layer_hi = 0;
};

/// Device placement for a model.  A RoundPlan is expanded once per shard; spans are shared across the shards of
/// a pipeline/expert group so that the executor keeps one request/KV-slot table per batch tick.
class DeviceTopology {
public:
    DeviceTopology() = default;

    static DeviceTopology single(int64_t layers, DeviceId device = 0);
    /// Contiguous non-overlapping layer shards over `devices` (order matters; layer 0 goes to the first device).
    /// More devices than layers keeps one layer per device and drops the surplus devices.
    static DeviceTopology pipeline(int64_t layers, const std::vector<DeviceId>& devices);
    /// Every device covers all layers; each device owns a disjoint expert partition (activation all-gather).
    static DeviceTopology expert_parallel(int64_t layers, const std::vector<DeviceId>& devices);

    DeviceMode mode() const noexcept { return mode_; }
    int64_t layers() const noexcept { return layers_; }
    const std::vector<DeviceShard>& shards() const noexcept { return shards_; }
    std::vector<DeviceId> devices() const;
    /// All device shards covering `layer`, in pipeline order.
    std::vector<DeviceId> devices_for_layer(int64_t layer) const;
    /// Structural check: non-empty, ranges within [0, layers), coverage matches the mode.
    bool valid() const noexcept;

private:
    DeviceMode mode_ = DeviceMode::Single;
    int64_t layers_ = 0;
    std::vector<DeviceShard> shards_;
};

// --- multi-request batch scheduling -----------------------------------------------------------------------------

/// One active request's scheduler cursor.  `pos` is the next sequence position to compute after what the cursor
/// has already consumed; `prefill_left` is the number of prompt tokens not yet prefilled.
struct RequestCursor {
    RequestId request = 0;
    SlotId slot = 0;
    int64_t pos = 0;
    int64_t prefill_left = 0;
    int64_t draft_tokens = 0;   ///< drafts available for a verify window (only used when policy.verify is set)
    bool active = true;
};

struct SchedulePolicy {
    int64_t prefill_chunk = 512;      ///< max prefill rows one request may get in a tick
    int64_t prefill_rows = 512;       ///< global prefill row budget per tick
    int64_t decode_rows = 32;         ///< global decode/verify row budget per tick
    int64_t max_verify_window = strata::kernels::kWindowMaxT;
    bool verify = false;              ///< allow verify windows for requests with drafts
};

struct TickPlan {
    /// Homogeneous rounds in execution order.  Each logical (kind, batch of requests) is expanded once per device
    /// shard of the DeviceTopology passed to plan_tick: pipeline shards are ordered device 0 .. N with
    /// `depends_on` chaining them; expert-parallel shards share the same layer range.
    std::vector<RoundPlan> rounds;

    bool empty() const noexcept { return rounds.empty(); }
    /// Total rows across all rounds of `kind` (device-expanded work).
    int64_t rows(RoundKind kind) const noexcept;
};

/// Expands one logical round onto the devices of `devices` (same spans, kind and rows; per-shard layer range and
/// device, with `depends_on` set for pipeline shards).  If the base round restricts its layer range, the shards
/// are intersected with it.
std::vector<RoundPlan> expand_over_devices(const RoundPlan& base, const DeviceTopology& devices);

/// Plans one batch tick across all active requests.  Requests are visited in order (FIFO fairness): prefill
/// requests consume the prefill budget (chunked per request), then ready requests produce a decode or verify
/// round under the decode row budget.  Round rows are grouped by kind and then expanded over `devices`.
/// The cursors are not mutated; call consume_prefill / commit_generated once the executor finishes the round.
TickPlan plan_tick(const std::vector<RequestCursor>& cursors, const SchedulePolicy& policy,
                   const DeviceTopology& devices);

/// Advances a request after a prefill round of `rows` committed: consumes prompt tokens and moves `pos`.
void consume_prefill(RequestCursor& cursor, int64_t rows);

/// Advances a request after a decode/verify round: moves `pos` by the number of accepted/generated rows.
/// `draft_tokens` is cleared once the round is committed.
void commit_generated(RequestCursor& cursor, int64_t committed_rows);

}  // namespace strata::compute
