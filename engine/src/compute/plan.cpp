// src/compute/plan.cpp - see include/strata/compute/plan.hpp.
#include "strata/compute/plan.hpp"

#include <algorithm>
#include <set>

namespace strata::compute {

// --- ModelSpec / ModelTopology ----------------------------------------------------------------------------------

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
        // Full-attention layers follow the geometry's stride pattern; all others use recurrent state.
        ls.state = (l % interval == interval - 1) ? StateKind::PagedKv : StateKind::Recurrent;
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
    prefix_recurrent_.assign(static_cast<std::size_t>(spec_.layers) + 1, 0);
    prefix_paged_.assign(static_cast<std::size_t>(spec_.layers) + 1, 0);
    for (int64_t l = 0; l < spec_.layers; ++l) {
        const LayerSpec ls = spec_.layer_spec(l);
        prefix_recurrent_[static_cast<std::size_t>(l) + 1] =
            prefix_recurrent_[static_cast<std::size_t>(l)] + (ls.state == StateKind::Recurrent ? 1 : 0);
        prefix_paged_[static_cast<std::size_t>(l) + 1] =
            prefix_paged_[static_cast<std::size_t>(l)] + (ls.state == StateKind::PagedKv ? 1 : 0);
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

LayerSlot ModelTopology::layer(int64_t index) const noexcept {
    LayerSlot slot;
    slot.layer = index;
    if (index < 0 || index >= spec_.layers) {
        slot.state = StateKind::None;
        return slot;
    }
    const LayerSpec ls = spec_.layer_spec(index);
    slot.state = ls.state;
    slot.hooks = ls.hooks;
    if (ls.state != StateKind::None) slot.state_ord = count_before(index, ls.state);
    return slot;
}

// --- block stages -----------------------------------------------------------------------------------------------

const char* stage_name(LayerStage stage) noexcept {
    switch (stage) {
    case LayerStage::GrAttnRead: return "gr_read (attn)";
    case LayerStage::Mixer: return "attention block";
    case LayerStage::GrAttnWrite: return "gr_write (attn)";
    case LayerStage::GrFfnRead: return "gr_read (ffn)";
    case LayerStage::Router: return "moe_route";
    case LayerStage::Combine: return "moe_finish";
    case LayerStage::GrFfnWrite: return "gr_write (ffn)";
    }
    return "unknown";
}

// --- single-request round planners ------------------------------------------------------------------------------

namespace {

void resolve_range(const ModelSpec& model, int64_t& layer_lo, int64_t& layer_hi) {
    const int64_t layers = model.layers > 0 ? model.layers : 0;
    if (layer_hi < 0 || layer_hi > layers) layer_hi = layers;
    if (layer_lo < 0) layer_lo = 0;
    if (layer_hi < layer_lo) layer_hi = layer_lo;
}

RowSpan single_span(int64_t pos0, int64_t rows) {
    RowSpan span;
    span.request = 0;
    span.slot = 0;
    span.pos0 = pos0;
    span.rows = rows;
    span.row0 = 0;
    return span;
}

void attach_single_span(RoundPlan& plan) {
    plan.spans.clear();
    plan.spans.push_back(single_span(plan.pos0, plan.rows));
}

}  // namespace

std::vector<RoundPlan> plan_prefill_chunks(const ModelSpec& model, int64_t pos0, int64_t tokens, int64_t chunk,
                                           int64_t layer_lo, int64_t layer_hi) {
    resolve_range(model, layer_lo, layer_hi);
    std::vector<RoundPlan> out;
    if (tokens <= 0) return out;
    const int64_t step = chunk > 0 ? chunk : tokens;
    out.reserve(static_cast<std::size_t>((tokens + step - 1) / step));
    for (int64_t off = 0; off < tokens; off += step) {
        RoundPlan plan;
        plan.kind = RoundKind::Prefill;
        plan.pos0 = pos0 + off;
        plan.rows = std::min(step, tokens - off);
        plan.layer_lo = layer_lo;
        plan.layer_hi = layer_hi;
        attach_single_span(plan);
        out.push_back(plan);
    }
    return out;
}

RoundPlan plan_decode_round(const ModelSpec& model, int64_t pos, int64_t layer_lo, int64_t layer_hi) {
    resolve_range(model, layer_lo, layer_hi);
    RoundPlan plan;
    plan.kind = RoundKind::Decode;
    plan.pos0 = pos;
    plan.rows = 1;
    plan.layer_lo = layer_lo;
    plan.layer_hi = layer_hi;
    attach_single_span(plan);
    return plan;
}

RoundPlan plan_verify_round(const ModelSpec& model, int64_t anchor_pos, int64_t draft_tokens, int64_t max_window,
                            int64_t layer_lo, int64_t layer_hi) {
    resolve_range(model, layer_lo, layer_hi);
    const int64_t cap = max_window > 0 ? max_window : 1;
    const int64_t rows = std::clamp<int64_t>(1 + (draft_tokens > 0 ? draft_tokens : 0), 1, cap);
    RoundPlan plan;
    plan.kind = RoundKind::Verify;
    plan.pos0 = anchor_pos;
    plan.rows = rows;
    plan.layer_lo = layer_lo;
    plan.layer_hi = layer_hi;
    attach_single_span(plan);
    return plan;
}

RoundPlan plan_draft_round(const ModelSpec& model, int64_t pos0, int64_t rows, int64_t layer_lo, int64_t layer_hi) {
    resolve_range(model, layer_lo, layer_hi);
    RoundPlan plan;
    plan.kind = RoundKind::Draft;
    plan.pos0 = pos0;
    plan.rows = rows > 0 ? rows : 0;
    plan.layer_lo = layer_lo;
    plan.layer_hi = layer_hi;
    attach_single_span(plan);
    return plan;
}

// --- multi-device placement -------------------------------------------------------------------------------------

DeviceTopology DeviceTopology::single(int64_t layers, DeviceId device) {
    DeviceTopology topo;
    topo.mode_ = DeviceMode::Single;
    topo.layers_ = layers > 0 ? layers : 0;
    if (topo.layers_ > 0) topo.shards_.push_back(DeviceShard{device, 0, topo.layers_});
    return topo;
}

DeviceTopology DeviceTopology::pipeline(int64_t layers, const std::vector<DeviceId>& devices) {
    DeviceTopology topo;
    topo.mode_ = DeviceMode::Pipeline;
    topo.layers_ = layers > 0 ? layers : 0;
    if (topo.layers_ <= 0 || devices.empty()) return topo;

    std::vector<DeviceId> unique;
    unique.reserve(devices.size());
    for (DeviceId d : devices) {
        if (std::find(unique.begin(), unique.end(), d) == unique.end()) unique.push_back(d);
    }
    const int64_t n = static_cast<int64_t>(std::min<std::size_t>(unique.size(), static_cast<std::size_t>(topo.layers_)));
    const int64_t base = topo.layers_ / n;
    const int64_t rem = topo.layers_ % n;
    int64_t lo = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t len = base + (i < rem ? 1 : 0);
        topo.shards_.push_back(DeviceShard{unique[static_cast<std::size_t>(i)], lo, lo + len});
        lo += len;
    }
    return topo;
}

DeviceTopology DeviceTopology::expert_parallel(int64_t layers, const std::vector<DeviceId>& devices) {
    DeviceTopology topo;
    topo.mode_ = DeviceMode::ExpertParallel;
    topo.layers_ = layers > 0 ? layers : 0;
    if (topo.layers_ <= 0) return topo;
    std::set<DeviceId> seen;
    for (DeviceId d : devices) {
        if (!seen.insert(d).second) continue;
        topo.shards_.push_back(DeviceShard{d, 0, topo.layers_});
    }
    return topo;
}

std::vector<DeviceId> DeviceTopology::devices() const {
    std::vector<DeviceId> out;
    out.reserve(shards_.size());
    for (const DeviceShard& s : shards_) out.push_back(s.device);
    return out;
}

std::vector<DeviceId> DeviceTopology::devices_for_layer(int64_t layer) const {
    std::vector<DeviceId> out;
    for (const DeviceShard& s : shards_) {
        if (layer >= s.layer_lo && layer < s.layer_hi) out.push_back(s.device);
    }
    return out;
}

bool DeviceTopology::valid() const noexcept {
    if (layers_ <= 0 || shards_.empty()) return false;
    std::set<DeviceId> seen;
    for (const DeviceShard& s : shards_) {
        if (s.layer_lo < 0 || s.layer_hi > layers_ || s.layer_lo >= s.layer_hi) return false;
        if (!seen.insert(s.device).second) return false;
    }
    switch (mode_) {
    case DeviceMode::Single:
        return shards_.size() == 1 && shards_[0].layer_lo == 0 && shards_[0].layer_hi == layers_;
    case DeviceMode::Pipeline: {
        if (shards_[0].layer_lo != 0) return false;
        for (std::size_t i = 1; i < shards_.size(); ++i) {
            if (shards_[i].layer_lo != shards_[i - 1].layer_hi) return false;
        }
        return shards_.back().layer_hi == layers_;
    }
    case DeviceMode::ExpertParallel:
        for (const DeviceShard& s : shards_) {
            if (s.layer_lo != 0 || s.layer_hi != layers_) return false;
        }
        return true;
    }
    return false;
}

// --- multi-request batch scheduling -----------------------------------------------------------------------------

int64_t TickPlan::rows(RoundKind kind) const noexcept {
    int64_t total = 0;
    for (const RoundPlan& r : rounds) {
        if (r.kind == kind) total += r.rows;
    }
    return total;
}

std::vector<RoundPlan> expand_over_devices(const RoundPlan& base, const DeviceTopology& devices) {
    std::vector<RoundPlan> out;
    if (!devices.valid() || devices.shards().empty()) return out;

    // An unset base range (hi <= lo) means the full model; otherwise intersect with each shard.
    const bool bounded = base.layer_hi > base.layer_lo;
    const int64_t base_lo = bounded ? std::max<int64_t>(0, base.layer_lo) : 0;
    const int64_t base_hi = bounded ? std::min<int64_t>(devices.layers(), base.layer_hi) : devices.layers();

    const std::vector<DeviceShard>& shards = devices.shards();
    for (std::size_t i = 0; i < shards.size(); ++i) {
        const DeviceShard& shard = shards[i];
        const int64_t lo = std::max(shard.layer_lo, base_lo);
        const int64_t hi = std::min(shard.layer_hi, base_hi);
        if (hi <= lo) continue;
        RoundPlan plan = base;
        plan.device = shard.device;
        plan.layer_lo = lo;
        plan.layer_hi = hi;
        plan.depends_on.clear();
        if (devices.mode() == DeviceMode::Pipeline && !out.empty()) {
            plan.depends_on.push_back(out.back().device);
        }
        out.push_back(std::move(plan));
    }
    return out;
}

namespace {

RoundPlan make_batch_round(RoundKind kind, const std::vector<RowSpan>& spans, int64_t rows, int64_t layers) {
    RoundPlan plan;
    plan.kind = kind;
    plan.rows = rows;
    plan.pos0 = spans.empty() ? 0 : spans.front().pos0;
    plan.layer_lo = 0;
    plan.layer_hi = layers;
    plan.spans = spans;
    return plan;
}

}  // namespace

TickPlan plan_tick(const std::vector<RequestCursor>& cursors, const SchedulePolicy& policy,
                   const DeviceTopology& devices) {
    TickPlan tick;
    if (!devices.valid()) return tick;

    // Prefill: chunk each active prompt request under the global prefill row budget, FIFO.
    std::vector<RowSpan> prefill_spans;
    int64_t prefill_rows = 0;
    int64_t prefill_budget = policy.prefill_rows > 0 ? policy.prefill_rows : 0;
    for (const RequestCursor& c : cursors) {
        if (!c.active || c.prefill_left <= 0 || prefill_budget <= 0) continue;
        const int64_t cap = policy.prefill_chunk > 0 ? policy.prefill_chunk : c.prefill_left;
        const int64_t rows = std::min({c.prefill_left, cap, prefill_budget});
        if (rows <= 0) continue;
        RowSpan span;
        span.request = c.request;
        span.slot = c.slot;
        span.pos0 = c.pos;
        span.rows = rows;
        span.row0 = prefill_rows;
        prefill_spans.push_back(span);
        prefill_rows += rows;
        prefill_budget -= rows;
    }
    if (!prefill_spans.empty()) {
        const RoundPlan base = make_batch_round(RoundKind::Prefill, prefill_spans, prefill_rows, devices.layers());
        for (RoundPlan& r : expand_over_devices(base, devices)) tick.rounds.push_back(std::move(r));
    }

    // Ready requests: decode or verify under the decode row budget.
    std::vector<RowSpan> decode_spans, verify_spans;
    int64_t decode_rows = 0, verify_rows = 0;
    int64_t budget = policy.decode_rows > 0 ? policy.decode_rows : 0;
    for (const RequestCursor& c : cursors) {
        if (!c.active || c.prefill_left > 0 || budget <= 0) continue;
        if (policy.verify && c.draft_tokens > 0 && budget >= 2) {
            const int64_t window = std::min(policy.max_verify_window > 0 ? policy.max_verify_window : 1, budget);
            const int64_t rows = std::min<int64_t>(1 + c.draft_tokens, window);
            if (rows >= 2) {
                RowSpan span;
                span.request = c.request;
                span.slot = c.slot;
                span.pos0 = c.pos;
                span.rows = rows;
                span.row0 = verify_rows;
                verify_spans.push_back(span);
                verify_rows += rows;
                budget -= rows;
                continue;
            }
        }
        RowSpan span;
        span.request = c.request;
        span.slot = c.slot;
        span.pos0 = c.pos;
        span.rows = 1;
        span.row0 = decode_rows;
        decode_spans.push_back(span);
        decode_rows += 1;
        budget -= 1;
    }
    if (!decode_spans.empty()) {
        const RoundPlan base = make_batch_round(RoundKind::Decode, decode_spans, decode_rows, devices.layers());
        for (RoundPlan& r : expand_over_devices(base, devices)) tick.rounds.push_back(std::move(r));
    }
    if (!verify_spans.empty()) {
        const RoundPlan base = make_batch_round(RoundKind::Verify, verify_spans, verify_rows, devices.layers());
        for (RoundPlan& r : expand_over_devices(base, devices)) tick.rounds.push_back(std::move(r));
    }
    return tick;
}

void consume_prefill(RequestCursor& cursor, int64_t rows) {
    if (rows <= 0 || cursor.prefill_left <= 0) return;
    const int64_t consumed = std::min(rows, cursor.prefill_left);
    cursor.prefill_left -= consumed;
    cursor.pos += consumed;
}

void commit_generated(RequestCursor& cursor, int64_t committed_rows) {
    if (committed_rows > 0) cursor.pos += committed_rows;
    cursor.draft_tokens = 0;
}

}  // namespace strata::compute
