// Host-only regression tests for the compute scheduling plan (include/strata/compute/plan.hpp).
//
// These tests do not need a device, a model pack or the ACE runtime: they pin the scheduling facts that the
// executors share (model-independent layer topology, block stage masks, single-request round plans, multi-device
// placement and multi-request batch ticks) so later kernel or executor work cannot silently change state
// ordinals, block stage order, row accounting or per-request/per-device placement.
#include "strata/compute/plan.hpp"
#include "strata/scheduler/prefill_plan.hpp"
#include "strata/compute/block_common.hpp"
#include "strata/graph/graph.hpp"
#include "strata/compute/op_binding.hpp"
#include "strata/memory/arena.hpp"
#include "strata/memory/session_layout.hpp"
#include "strata/memory/kv_store.hpp"
#include "strata/memory/workspace.hpp"
#include "strata/model/tensor_role.hpp"
#include "../../src/modules/qwen4/block_runner.hpp"
#include "../../src/modules/qwen4/runtime_config.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <set>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fails;                                                             \
        }                                                                          \
    } while (0)

using namespace strata::compute;

constexpr bool old_run_stage(LayerStage stage, int half, int stage_prefix) {
    const bool mixer = stage == LayerStage::GrAttnRead || stage == LayerStage::Mixer ||
                       stage == LayerStage::GrAttnWrite;
    const int need = static_cast<int>(stage) + 1;
    if (stage_prefix > 0) return stage_prefix >= need;
    return mixer ? (half == 0 || half == 1) : (half == 0 || half == 2);
}

ModelSpec small_model(int64_t layers = 24) {
    ModelSpec m;
    m.layers = layers;
    m.hidden = 1024;
    m.vocab = 32000;
    for (int64_t l = 0; l < layers; ++l) {
        LayerSpec ls;
        ls.state = (l % 3 == 2) ? StateKind::PagedKv : StateKind::Recurrent;
        if (l == 1) ls.hooks |= hook_bit(LayerHook::Ple);
        m.per_layer.push_back(ls);
    }
    return m;
}


void test_model_semantics() {
    strata::core::ModelGeometry g{};
    g.n_layers = 8;
    g.n_embd = 2048;
    g.n_vocab = 1000;
    g.n_expert = 0;
    g.n_expert_used = 0;
    g.hc = 0;
    g.hc_lr = 0;
    g.qsa_interval = 4;
    const ModelSpec spec = model_spec_from_geometry(g, {1});
    const ModelTopology topo(spec);
    CHECK(topo.layers() == 8);
    CHECK(topo.layers(MixerKind::Qsa) == 2);
    CHECK(topo.layers(MixerKind::Gdn) == 6);
    CHECK(topo.layer(0).is_gdn() && topo.layer(0).is_recurrent());
    CHECK(topo.layer(3).is_qsa() && topo.layer(3).is_paged_kv());
    CHECK(topo.layer(7).is_qsa());
    CHECK(topo.layer(1).has_hook(LayerHook::Ple));
    CHECK(!topo.layer(0).has_hook(LayerHook::Ple));
    CHECK(topo.count_before(7, MixerKind::Qsa) == 1);
    CHECK(topo.count_before(3, MixerKind::Gdn) == 3);
    CHECK(topo.spec().layer_spec(3).is_qsa());

    using strata::model::TensorRole;
    using strata::model::classify_tensor_role;
    CHECK(classify_tensor_role("blk.0.ssm_out.weight") == TensorRole::StateOut);
    CHECK(classify_tensor_role("blk.3.ffn_gate_shexp.weight") == TensorRole::SharedGate);
    CHECK(classify_tensor_role("blk.3.ffn_up_shexp.weight") == TensorRole::SharedUp);
    CHECK(classify_tensor_role("blk.3.attn_qkv.weight") == TensorRole::MixerQkv);
    CHECK(classify_tensor_role("blk.3.attn_gate.weight") == TensorRole::MixerGate);
    CHECK(classify_tensor_role("blk.3.attn_q.weight") == TensorRole::QsaProjection);
    CHECK(classify_tensor_role("blk.3.attn_output.weight") == TensorRole::QsaProjection);
    CHECK(classify_tensor_role("blk.3.unknown.weight") == TensorRole::Unknown);
    CHECK(classify_tensor_role("other.3.attn_qkv.weight") == TensorRole::Unknown);

    // Module composition follows the layer mixers plus model features (hyper-connections, MoE, shared expert, PLE).
    strata::core::ModelGeometry moe = g;
    moe.n_expert = 8;
    moe.n_expert_used = 2;
    moe.n_ff_shexp = 640;
    moe.hc = 4;
    moe.hc_lr = 320;
    const ModelDesc desc = model_desc_from_geometry(moe, {1});
    const ModelTopology moe_topo(desc.spec);
    CHECK(desc.spec.is_moe() && desc.spec.has_hyper_connections());
    CHECK(desc.spec.shared_expert);
    CHECK(desc.state.recurrent_floats == moe.ssm_state_size * moe.ssm_v_heads * moe.ssm_state_size);
    CHECK(desc.state.conv_floats == moe.ssm_conv_channels * (moe.ssm_d_conv - 1));
    const LayerSlot gdn_slot = moe_topo.layer(0);
    CHECK(gdn_slot.has_module(ModuleKind::HyperConnection));
    CHECK(gdn_slot.has_module(ModuleKind::GdnMixer));
    CHECK(!gdn_slot.has_module(ModuleKind::QsaMixer));
    CHECK(gdn_slot.has_module(ModuleKind::MoeFfn));
    CHECK(gdn_slot.has_module(ModuleKind::SharedExpert));
    CHECK(!gdn_slot.has_module(ModuleKind::PleUpdate));
    const LayerSlot qsa_slot = moe_topo.layer(3);
    CHECK(qsa_slot.has_module(ModuleKind::QsaMixer));
    CHECK(!qsa_slot.has_module(ModuleKind::GdnMixer));
    CHECK(moe_topo.layer(1).has_module(ModuleKind::PleUpdate));
    // Nested modules are a superset of the plain model (no hc/moe/shared).
    const ModelTopology plain_topo(model_spec_from_geometry(g));
    CHECK(!plain_topo.layer(0).has_module(ModuleKind::MoeFfn));
    CHECK(!plain_topo.layer(0).has_module(ModuleKind::SharedExpert));
    CHECK(!plain_topo.layer(0).has_module(ModuleKind::HyperConnection));

    // The allocation-free slot helper must match the full topology for every geometry shape.
    for (int64_t l = -2; l < 12; ++l) {
        const LayerSlot fast = layer_slot_from_geometry(moe, l);
        const LayerSlot slow = moe_topo.layer(l);
        CHECK(fast.layer == slow.layer);
        CHECK(fast.state == slow.state);
        CHECK(fast.mixer == slow.mixer);
        CHECK(fast.state_ord == slow.state_ord);
        CHECK(fast.hooks == slow.hooks);
        CHECK(fast.modules == slow.modules);
    }
}

void test_generic_topology() {
    // Explicit per-layer schedule: a hybrid model with recurrent, paged-KV and stateless layers.
    ModelSpec spec;
    spec.layers = 12;
    spec.hidden = 1024;
    spec.vocab = 32000;
    spec.experts = 64;
    spec.experts_used = 4;
    spec.per_layer.resize(12);
    for (int64_t l = 0; l < 12; ++l) {
        LayerSpec ls;
        ls.state = StateKind::Recurrent;
        if (l == 0 || l == 5) ls.state = StateKind::PagedKv;
        if (l == 3) ls.state = StateKind::None;
        if (l == 2) ls.hooks |= hook_bit(LayerHook::Ple);
        if (l == 5) ls.hooks |= hook_bit(LayerHook::Ple);
        spec.per_layer[static_cast<size_t>(l)] = ls;
    }
    const ModelTopology topo(spec);
    CHECK(topo.layers() == 12);
    CHECK(topo.layers(StateKind::PagedKv) == 2);
    CHECK(topo.layers(StateKind::Recurrent) == 9);
    CHECK(topo.layers(StateKind::None) == 1);
    CHECK(topo.hidden() == 1024);
    CHECK(topo.vocab() == 32000);
    CHECK(topo.experts() == 64);
    CHECK(topo.experts_used() == 4);
    CHECK(topo.is_moe());

    int64_t rec_seen = 0, kv_seen = 0, ple_seen = 0;
    for (int64_t l = 0; l < 12; ++l) {
        const LayerSlot slot = topo.layer(l);
        const LayerSpec ls = spec.per_layer[static_cast<size_t>(l)];
        CHECK(slot.layer == l);
        CHECK(slot.state == ls.state);
        CHECK(slot.hooks == ls.hooks);
        CHECK(slot.is_paged_kv() == (ls.state == StateKind::PagedKv));
        CHECK(slot.is_recurrent() == (ls.state == StateKind::Recurrent));
        CHECK(slot.has_hook(LayerHook::Ple) == ls.has_hook(LayerHook::Ple));
        if (slot.state == StateKind::PagedKv) {
            CHECK(slot.state_ord == kv_seen);
            CHECK(slot.state_ord == topo.count_before(l, StateKind::PagedKv));
            ++kv_seen;
        } else if (slot.state == StateKind::Recurrent) {
            CHECK(slot.state_ord == rec_seen);
            CHECK(slot.state_ord == topo.count_before(l, StateKind::Recurrent));
            ++rec_seen;
        } else {
            CHECK(slot.state_ord == -1);
            CHECK(topo.count_before(l, StateKind::None) == (l > 3 ? 1 : 0));
        }
        if (slot.has_hook(LayerHook::Ple)) ++ple_seen;
    }
    CHECK(rec_seen == 9 && kv_seen == 2 && ple_seen == 2);
    CHECK(topo.count_before(-5, StateKind::Recurrent) == 0);
    CHECK(topo.count_before(1000, StateKind::PagedKv) == 2);
    CHECK(topo.count_before(1000, StateKind::Recurrent) == 9);
    CHECK(topo.count_before(1000, StateKind::None) == 1);
    const LayerSlot out = topo.layer(99);
    CHECK(out.state == StateKind::None && out.state_ord == -1 && out.hooks == 0);

    // per_layer shorter than layers falls back to default_layer; empty per_layer means all default.
    ModelSpec dense;
    dense.layers = 6;
    dense.default_layer.state = StateKind::PagedKv;
    dense.per_layer.resize(2);
    dense.per_layer[0].state = StateKind::Recurrent;
    dense.per_layer[1].state = StateKind::Recurrent;
    const ModelTopology dense_topo(dense);
    CHECK(dense_topo.layers(StateKind::Recurrent) == 2);
    CHECK(dense_topo.layers(StateKind::PagedKv) == 4);
    CHECK(dense_topo.layer(0).state_ord == 0);
    CHECK(dense_topo.layer(1).state_ord == 1);
    CHECK(dense_topo.layer(2).is_paged_kv() && dense_topo.layer(2).state_ord == 0);
    CHECK(dense_topo.layer(5).is_paged_kv() && dense_topo.layer(5).state_ord == 3);
    CHECK(!dense_topo.is_moe());

    // An empty model is valid and has no slots.
    ModelSpec empty;
    const ModelTopology empty_topo(empty);
    CHECK(empty_topo.layers() == 0);
    CHECK(empty_topo.layers(StateKind::Recurrent) == 0);
    CHECK(empty_topo.count_before(3, StateKind::PagedKv) == 0);
    CHECK(empty_topo.layer(0).state == StateKind::None);
}

void test_geometry_adapter() {
    strata::core::ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    g.qsa_interval = 4;
    g.n_vocab = 248320;
    g.n_expert = 256;
    g.n_expert_used = 8;
    const ModelSpec spec = model_spec_from_geometry(g);
    const ModelTopology topo(spec);
    CHECK(spec.layers == 40);
    CHECK(spec.hidden == 2048);
    CHECK(spec.vocab == 248320);
    CHECK(spec.experts == 256 && spec.experts_used == 8);
    CHECK(topo.layers(StateKind::PagedKv) == 10);
    CHECK(topo.layers(StateKind::Recurrent) == 30);
    int64_t kv_seen = 0, rec_seen = 0, ple_seen = 0;
    for (int64_t l = 0; l < 40; ++l) {
        const LayerSlot slot = topo.layer(l);
        const bool want_kv = strata::core::is_qsa_layer(g, l);
        CHECK(slot.is_paged_kv() == want_kv);
        CHECK(slot.is_recurrent() == !want_kv);
        if (want_kv) {
            CHECK(slot.state_ord == kv_seen);
            ++kv_seen;
        } else {
            CHECK(slot.state_ord == rec_seen);
            ++rec_seen;
        }
        CHECK(slot.has_hook(LayerHook::Ple) == (l == 1));
        if (slot.has_hook(LayerHook::Ple)) ++ple_seen;
    }
    CHECK(kv_seen == 10 && rec_seen == 30 && ple_seen == 1);

    // Explicit PLE layers override the default adapter choice.
    const ModelTopology no_ple(model_spec_from_geometry(g, {}));
    for (int64_t l = 0; l < 40; ++l) CHECK(!no_ple.layer(l).has_hook(LayerHook::Ple));
    const ModelTopology custom_ple(model_spec_from_geometry(g, {0, 39}));
    CHECK(custom_ple.layer(0).has_hook(LayerHook::Ple));
    CHECK(!custom_ple.layer(1).has_hook(LayerHook::Ple));
    CHECK(custom_ple.layer(39).has_hook(LayerHook::Ple));

    // Another shape (48 layers) and an all-attention schedule.
    strata::core::ModelGeometry g48 = g;
    g48.n_layers = 48;
    const ModelTopology t48(model_spec_from_geometry(g48));
    CHECK(t48.layers(StateKind::PagedKv) == 12);
    CHECK(t48.layers(StateKind::Recurrent) == 36);

    strata::core::ModelGeometry all_attn = g;
    all_attn.n_layers = 8;
    all_attn.qsa_interval = 1;
    const ModelTopology t_attn(model_spec_from_geometry(all_attn));
    CHECK(t_attn.layers(StateKind::PagedKv) == 8);
    CHECK(t_attn.layers(StateKind::Recurrent) == 0);
    for (int64_t l = 0; l < 8; ++l) CHECK(t_attn.layer(l).state_ord == l);
}

void test_stage_masks() {
    for (int half = -2; half <= 3; ++half) {
        for (int prefix = -2; prefix <= 7; ++prefix) {
            const StageMask mask = pre_stage_mask(half, prefix);
            for (const LayerStage s : {LayerStage::GrAttnRead, LayerStage::Mixer, LayerStage::GrAttnWrite,
                                      LayerStage::GrFfnRead, LayerStage::Router}) {
                const bool expected = prefix > 0 ? prefix >= static_cast<int>(s) + 1
                                                 : old_run_stage(s, half, prefix);
                CHECK(stage_enabled(mask, s) == expected);
            }
            CHECK(!stage_enabled(mask, LayerStage::Combine));
            CHECK(!stage_enabled(mask, LayerStage::GrFfnWrite));
        }
    }
    CHECK(pre_stage_mask(0, 0) == kPreStageMask);
    CHECK(pre_stage_mask(1, 0) ==
          (stage_bit(LayerStage::GrAttnRead) | stage_bit(LayerStage::Mixer) | stage_bit(LayerStage::GrAttnWrite)));
    CHECK(pre_stage_mask(2, 0) == (stage_bit(LayerStage::GrFfnRead) | stage_bit(LayerStage::Router)));
    CHECK(pre_stage_mask(0, 6) == kPreStageMask);
    CHECK(post_stage_mask() == (stage_bit(LayerStage::Combine) | stage_bit(LayerStage::GrFfnWrite)));

    std::set<std::string> names;
    for (int i = 0; i <= static_cast<int>(LayerStage::GrFfnWrite); ++i) {
        const char* name = stage_name(static_cast<LayerStage>(i));
        CHECK(name != nullptr && name[0] != '\0');
        names.insert(name);
    }
    CHECK(names.size() == 7);
}

void test_single_request_rounds() {
    const ModelSpec model = small_model(40);

    const auto chunks = plan_prefill_chunks(model, 10, 2500, 1024);
    CHECK(chunks.size() == 3);
    CHECK(chunks[0].kind == RoundKind::Prefill);
    CHECK(chunks[0].pos0 == 10 && chunks[0].rows == 1024);
    CHECK(chunks[1].pos0 == 1034 && chunks[1].rows == 1024);
    CHECK(chunks[2].pos0 == 2058 && chunks[2].rows == 452);
    int64_t covered = 0;
    for (const auto& c : chunks) {
        covered += c.rows;
        CHECK(c.device == 0);
        CHECK(c.layer_lo == 0 && c.layer_hi == 40);
        CHECK(c.spans.size() == 1);
        CHECK(c.spans[0].request == 0 && c.spans[0].slot == 0 && c.spans[0].row0 == 0);
        CHECK(c.spans[0].pos0 == c.pos0 && c.spans[0].rows == c.rows);
        CHECK(c.rows > 0 && c.rows <= 1024);
    }
    CHECK(covered == 2500);

    const auto one = plan_prefill_chunks(model, 0, 128, 0);
    CHECK(one.size() == 1 && one[0].pos0 == 0 && one[0].rows == 128);
    CHECK(plan_prefill_chunks(model, 0, 0, 1024).empty());
    CHECK(plan_prefill_chunks(model, 5, -3, 1024).empty());

    const auto slice = plan_prefill_chunks(model, 7, 10, 4, 8, 20);
    CHECK(slice.size() == 3);
    CHECK(slice[0].layer_lo == 8 && slice[0].layer_hi == 20);
    CHECK(slice[2].pos0 == 15 && slice[2].rows == 2);

    const auto clamped = plan_prefill_chunks(model, 0, 4, 8, -3, 100);
    CHECK(clamped.size() == 1 && clamped[0].layer_lo == 0 && clamped[0].layer_hi == 40);
    const auto inverted = plan_prefill_chunks(model, 0, 4, 8, 30, 10);
    CHECK(inverted.size() == 1 && inverted[0].layer_lo == 30 && inverted[0].layer_hi == 30);

    const RoundPlan dec = plan_decode_round(model, 123);
    CHECK(dec.kind == RoundKind::Decode && dec.pos0 == 123 && dec.rows == 1);
    CHECK(dec.layer_lo == 0 && dec.layer_hi == 40 && dec.spans.size() == 1);
    CHECK(dec.spans[0].pos0 == 123 && dec.spans[0].rows == 1);
    const RoundPlan sub = plan_decode_round(model, 5, 8, 16);
    CHECK(sub.layer_lo == 8 && sub.layer_hi == 16);

    const RoundPlan v0 = plan_verify_round(model, 100, 0);
    CHECK(v0.kind == RoundKind::Verify && v0.pos0 == 100 && v0.rows == 1);
    const RoundPlan v5 = plan_verify_round(model, 100, 5);
    CHECK(v5.rows == 6 && v5.spans.size() == 1 && v5.spans[0].rows == 6);
    const RoundPlan capped = plan_verify_round(model, 100, 50, 8);
    CHECK(capped.rows == 8);
    const RoundPlan long_window = plan_verify_round(model, 100, 15, strata::kernels::kWindowMaxT);
    CHECK(long_window.rows == strata::kernels::kWindowMaxT);
    CHECK(plan_verify_round(model, 100, -3).rows == 1);
    CHECK(plan_verify_round(model, 100, 5, 0).rows == 1);
    const RoundPlan vslice = plan_verify_round(model, 7, 3, 8, 4, 12);
    CHECK(vslice.layer_lo == 4 && vslice.layer_hi == 12 && vslice.rows == 4);

    const RoundPlan draft = plan_draft_round(model, 77, 6);
    CHECK(draft.kind == RoundKind::Draft && draft.pos0 == 77 && draft.rows == 6);
    CHECK(draft.spans.size() == 1 && draft.spans[0].rows == 6);
    const RoundPlan empty_draft = plan_draft_round(model, 77, -1);
    CHECK(empty_draft.kind == RoundKind::Draft && empty_draft.rows == 0);
}

void test_device_topology() {
    const DeviceTopology single = DeviceTopology::single(40);
    CHECK(single.mode() == DeviceMode::Single && single.layers() == 40 && single.valid());
    CHECK(single.shards().size() == 1);
    CHECK(single.shards()[0].device == 0 && single.shards()[0].layer_lo == 0 && single.shards()[0].layer_hi == 40);
    CHECK(single.devices() == std::vector<DeviceId>{0});
    CHECK(single.devices_for_layer(0) == std::vector<DeviceId>{0});
    CHECK(single.devices_for_layer(39) == std::vector<DeviceId>{0});
    CHECK(single.devices_for_layer(40).empty());
    CHECK(DeviceTopology::single(40, 3).shards()[0].device == 3);
    CHECK(!DeviceTopology::single(0).valid());

    const DeviceTopology p2 = DeviceTopology::pipeline(40, {0, 1});
    CHECK(p2.mode() == DeviceMode::Pipeline && p2.valid());
    CHECK(p2.shards().size() == 2);
    CHECK(p2.shards()[0].device == 0 && p2.shards()[0].layer_lo == 0 && p2.shards()[0].layer_hi == 20);
    CHECK(p2.shards()[1].device == 1 && p2.shards()[1].layer_lo == 20 && p2.shards()[1].layer_hi == 40);
    CHECK(p2.devices() == (std::vector<DeviceId>{0, 1}));
    CHECK(p2.devices_for_layer(19) == std::vector<DeviceId>{0});
    CHECK(p2.devices_for_layer(20) == std::vector<DeviceId>{1});

    const DeviceTopology p3 = DeviceTopology::pipeline(40, {2, 5, 7});
    CHECK(p3.valid() && p3.shards().size() == 3);
    CHECK(p3.shards()[0].device == 2 && p3.shards()[0].layer_lo == 0 && p3.shards()[0].layer_hi == 14);
    CHECK(p3.shards()[1].device == 5 && p3.shards()[1].layer_lo == 14 && p3.shards()[1].layer_hi == 27);
    CHECK(p3.shards()[2].device == 7 && p3.shards()[2].layer_lo == 27 && p3.shards()[2].layer_hi == 40);
    CHECK(p3.devices_for_layer(13) == std::vector<DeviceId>{2});
    CHECK(p3.devices_for_layer(14) == std::vector<DeviceId>{5});
    CHECK(p3.devices_for_layer(27) == std::vector<DeviceId>{7});

    // More devices than layers / duplicate devices: only usable unique devices are kept.
    const DeviceTopology p2_of_3 = DeviceTopology::pipeline(2, {0, 1, 2});
    CHECK(p2_of_3.valid() && p2_of_3.shards().size() == 2);
    CHECK(p2_of_3.shards()[0].layer_hi == 1 && p2_of_3.shards()[1].layer_lo == 1);
    const DeviceTopology dedup = DeviceTopology::pipeline(40, {0, 0, 1});
    CHECK(dedup.valid() && dedup.shards().size() == 2);
    CHECK(dedup.devices() == (std::vector<DeviceId>{0, 1}));
    CHECK(!DeviceTopology::pipeline(0, {0}).valid());
    CHECK(!DeviceTopology::pipeline(40, {}).valid());

    const DeviceTopology ep = DeviceTopology::expert_parallel(40, {0, 1, 2, 3});
    CHECK(ep.mode() == DeviceMode::ExpertParallel && ep.valid());
    CHECK(ep.shards().size() == 4);
    for (const DeviceShard& s : ep.shards()) CHECK(s.layer_lo == 0 && s.layer_hi == 40);
    CHECK(ep.devices() == (std::vector<DeviceId>{0, 1, 2, 3}));
    CHECK(ep.devices_for_layer(17) == (std::vector<DeviceId>{0, 1, 2, 3}));
    CHECK(DeviceTopology::expert_parallel(40, {0, 0, 1}).shards().size() == 2);
    CHECK(!DeviceTopology::expert_parallel(0, {0}).valid());
    CHECK(!DeviceTopology::expert_parallel(40, {}).valid());
    CHECK(!DeviceTopology().valid());

    // expand_over_devices: pipeline shards carry layer ranges and a dependency chain.
    RoundPlan base = plan_decode_round(small_model(40), 12);
    const auto expanded_p = expand_over_devices(base, p2);
    CHECK(expanded_p.size() == 2);
    CHECK(expanded_p[0].device == 0 && expanded_p[0].layer_lo == 0 && expanded_p[0].layer_hi == 20);
    CHECK(expanded_p[0].depends_on.empty());
    CHECK(expanded_p[1].device == 1 && expanded_p[1].layer_lo == 20 && expanded_p[1].layer_hi == 40);
    CHECK(expanded_p[1].depends_on == std::vector<DeviceId>{0});
    for (const auto& r : expanded_p) {
        CHECK(r.kind == RoundKind::Decode && r.pos0 == 12 && r.rows == 1);
        CHECK(r.spans.size() == 1 && r.spans[0].pos0 == 12);
    }

    // A base range narrower than the model intersects each shard.
    RoundPlan mid = plan_decode_round(small_model(40), 3, 10, 30);
    const auto clipped = expand_over_devices(mid, p2);
    CHECK(clipped.size() == 2);
    CHECK(clipped[0].layer_lo == 10 && clipped[0].layer_hi == 20 && clipped[0].depends_on.empty());
    CHECK(clipped[1].layer_lo == 20 && clipped[1].layer_hi == 30);
    CHECK(clipped[1].depends_on == std::vector<DeviceId>{0});

    const auto expanded_ep = expand_over_devices(base, ep);
    CHECK(expanded_ep.size() == 4);
    for (const auto& r : expanded_ep) {
        CHECK(r.layer_lo == 0 && r.layer_hi == 40 && r.depends_on.empty());
        CHECK(r.rows == 1 && r.spans.size() == 1);
    }
    CHECK(expand_over_devices(base, DeviceTopology()).empty());
}

void test_multi_request_scheduling() {
    const DeviceTopology single = DeviceTopology::single(40);
    SchedulePolicy policy;
    policy.prefill_chunk = 64;
    policy.prefill_rows = 200;
    policy.decode_rows = 32;

    std::vector<RequestCursor> cursors;
    cursors.push_back(RequestCursor{/*request=*/1, /*slot=*/0, /*pos=*/0, /*prefill_left=*/100, /*draft=*/0, true});
    cursors.push_back(RequestCursor{2, 1, 0, 50, 0, true});
    cursors.push_back(RequestCursor{3, 2, 10, 0, 0, true});

    const TickPlan t1 = plan_tick(cursors, policy, single);
    CHECK(t1.rounds.size() == 2);
    CHECK(t1.rounds[0].kind == RoundKind::Prefill && t1.rounds[0].device == 0);
    CHECK(t1.rounds[0].rows == 114);
    CHECK(t1.rounds[0].pos0 == 0);
    CHECK(t1.rounds[0].spans.size() == 2);
    CHECK(t1.rounds[0].spans[0].request == 1 && t1.rounds[0].spans[0].slot == 0);
    CHECK(t1.rounds[0].spans[0].pos0 == 0 && t1.rounds[0].spans[0].rows == 64 && t1.rounds[0].spans[0].row0 == 0);
    CHECK(t1.rounds[0].spans[1].request == 2 && t1.rounds[0].spans[1].slot == 1);
    CHECK(t1.rounds[0].spans[1].pos0 == 0 && t1.rounds[0].spans[1].rows == 50 && t1.rounds[0].spans[1].row0 == 64);
    CHECK(t1.rounds[1].kind == RoundKind::Decode && t1.rounds[1].rows == 1);
    CHECK(t1.rounds[1].spans.size() == 1);
    CHECK(t1.rounds[1].spans[0].request == 3 && t1.rounds[1].spans[0].slot == 2);
    CHECK(t1.rounds[1].spans[0].pos0 == 10 && t1.rounds[1].spans[0].rows == 1);
    CHECK(t1.rows(RoundKind::Prefill) == 114);
    CHECK(t1.rows(RoundKind::Decode) == 1);
    CHECK(t1.rows(RoundKind::Verify) == 0);
    CHECK(!t1.empty());

    // Advance cursors as an executor would after committing t1.
    consume_prefill(cursors[0], 64);
    consume_prefill(cursors[1], 50);
    CHECK(cursors[0].prefill_left == 36 && cursors[0].pos == 64);
    CHECK(cursors[1].prefill_left == 0 && cursors[1].pos == 50);

    const TickPlan t2 = plan_tick(cursors, policy, single);
    CHECK(t2.rounds.size() == 2);
    CHECK(t2.rounds[0].kind == RoundKind::Prefill && t2.rounds[0].rows == 36);
    CHECK(t2.rounds[0].spans.size() == 1 && t2.rounds[0].spans[0].request == 1);
    CHECK(t2.rounds[0].spans[0].pos0 == 64 && t2.rounds[0].spans[0].rows == 36);
    CHECK(t2.rounds[1].kind == RoundKind::Decode && t2.rounds[1].rows == 2);
    CHECK(t2.rounds[1].spans.size() == 2);
    CHECK(t2.rounds[1].spans[0].request == 2 && t2.rounds[1].spans[0].slot == 1);
    CHECK(t2.rounds[1].spans[0].pos0 == 50 && t2.rounds[1].spans[0].row0 == 0);
    CHECK(t2.rounds[1].spans[1].request == 3 && t2.rounds[1].spans[1].slot == 2);
    CHECK(t2.rounds[1].spans[1].pos0 == 10 && t2.rounds[1].spans[1].row0 == 1);

    consume_prefill(cursors[0], 36);
    commit_generated(cursors[1], 1);
    commit_generated(cursors[2], 1);
    CHECK(cursors[0].prefill_left == 0 && cursors[0].pos == 100);
    CHECK(cursors[1].pos == 51 && cursors[1].prefill_left == 0);
    CHECK(cursors[2].pos == 11);

    const TickPlan t3 = plan_tick(cursors, policy, single);
    CHECK(t3.rounds.size() == 1 && t3.rounds[0].kind == RoundKind::Decode);
    CHECK(t3.rounds[0].rows == 3 && t3.rounds[0].spans.size() == 3);
    CHECK(t3.rounds[0].spans[0].request == 1 && t3.rounds[0].spans[0].slot == 0 &&
          t3.rounds[0].spans[0].pos0 == 100 && t3.rounds[0].spans[0].row0 == 0);
    CHECK(t3.rounds[0].spans[1].request == 2 && t3.rounds[0].spans[1].slot == 1 &&
          t3.rounds[0].spans[1].pos0 == 51 && t3.rounds[0].spans[1].row0 == 1);
    CHECK(t3.rounds[0].spans[2].request == 3 && t3.rounds[0].spans[2].slot == 2 &&
          t3.rounds[0].spans[2].pos0 == 11 && t3.rounds[0].spans[2].row0 == 2);
    CHECK(t3.rows(RoundKind::Prefill) == 0);
    CHECK(t3.rows(RoundKind::Decode) == 3);

    // Prefill row budget splits requests and preserves FIFO order.
    std::vector<RequestCursor> ps = {
        RequestCursor{10, 0, 0, 10, 0, true},
        RequestCursor{11, 1, 0, 10, 0, true},
        RequestCursor{12, 2, 0, 10, 0, true},
    };
    SchedulePolicy split;
    split.prefill_chunk = 8;
    split.prefill_rows = 15;
    split.decode_rows = 4;
    const TickPlan s1 = plan_tick(ps, split, single);
    CHECK(s1.rounds.size() == 1 && s1.rounds[0].kind == RoundKind::Prefill && s1.rounds[0].rows == 15);
    CHECK(s1.rounds[0].spans.size() == 2);
    CHECK(s1.rounds[0].spans[0].request == 10 && s1.rounds[0].spans[0].rows == 8);
    CHECK(s1.rounds[0].spans[1].request == 11 && s1.rounds[0].spans[1].rows == 7 &&
          s1.rounds[0].spans[1].row0 == 8);
    consume_prefill(ps[0], 8);
    consume_prefill(ps[1], 7);
    const TickPlan s2 = plan_tick(ps, split, single);
    CHECK(s2.rounds.size() == 1 && s2.rounds[0].rows == 13);   // 2 + 3 + 8
    CHECK(s2.rounds[0].spans.size() == 3);
    CHECK(s2.rounds[0].spans[0].request == 10 && s2.rounds[0].spans[0].rows == 2);
    CHECK(s2.rounds[0].spans[1].request == 11 && s2.rounds[0].spans[1].rows == 3 &&
          s2.rounds[0].spans[1].row0 == 2);
    CHECK(s2.rounds[0].spans[2].request == 12 && s2.rounds[0].spans[2].rows == 8 &&
          s2.rounds[0].spans[2].row0 == 5);

    // Inactive requests and zero budgets are ignored.
    std::vector<RequestCursor> mixed = {
        RequestCursor{20, 0, 0, 0, 0, false},
        RequestCursor{21, 1, 4, 0, 0, true},
    };
    SchedulePolicy small;
    small.decode_rows = 1;
    const TickPlan m = plan_tick(mixed, small, single);
    CHECK(m.rounds.size() == 1 && m.rounds[0].rows == 1 && m.rounds[0].spans.size() == 1);
    CHECK(m.rounds[0].spans[0].request == 21 && m.rounds[0].spans[0].pos0 == 4);
    SchedulePolicy zero = small;
    zero.decode_rows = 0;
    CHECK(plan_tick(mixed, zero, single).empty());
    SchedulePolicy only_prefill = small;
    only_prefill.decode_rows = 0;
    only_prefill.prefill_rows = 4;
    only_prefill.prefill_chunk = 8;
    std::vector<RequestCursor> pc = {RequestCursor{30, 0, 0, 10, 0, true}};
    const TickPlan pp = plan_tick(pc, only_prefill, single);
    CHECK(pp.rounds.size() == 1 && pp.rounds[0].kind == RoundKind::Prefill && pp.rounds[0].rows == 4);
}

void test_verify_and_drafts() {
    const DeviceTopology single = DeviceTopology::single(40);
    SchedulePolicy policy;
    policy.prefill_rows = 0;
    policy.decode_rows = 32;
    policy.verify = true;
    policy.max_verify_window = 8;

    std::vector<RequestCursor> cs = {
        RequestCursor{1, 0, 5, 0, 3, true},
        RequestCursor{2, 1, 7, 0, 0, true},
    };
    const TickPlan t = plan_tick(cs, policy, single);
    CHECK(t.rounds.size() == 2);
    // Decode rounds are emitted before verify rounds in the tick grouping.
    const RoundPlan* dec = nullptr;
    const RoundPlan* ver = nullptr;
    for (const auto& r : t.rounds) {
        if (r.kind == RoundKind::Decode) dec = &r;
        if (r.kind == RoundKind::Verify) ver = &r;
    }
    CHECK(dec != nullptr && ver != nullptr);
    CHECK(dec->rows == 1 && dec->spans.size() == 1);
    CHECK(dec->spans[0].request == 2 && dec->spans[0].slot == 1 && dec->spans[0].pos0 == 7);
    CHECK(ver->rows == 4 && ver->spans.size() == 1);
    CHECK(ver->spans[0].request == 1 && ver->spans[0].slot == 0 && ver->spans[0].pos0 == 5);
    CHECK(ver->pos0 == 5 && ver->spans[0].rows == 4);
    CHECK(t.rows(RoundKind::Verify) == 4);

    // verify disabled: drafts are ignored and the request decodes one row.
    policy.verify = false;
    const TickPlan t_off = plan_tick({cs[0]}, policy, single);
    CHECK(t_off.rounds.size() == 1 && t_off.rounds[0].kind == RoundKind::Decode &&
          t_off.rounds[0].rows == 1);

    // max_verify_window caps 1 + drafts.
    policy.verify = true;
    policy.max_verify_window = 4;
    std::vector<RequestCursor> c10 = {RequestCursor{3, 2, 9, 0, 10, true}};
    const TickPlan t_cap = plan_tick(c10, policy, single);
    CHECK(t_cap.rounds.size() == 1 && t_cap.rounds[0].kind == RoundKind::Verify &&
          t_cap.rounds[0].rows == 4);

    // The decode row budget caps verify windows; a budget of one falls back to plain decode.
    policy.max_verify_window = 8;
    policy.decode_rows = 3;
    const TickPlan t_budget = plan_tick({cs[0]}, policy, single);
    CHECK(t_budget.rounds.size() == 1 && t_budget.rounds[0].kind == RoundKind::Verify &&
          t_budget.rounds[0].rows == 3);
    policy.decode_rows = 1;
    const TickPlan t_tiny = plan_tick({cs[0]}, policy, single);
    CHECK(t_tiny.rounds.size() == 1 && t_tiny.rounds[0].kind == RoundKind::Decode &&
          t_tiny.rounds[0].rows == 1);

    // commit_generated advances the cursor and clears the drafts.
    RequestCursor c = cs[0];
    commit_generated(c, 3);
    CHECK(c.pos == 8 && c.draft_tokens == 0 && c.prefill_left == 0);
    commit_generated(c, 0);
    CHECK(c.pos == 8 && c.draft_tokens == 0);
}

void test_multi_device_scheduling() {
    SchedulePolicy policy;
    policy.prefill_chunk = 8;
    policy.prefill_rows = 16;
    policy.decode_rows = 8;
    policy.verify = true;
    policy.max_verify_window = 4;

    std::vector<RequestCursor> cs = {
        RequestCursor{1, 0, 0, 10, 0, true},   // prefill
        RequestCursor{2, 1, 5, 0, 2, true},    // verify window (3 rows)
    };

    const DeviceTopology p2 = DeviceTopology::pipeline(40, {0, 1});
    const TickPlan t = plan_tick(cs, policy, p2);
    CHECK(t.rounds.size() == 4);
    // Prefill expands to device 0 then device 1; verify expands the same way.
    CHECK(t.rounds[0].kind == RoundKind::Prefill && t.rounds[0].device == 0);
    CHECK(t.rounds[0].layer_lo == 0 && t.rounds[0].layer_hi == 20 && t.rounds[0].depends_on.empty());
    CHECK(t.rounds[1].kind == RoundKind::Prefill && t.rounds[1].device == 1);
    CHECK(t.rounds[1].layer_lo == 20 && t.rounds[1].layer_hi == 40);
    CHECK(t.rounds[1].depends_on == std::vector<DeviceId>{0});
    CHECK(t.rounds[2].kind == RoundKind::Verify && t.rounds[2].device == 0);
    CHECK(t.rounds[2].layer_lo == 0 && t.rounds[2].layer_hi == 20 && t.rounds[2].rows == 3);
    CHECK(t.rounds[3].kind == RoundKind::Verify && t.rounds[3].device == 1);
    CHECK(t.rounds[3].layer_lo == 20 && t.rounds[3].layer_hi == 40 && t.rounds[3].rows == 3);
    CHECK(t.rounds[3].depends_on == std::vector<DeviceId>{0});
    // Spans are shared across the pipeline shards of one logical round.
    CHECK(t.rounds[0].rows == 8 && t.rounds[1].rows == 8);
    CHECK(t.rounds[0].spans.size() == 1 && t.rounds[1].spans.size() == 1);
    CHECK(t.rounds[0].spans[0].request == 1 && t.rounds[0].spans[0].slot == 0 &&
          t.rounds[0].spans[0].pos0 == 0 && t.rounds[0].spans[0].rows == 8);
    CHECK(t.rounds[1].spans[0].request == 1 && t.rounds[1].spans[0].rows == 8);
    CHECK(t.rounds[2].spans[0].request == 2 && t.rounds[2].spans[0].pos0 == 5 &&
          t.rounds[2].spans[0].rows == 3);
    CHECK(t.rounds[3].spans[0].request == 2 && t.rounds[3].spans[0].rows == 3);
    // TickPlan::rows is device-expanded work.
    CHECK(t.rows(RoundKind::Prefill) == 16);
    CHECK(t.rows(RoundKind::Verify) == 6);

    // Three-device uneven pipeline over 24 layers: 8 layers per device.
    const DeviceTopology p3 = DeviceTopology::pipeline(24, {0, 1, 2});
    const TickPlan t3 = plan_tick({RequestCursor{5, 3, 20, 0, 0, true}}, policy, p3);
    CHECK(t3.rounds.size() == 3);
    for (size_t i = 0; i < 3; ++i) {
        CHECK(t3.rounds[i].device == i);
        CHECK(t3.rounds[i].layer_lo == static_cast<int64_t>(i) * 8);
        CHECK(t3.rounds[i].layer_hi == static_cast<int64_t>(i + 1) * 8);
        if (i == 0) CHECK(t3.rounds[i].depends_on.empty());
        else CHECK(t3.rounds[i].depends_on == std::vector<DeviceId>{static_cast<DeviceId>(i - 1)});
    }

    // Expert parallel: every shard runs all layers and shares the same request rows.
    const DeviceTopology ep = DeviceTopology::expert_parallel(40, {0, 1, 2, 3});
    const TickPlan te = plan_tick({RequestCursor{7, 5, 30, 0, 0, true}}, policy, ep);
    CHECK(te.rounds.size() == 4);
    for (size_t i = 0; i < 4; ++i) {
        CHECK(te.rounds[i].kind == RoundKind::Decode);
        CHECK(te.rounds[i].device == i);
        CHECK(te.rounds[i].layer_lo == 0 && te.rounds[i].layer_hi == 40);
        CHECK(te.rounds[i].depends_on.empty());
        CHECK(te.rounds[i].rows == 1 && te.rounds[i].spans.size() == 1);
        CHECK(te.rounds[i].spans[0].request == 7 && te.rounds[i].spans[0].slot == 5);
    }
    // An invalid topology yields no rounds.
    CHECK(plan_tick(cs, policy, DeviceTopology()).empty());
}

// Phase 0 dependency guard: the static model layer must stay free of runtime/backend/kernel/core headers and
// environment reads; compute planning may depend on model/geometry but never on executors or backends.
void test_layer_boundaries() {
#ifndef STRATA_ENGINE_SOURCE_DIR
    return;
#else
    namespace fs = std::filesystem;
    const fs::path root = fs::path(STRATA_ENGINE_SOURCE_DIR) / "include" / "strata";
    auto read_lines = [](const fs::path& file, std::vector<std::string>& lines) {
        std::ifstream in(file);
        std::string line;
        while (std::getline(in, line)) lines.push_back(line);
    };
    auto check_file = [&](const fs::path& file, const std::vector<std::string>& forbidden,
                          const std::vector<std::string>& forbidden_substrings) {
        std::vector<std::string> lines;
        read_lines(file, lines);
        bool ok = true;
        for (const std::string& line : lines) {
            if (line.find("#include") != std::string::npos) {
                for (const std::string& prefix : forbidden) {
                    if (line.find(prefix) != std::string::npos) {
                        std::fprintf(stderr, "boundary violation: %s includes %s\n", file.string().c_str(),
                                     prefix.c_str());
                        ok = false;
                    }
                }
            }
            for (const std::string& needle : forbidden_substrings) {
                if (line.find(needle) != std::string::npos) {
                    std::fprintf(stderr, "boundary violation: %s contains %s\n", file.string().c_str(),
                                 needle.c_str());
                    ok = false;
                }
            }
        }
        CHECK(ok);
    };

    const fs::path model_dir = root / "model";
    std::error_code ec;
    size_t model_headers = 0;
    for (const auto& entry : fs::directory_iterator(model_dir, ec)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".hpp") continue;
        ++model_headers;
        check_file(entry.path(),
                   {"strata/ace/", "strata/backends/", "strata/kernels/", "strata/platform/", "strata/core/",
                    "strata/prefill/", "strata/scheduler/", "strata/execution/"},
                   {"getenv(", "std::getenv"});
    }
    CHECK(model_headers >= 2);
    CHECK(!ec);

    const fs::path graph_dir = root / "graph";
    size_t graph_headers = 0;
    for (const auto& entry : fs::directory_iterator(graph_dir, ec)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".hpp") continue;
        ++graph_headers;
        check_file(entry.path(),
                   {"strata/ace/", "strata/backends/", "strata/kernels/", "strata/platform/", "strata/core/",
                    "strata/prefill/", "strata/scheduler/", "strata/execution/"},
                   {"getenv(", "std::getenv"});
    }
    CHECK(graph_headers >= 1);
    CHECK(!ec);

    check_file(model_dir / "tensor_role.hpp", {"strata/"}, {"getenv("});
    check_file(root / "compute" / "plan.hpp",
               {"strata/ace/", "strata/backends/", "strata/core/layer.hpp", "strata/core/session.hpp",
                "strata/prefill/", "strata/execution/"},
               {"getenv("});
#endif
}

void test_graph_ir() {
    using namespace strata::graph;
    ModelSpec plain;
    plain.layers = 1;
    plain.default_layer.state = StateKind::Recurrent;
    plain.default_layer.mixer = MixerKind::Gdn;
    const ModelTopology plain_topo(plain);
    const CompiledGraph gdn_graph = build_block_graph(plain_topo.layer(0), plain);
    CHECK(!gdn_graph.empty());
    CHECK(validate(gdn_graph));
    std::vector<OpKind> kinds;
    for (const auto& op : gdn_graph.ops) kinds.push_back(op.kind);
    const std::vector<OpKind> expect_plain = {OpKind::GrRead, OpKind::GdnMixer, OpKind::GrWrite,
                                              OpKind::GrRead, OpKind::Ffn, OpKind::GrWrite};
    CHECK(kinds == expect_plain);

    ModelSpec hybrid;
    hybrid.layers = 1;
    hybrid.default_layer.state = StateKind::PagedKv;
    hybrid.default_layer.mixer = MixerKind::Qsa;
    hybrid.default_layer.hooks = hook_bit(LayerHook::Ple);
    hybrid.experts = 8;
    hybrid.experts_used = 2;
    hybrid.shared_expert = true;
    const ModelTopology hybrid_topo(hybrid);
    const CompiledGraph qsa_graph = build_block_graph(hybrid_topo.layer(0), hybrid, true);
    CHECK(!qsa_graph.empty());
    CHECK(validate(qsa_graph));
    kinds.clear();
    for (const auto& op : qsa_graph.ops) kinds.push_back(op.kind);
    const std::vector<OpKind> expect_hybrid = {
        OpKind::PleUpdate, OpKind::GrRead,  OpKind::QsaMixer,  OpKind::GrWrite,   OpKind::GrRead,
        OpKind::Router,    OpKind::SharedExpert, OpKind::MoeFfn, OpKind::MoeCombine, OpKind::GrWrite};
    CHECK(kinds == expect_hybrid);
    // Shared expert feeds the routed experts when early, and the combine otherwise.
    const CompiledGraph late = build_block_graph(hybrid_topo.layer(0), hybrid, false);
    CHECK(validate(late));
    for (const auto& op : qsa_graph.ops) {
        if (op.kind == OpKind::MoeFfn) CHECK(op.reads.size() == 4);
        if (op.kind == OpKind::MoeCombine) CHECK(op.reads.size() == 1);
    }
    for (const auto& op : late.ops) {
        if (op.kind == OpKind::MoeFfn) CHECK(op.reads.size() == 3);
        if (op.kind == OpKind::MoeCombine) CHECK(op.reads.size() == 2);
    }

    // Invalid graphs are rejected: undefined read and duplicate writer.
    GraphBuilder bad;
    const TensorSlot x = bad.input("x");
    const TensorSlot y = bad.value("y");
    const TensorSlot z = bad.value("z");
    bad.add_op(OpKind::GrRead, "reads_undefined", {y}, {z});
    std::string err;
    CHECK(bad.build(&err).empty());
    CHECK(!err.empty());
    GraphBuilder dup;
    const TensorSlot a = dup.input("a");
    const TensorSlot b = dup.value("b");
    dup.add_op(OpKind::GrRead, "w1", {a}, {b});
    dup.add_op(OpKind::GrRead, "w2", {a}, {b});
    err.clear();
    CHECK(dup.build(&err).empty());
    CHECK(!err.empty());

    // Whole-model graph from the real geometry: 12 QSA + 36 GDN layers, PLE on layer 1, routed MoE + shared.
    strata::core::ModelGeometry g = strata::core::ModelGeometry{};
    g.n_layers = 48;
    g.n_embd = 2560;
    g.n_vocab = 248320;
    g.n_expert = 8;
    g.n_expert_used = 2;
    g.n_ff_shexp = 640;
    g.qsa_interval = 4;
    const ModelDesc desc = model_desc_from_geometry(g, {1});
    const CompiledGraph model = build_model_graph(desc.spec);
    CHECK(!model.empty());
    CHECK(validate(model));
    size_t gdn = 0, qsa = 0, ple = 0, router = 0, shared = 0, moe = 0, combine = 0, reads = 0, writes = 0;
    for (const auto& op : model.ops) {
        gdn += op.kind == OpKind::GdnMixer;
        qsa += op.kind == OpKind::QsaMixer;
        ple += op.kind == OpKind::PleUpdate;
        router += op.kind == OpKind::Router;
        shared += op.kind == OpKind::SharedExpert;
        moe += op.kind == OpKind::MoeFfn;
        combine += op.kind == OpKind::MoeCombine;
        reads += op.kind == OpKind::GrRead;
        writes += op.kind == OpKind::GrWrite;
    }
    CHECK(gdn == 36 && qsa == 12 && ple == 1);
    CHECK(router == 48 && shared == 48 && moe == 48 && combine == 48);
    CHECK(reads == 96 && writes == 96);
}

void test_blocks_layout() {
    namespace fs = std::filesystem;
    using namespace strata::compute;
    const fs::path engine_dir = fs::path(STRATA_ENGINE_SOURCE_DIR);
    // BlockKind 是 graph/宿主内部标识（legacy 简称）；计算模块目录使用行业架构名。
    const std::vector<std::pair<BlockKind, const char*>> kinds = {
        {BlockKind::HyperConnection, "hyper_connection"}, {BlockKind::GdnMixer, "gdn"},
        {BlockKind::QsaMixer, "qsa"},                     {BlockKind::MoeFfn, "moe"},
        {BlockKind::SharedExpert, "shared_expert"},       {BlockKind::PleUpdate, "ple"},
    };
    const std::vector<std::pair<const char*, const char*>> module_dirs = {
        {"hyper_connection", "hyper_connection"}, {"gdn", "gated_deltanet"},
        {"qsa", "sparse_attention"},             {"moe", "mixture_of_experts"},
        {"shared_expert", "shared_expert"},      {"ple", "per_layer_embedding"},
    };
    for (const auto& [kind, dir] : kinds) {
        CHECK(std::string(block_kind_name(kind)) == dir);
        fs::path mod = dir;
        for (const auto& [legacy, module] : module_dirs)
            if (std::string(legacy) == dir) mod = module;
        const fs::path header = engine_dir / "src" / "modules" / mod / "block.hpp";
        const fs::path source = engine_dir / "src" / "modules" / mod / "block.cpp";
        CHECK(fs::exists(header));
        CHECK(fs::exists(source));
        for (const fs::path& file : {header, source}) {
            std::ifstream in(file);
            CHECK(in.good());
            std::string line;
            while (std::getline(in, line)) {
                CHECK(line.find("strata/ace/") == std::string::npos);
                CHECK(line.find("strata/backends/") == std::string::npos);
            }
        }
    }
    CHECK(is_mixer(BlockKind::GdnMixer) && is_mixer(BlockKind::QsaMixer));
    CHECK(!is_mixer(BlockKind::MoeFfn));
}

void test_arena_carver() {
    using namespace strata::memory;
    alignas(256) static std::uint8_t storage[4096];
    ArenaCarver c(storage, sizeof(storage));
    std::uint8_t* a = c.take_bytes(3, 256);
    CHECK(a == storage);
    CHECK(c.used() == 3);
    CHECK(c.aligned_used() == 256);
    const BufferView<float> f = c.take<float>(16, 256);
    CHECK(f.data == reinterpret_cast<float*>(storage + 256));
    CHECK(f.count == 16 && !f.empty());
    const BufferView<float> g = c.take<float>(1, 256);
    CHECK(reinterpret_cast<std::uintptr_t>(g.data) % 256 == 0);
    CHECK(!c.overflowed());
    ArenaCarver small(storage, 64);
    (void) small.take_bytes(128, 64);
    CHECK(small.overflowed());
}

void test_session_layout() {
    strata::core::ModelGeometry g = strata::core::ModelGeometry{};
    g.n_layers = 48;
    g.n_embd = 2560;
    g.n_vocab = 248320;
    g.n_expert = 8;
    g.n_expert_used = 2;
    g.qsa_interval = 4;
    const auto full = strata::memory::plan_session_alloc(g, 0, 48, 0, 0);
    CHECK(full.n_qsa_total == 12);
    CHECK(full.q_range == 12 && full.gdn_range == 36);
    CHECK(full.qsa_alloc == 12 && full.gdn_alloc == 36);
    CHECK(full.qsa_ord0 == 0 && full.gdn_ord0 == 0);
    const auto sub = strata::memory::plan_session_alloc(g, 1, 5, 1, 2);
    CHECK(sub.q_range == 1 && sub.gdn_range == 3);
    CHECK(sub.qsa_alloc == 2 && sub.gdn_alloc == 5);
    CHECK(sub.qsa_ord0 == 0 && sub.gdn_ord0 == 1);
    const auto empty = strata::memory::plan_session_alloc(g, 48, 48, 0, 0);
    CHECK(empty.qsa_alloc == 1 && empty.gdn_alloc == 0);
}

void test_workspace_plan() {
    using strata::memory::WorkspacePlan;
    WorkspacePlan p(256);
    const auto a = p.add(3);
    CHECK(a.offset == 0 && a.bytes == 3);
    const auto b = p.add(10);
    CHECK(b.offset == 256 && b.bytes == 10);
    const auto zero = p.add(0);
    CHECK(zero.offset == 512 && zero.bytes == 0);
    CHECK(p.used() == 512);
    CHECK(p.aligned_total() == 512);
    const auto d = p.add(1);
    CHECK(d.offset == 512 && d.bytes == 1);
    CHECK(p.aligned_total() == 768);
    WorkspacePlan q(64);
    CHECK(q.align() == 64);
    CHECK(q.add(64).offset == 0);
    CHECK(q.add(1).offset == 64);
    CHECK(q.aligned_total() == 128);
    WorkspacePlan defaults;
    CHECK(defaults.align() == 256);
    CHECK(defaults.aligned_total() == 0);

    // Explicit view/owner types: WorkspaceView only refers to a carved arena, never releases it.
    std::uint8_t storage[1024] = {};
    strata::memory::WorkspaceView view{storage, sizeof storage};
    CHECK(view.valid());
    CHECK(view.at<float>(256) == reinterpret_cast<float*>(storage + 256));
    CHECK(view.contains(1024, 0));
    CHECK(view.contains(0, 1024));
    CHECK(!view.contains(1024, 1));
    CHECK(!view.contains(2048, 0));
    strata::memory::ArenaCarver carver = view.carver();
    CHECK(carver.take_bytes(16) == storage);
    CHECK(carver.take<float>(1).data == reinterpret_cast<float*>(storage + 256));
    CHECK(!carver.overflowed());
    strata::memory::WorkspaceView empty;
    CHECK(!empty.valid());
    CHECK(!empty.contains(0, 1));
    strata::memory::Workspace owner_default;
    CHECK(owner_default.empty() && !owner_default.view().valid());
    strata::memory::Workspace owner_moved(std::move(owner_default));
    CHECK(owner_moved.empty() && owner_default.empty());
}

void test_kv_store() {
    using strata::core::QsaState;
    strata::memory::KvStore empty;
    CHECK(empty.data() == nullptr && !empty.owns());
    CHECK(empty == nullptr && !(empty != nullptr));
    QsaState borrowed[2]{};
    empty.borrow(borrowed);
    CHECK(empty.data() == borrowed && !empty.owns());
    CHECK(&empty[1] == &borrowed[1]);
    strata::memory::KvStore moved(std::move(empty));
    CHECK(moved.data() == borrowed && empty.data() == nullptr);
    moved.release();
    CHECK(moved.data() == nullptr && !moved.owns());
    QsaState* owned = new QsaState[3]();
    moved.adopt(owned);
    CHECK(moved.owns() && moved.data() == owned);
    strata::memory::KvStore target;
    target = std::move(moved);
    CHECK(target.owns() && target.data() == owned && moved.data() == nullptr);
    target.release();
    CHECK(target.data() == nullptr && !target.owns());
}


void test_op_bindings() {
    using namespace strata::graph;
    using namespace strata::compute;
    for (int i = 0; i < static_cast<int>(OpKind::Count); ++i) {
        const OpKind op = static_cast<OpKind>(i);
        CHECK(has_op_binding(op));
        const OpBinding& b = op_binding(op);
        CHECK(b.block != BlockKind::Count);
        CHECK(std::string(op_placement_name(b.placement)) != "unknown");
    }
    CHECK(!has_op_binding(OpKind::Count));
    CHECK(op_binding(OpKind::Count).block == BlockKind::Count);
    CHECK(op_binding(OpKind::GdnMixer).block == BlockKind::GdnMixer);
    CHECK(op_binding(OpKind::QsaMixer).block == BlockKind::QsaMixer);
    CHECK(op_binding(OpKind::GrRead).block == BlockKind::HyperConnection);
    CHECK(op_binding(OpKind::GrWrite).placement == OpPlacement::Post);
    CHECK(op_binding(OpKind::PleUpdate).block == BlockKind::PleUpdate);
    CHECK(op_binding(OpKind::Router).block == BlockKind::MoeFfn);
    CHECK(op_binding(OpKind::MoeFfn).placement == OpPlacement::External);
    CHECK(op_binding(OpKind::MoeCombine).placement == OpPlacement::Post);
    CHECK(op_binding(OpKind::SharedExpert).block == BlockKind::SharedExpert);

    ModelSpec spec;
    spec.layers = 2;
    spec.default_layer.state = StateKind::PagedKv;
    spec.default_layer.mixer = MixerKind::Qsa;
    spec.experts = 8;
    spec.experts_used = 2;
    spec.shared_expert = true;
    const ModelTopology topo(spec);
    const CompiledGraph layer_graph = build_block_graph(topo.layer(0), spec);
    CHECK(!layer_graph.empty());
    std::string err;
    CHECK(validate_op_bindings(layer_graph, &err));
    CHECK(err.empty());
    CompiledGraph bad;
    bad.ops.push_back(OpNode{OpKind::Count, "unknown", {}, {}});
    err.clear();
    CHECK(!validate_op_bindings(bad, &err));
    CHECK(!err.empty());
}

void test_runtime_policy_presets() {
    using namespace strata::execution;
    CHECK(std::string(policy_preset_name(PolicyPreset::Default)) == "default");
    CHECK(std::string(policy_preset_name(PolicyPreset::V026)) == "026");
    CHECK(policy_preset_from(nullptr) == PolicyPreset::Default);
    CHECK(policy_preset_from("026") == PolicyPreset::V026);
    CHECK(policy_preset_from("0.2.6") == PolicyPreset::Default);
    CHECK(runtime_policy_preset(PolicyPreset::Default).selector.sm70_perf);
    CHECK(!runtime_policy_preset(PolicyPreset::V026).selector.sm70_perf);
    const PolicyPresetProfile default_profile = policy_preset_profile(PolicyPreset::Default);
    CHECK(default_profile.selector.cluster && default_profile.selector.early_exit);
    CHECK(default_profile.prefill.depth == 16 && !default_profile.prefill.routed);
    CHECK(!default_profile.schedule.any());
    CHECK(!default_profile.dense_off && !default_profile.paired_q8);
    CHECK(default_profile.spec.proposers.empty() && !default_profile.spec.counts);
    const PolicyPresetProfile v026_profile = policy_preset_profile(PolicyPreset::V026);
    CHECK(!v026_profile.selector.sm70_perf && v026_profile.selector.sm75_perf);
    CHECK(runtime_policy_preset(PolicyPreset::Default).schedule.routed_queue ==
          default_profile.schedule.routed_queue);

    const strata::memory::Placement facts{};
    const ProjectionQualification qual{32};
    auto resolve = [&](std::initializer_list<const char*> env) {
        std::vector<std::string> owned;
        for (const char* e : env) owned.emplace_back(e);
        std::vector<char*> settings;
        for (auto& value : owned) settings.push_back(value.data());
        settings.push_back(nullptr);
        strata::program::RuntimeConfig cfg(settings.data());
        return cfg.resolve(32, facts, qual, 256);
    };

    const auto base = resolve({});
    CHECK(base.has_value());
    if (base) {
        CHECK(base->selector.cluster);
        CHECK(base->selector.early_exit);
        CHECK(base->selector.multi);
        CHECK(base->selector.stream);
        CHECK(base->selector.sm70_perf);
        CHECK(base->selector.sm75_perf);
        CHECK(base->selector.pack_prompt_keys);
        CHECK(!base->selector.rows);
        CHECK(!base->selector.e12);
        CHECK(base->prefill.depth == 16);
        CHECK(!base->prefill.routed);
        CHECK(!base->prefill.legacy_selector);
        CHECK(!base->schedule.any());
        CHECK(!base->dense_off);
        CHECK(!base->paired_q8);
        CHECK(!base->memory.queue_start);
        CHECK(base->admission.block == 256);
        CHECK(!base->admission.allow_clone);
        CHECK(base->spec.proposers.empty());
        CHECK(base->spec.confidence == 0.0f);
        CHECK(!base->spec.counts);
    }

    const auto v026 = resolve({"STRATA_DEFAULTS=026"});
    CHECK(v026.has_value());
    if (v026) {
        CHECK(!v026->selector.sm70_perf);
        CHECK(v026->selector.sm75_perf);
        CHECK(v026->selector.cluster);
    }
    const auto v026_override = resolve({"STRATA_DEFAULTS=026", "STRATA_SM70_PERF=1"});
    CHECK(v026_override.has_value() && !v026_override->selector.sm70_perf);
    const auto malformed = resolve({"STRATA_DEFAULTS=026", "STRATA_SM70_PERF=yes"});
    CHECK(!malformed.has_value());

    const auto flags_off = resolve({"STRATA_QSA_CLUSTER=0", "STRATA_QSA_EARLY_EXIT=0",
                                    "STRATA_SCORES_MULTI=0", "STRATA_TOPK_STREAM=0",
                                    "STRATA_SM70_PERF=0", "STRATA_SM75_PERF=0"});
    CHECK(flags_off.has_value());
    if (flags_off) {
        CHECK(!flags_off->selector.cluster);
        CHECK(!flags_off->selector.early_exit);
        CHECK(!flags_off->selector.multi);
        CHECK(!flags_off->selector.stream);
        CHECK(!flags_off->selector.sm70_perf);
        CHECK(!flags_off->selector.sm75_perf);
    }

    const auto paired = resolve({"STRATA_PAIRED_Q8_W32=1", "STRATA_DENSE_I8_TC=0"});
    CHECK(paired.has_value());
    if (paired) {
        CHECK(paired->dense_off);
        CHECK(paired->paired_q8);
    }
    const auto paired_without_dense = resolve({"STRATA_PAIRED_Q8_W32=1"});
    CHECK(paired_without_dense.has_value() && !paired_without_dense->paired_q8);
    const auto paired_emulated = resolve({"STRATA_PAIRED_Q8_W32=1", "STRATA_DENSE_I8_TC=0", "STRATA_EMULATE_CC=1"});
    CHECK(paired_emulated.has_value() && !paired_emulated->paired_q8);

    const auto routed = resolve({"STRATA_PREFILL_ROUTED_STREAM=1", "STRATA_PREFILL_ROUTED_STREAM_DEPTH=24"});
    CHECK(routed.has_value());
    if (routed) {
        CHECK(routed->prefill.routed);
        CHECK(routed->prefill.depth == 24);
    }
    const auto routed_default = resolve({"STRATA_PREFILL_ROUTED_STREAM=1"});
    CHECK(routed_default.has_value() && routed_default->prefill.depth == 16);
    CHECK(!resolve({"STRATA_PREFILL_ROUTED_STREAM=1", "STRATA_PREFILL_ROUTED_STREAM_DEPTH=0"}).has_value());

    const auto spec = resolve({"STRATA_DRAFT_PROPOSERS=record", "STRATA_MTP_CONF_TAU=0.5", "STRATA_DRAFT_COUNTS=1"});
    CHECK(spec.has_value());
    if (spec) {
        CHECK(spec->spec.proposers == "record");
        CHECK(spec->spec.confidence == 0.5f);
        CHECK(spec->spec.counts);
    }
    CHECK(!resolve({"STRATA_DRAFT_PROPOSERS=invalid"}).has_value());

    // Preset rule tables feed RuntimePolicy defaults; env flags overlay them individually.
    const auto preset_schedule = resolve({"STRATA_PF_ROUTED_QUEUE=1"});
    CHECK(preset_schedule.has_value());
    if (preset_schedule) {
        CHECK(preset_schedule->schedule.routed_queue);
        CHECK(!preset_schedule->schedule.routed_whole_stage);
        CHECK(!preset_schedule->schedule.gdn_inline);
        // Untouched rule-table defaults still come from the preset.
        CHECK(preset_schedule->selector.pack_prompt_keys);
        CHECK(preset_schedule->prefill.depth == 16);
    }
    const PolicyPresetProfile custom = [] {
        PolicyPresetProfile profile = policy_preset_profile(PolicyPreset::Default);
        profile.schedule.gdn_inline = true;
        profile.selector.stream = false;
        return profile;
    }();
    CHECK(custom.schedule.gdn_inline && !custom.selector.stream);
    const RuntimePolicy built_default = runtime_policy_preset(PolicyPreset::Default);
    CHECK(built_default.memory.kv == strata::memory::KvFormat::Fp16);
    CHECK(built_default.admission.block == 0);
}


void test_block_runner_graph_plan() {
    using namespace strata::graph;
    using namespace strata::exec;
    using strata::compute::StageMask;
    using strata::compute::LayerStage;
    using strata::compute::stage_bit;

    ModelSpec spec;
    spec.layers = 1;
    spec.default_layer.state = StateKind::PagedKv;
    spec.default_layer.mixer = MixerKind::Qsa;
    spec.default_layer.hooks = hook_bit(LayerHook::Ple);
    spec.experts = 8;
    spec.experts_used = 2;
    spec.shared_expert = true;

    const StageMask full_pre = stage_bit(LayerStage::GrAttnRead) | stage_bit(LayerStage::Mixer) |
                               stage_bit(LayerStage::GrAttnWrite) | stage_bit(LayerStage::GrFfnRead) |
                               stage_bit(LayerStage::Router);
    const StageMask full_post = stage_bit(LayerStage::Combine) | stage_bit(LayerStage::GrFfnWrite);

    const CompiledGraph early = build_model_graph(spec, true);
    const LayerStagePlan early_plan = plan_layer_stages(early, 0);
    CHECK(early_plan.valid);
    CHECK(early_plan.has_ple);
    CHECK(early_plan.has_external);
    CHECK(early_plan.pre == full_pre);
    CHECK(early_plan.post == full_post);

    const CompiledGraph late = build_model_graph(spec, false);
    const LayerStagePlan late_plan = plan_layer_stages(late, 0);
    CHECK(late_plan.valid);
    CHECK(late_plan.pre == full_pre);
    CHECK(late_plan.post == full_post);

    // A GDN layer without PLE and without MoE: the dense FFN maps onto the router/FFN stage and post has only the write.
    ModelSpec dense;
    dense.layers = 1;
    dense.default_layer.state = StateKind::Recurrent;
    dense.default_layer.mixer = MixerKind::Gdn;
    const CompiledGraph dense_graph = build_model_graph(dense, true);
    const LayerStagePlan dense_plan = plan_layer_stages(dense_graph, 0);
    CHECK(dense_plan.valid);
    CHECK(!dense_plan.has_ple);
    CHECK(!dense_plan.has_external);
    CHECK(dense_plan.pre == full_pre);
    CHECK(dense_plan.post == stage_bit(LayerStage::GrFfnWrite));

    CHECK(!plan_layer_stages(dense_graph, 5).valid);
    CompiledGraph unknown;
    unknown.ops.push_back(OpNode{OpKind::Count, "blk.0.bad", {}, {}});
    CHECK(!plan_layer_stages(unknown, 0).valid);
}

void test_prefill_plan_rules() {
    using namespace strata::scheduler;
    // Stream floor: default 1024; plain pack or trellis fused-only pack without a fast staged entry stream from 64.
    CHECK(stream_floor_default(false, false) == 1024);
    CHECK(stream_floor_default(true, false) == 64);
    CHECK(stream_floor_default(false, true) == 64);
    CHECK(floor_with_share(0, 1024) == 1024);
    CHECK(floor_with_share(3072, 1024) == 3072);
    CHECK(floor_with_share(-1, 64) == 64);

    // Host memory guard: enough RAM passes, tight RAM / tight commit / unpinned file pages refuse.
    ShareMemory m;
    m.avail_ram = 16ull << 30;
    m.buffer_bytes = 512ull << 20;
    CHECK(share_memory_verdict(m).ok);
    m.avail_ram = 2ull << 30;
    CHECK(!share_memory_verdict(m).ok);
    ShareMemory c;
    c.avail_commit = 1ull << 30;
    c.buffer_bytes = 512ull << 20;
    CHECK(!share_memory_verdict(c).ok);

    // Pipeline chunk planning: fewer than 2 stages or disabled ratio keep cap; ratio=1 evens chunks when tail streams.
    CHECK(prefill_pipeline_chunk(4096, 2048, 1, 1.0, 1024, 512) == 2048);
    CHECK(prefill_pipeline_chunk(4096, 2048, 2, 0.0, 1024, 512) == 2048);
    CHECK(prefill_pipeline_chunk(3000, 2048, 2, 1.0, 1024, 512) > 0);
}

}  // namespace

int main() {
    test_prefill_plan_rules();
    test_generic_topology();
    test_model_semantics();
    test_geometry_adapter();
    test_stage_masks();
    test_single_request_rounds();
    test_device_topology();
    test_multi_request_scheduling();
    test_verify_and_drafts();
    test_multi_device_scheduling();
    test_graph_ir();
    test_op_bindings();
    test_blocks_layout();
    test_arena_carver();
    test_session_layout();
    test_workspace_plan();
    test_kv_store();
    test_runtime_policy_presets();
    test_block_runner_graph_plan();
    test_layer_boundaries();
    if (g_fails == 0) {
        std::printf("test_compute_plan: ALL %d CHECKS PASSED\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "test_compute_plan: %d / %d CHECKS FAILED\n", g_fails, g_checks);
    return 1;
}
