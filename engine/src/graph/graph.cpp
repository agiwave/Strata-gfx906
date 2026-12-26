// src/graph/graph.cpp - 见 include/strata/graph/graph.hpp。
#include "strata/graph/graph.hpp"

#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace strata::graph {

const char* op_kind_name(OpKind kind) noexcept {
    switch (kind) {
    case OpKind::PleUpdate: return "ple_update";
    case OpKind::GrRead: return "gr_read";
    case OpKind::GdnMixer: return "gdn_mixer";
    case OpKind::QsaMixer: return "qsa_mixer";
    case OpKind::GrWrite: return "gr_write";
    case OpKind::Router: return "router";
    case OpKind::SharedExpert: return "shared_expert";
    case OpKind::MoeFfn: return "moe_ffn";
    case OpKind::MoeCombine: return "moe_combine";
    case OpKind::Ffn: return "ffn";
    case OpKind::Count: break;
    }
    return "unknown";
}

bool validate(const CompiledGraph& graph, std::string* err) {
    std::unordered_map<std::uint32_t, std::string> names;
    for (const TensorSlot& slot : graph.inputs) names[slot.id] = slot.name;
    std::unordered_set<std::uint32_t> defined;
    for (const TensorSlot& slot : graph.inputs) defined.insert(slot.id);
    std::unordered_set<std::uint32_t> written;
    for (std::size_t i = 0; i < graph.ops.size(); ++i) {
        const OpNode& op = graph.ops[i];
        for (const TensorSlot& slot : op.writes) {
            if (!written.insert(slot.id).second) {
                if (err) *err = "slot '" + slot.name + "' has multiple writers (op " + std::to_string(i) + " " + op.name + ")";
                return false;
            }
            if (names.find(slot.id) == names.end()) names[slot.id] = slot.name;
        }
        for (const TensorSlot& slot : op.reads) {
            if (defined.find(slot.id) == defined.end()) {
                if (err) *err = "op " + std::to_string(i) + " (" + op.name + ") reads undefined slot '" + slot.name + "'";
                return false;
            }
        }
        for (const TensorSlot& slot : op.writes) defined.insert(slot.id);
    }
    return true;
}

TensorSlot GraphBuilder::input(const std::string& name) {
    TensorSlot slot{next_id_++, name};
    inputs_.push_back(slot);
    return slot;
}

TensorSlot GraphBuilder::value(const std::string& name) {
    return TensorSlot{next_id_++, name};
}

void GraphBuilder::add_op(OpKind kind, const std::string& name, std::vector<TensorSlot> reads,
                          std::vector<TensorSlot> writes) {
    OpNode op;
    op.kind = kind;
    op.name = name;
    op.reads = std::move(reads);
    op.writes = std::move(writes);
    ops_.push_back(std::move(op));
}

CompiledGraph GraphBuilder::build(std::string* err) const {
    CompiledGraph g;
    g.inputs = inputs_;
    g.ops = ops_;
    std::string why;
    if (!validate(g, &why)) {
        if (err) *err = why;
        return CompiledGraph{};
    }
    return g;
}

namespace {

std::string block_prefix(int64_t layer) { return "blk." + std::to_string(layer); }

std::vector<TensorSlot> read_list(std::initializer_list<TensorSlot> slots) {
    return std::vector<TensorSlot>(slots);
}

TensorSlot append_block(GraphBuilder& b, const model::LayerSpec& spec, const model::ModelSpec& model,
                        int64_t layer, TensorSlot residual_in, bool shared_early) {
    const std::string p = block_prefix(layer);
    TensorSlot R = residual_in;
    if (spec.has_hook(model::LayerHook::Ple)) {
        const TensorSlot hist = b.input(p + ".ple.hist");
        const TensorSlot r_ple = b.value(p + ".R.ple");
        b.add_op(OpKind::PleUpdate, p + ".ple_update", read_list({R, hist}), {r_ple});
        R = r_ple;
    }

    const TensorSlot state = b.input(p + (spec.is_qsa() ? ".kv_state" : ".gdn_state"));
    const TensorSlot mixed = b.value(p + ".mixed");
    b.add_op(OpKind::GrRead, p + ".gr_read.attn", read_list({R}), {mixed});
    const TensorSlot bo = b.value(p + ".bo");
    if (spec.is_qsa()) {
        b.add_op(OpKind::QsaMixer, p + ".qsa_mixer", read_list({mixed, state}), {bo, state});
    } else {
        b.add_op(OpKind::GdnMixer, p + ".gdn_mixer", read_list({mixed, state}), {bo, state});
    }
    const TensorSlot r_attn = b.value(p + ".R.attn");
    b.add_op(OpKind::GrWrite, p + ".gr_write.attn", read_list({bo, R}), {r_attn});

    const TensorSlot mixed_ffn = b.value(p + ".mixed_ffn");
    b.add_op(OpKind::GrRead, p + ".gr_read.ffn", read_list({r_attn}), {mixed_ffn});
    const TensorSlot ffn_out = b.value(p + ".ffn_out");
    if (model.is_moe()) {
        const TensorSlot ids = b.value(p + ".route_ids");
        const TensorSlot weights = b.value(p + ".route_weights");
        b.add_op(OpKind::Router, p + ".router", read_list({mixed_ffn}), {ids, weights});
        std::vector<TensorSlot> moe_reads{mixed_ffn, ids, weights};
        std::vector<TensorSlot> combine_reads;
        TensorSlot shared;
        if (model.shared_expert) {
            shared = b.value(p + ".shared");
            b.add_op(OpKind::SharedExpert, p + ".shared_expert", read_list({mixed_ffn}), {shared});
            if (shared_early) {
                moe_reads.push_back(shared);
            } else {
                combine_reads.push_back(shared);
            }
        }
        const TensorSlot parts = b.value(p + ".parts");
        b.add_op(OpKind::MoeFfn, p + ".moe_ffn", moe_reads, {parts});
        combine_reads.insert(combine_reads.begin(), parts);
        b.add_op(OpKind::MoeCombine, p + ".moe_combine", combine_reads, {ffn_out});
    } else {
        b.add_op(OpKind::Ffn, p + ".ffn", read_list({mixed_ffn}), {ffn_out});
    }
    const TensorSlot r_next = b.value(p + ".R.next");
    b.add_op(OpKind::GrWrite, p + ".gr_write.ffn", read_list({ffn_out, r_attn}), {r_next});
    return r_next;
}

}  // namespace

CompiledGraph build_block_graph(const model::LayerSlot& slot, const model::ModelSpec& spec, bool shared_early) {
    GraphBuilder b;
    const TensorSlot residual = b.input(block_prefix(slot.layer) + ".R.in");
    const TensorSlot out = append_block(b, spec.layer_spec(slot.layer), spec, slot.layer, residual, shared_early);
    // The block's final residual is an observable output; declare it as an input-form boundary so validation
    // accepts the graph without changing the op sequence.
    (void) out;
    return b.build();
}

CompiledGraph build_model_graph(const model::ModelSpec& spec, bool shared_early) {
    GraphBuilder b;
    TensorSlot residual = b.input("R.0");
    for (int64_t l = 0; l < spec.layers; ++l) {
        residual = append_block(b, spec.layer_spec(l), spec, l, residual, shared_early);
    }
    return b.build();
}

}  // namespace strata::graph
