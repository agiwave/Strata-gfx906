// src/blocks/op_binding.cpp - 见 include/strata/blocks/op_binding.hpp。
#include "strata/blocks/op_binding.hpp"

namespace strata::blocks {

namespace {

constexpr OpBinding kBindings[] = {
    {BlockKind::PleUpdate, OpPlacement::Pre},         // PleUpdate
    {BlockKind::HyperConnection, OpPlacement::Pre},   // GrRead
    {BlockKind::GdnMixer, OpPlacement::Pre},          // GdnMixer
    {BlockKind::QsaMixer, OpPlacement::Pre},          // QsaMixer
    {BlockKind::HyperConnection, OpPlacement::Post},  // GrWrite
    {BlockKind::MoeFfn, OpPlacement::Pre},            // Router
    {BlockKind::SharedExpert, OpPlacement::Pre},      // SharedExpert
    {BlockKind::MoeFfn, OpPlacement::External},       // MoeFfn (routed experts)
    {BlockKind::MoeFfn, OpPlacement::Post},           // MoeCombine
    {BlockKind::SharedExpert, OpPlacement::Pre},      // Ffn (dense fallback)
};

constexpr OpBinding kInvalid{BlockKind::Count, OpPlacement::Pre};
constexpr std::size_t kBindingCount = sizeof(kBindings) / sizeof(kBindings[0]);

}  // namespace

const OpBinding& op_binding(graph::OpKind op) noexcept {
    const std::size_t idx = static_cast<std::size_t>(op);
    if (idx >= kBindingCount) return kInvalid;
    return kBindings[idx];
}

bool has_op_binding(graph::OpKind op) noexcept {
    const std::size_t idx = static_cast<std::size_t>(op);
    return idx < kBindingCount && kBindings[idx].block != BlockKind::Count;
}

const char* op_placement_name(OpPlacement placement) noexcept {
    switch (placement) {
    case OpPlacement::Pre: return "pre";
    case OpPlacement::External: return "external";
    case OpPlacement::Post: return "post";
    }
    return "unknown";
}

bool validate_op_bindings(const graph::CompiledGraph& graph, std::string* err) {
    for (const graph::OpNode& op : graph.ops) {
        if (!has_op_binding(op.kind)) {
            if (err != nullptr) {
                *err = "graph op '" + op.name + "' has no block binding (kind " +
                       std::to_string(static_cast<int>(op.kind)) + ")";
            }
            return false;
        }
    }
    return true;
}

}  // namespace strata::blocks
