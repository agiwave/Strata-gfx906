// src/blocks/moe/block.cpp - 见 include/strata/blocks/moe/block.hpp。
#include "strata/blocks/moe/block.hpp"

#include "strata/blocks/projection.hpp"
#include "strata/core/weights.hpp"
#include "strata/platform/runtime.hpp"
#include "strata/prefill/kernels.hpp"

namespace strata::blocks {

bool moe_router_prefill(const MoeRouterArgs& args) {
    const strata::rt::Stream cs = (strata::rt::Stream) args.stream;
    const core::WeightRef* w = args.v.get("ffn_gate_inp.weight");
    if (!w) {
        *args.err = args.v.name("ffn_gate_inp.weight") + " is missing";
        return false;
    }
    if (!bf16_proj(args.gemm, w, args.mixed_bf, args.logits, args.T, args.v.name("ffn_gate_inp.weight"), *args.err, 0,
                   args.mixed_bf_lo))
        return false;
    strata::prefill::route(args.logits, args.ids, args.weights, args.T, args.n_expert, cs);
    return true;
}

}  // namespace strata::blocks
