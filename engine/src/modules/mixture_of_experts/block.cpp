// src/modules/mixture_of_experts/block.cpp
#include "block.hpp"

#include "../gemm/projection.hpp"
#include "strata/core/block_types.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/platform/runtime.hpp"
#include "strata/prefill/kernels.hpp"

#include <exception>

namespace strata::mixture_of_experts {
using namespace strata::gemm;

namespace {

void project_bf16_router(const float* x, const uint16_t* x_bf16, const uint16_t* weights, float* out,
                         int64_t n_in, int64_t n_out, bool split, bool native_bf16, void* stream) {
    using namespace strata::kernels;
    if (native_bf16) bf16_gemv_fp32_mmvf(x, weights, out, n_in, n_out, stream);
    else if (split) bf16_gemv_split(x_bf16, weights, out, n_in, n_out, 32, stream);
    else bf16_gemv(x_bf16, weights, out, n_in, n_out, stream);
}

}  // namespace

bool moe_route_decode(const MoeRouteDecodeArgs& args, std::string& err) {
    using namespace strata::kernels;
    const core::WeightTable& tables = args.tables;
    const core::ModelGeometry& g = args.geometry;
    const int64_t layer = args.layer;
    const int64_t k = args.k;
    const core::MoEBuffers& b = args.buffers;
    const float* x = args.x;
    void* stream = args.stream;
    const core::Doorbell* db = args.db;
    const bool native_bf16 = args.policy.native_bf16_projections;
    const core::LayerView v(tables, layer);
    const core::WeightRef* w_router = v.get("ffn_gate_inp.weight");
    if (w_router == nullptr) {
        err = v.name("ffn_gate_inp.weight") + " is missing";
        return false;
    }
    if (k < 1 || k > 64) {
        err = "moe_route: k must be 1..64";
        return false;
    }
    if (!native_bf16) f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);
    project_bf16_router(x, b.x_bf16, (const uint16_t*) w_router->data, b.logits, g.n_embd, g.n_expert, true,
                        native_bf16, stream);
    if (native_router_enabled() && g.n_expert == 512 && k == 10) {
        try {
            native_router_top10(b.logits, b.ids, b.weights, stream);
        } catch (const std::exception& error) {
            err = v.name("router") + ": " + error.what();
            return false;
        }
    } else if (native_router_enabled() && strata::core::q4_router_fast(g.n_expert, k)) {
        try {
            native_router_topk_logits(b.logits, b.ids, b.weights, 1, stream);
        } catch (const std::exception& error) {
            err = v.name("router") + ": " + error.what();
            return false;
        }
    } else {
        router_top10(b.logits, 1, (int) g.n_expert, (int) k, b.ids, b.weights, stream);
    }
    if (db != nullptr && args.policy.publish_kernel) {
        doorbell_publish(x, b.ids, b.weights, g.n_embd, k, db->d_x_f, db->d_ids, db->d_weights, db->d_seq, stream);
    } else if (db != nullptr) {
        if (strata::rt::memcpy_async(db->d_x_f, x, (size_t) g.n_embd * 4, strata::rt::CopyDeviceToDevice,
                                     (strata::rt::Stream) stream) != strata::rt::Ok ||
            strata::rt::memcpy_async(db->d_ids, b.ids, (size_t) k * 4, strata::rt::CopyDeviceToDevice,
                                     (strata::rt::Stream) stream) != strata::rt::Ok ||
            strata::rt::memcpy_async(db->d_weights, b.weights, (size_t) k * 4, strata::rt::CopyDeviceToDevice,
                                     (strata::rt::Stream) stream) != strata::rt::Ok) {
            err = "moe_route: the doorbell handoff copy failed";
            return false;
        }
        doorbell_ring(db->d_seq, stream);
    }
    return true;
}

bool moe_combine_decode(const MoeCombineDecodeArgs& args, std::string& err) {
    using namespace strata::kernels;
    const core::ModelGeometry& g = args.geometry;
    const int64_t k = args.k;
    const core::MoEBuffers& b = args.buffers;
    if (k < 1 || k > 64) {
        err = "moe_finish: k must be 1..64";
        return false;
    }
    try {
        if (native_moe_combine_enabled())
            native_moe_combine(args.parts, b.weights, b.shared, args.out, g.n_embd, k, args.stream);
        else
            moe_combine(args.parts, b.weights, b.shared, args.out, g.n_embd, k, args.stream);
    } catch (const std::exception& error) {
        err = "blk." + std::to_string(args.layer) + ".moe_combine" + ": " + error.what();
        return false;
    }
    return true;
}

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

void moe_combine_batch(const MoeCombineArgs& args) {
    strata::prefill::moe_combine(args.parts, args.slot, args.weights, args.shared, args.shared_gate, args.out, args.T,
                                 (strata::rt::Stream) args.stream, nullptr);
}

void moe_shared_init_batch(const MoeSharedInitArgs& args) {
    strata::prefill::moe_shared_init(args.shared, args.shared_gate, args.acc, args.T,
                                     (strata::rt::Stream) args.stream);
}

}  // namespace strata::mixture_of_experts
