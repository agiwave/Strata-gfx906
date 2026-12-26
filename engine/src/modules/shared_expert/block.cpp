// src/blocks/shared_expert/block.cpp - 见 include/strata/blocks/shared_expert/block.hpp。
#include "strata/blocks/shared_expert/block.hpp"

#include "strata/blocks/projection.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/platform/runtime.hpp"
#include "strata/prefill/kernels.hpp"

#include <cstdint>

namespace strata::blocks {

bool shared_expert_gate_prefill(const SharedExpertGateArgs& args) {
    const strata::rt::Stream cs = (strata::rt::Stream) args.stream;
    const core::WeightRef* w = args.v.get("ffn_gate_inp_shexp.weight");
    if (!w) {
        *args.err = args.v.name("ffn_gate_inp_shexp.weight") + " is missing";
        return false;
    }
    if (w->kind != core::WeightKind::Bf16InF32) {
        *args.err = std::string(args.where) + " is not BF16";
        return false;
    }
    const bool misaligned = (reinterpret_cast<uintptr_t>(args.sg) & 7u) != 0;
    float* dst = misaligned ? args.temp : args.sg;
    args.gemm.bf16(args.mixed_bf, (const uint16_t*) w->data, dst, args.T, 1, strata::core::kCompiledGeometry.n_embd);
    if (args.mixed_bf_lo)
        args.gemm.bf16(args.mixed_bf_lo, (const uint16_t*) w->data, dst, args.T, 1,
                       strata::core::kCompiledGeometry.n_embd, 0, 1.0f);
    if (misaligned && strata::rt::memcpy_async(args.sg, dst, (size_t) args.T * sizeof(float),
                                               strata::rt::CopyDeviceToDevice, cs) != strata::rt::Ok) {
        *args.err = std::string(args.where) + " copy failed";
        return false;
    }
    return true;
}

bool shared_expert_prefill(const SharedExpertArgs& args) {
    const strata::rt::Stream cs = (strata::rt::Stream) args.stream;
    const core::LayerView& v = args.v;
    const core::WeightRef* wsg = v.get("ffn_gate_shexp.weight");
    const core::WeightRef* wsu = v.get("ffn_up_shexp.weight");
    const core::WeightRef* wsd = v.get("ffn_down_shexp.weight");
    if (!wsg || !wsu || !wsd) {
        *args.err = v.name(!wsg ? "ffn_gate_shexp.weight" : (!wsu ? "ffn_up_shexp.weight" : "ffn_down_shexp.weight")) +
                    " is missing";
        return false;
    }
    const uint16_t* x_bf16 = args.proj_x_bf16 ? args.mixed_bf : nullptr;
    if (!native_proj(args.gemm, wsg, args.mixed_h, args.gate, args.T, v.name("ffn_gate_shexp.weight"), *args.err, 0,
                     0, x_bf16)) return false;
    if (!native_proj(args.gemm, wsu, args.mixed_h, args.up, args.T, v.name("ffn_up_shexp.weight"), *args.err, 0, 0,
                     x_bf16)) return false;
    bool sh_bf16 = false;
    if (args.allow_h16_bf16)
        strata::prefill::swiglu_pair(args.gate, args.up, args.h16, args.T, cs, &sh_bf16);
    else
        strata::prefill::swiglu_pair(args.gate, args.up, args.h16, args.T, cs);
    if (!native_proj(args.gemm, wsd, args.h16, args.shared, args.T, v.name("ffn_down_shexp.weight"), *args.err, 0, 0,
                     sh_bf16 ? args.h16 : nullptr)) return false;
    return true;
}

bool shared_expert_decode(const SharedExpertDecodeArgs& args, std::string& err) {
    using namespace strata::kernels;
    const core::ModelGeometry& g = args.geometry;
    const core::MoEBuffers& b = args.buffers;
    const float* x = args.x;
    void* stream = args.stream;
    const core::LayerView v(args.tables, args.layer);
    const core::WeightRef* w_ginp = v.get("ffn_gate_inp_shexp.weight");
    const core::WeightRef* w_sgate = v.get("ffn_gate_shexp.weight");
    const core::WeightRef* w_sup = v.get("ffn_up_shexp.weight");
    const core::WeightRef* w_sdown = v.get("ffn_down_shexp.weight");
    const char* missing = !w_ginp ? "ffn_gate_inp_shexp.weight"
                                 : !w_sgate ? "ffn_gate_shexp.weight"
                                            : !w_sup ? "ffn_up_shexp.weight"
                                                     : !w_sdown ? "ffn_down_shexp.weight" : nullptr;
    if (missing) {
        err = v.name(missing) + " is missing";
        return false;
    }
    SForm f_gate, f_up, f_down;
    if (!sform_of(*w_sgate, f_gate, v.name("ffn_gate_shexp.weight"), err)) return false;
    if (!sform_of(*w_sup, f_up, v.name("ffn_up_shexp.weight"), err)) return false;
    if (!sform_of(*w_sdown, f_down, v.name("ffn_down_shexp.weight"), err)) return false;
    Planes p_gate, p_up, p_down;
    if (!plane_ptrs(*w_sgate, v.name("ffn_gate_shexp.weight"), p_gate, err)) return false;
    if (!plane_ptrs(*w_sup, v.name("ffn_up_shexp.weight"), p_up, err)) return false;
    if (!plane_ptrs(*w_sdown, v.name("ffn_down_shexp.weight"), p_down, err)) return false;
    if (w_ginp->kind != core::WeightKind::Bf16InF32) {
        err = v.name("ffn_gate_inp_shexp.weight") + " is engine form " +
              std::to_string((int) w_ginp->kind) + " (" + std::to_string(w_ginp->bytes) +
              " B); the scalar gate reads it as bf16, so it must be form 1 (" +
              std::to_string((uint64_t) g.n_embd * 2) + " B)";
        return false;
    }
    if (!w_sgate->native_data || !w_sup->native_data) {
        f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);
        quantize_q8_K(x, b.x_q8k, g.n_embd, stream);
        quantize_q8_0(x, b.x_q8_0, g.n_embd, stream);
    } else {
        f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);
    }
    NativeSharedWeights native;
    native.gate_type = w_sgate->native_type;
    native.gate_data = w_sgate->native_data;
    native.up_type = w_sup->native_type;
    native.up_data = w_sup->native_data;
    native.down_type = w_sdown->native_type;
    native.down_data = w_sdown->native_data;
    native.q8_1 = w_sgate->native_q8_1 ? w_sgate->native_q8_1
                  : w_sup->native_q8_1 ? w_sup->native_q8_1 : w_sdown->native_q8_1;
    try {
        shared_expert(b.x_q8_0, b.x_q8k, b.x_bf16, f_gate, p_gate.codes, p_gate.scales, p_gate.offset, f_up,
                      p_up.codes, p_up.scales, p_up.offset, f_down, p_down.codes, p_down.scales, p_down.offset,
                      (const uint16_t*) w_ginp->data, b.sh_scratch, b.shared, g.n_embd, g.n_ff, /*tpr=*/32, stream, x,
                      &native);
    } catch (const std::exception& error) {
        err = v.name("shared_expert") + ": " + error.what();
        return false;
    }
    return true;
}

}  // namespace strata::blocks
