// src/blocks/shared_expert/block.cpp - 见 include/strata/blocks/shared_expert/block.hpp。
#include "strata/blocks/shared_expert/block.hpp"

#include "strata/blocks/projection.hpp"
#include "strata/core/weights.hpp"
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

}  // namespace strata::blocks
