// src/modules/shared_expert/block.hpp
#pragma once

#include "strata/compute/block_common.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/weights.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <string>

namespace strata::core {
struct MoEBuffers;
}  // namespace strata::core

namespace strata::shared_expert_module {

/// 单 token 解码 shared expert：产出写入 buffers.shared（与 prefill 组合共享同一组权重语义）。
struct SharedExpertDecodeArgs {
    const core::WeightTable& tables;
    const core::ModelGeometry& geometry;
    int64_t layer = 0;
    const core::MoEBuffers& buffers;
    const float* x = nullptr;
    void* stream = nullptr;
};
bool shared_expert_decode(const SharedExpertDecodeArgs& args, std::string& err);

struct SharedExpertGateArgs {
    strata::prefill::Gemm& gemm;
    const core::LayerView& v;
    const uint16_t* mixed_bf = nullptr;
    const uint16_t* mixed_bf_lo = nullptr;
    float* sg = nullptr;
    float* temp = nullptr;   ///< 未对齐 sg 时的临时输出
    int64_t T = 0;
    const char* where = "prefill shared gate";
    void* stream = nullptr;
    std::string* err = nullptr;
};

struct SharedExpertArgs {
    strata::prefill::Gemm& gemm;
    const core::LayerView& v;
    const uint16_t* mixed_h = nullptr;
    const uint16_t* mixed_bf = nullptr;
    float* gate = nullptr;
    float* up = nullptr;
    uint16_t* h16 = nullptr;
    float* shared = nullptr;
    int64_t T = 0;
    bool proj_x_bf16 = false;
    bool allow_h16_bf16 = false;
    void* stream = nullptr;
    std::string* err = nullptr;
};

bool shared_expert_gate_prefill(const SharedExpertGateArgs& args);
bool shared_expert_prefill(const SharedExpertArgs& args);

}  // namespace strata::shared_expert_module
