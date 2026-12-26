// src/modules/mixture_of_experts/experts.hpp
//
// 把 prefill suffix-batch 路径里内联的“整层所有 token 一次分组 + 专家分批驻留/流式暂存 + fused/FP4/FP8 分派 +
// combine”收敛为独立计算块入口：块只通过显式参数接收几何、格式、缓冲与 staging 环状态，不依赖 prefill 局部变量。
#pragma once

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/platform/runtime.hpp"

#include <cstdint>
#include <string>

namespace strata::mixture_of_experts {

struct MoeExpertsBatchArgs {
    // Compile-time shape parameters of the layer.
    int64_t layer = 0;
    int64_t T = 0;       ///< tokens in the batch
    int64_t K = 0;       ///< routed experts per token
    int64_t NE = 0;      ///< total experts
    int64_t N = 0;       ///< hidden width
    int pf_batch = 0;    ///< max experts per launch (policy)

    // Layer quantized format.
    int gu_type = -1;
    int d_type = -1;
    size_t gu_row = 0, d_row = 0;
    size_t up_off = 0, down_off = 0;
    size_t tail_off = 0;
    size_t blob_bytes = 0;

    // Activations / routing / outputs.
    const float* mixed = nullptr;
    void* Xq = nullptr;
    float* H = nullptr;
    float* Dm = nullptr;
    float* GU = nullptr;
    const int32_t* ids = nullptr;
    int32_t* slot_dev = nullptr;
    int32_t* src_dev = nullptr;
    const int32_t* host_res = nullptr;   ///< `[NE]` residency slots for this layer (-1: streamed)
    const float* weights = nullptr;      ///< per-(token, k) router weights
    const float* shared = nullptr;       ///< shared-expert outputs
    const float* shared_gate = nullptr;  ///< shared-expert gate scales
    float* out = nullptr;                ///< combined MoE output

    // Expert storage / staging ring.
    core::ExpertSource* src = nullptr;
    const core::ExpertCache* cache = nullptr;
    uint8_t** stage_dev = nullptr;
    strata::rt::Event* copied = nullptr;
    strata::rt::Event* used = nullptr;
    int* used_of = nullptr;
    bool* stage_live = nullptr;
    int ring = 0;
    int& ring_cursor;
    strata::rt::Stream cs = nullptr;
    strata::rt::Stream copy = nullptr;
    bool& copy_used;

    // Stats counters written by the block.
    int64_t& experts_resident;
    int64_t& experts_streamed;

    std::string& err;
};

/// One batched routed-MoE pass across all `T` tokens of a layer: quantize activations, group routing pairs,
/// stage/stream each expert batch once, dispatch the layer's expert kernels, then combine all slots.
bool moe_experts_batch(MoeExpertsBatchArgs& args);

}  // namespace strata::mixture_of_experts
