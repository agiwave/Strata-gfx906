// include/strata/blocks/moe/block.hpp - MoE 计算块的共享入口（router）。
#pragma once

#include "strata/blocks/block.hpp"
#include "strata/core/layout.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <string>

namespace strata::blocks {

/// Batched router: logits from BF16 activation, top-k routing ids/weights.
struct MoeRouterArgs {
    strata::prefill::Gemm& gemm;
    const core::LayerView& v;
    const uint16_t* mixed_bf = nullptr;
    const uint16_t* mixed_bf_lo = nullptr;
    float* logits = nullptr;
    int32_t* ids = nullptr;
    float* weights = nullptr;
    int64_t T = 0;
    int64_t n_expert = 0;
    void* stream = nullptr;
    std::string* err = nullptr;
};

struct MoeCombineArgs {
    const float* parts = nullptr;
    const int32_t* slot = nullptr;
    const float* weights = nullptr;
    const float* shared = nullptr;
    const float* shared_gate = nullptr;
    float* out = nullptr;
    int64_t T = 0;
    void* stream = nullptr;
};

struct MoeSharedInitArgs {
    const float* shared = nullptr;
    const float* shared_gate = nullptr;
    float* acc = nullptr;
    int64_t T = 0;
    void* stream = nullptr;
};

bool moe_router_prefill(const MoeRouterArgs& args);
/// 汇总 routed experts 与 shared expert，写回 block 输出。
void moe_combine_batch(const MoeCombineArgs& args);
/// 用 shared expert 初始化 MoE 累加器。
void moe_shared_init_batch(const MoeSharedInitArgs& args);

}  // namespace strata::blocks
