// src/modules/mixture_of_experts/block.hpp
#pragma once

#include "strata/compute/block_common.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/weights.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <string>

namespace strata::core {
struct Doorbell;
struct MoEBuffers;
}  // namespace strata::core

namespace strata::mixture_of_experts {

/// 单 token 解码路径的 MoE 策略开关（由执行器解析，块内不读全局配置）。
struct MoeDecodePolicy {
    bool native_bf16_projections = false;   ///< 路由投影使用原生 BF16 GEMV
    bool publish_kernel = true;             ///< 用门铃内核发布路由输入/结果
};

/// 单 token 解码路由：router 投影 + top-k + 可选门铃发布。
struct MoeRouteDecodeArgs {
    const core::WeightTable& tables;
    const core::ModelGeometry& geometry;
    int64_t layer = 0;
    int64_t k = 0;
    const core::MoEBuffers& buffers;
    const float* x = nullptr;
    void* stream = nullptr;
    const core::Doorbell* db = nullptr;
    MoeDecodePolicy policy{};
};
bool moe_route_decode(const MoeRouteDecodeArgs& args, std::string& err);

/// 单 token 解码 combine：按路由权重汇总 routed parts 并加上 shared 输出。
struct MoeCombineDecodeArgs {
    const core::ModelGeometry& geometry;
    int64_t layer = 0;
    int64_t k = 0;
    const core::MoEBuffers& buffers;
    const float* parts = nullptr;
    float* out = nullptr;
    void* stream = nullptr;
};
bool moe_combine_decode(const MoeCombineDecodeArgs& args, std::string& err);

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

}  // namespace strata::mixture_of_experts
