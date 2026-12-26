// include/strata/blocks/hyper_connection/block.hpp - HyperConnection 计算块（残差读写与流归一化）。
#pragma once

#include "strata/blocks/block.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/weights.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <string>

namespace strata::core {
struct BlockBuffers;
}  // namespace strata::core

namespace strata::blocks {

/// 单 token 解码 HC read：一个 half 的残差归一化 / down-up / inject / gated mix（可融合上一 half 写回）。
struct HcDecodeReadArgs {
    const core::WeightTable& tables;
    const core::ModelGeometry& geometry;
    int64_t layer = 0;
    int half = 0;   ///< 0 = attention half, 1 = FFN half
    const core::BlockBuffers& buffers;
    bool fused = false;
    bool apply = false;          ///< fused read: 先应用上一 half 的写回
    const float* bo_prev = nullptr;
    const float* inj_prev = nullptr;
    float* inject_out = nullptr;
    void* stream = nullptr;
};
bool hc_decode_read(const HcDecodeReadArgs& args, std::string& err);

/// 单 token 解码 HC write：FFN half 的残差写回与可选控制向量叠加。
struct HcDecodeWriteArgs {
    const core::ModelGeometry& geometry;
    int64_t layer = 0;
    const core::BlockBuffers& buffers;
    bool fused = false;
    bool steer = false;
    void* stream = nullptr;
};
bool hc_decode_write(const HcDecodeWriteArgs& args, std::string& err);

/// 一次 prompt slice 的 HC read：normalize residual -> low-rank down/up + inject -> gated mix。
/// 策略开关由执行器计算后传入，块实现不读环境变量。
struct HcReadArgs {
    strata::prefill::Gemm& gemm;
    const core::LayerView& v;
    int64_t half = 0;   ///< 0 = attention half, 1 = FFN half
    const float* R = nullptr;
    int64_t T = 0;
    float* mixed = nullptr;
    uint16_t* mixed_h = nullptr;
    uint16_t* mixed_bf = nullptr;
    uint16_t* mixed_bf_lo = nullptr;
    float* inj = nullptr;
    float* xn = nullptr;
    uint16_t* xn16 = nullptr;
    uint16_t* xn16_lo = nullptr;
    float* rs = nullptr;
    float* lo = nullptr;
    uint16_t* lo16 = nullptr;
    uint16_t* lo16_lo = nullptr;
    float* gated = nullptr;
    bool xn_f16 = false;
    bool gr_unfused = false;
    bool hc_pad = false;
    bool pf_hcdown = false;
    bool hc_upmix = false;
    int64_t switch_min_t = 0;
    int64_t hc_upmix_min_t = 0;
    void* stream = nullptr;
    std::string* err = nullptr;
};

bool hc_prefill_read(const HcReadArgs& args);

}  // namespace strata::blocks
