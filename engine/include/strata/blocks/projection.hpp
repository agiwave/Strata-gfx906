// include/strata/blocks/projection.hpp - 预填充/块执行共享的宿主投影封装。
//
// 把 WeightRef 的 native/bf16 表示与 Gemm 调用收口到一处，避免每个计算块重复写权重类型检查与可选诊断。
#pragma once

#include "strata/core/weights.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <string>

namespace strata::blocks {

bool native_proj(strata::prefill::Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T,
                 const std::string& name, std::string& err, int64_t ldy = 0, int64_t ldx = 0,
                 const uint16_t* X_bf16 = nullptr);

bool bf16_proj(strata::prefill::Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T,
               const std::string& name, std::string& err, int64_t ldy = 0, const uint16_t* X_lo = nullptr,
               int64_t ldx = 0, void* stream = nullptr, bool x_f16 = false);

}  // namespace strata::blocks
