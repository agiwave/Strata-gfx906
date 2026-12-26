// include/strata/blocks/projection.hpp - 预填充/块执行共享的宿主投影封装。
//
// 把 WeightRef 的 native/bf16 表示与 Gemm 调用收口到一处，避免每个计算块重复写权重类型检查与可选诊断。
#pragma once

#include "strata/core/weights.hpp"
#include "strata/kernels/s_gemv.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <string>

namespace strata::blocks {

/// 量化张量的三平面（codes/scales/offset）在已加载区域内的位置；offset 在无偏移平面时为 null。
struct Planes {
    const uint8_t* codes = nullptr;
    const float* scales = nullptr;
    const float* offset = nullptr;
};

/// 从 WeightRef 的 canonical 属性构造 SForm；未量化张量直接失败并命名张量。
bool sform_of(const core::WeightRef& r, strata::kernels::SForm& f, const std::string& name, std::string& err);
/// 按 WeightRef 记录的平面尺寸定位三平面并校验其和等于张量字节数。
bool plane_ptrs(const core::WeightRef& r, const std::string& name, Planes& out, std::string& err);

bool native_proj(strata::prefill::Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T,
                 const std::string& name, std::string& err, int64_t ldy = 0, int64_t ldx = 0,
                 const uint16_t* X_bf16 = nullptr);

bool bf16_proj(strata::prefill::Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T,
               const std::string& name, std::string& err, int64_t ldy = 0, const uint16_t* X_lo = nullptr,
               int64_t ldx = 0, void* stream = nullptr, bool x_f16 = false);

}  // namespace strata::blocks
