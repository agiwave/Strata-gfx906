// feed_forward 模块私有实现：稠密 FFN（SwiGLU）的 prefill / decode 计算桥接。
//
// 稠密 FFN：out = down @ swiglu(gate @ x, up @ x)，权重为每层的
// ffn_gate.weight [n_embd, n_ff]、ffn_up.weight [n_embd, n_ff]、ffn_down.weight [n_ff, n_embd]。
// 与 shared_expert 同构，但无共享专家标量门控（ffn_gate_inp_shexp）。
//
// 权重以 WeightRef* 直接传入（与 gemm 模块一致：调用方经 LayerView 解析后传指针），
// 模块自身不依赖 WeightTable/LayerView 的解析，便于合成数据的模块级位级测试。
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/core/weights.hpp"
#include "strata/prefill/gemm.hpp"

#include <cstdint>
#include <string>

namespace strata::feed_forward_module {

// 稠密 FFN prefill：T 个 token，bf16/f16 激活，Gemm 批量投影路径。
// 镜像 shared_expert_prefill：native_proj(gate) + native_proj(up) -> swiglu_pair -> native_proj(down)。
// gate/up/down 须为 native GGUF 布局（WeightRef::native_data 非空），由调用方经 LayerView 解析后传入。
struct DenseFfnArgs {
    strata::prefill::Gemm& gemm;
    const core::WeightRef* wg = nullptr;  // ffn_gate.weight [n_embd, n_ff]
    const core::WeightRef* wu = nullptr;  // ffn_up.weight [n_embd, n_ff]
    const core::WeightRef* wd = nullptr;  // ffn_down.weight [n_ff, n_embd]
    const uint16_t* mixed_h = nullptr;    // [T, n_embd] bf16/f16 输入激活
    const uint16_t* mixed_bf = nullptr;   // [T, n_embd] bf16 副本（proj_x_bf16 时作为投影输入）
    float* gate = nullptr;                // [T, n_ff] gate 投影输出
    float* up = nullptr;                  // [T, n_ff] up 投影输出
    uint16_t* h16 = nullptr;              // [T, n_ff] SwiGLU 输出（fp16，allow_h16_bf16 时为 bf16）
    float* out = nullptr;                 // [T, n_embd] FFN 输出（float，与 shared_expert 的 shared 一致）
    int64_t T = 0;
    bool proj_x_bf16 = false;
    bool allow_h16_bf16 = false;
    void* stream = nullptr;
    std::string* err = nullptr;
};
bool dense_ffn_prefill(const DenseFfnArgs& args);

// 稠密 FFN decode：单 token，float 激活，native GGUF 投影权重。
// 计算链（与参考 q36_engine 稠密 FFN 一致）：
//   native_quantize_q8_1(x) -> native_mmvq(gate/up) -> native_swiglu_quantize_q8_1 -> native_mmvq(down)。
// gate/up/down 均须为 native 权重（WeightRef::native_data 非空）；否则返回 false（量化投影路径为后续项）。
// 暂存尺寸：x_q8_1 需 native_q8_1_bytes(n_embd, 1) 字节，swiglu_q8_1 需 native_q8_1_bytes(n_ff, 1) 字节。
struct DenseFfnDecodeArgs {
    const core::ModelGeometry& geometry;
    const core::WeightRef* wg = nullptr;  // ffn_gate.weight [n_embd, n_ff]
    const core::WeightRef* wu = nullptr;  // ffn_up.weight [n_embd, n_ff]
    const core::WeightRef* wd = nullptr;  // ffn_down.weight [n_ff, n_embd]
    const float* x = nullptr;             // [n_embd] 输入激活（float）
    float* out = nullptr;                 // [n_embd] 输出激活
    float* gate = nullptr;                // [n_ff] gate 投影输出
    float* up = nullptr;                  // [n_ff] up 投影输出
    void* x_q8_1 = nullptr;               // x 的 q8_1 暂存
    void* swiglu_q8_1 = nullptr;          // SwiGLU 输出的 q8_1 暂存
    void* stream = nullptr;
};
bool dense_ffn_decode(const DenseFfnDecodeArgs& args, std::string& err);

}  // namespace strata::feed_forward_module