// include/strata/model/tensor_role.hpp - 从 GGUF/pack 张量名到语义角色的统一分类。
//
// 模型加载、prefill 计划与层查找不应各自解析字符串；这里集中定义 `blk.<n>.<role>` 的角色分类，
// 其余模块只按枚举做决策，新增张量角色只需改这一处。
#pragma once

#include <cstdint>
#include <string_view>

namespace strata::model {

enum class TensorRole : std::uint8_t {
    Unknown = 0,
    StateOut,        ///< blk.N.ssm_out.weight
    SharedGate,      ///< blk.N.ffn_gate_shexp.weight
    SharedUp,        ///< blk.N.ffn_up_shexp.weight
    MixerQkv,        ///< blk.N.attn_qkv.weight
    MixerGate,       ///< blk.N.attn_gate.weight
    QsaProjection,   ///< blk.N.attn_{q,k,v,output}.weight
};

constexpr TensorRole classify_tensor_role(std::string_view name) noexcept {
    if (name.size() <= 4 || name.substr(0, 4) != "blk.") return TensorRole::Unknown;
    const auto dot = name.find('.', 4);
    if (dot == std::string_view::npos || dot == 4) return TensorRole::Unknown;
    const auto role = name.substr(dot + 1);
    if (role == "ssm_out.weight") return TensorRole::StateOut;
    if (role == "ffn_gate_shexp.weight") return TensorRole::SharedGate;
    if (role == "ffn_up_shexp.weight") return TensorRole::SharedUp;
    if (role == "attn_qkv.weight") return TensorRole::MixerQkv;
    if (role == "attn_gate.weight") return TensorRole::MixerGate;
    if (role == "attn_q.weight" || role == "attn_k.weight" || role == "attn_v.weight" ||
        role == "attn_output.weight")
        return TensorRole::QsaProjection;
    return TensorRole::Unknown;
}

}  // namespace strata::model
