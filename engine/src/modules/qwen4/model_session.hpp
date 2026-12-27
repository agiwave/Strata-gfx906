// Qwen4 进程内模型会话 API（模块私有实现）。
//
// 会话不拥有推理资源：调用方完成权重加载、SessionState 与 Prefill 初始化后，把资源绑定到
// ModelSession，随后可直接在进程内调用 prefill/decode；门面模块 qwen4 的 prefill/decode op
// 也通过同一实现执行。所有入口都在调用方提供的设备流上异步执行，结果写入设备侧 logits。
#pragma once

#include "layer.hpp"
#include "session.hpp"

#include <cstdint>
#include <string>

namespace strata::core {
class NativeHead;
}
namespace strata::prefill {
class Prefill;
}

namespace strata::qwen4 {

struct ModelSessionResources {
    const strata::core::WeightTable* weights = nullptr;
    const strata::core::ModelGeometry* geometry = nullptr;
    strata::core::SessionState* state = nullptr;
    strata::prefill::Prefill* prefill = nullptr;
    const strata::core::NativeHead* native_head = nullptr; // 可选：原生输出头
    void* stream = nullptr;                                 // 与 Prefill 执行流一致的设备流
};

struct ModelSessionConfig {
    ModelSessionResources resources{};
};

class ModelSession {
public:
    bool bind(const ModelSessionConfig& config, std::string& error);
    void unbind() noexcept;
    bool bound() const noexcept { return resources_.weights != nullptr; }
    int64_t vocabulary_size() const noexcept { return n_vocab_; }
    void* stream() const noexcept { return resources_.stream; }
    void set_stream(void* stream) noexcept;

    // tokens/positions 为设备指针（int64），logits 为设备指针（float[n_vocab]）。
    // Prefill 与 decode 共用同一前向路径：Prefill::run 推进会话状态，随后输出头产生末 token logits。
    bool prefill(const int64_t* tokens_device, int64_t n_tokens, int64_t pos0, float* logits_device,
                 std::string& error);
    bool decode(const int64_t* tokens_device, int64_t n_tokens, int64_t pos0, float* logits_device,
                std::string& error);

private:
    bool forward(const int64_t* tokens_device, int64_t n_tokens, int64_t pos0, float* logits_device,
                 std::string& error);
    bool run_head(float* logits_device, std::string& error);

    ModelSessionResources resources_{};
    int64_t n_vocab_ = 0;
};

}  // namespace strata::qwen4
