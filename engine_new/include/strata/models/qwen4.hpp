#pragma once

#include "strata/engine/model.hpp"
#include <string>
#include <vector>

namespace strata::models {

class Qwen4Model : public strata::engine::Model {
public:
    Qwen4Model();
    ~Qwen4Model() override;
    
    // 加载权重
    bool load(const std::string& path) override;
    
    // 前向传播
    bool forward(
        const std::vector<int32_t>& tokens,
        std::vector<int32_t>& output
    ) override;
    
    // 获取配置
    const strata::engine::ModelConfig& config() const override;
    
    // 清理资源
    void cleanup() override;

private:
    struct Impl;
    Impl* impl_;
    
    strata::engine::ModelConfig config_;
};

} // namespace strata::models
