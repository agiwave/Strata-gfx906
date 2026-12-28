#pragma once

#include "strata/engine/config.hpp"
#include <vector>
#include <string>

namespace strata::engine {

class Model {
public:
    virtual ~Model() = default;
    
    // 加载权重
    virtual bool load(const std::string& path) = 0;
    
    // 前向传播
    // tokens: 输入 token ID
    // output: 输出（下一个 token 的 logits 或 token ID）
    virtual bool forward(
        const std::vector<int32_t>& tokens,
        std::vector<int32_t>& output
    ) = 0;
    
    // 获取配置
    virtual const ModelConfig& config() const = 0;
    
    // 清理资源
    virtual void cleanup() = 0;
};

} // namespace strata::engine
