// engine/include/strata/engine/model_interface.hpp
// 模型抽象接口 - 使引擎可以支持不同的模型实现
#pragma once

#include <string>
#include <vector>
#include <memory>

namespace strata::engine {

/// 模型能力描述
struct ModelCapabilities {
    int n_layers = 0;
    int n_heads = 0;
    int hidden_dim = 0;
    bool supports_mtp = false;
    bool supports_batch = false;
    // ... 更多能力标志
};

/// 模型实例接口 - Qwen4 和其他模型需要实现这个接口
class ModelInterface {
public:
    virtual ~ModelInterface() = default;
    
    /// 获取模型能力
    virtual ModelCapabilities capabilities() const = 0;
    
    /// 加载模型权重
    virtual bool load_weights(const std::string& path) = 0;
    
    /// 执行一层计算
    virtual bool compute_layer(int layer_id, void* stream) = 0;
    
    /// 执行注意力计算
    virtual bool compute_attention(void* stream) = 0;
    
    /// 执行前馈网络
    virtual bool compute_ffn(void* stream) = 0;
    
    /// 获取层数
    virtual int num_layers() const = 0;
    
    /// 清理资源
    virtual void cleanup() = 0;
};

/// 模型工厂函数类型
using ModelFactory = std::unique_ptr<ModelInterface>(*)();

/// 注册模型工厂
void register_model_factory(const std::string& name, ModelFactory factory);

/// 创建模型实例
std::unique_ptr<ModelInterface> create_model(const std::string& name);

} // namespace strata::engine
