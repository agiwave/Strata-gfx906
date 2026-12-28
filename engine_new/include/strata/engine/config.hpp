#pragma once

#include <string>
#include <vector>

namespace strata::engine {

struct ModelConfig {
    int n_layers = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int hidden_dim = 0;
    int vocab_size = 0;
    int max_position = 0;
    
    bool validate() const {
        return n_layers > 0 && n_heads > 0 && hidden_dim > 0 && vocab_size > 0;
    }
};

struct SessionConfig {
    int max_tokens = 2048;
    float temperature = 0.0f;  // 0.0 = greedy
    float top_p = 1.0f;
    int top_k = 0;  // 0 = disabled
    
    bool validate() const {
        return max_tokens > 0;
    }
};

struct EngineConfig {
    std::string model_path;
    ModelConfig model;
    SessionConfig session;
    
    // 设备配置
    int device_id = 0;
    int n_devices = 1;
    
    bool validate() const {
        return !model_path.empty() && model.validate() && session.validate();
    }
};

} // namespace strata::engine
