#pragma once

#include "strata/engine/model.hpp"
#include "strata/engine/config.hpp"
#include <functional>
#include <atomic>
#include <vector>

namespace strata::engine {

class Session {
public:
    Session(Model& model, const SessionConfig& config);
    ~Session();
    
    // 生成文本
    // prompt: 输入 prompt tokens
    // callback: 每个生成的 token 的回调
    bool generate(
        const std::vector<int32_t>& prompt,
        std::function<void(int32_t)> callback
    );
    
    // 停止生成
    void stop();
    
    // 状态查询
    bool is_running() const { return is_running_.load(); }
    
    // 获取配置
    const SessionConfig& config() const { return config_; }

private:
    Model& model_;
    SessionConfig config_;
    std::atomic<bool> is_running_;
    std::atomic<bool> stop_requested_;
};

} // namespace strata::engine
