#pragma once

#include "strata/engine/model.hpp"
#include "strata/engine/session.hpp"
#include "strata/engine/config.hpp"
#include <memory>
#include <vector>

namespace strata::engine {

class Engine {
public:
    explicit Engine(const EngineConfig& config);
    ~Engine();
    
    // 初始化引擎
    bool initialize();
    
    // 创建会话
    std::unique_ptr<Session> create_session();
    
    // 运行请求循环（从 stdin 读取，写入 stdout）
    int run_request_loop();
    
    // 获取模型
    Model* model() { return model_.get(); }
    
    // 获取配置
    const EngineConfig& config() const { return config_; }

private:
    // 处理单个请求
    void process_request(const std::string& line);
    
    EngineConfig config_;
    std::unique_ptr<Model> model_;
    std::vector<std::unique_ptr<Session>> sessions_;
};

} // namespace strata::engine
