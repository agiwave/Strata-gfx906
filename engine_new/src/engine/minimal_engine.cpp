// 最小可编译版本 - 不依赖复杂的 ACE 集成
#include "strata/engine/engine.hpp"
#include "strata/engine/session.hpp"
#include <iostream>
#include <vector>

namespace strata::engine {

// 最小化的 Session 实现
Session::Session(Model& model, const SessionConfig& config)
    : model_(model)
    , config_(config)
    , is_running_(false)
    , stop_requested_(false) {
}

Session::~Session() = default;

bool Session::generate(
    const std::vector<int32_t>& prompt,
    std::function<void(int32_t)> callback
) {
    if (!config_.validate()) {
        std::cerr << "Session::generate: invalid config" << std::endl;
        return false;
    }
    
    is_running_.store(true);
    stop_requested_.store(false);
    
    std::vector<int32_t> tokens = prompt;
    std::vector<int32_t> output;
    
    for (int i = 0; i < config_.max_tokens; ++i) {
        if (stop_requested_.load()) {
            break;
        }
        
        if (!model_.forward(tokens, output)) {
            std::cerr << "Session::generate: forward pass failed" << std::endl;
            is_running_.store(false);
            return false;
        }
        
        if (output.empty()) {
            std::cerr << "Session::generate: empty output" << std::endl;
            is_running_.store(false);
            return false;
        }
        
        int32_t next_token = output[0];
        callback(next_token);
        tokens.push_back(next_token);
    }
    
    is_running_.store(false);
    return true;
}

void Session::stop() {
    stop_requested_.store(true);
}

} // namespace strata::engine
