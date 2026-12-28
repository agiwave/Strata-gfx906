#include "strata/engine/engine.hpp"
#include <iostream>
#include <sstream>

namespace strata::engine {

Engine::Engine(const EngineConfig& config)
    : config_(config) {
}

Engine::~Engine() = default;

bool Engine::initialize() {
    if (!config_.validate()) {
        std::cerr << "Engine::initialize: invalid config" << std::endl;
        return false;
    }
    
    // TODO: 创建模型实例
    // model_ = std::make_unique<Qwen4Model>();
    
    if (!model_) {
        std::cerr << "Engine::initialize: model not created" << std::endl;
        return false;
    }
    
    if (!model_->load(config_.model_path)) {
        std::cerr << "Engine::initialize: failed to load model" << std::endl;
        return false;
    }
    
    std::cout << "Engine initialized successfully" << std::endl;
    return true;
}

std::unique_ptr<Session> Engine::create_session() {
    if (!model_) {
        std::cerr << "Engine::create_session: model not initialized" << std::endl;
        return nullptr;
    }
    
    auto session = std::make_unique<Session>(*model_, config_.session);
    Session* ptr = session.get();
    sessions_.push_back(std::move(session));
    return std::unique_ptr<Session>(ptr);
}

void Engine::process_request(const std::string& line) {
    // 简单解析: GEN <max_tokens> <token1,token2,...>
    std::istringstream iss(line);
    std::string cmd;
    iss >> cmd;
    
    if (cmd == "GEN") {
        int max_tokens;
        iss >> max_tokens;
        
        std::vector<int32_t> prompt;
        std::string token_str;
        while (iss >> token_str) {
            try {
                prompt.push_back(std::stoi(token_str));
            } catch (...) {
                std::cerr << "Invalid token: " << token_str << std::endl;
                return;
            }
        }
        
        auto session = create_session();
        if (!session) {
            std::cerr << "Failed to create session" << std::endl;
            return;
        }
        
        bool success = session->generate(prompt, [](int32_t token) {
            std::cout << "T " << token << std::endl;
        });
        
        if (success) {
            std::cout << "DONE" << std::endl;
        } else {
            std::cout << "ERR generation failed" << std::endl;
        }
        
    } else if (cmd == "STOP") {
        // TODO: 停止当前会话
        std::cout << "OK" << std::endl;
        
    } else if (cmd == "QUIT") {
        // TODO: 退出
        std::cout << "BYE" << std::endl;
        
    } else {
        std::cerr << "Unknown command: " << cmd << std::endl;
    }
}

int Engine::run_request_loop() {
    std::string line;
    
    while (std::getline(std::cin, line)) {
        if (line.empty()) {
            continue;
        }
        
        process_request(line);
        
        if (line == "QUIT") {
            break;
        }
    }
    
    return 0;
}

} // namespace strata::engine
