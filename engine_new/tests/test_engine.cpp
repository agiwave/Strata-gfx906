#include "strata/engine/engine.hpp"
#include "strata/models/qwen4.hpp"
#include <iostream>
#include <memory>

int main(int argc, char** argv) {
    std::cout << "=== Strata Engine Test ===" << std::endl;
    
    // 配置
    strata::engine::EngineConfig config;
    config.model_path = "/path/to/qwen4/model.gguf";
    config.model.n_layers = 64;
    config.model.n_heads = 64;
    config.model.hidden_dim = 8192;
    config.model.vocab_size = 152064;
    
    // 创建引擎
    strata::engine::Engine engine(config);
    
    // 初始化
    if (!engine.initialize()) {
        std::cerr << "Failed to initialize engine" << std::endl;
        return 1;
    }
    
    // 创建会话
    auto session = engine.create_session();
    if (!session) {
        std::cerr << "Failed to create session" << std::endl;
        return 1;
    }
    
    // 测试生成
    std::vector<int32_t> prompt = {1, 2, 3, 4, 5};
    std::cout << "Generating..." << std::endl;
    
    bool success = session->generate(prompt, [](int32_t token) {
        std::cout << "Token: " << token << std::endl;
    });
    
    if (success) {
        std::cout << "Generation completed" << std::endl;
    } else {
        std::cerr << "Generation failed" << std::endl;
        return 1;
    }
    
    std::cout << "=== Test passed ===" << std::endl;
    return 0;
}
