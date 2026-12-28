#include "strata/models/qwen4.hpp"
#include <iostream>
#include <memory>

int main(int argc, char** argv) {
    std::cout << "=== Qwen4 Model Load Test ===" << std::endl;
    
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model.strata>" << std::endl;
        return 1;
    }
    
    std::string model_path = argv[1];
    
    // 创建模型
    strata::models::Qwen4Model model;
    
    // 加载权重
    if (!model.load(model_path)) {
        std::cerr << "Failed to load model" << std::endl;
        return 1;
    }
    
    std::cout << "Model loaded successfully" << std::endl;
    std::cout << "Config:" << std::endl;
    std::cout << "  n_layers: " << model.config().n_layers << std::endl;
    std::cout << "  n_heads: " << model.config().n_heads << std::endl;
    std::cout << "  hidden_dim: " << model.config().hidden_dim << std::endl;
    std::cout << "  vocab_size: " << model.config().vocab_size << std::endl;
    
    // 测试前向传播
    std::vector<int32_t> input = {1, 2, 3, 4, 5};
    std::vector<int32_t> output;
    
    std::cout << "Testing forward pass..." << std::endl;
    if (!model.forward(input, output)) {
        std::cerr << "Forward pass failed" << std::endl;
        return 1;
    }
    
    std::cout << "Forward pass succeeded" << std::endl;
    std::cout << "Output size: " << output.size() << std::endl;
    
    // 清理
    model.cleanup();
    
    std::cout << "=== Test passed ===" << std::endl;
    return 0;
}
