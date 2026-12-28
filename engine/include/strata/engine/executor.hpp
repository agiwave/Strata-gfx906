// engine/include/strata/engine/executor.hpp
// 通用引擎执行器 - 负责调度预填充、解码、批处理等流程
#pragma once

#include "model_interface.hpp"
#include <functional>
#include <string>
#include <vector>

namespace strata::engine {

/// 执行请求
struct ExecutionRequest {
    std::vector<int> prompt_tokens;
    int max_new_tokens = 0;
    int slot = -1;  // 批处理槽位，-1 表示非批处理
};

/// 执行结果
struct ExecutionResult {
    std::vector<int> generated_tokens;
    int prompt_tokens_used = 0;
    double prompt_ms = 0.0;
    double decode_ms = 0.0;
    std::string status;  // "stop", "length", "cancel", "nonfinite"
};

/// 引擎执行器接口
class EngineExecutor {
public:
    virtual ~EngineExecutor() = default;
    
    /// 初始化执行器
    virtual bool initialize(ModelInterface* model) = 0;
    
    /// 执行单个请求
    virtual ExecutionResult execute(const ExecutionRequest& request) = 0;
    
    /// 执行批处理请求
    virtual std::vector<ExecutionResult> execute_batch(
        const std::vector<ExecutionRequest>& requests) = 0;
    
    /// 取消当前执行
    virtual void cancel() = 0;
    
    /// 清理资源
    virtual void cleanup() = 0;
};

/// 创建执行器工厂函数类型
using ExecutorFactory = std::unique_ptr<EngineExecutor>(*)();

} // namespace strata::engine
