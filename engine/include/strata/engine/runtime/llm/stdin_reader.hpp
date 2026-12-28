// engine/include/strata/engine/runtime/llm/stdin_reader.hpp
// 标准输入读取器 - 处理持久引擎协议的命令流
#pragma once

#include <string>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <atomic>
#include <functional>

namespace strata::runtime::llm {

/// 标准输入读取器
/// 从 stdin 读取命令，支持 STOP/QUIT 等特殊命令的快速响应
class StdinReader {
public:
    using CommandHandler = std::function<bool(const std::string& line)>;
    
    StdinReader();
    ~StdinReader();
    
    /// 启动读取线程
    /// handler: 处理每行命令，返回 false 表示停止
    void start(CommandHandler handler);
    
    /// 停止读取
    void stop();
    
    /// 检查是否已停止
    bool should_stop() const { return stop_requested_.load(); }
    
    /// 请求停止
    void request_stop() { stop_requested_.store(true); }

private:
    void read_loop(CommandHandler handler);
    
    std::thread reader_thread_;
    std::atomic<bool> stop_requested_{false};
    bool started_ = false;
};

} // namespace strata::runtime::llm
