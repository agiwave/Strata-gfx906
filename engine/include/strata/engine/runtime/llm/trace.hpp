// engine/include/strata/engine/runtime/llm/trace.hpp
// 追踪工具 - 用于调试和性能分析
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace strata::runtime::llm {

/// 追踪器 - 记录请求处理的各个阶段
class Tracer {
public:
    explicit Tracer(const char* env_var = "STRATA_TRACE") 
        : enabled_(std::getenv(env_var) != nullptr) {}
    
    bool enabled() const { return enabled_; }
    
    /// 记录一个追踪点
    void trace(const char* what, long long a = -1, long long b = -1) {
        if (!enabled_) return;
        
        static std::chrono::steady_clock::time_point t0;
        static bool t0_set = false;
        if (!t0_set) { t0 = std::chrono::steady_clock::now(); t0_set = true; }
        
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "strata trace: %s %lld %lld %.1f ms\n", what, a, b, ms);
        std::fflush(stderr);
    }

private:
    bool enabled_;
};

} // namespace strata::runtime::llm
