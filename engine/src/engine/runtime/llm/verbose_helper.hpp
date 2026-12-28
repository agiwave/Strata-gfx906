// verbose_helper.hpp - 诊断输出辅助函数
#pragma once

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace strata::runtime::llm {

// 统一诊断输出（可通过环境变量控制详细程度）
inline bool verbose_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_VERBOSE");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return enabled;
}

inline void verbose_print(const char* fmt, ...) {
    if (!verbose_enabled()) return;
    
    va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
}

// 统一的错误处理输出
inline void print_serve_error(const char* err) {
    verbose_print("strata serve: %s\n", err);
    std::printf("ERR %s\n", err);
    std::fflush(stdout);
}

inline void print_generate_error(const char* err) {
    verbose_print("strata generate: %s\n", err);
    std::printf("ERR %s\n", err);
    std::fflush(stdout);
}


// 检查环境变量是否设置且非空
inline bool env_is_set(const char* env) {
    return env != nullptr && env[0] != '\0';
}

} // namespace strata::runtime::llm
