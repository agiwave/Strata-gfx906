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

} // namespace strata::runtime::llm
