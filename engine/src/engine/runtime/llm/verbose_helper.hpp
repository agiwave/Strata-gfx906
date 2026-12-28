// verbose_helper.hpp - 诊断输出辅助函数
#pragma once

#include <cstdio>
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

// 常用诊断消息模板
inline void log_device_selection(int primary_device, int total_devices) {
    std::fprintf(stderr, "strata: primary device %d of %d visible\n", primary_device, total_devices);
}

inline void log_memory_allocation(const char* context, size_t bytes) {
    std::fprintf(stderr, "strata: %s allocated %.2f MiB\n", context, bytes / (1024.0 * 1024.0));
}

} // namespace strata::runtime::llm
