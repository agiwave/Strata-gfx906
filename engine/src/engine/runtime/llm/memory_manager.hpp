#pragma once
/**
 * 内存管理抽象
 * 
 * 从 Qwen4 模块提取的内存管理逻辑
 */

#include <cstdint>

namespace strata::runtime::llm {

struct MemoryStats {
    uint64_t total_vram;
    uint64_t free_vram;
    uint64_t used_vram;
    uint64_t expert_cache_size;
};

class MemoryManager {
public:
    virtual ~MemoryManager() = default;
    
    // 获取内存统计
    virtual MemoryStats get_memory_stats() = 0;
    
    // 分配专家缓存
    virtual bool allocate_expert_cache(uint64_t size_bytes) = 0;
    
    // 释放专家缓存
    virtual void free_expert_cache() = 0;
};

} // namespace strata::runtime::llm
