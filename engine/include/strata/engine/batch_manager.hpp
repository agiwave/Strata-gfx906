// engine/include/strata/engine/batch_manager.hpp
// 批处理管理器 - 管理批处理槽位和调度
#pragma once

#include "executor.hpp"
#include <vector>
#include <memory>

namespace strata::engine {

/// 批处理槽位
struct BatchSlot {
    int slot_id = 0;
    int session_id = 0;
    bool is_active = false;
    ExecutionRequest current_request;
};

/// 批处理管理器
class BatchManager {
public:
    virtual ~BatchManager() = default;
    
    /// 初始化批处理
    virtual bool initialize(int max_slots) = 0;
    
    /// 分配槽位
    virtual int allocate_slot() = 0;
    
    /// 释放槽位
    virtual bool release_slot(int slot_id) = 0;
    
    /// 获取槽位状态
    virtual BatchSlot* get_slot(int slot_id) = 0;
    
    /// 清理所有槽位
    virtual void cleanup() = 0;
};

} // namespace strata::engine
