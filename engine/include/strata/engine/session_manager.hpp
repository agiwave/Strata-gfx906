// engine/include/strata/engine/session_manager.hpp
// 会话管理器 - 管理对话状态、检查点和批处理槽位
#pragma once

#include <string>
#include <vector>
#include <memory>
#include <unordered_map>

namespace strata::engine {

/// 会话状态
struct SessionState {
    int id = 0;
    std::vector<int> tokens;
    int position = 0;
    bool is_active = false;
};

/// 检查点
struct Checkpoint {
    int session_id = 0;
    std::vector<int> tokens;
    int position = 0;
};

/// 会话管理器
class SessionManager {
public:
    virtual ~SessionManager() = default;
    
    /// 创建新会话
    virtual int create_session() = 0;
    
    /// 销毁会话
    virtual bool destroy_session(int session_id) = 0;
    
    /// 保存检查点
    virtual bool save_checkpoint(int session_id) = 0;
    
    /// 恢复检查点
    virtual bool restore_checkpoint(int session_id) = 0;
    
    /// 获取会话状态
    virtual SessionState* get_session(int session_id) = 0;
    
    /// 清理所有会话
    virtual void cleanup() = 0;
};

} // namespace strata::engine
