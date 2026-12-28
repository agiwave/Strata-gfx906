// engine/include/strata/engine/session_manager.hpp
// 会话管理器 - 管理会话生命周期和检查点
#pragma once

#include <string>
#include <vector>
#include <memory>
#include <functional>

namespace strata::engine {

/// 会话状态
enum class SessionStatus {
    Created,
    Active,
    Paused,
    Completed,
    Error
};

/// 会话检查点
struct Checkpoint {
    int64_t position = 0;
    std::vector<uint8_t> state_data;
    std::string description;
};

/// 会话请求
struct SessionRequest {
    int request_id = 0;
    int max_new_tokens = 0;
    std::vector<int> prompt_tokens;
    std::function<void(int)> token_callback;
};

/// 会话管理器接口
class SessionManager {
public:
    virtual ~SessionManager() = default;
    
    /// 创建新会话
    virtual int create_session() = 0;
    
    /// 销毁会话
    virtual bool destroy_session(int session_id) = 0;
    
    /// 保存检查点
    virtual bool save_checkpoint(int session_id, const Checkpoint& ckpt) = 0;
    
    /// 恢复检查点
    virtual bool restore_checkpoint(int session_id, int64_t position) = 0;
    
    /// 获取会话状态
    virtual SessionStatus get_session_status(int session_id) = 0;
    
    /// 提交请求
    virtual bool submit_request(int session_id, const SessionRequest& request) = 0;
    
    /// 取消请求
    virtual bool cancel_request(int session_id, int request_id) = 0;
};

} // namespace strata::engine
