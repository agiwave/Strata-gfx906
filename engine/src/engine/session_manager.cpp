// engine/src/engine/session_manager.cpp - 会话管理器实现
#include "strata/engine/session_manager.hpp"
#include <unordered_map>

namespace strata::engine {

class DefaultSessionManager : public SessionManager {
public:
    DefaultSessionManager() = default;
    ~DefaultSessionManager() override = default;
    
    int create_session() override {
        int id = next_id_++;
        sessions_[id] = SessionState{id, {}, 0, true};
        return id;
    }
    
    bool destroy_session(int session_id) override {
        auto it = sessions_.find(session_id);
        if (it == sessions_.end()) return false;
        sessions_.erase(it);
        return true;
    }
    
    bool save_checkpoint(int session_id) override {
        auto it = sessions_.find(session_id);
        if (it == sessions_.end()) return false;
        checkpoints_[session_id] = Checkpoint{session_id, it->second.tokens, it->second.position};
        return true;
    }
    
    bool restore_checkpoint(int session_id) override {
        auto it = checkpoints_.find(session_id);
        if (it == checkpoints_.end()) return false;
        sessions_[session_id].tokens = it->second.tokens;
        sessions_[session_id].position = it->second.position;
        return true;
    }
    
    SessionState* get_session(int session_id) override {
        auto it = sessions_.find(session_id);
        return it != sessions_.end() ? &it->second : nullptr;
    }
    
    void cleanup() override {
        sessions_.clear();
        checkpoints_.clear();
    }
    
private:
    std::unordered_map<int, SessionState> sessions_;
    std::unordered_map<int, Checkpoint> checkpoints_;
    int next_id_ = 1;
};

std::unique_ptr<SessionManager> create_session_manager() {
    return std::make_unique<DefaultSessionManager>();
}

} // namespace strata::engine
