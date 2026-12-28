// engine/src/engine/batch_manager.cpp - 批处理管理器实现
#include "strata/engine/batch_manager.hpp"
#include <vector>

namespace strata::engine {

class DefaultBatchManager : public BatchManager {
public:
    DefaultBatchManager() = default;
    ~DefaultBatchManager() override = default;
    
    bool initialize(int max_slots) override {
        max_slots_ = max_slots;
        slots_.resize(max_slots);
        for (int i = 0; i < max_slots; ++i) {
            slots_[i].slot_id = i;
            slots_[i].session_id = -1;
            slots_[i].is_active = false;
        }
        return true;
    }
    
    int allocate_slot() override {
        for (auto& slot : slots_) {
            if (!slot.is_active) {
                slot.is_active = true;
                return slot.slot_id;
            }
        }
        return -1;  // 无可用槽位
    }
    
    bool release_slot(int slot_id) override {
        if (slot_id < 0 || slot_id >= max_slots_) return false;
        slots_[slot_id].is_active = false;
        slots_[slot_id].session_id = -1;
        slots_[slot_id].current_request = ExecutionRequest{};
        return true;
    }
    
    BatchSlot* get_slot(int slot_id) override {
        if (slot_id < 0 || slot_id >= max_slots_) return nullptr;
        return &slots_[slot_id];
    }
    
    void cleanup() override {
        slots_.clear();
    }
    
private:
    std::vector<BatchSlot> slots_;
    int max_slots_ = 0;
};

std::unique_ptr<BatchManager> create_batch_manager() {
    return std::make_unique<DefaultBatchManager>();
}

} // namespace strata::engine
