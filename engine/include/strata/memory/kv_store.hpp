// include/strata/memory/kv_store.hpp - QSA 层状态数组的显式 owner。
//
// 原先 `SessionState::qsa_states` 是裸指针 + 手工 new[]/delete[]，所有权只存在于注释里：
//   * `adopt()` 接管一块 new[] 分配的 QsaState 数组，析构/reset 时释放；
//   * `borrow()` 仅借用外部数组（临时探针或元数据模板），不释放；
//   * 索引与只读指针转换保持既有调用形式，便于按值访问但禁止隐式拷贝。
#pragma once

#include "strata/core/block_types.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::memory {

class KvStore {
public:
    KvStore() noexcept = default;
    ~KvStore() { release(); }

    KvStore(const KvStore&) = delete;
    KvStore& operator=(const KvStore&) = delete;

    KvStore(KvStore&& other) noexcept : states_(other.states_), owned_(other.owned_) {
        other.states_ = nullptr;
        other.owned_ = false;
    }
    KvStore& operator=(KvStore&& other) noexcept {
        if (this != &other) {
            release();
            states_ = other.states_;
            owned_ = other.owned_;
            other.states_ = nullptr;
            other.owned_ = false;
        }
        return *this;
    }

    /// 接管 `new[]` 分配的数组；旧数组若由本对象拥有会先释放。
    void adopt(strata::core::QsaState* states) noexcept {
        release();
        states_ = states;
        owned_ = states != nullptr;
    }

    /// 借用外部数组：只读写，不负责释放。
    void borrow(strata::core::QsaState* states) noexcept {
        release();
        states_ = states;
        owned_ = false;
    }

    void release() noexcept {
        if (owned_) delete[] states_;
        states_ = nullptr;
        owned_ = false;
    }

    strata::core::QsaState* data() const noexcept { return states_; }
    bool owns() const noexcept { return owned_; }

    explicit operator bool() const noexcept { return states_ != nullptr; }
    operator strata::core::QsaState*() const noexcept { return states_; }
    strata::core::QsaState& operator[](std::ptrdiff_t i) const noexcept { return states_[i]; }
    bool operator==(std::nullptr_t) const noexcept { return states_ == nullptr; }
    bool operator!=(std::nullptr_t) const noexcept { return states_ != nullptr; }

private:
    strata::core::QsaState* states_ = nullptr;
    bool owned_ = false;
};

}  // namespace strata::memory
