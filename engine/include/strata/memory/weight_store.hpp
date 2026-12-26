// include/strata/memory/weight_store.hpp - 设备权重区的显式 owner。
//
// WeightStore 独占一段设备 arena 与其上的 WeightTable 元数据：所有权只经移动转移，
// reset/析构时按运行时的分配记录释放（不依赖调用方当前所在设备）。调用方通过 table()
// 读取权重视图，通过 base()/bytes() 做定价与诊断，不再自己保存裸指针与释放约定。
#pragma once

#include "strata/core/weights.hpp"
#include "strata/platform/runtime.hpp"

#include <cstdint>
#include <utility>

namespace strata::memory {

class WeightStore {
public:
    WeightStore() = default;
    ~WeightStore() { reset(); }
    WeightStore(const WeightStore&) = delete;
    WeightStore& operator=(const WeightStore&) = delete;

    WeightStore(WeightStore&& other) noexcept
        : base_(other.base_), bytes_(other.bytes_), table_(std::move(other.table_)) {
        other.base_ = nullptr;
        other.bytes_ = 0;
    }
    WeightStore& operator=(WeightStore&& other) noexcept {
        if (this != &other) {
            reset();
            base_ = other.base_;
            bytes_ = other.bytes_;
            table_ = std::move(other.table_);
            other.base_ = nullptr;
            other.bytes_ = 0;
        }
        return *this;
    }

    /// 接管一段已分配的设备 arena；旧内容先被释放。
    void adopt(void* base, std::uint64_t bytes) noexcept {
        reset();
        base_ = base;
        bytes_ = bytes;
    }

    /// 释放 arena 并清空权重表。
    void reset() noexcept {
        if (base_ != nullptr) (void) strata::rt::free(base_);
        base_ = nullptr;
        bytes_ = 0;
        table_ = strata::core::WeightTable{};
    }

    /// 用当前 arena 载入 pack 的权重表。
    bool load(const std::string& pack_dir, const std::set<std::string>* skip, std::string& err) {
        return table_.load(pack_dir, base_, bytes_, err, skip);
    }

    bool empty() const noexcept { return base_ == nullptr; }
    void* base() const noexcept { return base_; }
    std::uint64_t bytes() const noexcept { return bytes_; }
    const strata::core::WeightTable& table() const noexcept { return table_; }
    strata::core::WeightTable& table() noexcept { return table_; }

private:
    void* base_ = nullptr;
    std::uint64_t bytes_ = 0;
    strata::core::WeightTable table_;
};

}  // namespace strata::memory
