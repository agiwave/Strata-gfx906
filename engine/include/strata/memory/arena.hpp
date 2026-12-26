// include/strata/memory/arena.hpp - 显式 arena 所有权/视图基础类型。
//
// ArenaCarver 拥有“从 base 切分”的唯一游标与对齐规则；返回的 BufferView 只是非拥有视图。
// 这样会话/工作区初始化不再各自维护 used/p 指针算术，边界与对齐只有一处实现。
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::memory {

template <class T>
struct BufferView {
    T* data = nullptr;
    std::size_t count = 0;

    bool empty() const noexcept { return data == nullptr || count == 0; }
    T* begin() const noexcept { return data; }
    T* end() const noexcept { return data + count; }
};

/// 线性 arena 切分器：按 `align` 对齐地依次切出缓冲区；超过 capacity 时标记 overflow，调用方负责失败处理。
class ArenaCarver {
public:
    static constexpr std::uint64_t kDefaultAlign = 256;

    explicit ArenaCarver(void* base, std::uint64_t capacity = 0) noexcept
        : p_(static_cast<std::uint8_t*>(base)), capacity_(capacity) {}

    std::uint8_t* take_bytes(std::uint64_t bytes, std::uint64_t align = kDefaultAlign) noexcept {
        if (align == 0) align = 1;
        const std::uint64_t start = (used_ + align - 1) / align * align;
        const std::uint64_t end = start + bytes;
        if (capacity_ != 0 && end > capacity_) overflow_ = true;
        used_ = end;
        return p_ + start;
    }

    template <class T>
    BufferView<T> take(std::size_t count, std::uint64_t align = kDefaultAlign) noexcept {
        return BufferView<T>{reinterpret_cast<T*>(take_bytes((std::uint64_t) count * sizeof(T), align)), count};
    }

    std::uint64_t used() const noexcept { return used_; }
    std::uint64_t aligned_used() const noexcept { return (used_ + kDefaultAlign - 1) / kDefaultAlign * kDefaultAlign; }
    bool overflowed() const noexcept { return overflow_; }

private:
    std::uint8_t* p_ = nullptr;
    std::uint64_t capacity_ = 0;
    std::uint64_t used_ = 0;
    bool overflow_ = false;
};

}  // namespace strata::memory
