// include/strata/memory/workspace.hpp - 工作区字节布局计划与显式 owner/view 类型。
//
// WorkspacePlan 只描述“按固定对齐顺序切出的各段字节范围”，不拥有内存；
// Workspace 是设备工作区的显式 owner（移动语义 + 析构释放），WorkspaceView 是对已切分 arena 的非拥有视图；
// 尺寸计算、切分与生命周期都由这里表达，消费方不再各自维护裸指针与释放约定。
#pragma once

#include "strata/memory/arena.hpp"
#include "strata/platform/runtime.hpp"

#include <cstdint>

namespace strata::memory {

/// 非拥有的工作区视图：只在 owner 存活期间有效（如调用方传入 session_init 的 arena）。
struct WorkspaceView {
    std::uint8_t* base = nullptr;
    std::uint64_t bytes = 0;

    bool valid() const noexcept { return base != nullptr && bytes > 0; }
    template <class T>
    T* at(std::uint64_t offset) const noexcept {
        return reinterpret_cast<T*>(base + offset);
    }
    bool contains(std::uint64_t offset, std::uint64_t length) const noexcept {
        return base != nullptr && offset <= bytes && length <= bytes - offset;
    }
    ArenaCarver carver() const noexcept { return ArenaCarver(base, bytes); }
};

/// 设备工作区的显式 owner：allocate/adopt 取得所有权，reset/析构按运行时分配记录释放。
class Workspace {
public:
    Workspace() = default;
    ~Workspace() { reset(); }
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;

    Workspace(Workspace&& other) noexcept : base_(other.base_), bytes_(other.bytes_) {
        other.base_ = nullptr;
        other.bytes_ = 0;
    }
    Workspace& operator=(Workspace&& other) noexcept {
        if (this != &other) {
            reset();
            base_ = other.base_;
            bytes_ = other.bytes_;
            other.base_ = nullptr;
            other.bytes_ = 0;
        }
        return *this;
    }

    bool allocate(std::uint64_t bytes) {
        reset();
        if (bytes == 0) return true;
        if (strata::rt::malloc(&base_, bytes) != strata::rt::Ok) {
            base_ = nullptr;
            return false;
        }
        bytes_ = bytes;
        return true;
    }

    /// 接管一段已分配的 arena；旧内容先释放。
    void adopt(void* base, std::uint64_t bytes) noexcept {
        reset();
        base_ = base;
        bytes_ = bytes;
    }

    void reset() noexcept {
        if (base_ != nullptr) (void) strata::rt::free(base_);
        base_ = nullptr;
        bytes_ = 0;
    }

    bool empty() const noexcept { return base_ == nullptr; }
    void* base() const noexcept { return base_; }
    std::uint64_t bytes() const noexcept { return bytes_; }
    WorkspaceView view() const noexcept { return WorkspaceView{static_cast<std::uint8_t*>(base_), bytes_}; }

private:
    void* base_ = nullptr;
    std::uint64_t bytes_ = 0;
};

struct WorkspaceSegment {
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
};

class WorkspacePlan {
public:
    explicit WorkspacePlan(std::uint64_t align = 256) noexcept : align_(align ? align : 1) {}

    /// 追加一段 `bytes` 字节的工作区，返回其对齐后的偏移与长度。
    WorkspaceSegment add(std::uint64_t bytes) noexcept {
        const std::uint64_t offset = round_up(used_, align_);
        used_ = offset + bytes;
        return WorkspaceSegment{offset, bytes};
    }

    std::uint64_t used() const noexcept { return used_; }
    std::uint64_t aligned_total() const noexcept { return round_up(used_, align_); }
    std::uint64_t align() const noexcept { return align_; }

private:
    static std::uint64_t round_up(std::uint64_t n, std::uint64_t a) noexcept { return (n + a - 1) / a * a; }

    std::uint64_t align_ = 256;
    std::uint64_t used_ = 0;
};

}  // namespace strata::memory
