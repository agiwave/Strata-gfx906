// include/strata/memory/workspace.hpp - 工作区字节布局计划。
//
// WorkspacePlan 只描述“按固定对齐顺序切出的各段字节范围”，不拥有内存；
// 尺寸计算与切分消费同一份计划，避免两处各自累加导致偏移漂移。
#pragma once

#include <cstdint>

namespace strata::memory {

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
