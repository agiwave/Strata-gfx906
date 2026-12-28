// include/strata/scheduler/prefill_fit_out.hpp - 与模型无关的预填充分块扫描规则。
//
// 扫描取 256-token 网格上满足专家缓存借用约束的最大 chunk；同时在单设备、等分切块与请求级尾块借用下，
// 判定扫描是否需要计入短尾。所有规则均为纯函数，不依赖具体模型或设备。
#pragma once

#include <cstdint>

namespace strata::scheduler::fit_out {

/// 扫描所知晓的分块条件。
struct ScanCase {
    bool auto_chunk = false;      // 自动选择 chunk（而非显式指定）
    bool one_gpu = false;         // 单设备、单槽、无 head alias
    bool tail_loan = false;       // 请求布局按自身尾块借用
    bool equal_cut = false;       // 采用等分切块
    bool fused_at_chunk = false;  // 当前 chunk 会切出短尾
};

/// 扫描计入的尾块：0 表示等分与尾块借用下不会再出现短尾；-1 表示沿用旧的 floor - 1 计数。
constexpr int64_t scan_tail(const ScanCase& c) {
    return c.auto_chunk && c.one_gpu && c.tail_loan && c.equal_cut && c.fused_at_chunk ? 0 : -1;
}

/// 扫描选出的 chunk：计入尾块 0 且找到更大 chunk 时取它，否则维持 today。
constexpr int64_t pick(int64_t today, int64_t tail0, int64_t tail) {
    return tail == 0 && tail0 > today ? tail0 : today;
}

/// 等分切块借用更大时是否保留 today 的切法；尾块 0 扫描后仅允许不超过 small_max 的 today chunk。
constexpr bool today_cut_ok(int64_t tail, int64_t today_chunk, int64_t small_max) {
    return tail < 0 || today_chunk <= small_max;
}

/// RAM 副本的借用区域容量：取 today 与尾块 0 扫描两者的较大起始借用。
constexpr int64_t region_slots(int64_t today_k, int64_t tail0_k, int64_t tail) {
    return tail == 0 && tail0_k > today_k ? tail0_k : today_k;
}

/// 借用区域是否覆盖某次扫描的起始借用；region_k < 0 表示无区域限制。
constexpr bool region_holds(int64_t loan_k, int64_t region_k) {
    return region_k < 0 || loan_k <= region_k;
}

/// 借用槽位约束：k > 0，保留 keep 个槽位，且启用上限时不超过 pct%。
constexpr bool loan_fits(int64_t k, int64_t slots, int64_t keep, int64_t pct, bool cap) {
    return k > 0 && k + keep <= slots && !(cap && k * 100 > pct * slots);
}

/// 在 256-token 网格上二分求 ok 接受的最大 chunk。
template <class Ok>
constexpr int64_t biggest_chunk(int64_t ceiling, Ok&& ok) {
    if (ceiling < 256) return 0;
    int64_t lo = 1, hi = ceiling / 256, best = 0;
    while (lo <= hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (ok(mid * 256)) { best = mid * 256; lo = mid + 1; } else hi = mid - 1;
    }
    return best;
}

/// 显式 chunk 的回退：能放下就保持原值（保留非 256 倍数），否则沿 256 网格向下找最大可行值。
/// 向下遍历而非二分，以兼容非单调的借用判定。
template <class Ok>
constexpr int64_t fit_explicit_chunk(int64_t requested, Ok&& ok) {
    if (requested < 256) return 0;
    if (ok(requested)) return requested;
    for (int64_t c = (requested % 256 == 0) ? (requested - 256) : ((requested / 256) * 256); c >= 256; c -= 256) {
        if (ok(c)) return c;
    }
    return 0;
}

}  // namespace strata::scheduler::fit_out
