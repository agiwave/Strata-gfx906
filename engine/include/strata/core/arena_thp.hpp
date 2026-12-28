// include/strata/core/arena_thp.hpp - 通用 arena 透明大页请求策略（与设备/后端无关）。
#pragma once

#include <cstdlib>

namespace strata::core {

/// 是否跳过 arena 的 MADV_HUGEPAGE 请求：`no_arena_thp` 是 STRATA_NO_ARENA_THP（nullptr 表示未设置）：
/// "0" 请求大页，其他非 null 值跳过；未设置时按 `igpu_rule` 与系统 THP 模式决定。
inline bool arena_skip_thp_request(const char* no_arena_thp, bool thp_always, bool igpu_rule) {
    if (no_arena_thp != nullptr) return no_arena_thp[0] != '0' || thp_always;
    return thp_always || igpu_rule;
}

}  // namespace strata::core
