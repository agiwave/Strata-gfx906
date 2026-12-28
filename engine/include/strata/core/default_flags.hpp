// include/strata/core/default_flags.hpp - 通用运行开关默认来源标记（与设备架构无关）。
//
// 设备专属默认值表已移除，默认来源统一由 ACE/运行配置决定；这里只保留
// 少量宿主逻辑用于区分“用户显式设置”与“默认未设置”。
#pragma once

namespace strata::core {

inline bool& adapt_fetch_default_flag() { static bool v = false; return v; }
inline bool adapt_fetch_is_default() { return adapt_fetch_default_flag(); }

inline bool& gdn_split_default_flag() { static bool v = false; return v; }
inline bool gdn_split_is_default() { return gdn_split_default_flag(); }

struct GdnSplitWindowFix {
    bool drop_default_split;
    int lookup_max_t;
};

inline GdnSplitWindowFix gdn_split_window_fix(bool split_on, bool split_from_default,
                                              int lookup_max_t, int verify_max_t) {
    if (!split_on || lookup_max_t <= verify_max_t) return {false, lookup_max_t};
    if (split_from_default) return {true, lookup_max_t};
    return {false, verify_max_t};
}

}  // namespace strata::core
