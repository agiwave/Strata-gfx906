// 通用提示路径规则（与设备无关）。
#pragma once

#include <cstdint>
#include <cstdlib>

namespace strata {

/// STRATA_PREFILL_LAYER_MAJOR 显式设置优先，未设置时默认关闭。
inline bool prefill_layer_major_resolve(const char* env, bool /*hip*/, int /*stages*/, bool /*v026*/ = false) {
    if (env != nullptr && env[0] != '\0') return std::atoi(env) != 0;
    return false;
}

/// STRATA_ROUTE_PRIOR 显式设置优先，未设置时为 0。
inline float route_prior_resolve(const char* env, bool /*hip*/, bool /*integrated*/, double /*total_bytes*/, bool /*v026*/ = false) {
    return env != nullptr ? (float) std::atof(env) : 0.0f;
}

/// 启动后的 dummy window 预热：显式 0/1 优先，未设置时在 route prior 关闭时开启。
inline bool window_warm_on(const char* warm_env, float prior) {
    if (warm_env != nullptr && warm_env[0] == '0') return false;
    if (warm_env != nullptr && warm_env[0] == '1') return true;
    return !(prior > 0.0f);
}

/// 小缓存提示路径。
struct SmallCardPromptPath {
    bool fused_off = false;
    bool layer_major = false;
    bool any() const { return fused_off || layer_major; }
};
inline constexpr long long kSmallCardChunkBelow = 8192;
inline SmallCardPromptPath small_card_prompt_path(long long default_chunk, bool hip, int stages, bool native_pack, bool v026,
                                                  bool fused_env_set, bool lm_env_set) {
    SmallCardPromptPath r;
    if (hip || v026 || !native_pack || stages > 1 || default_chunk <= 0 || default_chunk >= kSmallCardChunkBelow) return r;
    if (fused_env_set) return r;
    r.fused_off = true;
    r.layer_major = !lm_env_set;
    return r;
}

}  // namespace strata
