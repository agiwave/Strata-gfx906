#pragma once
// PCIe share rules for MoE expert miss handling.
// ACE handles all devices uniformly; device-specific branching is removed.
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace strata {

inline constexpr double kPcieCeilingShipped = 0.60;
inline constexpr double kPcieCeilingFollow  = 0.95;

inline double pcie_pool_k(double r, bool k_rule) {
    if (!k_rule || r >= 30.0) return 1.85;
    if (r <= 12.0) return 0.8;
    return 0.8 + (r - 12.0) / 18.0 * (1.85 - 0.8);
}

inline double pcie_share_for(double link, double r, double ceiling, bool k_rule) {
    const double raw = link / (link + pcie_pool_k(r, k_rule) * r);
    return std::min(ceiling, std::max(0.10, std::round(raw * 20.0) / 20.0));
}

/// Auto-split: env wins, else enabled unless v026 compat mode.
inline bool pcie_auto_split_default(bool v026, const char* env) {
    if (env != nullptr && env[0] != 0) return std::atoi(env) != 0;
    return !v026;
}

/// K-rule: env wins, else enabled unless v026 compat mode.
inline bool pcie_k_rule_default(bool v026, const char* env) {
    if (env != nullptr && env[0] != 0) return std::atoi(env) != 0;
    return !v026;
}

/// Share ceiling: env wins (clamped 0.10..1.0), else follow ceiling unless v026.
inline double pcie_share_ceiling(bool v026, const char* env) {
    if (env != nullptr && env[0] != 0) return std::min(1.0, std::max(0.10, std::atof(env)));
    return v026 ? kPcieCeilingShipped : kPcieCeilingFollow;
}

inline constexpr double kPcieFastLinkMinGbps = 20.0;
inline constexpr double kPcieFastLinkRatio   = 0.75;

/// Fast-link: opt-in via env, no device gating.
inline bool pcie_fast_link_on(const char* env) {
    return env != nullptr && env[0] != 0 && std::atoi(env) != 0;
}

inline double pcie_share_for_fast(double link, double r, double ceiling, bool k_rule, bool fast_link) {
    if (fast_link && link >= kPcieFastLinkMinGbps && (r <= 0.0 || link >= kPcieFastLinkRatio * r))
        return 1.0;
    return pcie_share_for(link, r, ceiling, k_rule);
}

inline double pcie_start_frac_fast(double gbps, double base, bool fast_link) {
    if (fast_link && gbps >= kPcieFastLinkMinGbps) return 1.0;
    return gbps <= 0.0 ? base : base * std::min(1.0, gbps / 20.0);
}

}  // namespace strata