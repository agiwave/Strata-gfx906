// include/strata/core/adapt_coverage_rules.hpp - the #4870 mid-coverage adaptive-tier defaults as a pure rule (no GPU needed to test).
//
// The mid-coverage adaptive-tier curve doubles the swap rate for caches holding 15%..65% of the routed experts.
// Per-device defaults belong in ACE; Strata has one explicit default, overridable by STRATA_ADAPT_MID=1/0 and
// --adapt-every / --adapt-swaps / --adapt-decay.
#pragma once

namespace strata::core {

constexpr double kAdaptMidCoverageLow = 0.15;    ///< share of the routed experts the VRAM cache holds: lower bound
constexpr double kAdaptMidCoverageHigh = 0.65;   ///< ...and upper bound of the mid-coverage band

/// The default for the mid-coverage curve.
constexpr bool adapt_mid_default_on() noexcept {
    return false;
}

/// STRATA_ADAPT_MID: "1" -> on, "0" -> off, unset or anything else -> `default_on`.
inline bool adapt_mid_coverage_enabled(const char* env, bool default_on) noexcept {
    if (env != nullptr && env[0] == '1' && env[1] == '\0') return true;
    if (env != nullptr && env[0] == '0' && env[1] == '\0') return false;
    return default_on;
}

/// Whether the 2 / 192 / 0.92 defaults replace the 4 / 96 / 0.70 ones for a cache holding `coverage` (0..1) of the routed experts.
inline bool adapt_mid_coverage_applies(double coverage, const char* env, bool default_on) noexcept {
    return adapt_mid_coverage_enabled(env, default_on) && coverage >= kAdaptMidCoverageLow && coverage <= kAdaptMidCoverageHigh;
}

}  // namespace strata::core
