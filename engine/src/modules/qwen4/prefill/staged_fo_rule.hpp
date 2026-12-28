// Whether the staged walk's batched group entry may take fused-only layers (layers without an MMQ tile that the fused
// kernels cover).  STRATA_PF_STAGED_FO: "1" on, "0" off, unset takes `default_on`.  Pure: no GPU, no environment read here.
#pragma once

namespace strata::prefill {

/// STRATA_PF_STAGED_FO asked for on: only "1".
inline bool staged_fo_switch(const char* env) { return env != nullptr && env[0] == '1' && env[1] == '\0'; }
/// STRATA_PF_STAGED_FO asked for off: only "0".
inline bool staged_fo_off(const char* env) { return env != nullptr && env[0] == '0' && env[1] == '\0'; }

/// "1" on, "0" off, else `default_on`.
inline bool staged_fo_decide(const char* env, bool default_on) {
    if (staged_fo_switch(env)) return true;
    if (staged_fo_off(env)) return false;
    return default_on;
}

/// A layer takes the staged group entry when it has an MMQ tile, or it is fused-only and the entry is on.
constexpr bool staged_entry_layer(bool use_mmq, bool fused_only, bool fo_on) { return use_mmq || (fused_only && fo_on); }

}  // namespace strata::prefill
