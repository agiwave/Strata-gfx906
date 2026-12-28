// include/strata/prefill/own_only_switches.hpp - the opt-in switches of Strata's fused prompt kernels that an engine built without llama.cpp's MMQ prompt kernels turns on by default.
//
// Such an engine takes the fused kernels wherever they exist for the card and the layer's formats (prefill.cpp, g_own_only_defaults); a switch the user set, either value, is kept.
// The list is fixed for the ACE-only build; a switch the user set, either value, is kept.
// No GPU, no model; own_only_switches_test checks it.
#pragma once

#include <cstring>
#include <string>
#include <vector>

namespace strata::prefill {

/// The switch names set to "1" (unless set) before main() in a build without MMQ.
inline std::vector<const char*> own_only_default_switches() {
    return {"STRATA_PF_FUSED", "STRATA_PF_FUSED_Q50", "STRATA_PF_FUSED_Q8D", "STRATA_PF_FUSED_Q8GU",
            "STRATA_PF_FUSED_Q6K", "STRATA_PF_FUSED_KQ", "STRATA_PF_FUSED_TQ"};
}

/// Whether `name` is on by default in such a build.
inline bool own_only_switch_on(const char* name) {
    for (const char* k : own_only_default_switches())
        if (std::strcmp(k, name) == 0) return true;
    return false;
}

/// The names the build itself put into the environment before main() (a name that was already there, set by the user, is not in it).  One list for the
/// whole process: the start-up initialiser in prefill.cpp fills it, the engine's start-up rules read it.
inline std::vector<std::string>& own_only_recorded() {
    static std::vector<std::string> set;
    return set;
}

/// This process is an engine built without llama.cpp's MMQ (the start-up initialiser in prefill.cpp says so, whatever the user had set).  False in every other build.
inline bool& own_only_build_flag() {
    static bool v = false;
    return v;
}
inline bool own_only_build() { return own_only_build_flag(); }

/// Sets every default switch that `get` says is not in the environment (get(name) == nullptr: a name that is there, either value, stays the user's) through
/// `set(name)`, and appends the names it set to `recorded`.  `get` and `set` are getenv and setenv("1", 0) in the engine and a fake environment in the test.
template <class Get, class Set>
inline void own_only_apply_defaults(Get get, Set set, std::vector<std::string>& recorded) {
    for (const char* k : own_only_default_switches()) {
        if (get(k) != nullptr) continue;
        set(k);
        recorded.push_back(k);
    }
}

/// Whether `name` is in the environment because the build put it there (own_only_apply_defaults ran for it) and not because the user named it.
inline bool own_only_set_by_build(const char* name, const std::vector<std::string>& recorded) {
    for (const std::string& k : recorded)
        if (k == name) return true;
    return false;
}
inline bool own_only_set_by_build(const char* name) { return own_only_set_by_build(name, own_only_recorded()); }

/// A switch the USER named: its text (getenv's answer, nullptr = unset) is non-empty and the build did not put it there.  The start-up rules that step aside for
/// a variable the user set (the small-card prompt path and STRATA_PF_FUSED) ask this instead of "is it non-empty", so that a build without MMQ, which sets
/// STRATA_PF_FUSED=1 itself, does not look like a user who chose it.
inline bool own_only_user_named(const char* name, const char* value, const std::vector<std::string>& recorded) {
    return value != nullptr && value[0] != '\0' && !own_only_set_by_build(name, recorded);
}
inline bool own_only_user_named(const char* name, const char* value) { return own_only_user_named(name, value, own_only_recorded()); }

/// The fused switches the Qwen3.6 engine's run() sets to "1" when they are unset (src/qwen35/q36_engine.cu), on both of its entries: `strata --model` (where prefill.cpp's
/// start-up list above has already run) and the standalone strata-q36 (which does not link that list).  Always the K-quant, Q6_K and Q8_0 gate/up instances (this family's
/// formats); in a build without MMQ also the Turing set-up, STRATA_PF_FUSED_SM75 (TUNE-0216: without it the standalone entry ran every Qwen3.6 layer of a Turing card on the
/// plain int8 kernels while `strata --model` took the fused ones).  STRATA_PF_FUSED itself follows fused_tile::q36_start_env.  CUDA only: a HIP build reads none of the four.
inline std::vector<const char*> q36_entry_switches(bool mmq_built) {
    std::vector<const char*> v = {"STRATA_PF_FUSED_KQ", "STRATA_PF_FUSED_Q6K", "STRATA_PF_FUSED_Q8GU"};
    if (!mmq_built) v.push_back("STRATA_PF_FUSED_SM75");
    return v;
}

}  // namespace strata::prefill
