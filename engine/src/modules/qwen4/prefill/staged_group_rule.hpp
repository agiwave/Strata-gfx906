// include/strata/prefill/staged_group_rule.hpp - whether the staged walk (prompt chunks below stream_all_min(), 1,024 tokens) runs a layer's MMQ groups through
// the batched group entry (fused::group_bounds + experts_native, prefill.cpp fz_staged) in place of MMQ's per-row quantize / gather / gate-up / SwiGLU / down.
//
// ACE handles all device types uniformly. The staged group entry is enabled by default unless explicitly disabled.
// STRATA_PF_FUSED=0 turns it off. Pure function: no GPU, no environment read here (the caller passes getenv's answer).
#pragma once

namespace strata::prefill {

inline bool staged_group_entry_default(const char* pf_fused) {
    if (pf_fused != nullptr && pf_fused[0] != '\0') return pf_fused[0] == '1';
    return true;  // enabled by default with ACE
}

}  // namespace strata::prefill
