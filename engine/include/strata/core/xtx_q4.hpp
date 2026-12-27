// include/strata/core/xtx_q4.hpp - the RX 7900 XTX (gfx1100, 96 CUs) Qwen4-35B-A3B switch of the `strata` GGUF engine (Engine A).
//
//   STRATA_XTX_Q4=1   the q4_lite Q4_OPT paths (strata/core/q4_opt.hpp) on an RX 7900 XTX, the fused 256 x 8 router + resident plan included.
//                     Off by default.  STRATA_Q4_OPT=0 still switches every Q4_OPT path off.
//
// The switch takes effect only on the card it was measured on: EVERY visible HIP device must be an RX 7900 XTX (gcnArchName gfx1100,
// 96 CUs, wave32, discrete, 22-26 GiB).  Anything else (the 84-CU RX 7900 XT, which STRATA_RDNA23 covers; the 80-CU GRE; the 48 GiB
// W7900; a box that also holds another card; a CUDA / Metal / SYCL build) refuses it with one line on stderr and runs the engine exactly as
// without it.  Header-only; the decision is made once per process, at first use (after the HIP runtime is up).
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>


namespace strata::core {

/// Was the switch asked for (STRATA_XTX_Q4=1)?  Says nothing about the card.
inline bool xtx_q4_requested() {
    static const bool r = [] {
        const char* v = std::getenv("STRATA_XTX_Q4");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return r;
}


/// The switch is on AND every visible device is an RX 7900 XTX.  One line on stderr the first time it is asked when the switch is set
/// (taken, or refused and why); nothing at all when it is not set.
inline bool xtx_q4_active() {
    static const bool on = [] {
        if (!xtx_q4_requested()) return false;
        std::fprintf(stderr, "strata: STRATA_XTX_Q4=1 refused: not a HIP (gfx1100) build; the engine runs without it\n");
        return false;
    }();
    return on;
}

}  // namespace strata::core
