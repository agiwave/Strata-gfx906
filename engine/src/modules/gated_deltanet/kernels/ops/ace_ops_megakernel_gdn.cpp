// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/megakernel_gdn.cu - Per-layer persistent GDN dense chain for RDNA3/4 (STRATA_MEGAKERNEL=1).
// Ported from MIT Strata-rdna3 (nicejunjie/Strata-rdna3) with CU-count-safe persistent grid sizing (12..96 CUs)
// and WDDM-safe 150 ms wall_clock64() spin guards (rdna3_wddm_guard.hpp).
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/megakernel.hpp"
#include "strata/kernels/rdna3_wddm_guard.hpp"
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

#ifndef MK_TH
#define MK_TH 512
#endif
constexpr int TH = MK_TH;
constexpr int S = 128;
constexpr int RG = 4;
constexpr int RPG = S / RG;
constexpr int WARP = 32;
constexpr int WARPS = 4;
constexpr int Q8K = 32;
constexpr int QUANT_THREADS = 256;

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
struct Q80Block {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36 && sizeof(Q80Block) == 34);







struct Q80Traits {
    static constexpr int DIV = 32;
    static constexpr int T = 4;
    static constexpr int KBY = 1;
    static constexpr int BPI = 2 * WARPS * WARP / 8;
    
    struct W {
        int v[2];
        float d0;
    };
    
};







struct GdnQ81 {
    half2 ds;
    int8_t qs[32];
};


struct StepShared {
    float sk[2][S];
    float sq[2][S];
    float red_kv[RG][S];
    float red_o[RG][S];
    float wsum[S / 32];
};






}  // namespace

void q80_mmvq_mapped(const void* w, const MkMat& m, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    strata::rt::Stream s = (strata::rt::Stream) stream;
    const unsigned g = (unsigned) ((n_out + 7) / 8);
    const Q80Block* W = (const Q80Block*) w;
    const Q81Block* X = (const Q81Block*) xq;
    switch (ncols) {
        case 1:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("q80_mapped_kernel"), ::strata::rt::to_dim3((g)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), W, m, X, y, n_in, n_out); break;
        case 2:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("q80_mapped_kernel"), ::strata::rt::to_dim3((g)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), W, m, X, y, n_in, n_out); break;
        case 3:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("q80_mapped_kernel"), ::strata::rt::to_dim3((g)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), W, m, X, y, n_in, n_out); break;
        case 4:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("q80_mapped_kernel"), ::strata::rt::to_dim3((g)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), W, m, X, y, n_in, n_out); break;
        case 5:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("q80_mapped_kernel"), ::strata::rt::to_dim3((g)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), W, m, X, y, n_in, n_out); break;
        case 6:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("q80_mapped_kernel"), ::strata::rt::to_dim3((g)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), W, m, X, y, n_in, n_out); break;
        case 7:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("q80_mapped_kernel"), ::strata::rt::to_dim3((g)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), W, m, X, y, n_in, n_out); break;
        case 8:  ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("q80_mapped_kernel"), ::strata::rt::to_dim3((g)), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)(s), W, m, X, y, n_in, n_out); break;
        default: std::fprintf(stderr, "q80_mmvq_mapped: %d columns\n", ncols); std::exit(1);
    }
}

unsigned* mk_counters_alloc() {
    unsigned* p = nullptr;
    if (strata::rt::malloc((void**) &p, 64) != strata::rt::Ok) return nullptr;
    strata::rt::memset(p, 0, 64);
    return p;
}

int mk_gdn_grid(int n_tok) {
    (void) n_tok;
    return 0;
}

void mk_gdn_dense(const MkGdnArgs& a, int n_tok, void* stream) {
    (void) a; (void) n_tok; (void) stream;
    std::fprintf(stderr, "mk_gdn_dense: RDNA3/4 HIP build required\n");
    std::exit(1);
}

}  // namespace strata::kernels
