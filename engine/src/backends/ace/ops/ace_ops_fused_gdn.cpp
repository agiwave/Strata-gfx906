// src/kernels/cuda/fused_gdn.cu - see include/strata/kernels/fused_gdn.hpp.
#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/verify_kernels.hpp"   // STRATA_GDN_STATE_ROUND: sync_gdn_state_round (host-side)
#include "strata/core/geometry.hpp"
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int S = 128;          // state size (rows = cols = 128)
static_assert(S == strata::core::kCompiledGeometry.ssm_state_size, "fused_gdn is compiled for core/geometry.hpp");
constexpr int RG = 4;           // row groups
constexpr int RPG = S / RG;     // 32 rows per thread

// STRATA_GDN_STATE_ROUND (alesha-pro/Strata qwen4-max-sm86 aa2c4662, opt-in quality probe): the device helpers, a copy
// of verify_kernels.cu's (each TU keeps its own; a header-level cuda_fp16.h include would clash with the
// __shfl_xor_sync overloads there).  The single-token step's state write-back is rounded with the probe on, so a probe
// run rounds EVERY GDN state write in the engine, not just the verify window's.  Off by default: bitwise the FP32 store.



// SILU: the output gate is SiLU(z) (Qwen3.6, qwen35moe) instead of sigmoid(z) (Flash-Next); a compile-time flag, so
// the sigmoid instantiation is the kernel it was.






}  // namespace

void fused_gdn_conv_l2(float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, void* stream) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || qk_heads < 0 || qk_heads > channels / S) {
        std::fprintf(stderr, "fused_gdn_conv_l2: invalid arguments\n");
        std::exit(1);
    }
     ::strata::rt::launch_kernel(::strata::ace::kref(::strata::ace::ace_kref_gdn_conv_l2_kernel_v0), ::strata::rt::to_dim3(((unsigned) (channels / S))), ::strata::rt::to_dim3((S)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), history, qkv, conv_w, h, qk_heads, eps);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) { std::fprintf(stderr, "fused_gdn_conv_l2: %s\n", strata::rt::error_string(e)); std::exit(1); }
}

void fused_gdn_ab(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, void* stream) {
    if (!x || !w_alpha || !w_beta || !dt || !ssm_a || !gate || !beta || n_embd % 8 != 0 || h_v <= 0) {
        std::fprintf(stderr, "fused_gdn_ab: invalid arguments\n");
        std::exit(1);
    }
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_ab_kernel"), ::strata::rt::to_dim3(((unsigned) ((2 * h_v + 7) / 8))), ::strata::rt::to_dim3((256)), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), x, w_alpha, w_beta, dt, ssm_a, gate,
                                                                                     beta, n_embd, h_v);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) { std::fprintf(stderr, "fused_gdn_ab: %s\n", strata::rt::error_string(e)); std::exit(1); }
}

namespace {
template <bool SILU>
void step_norm(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta,
               const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, void* stream) {
    if (!state || !q || !k || !v || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v <= 0 || h_v % h_k) {
        std::fprintf(stderr, "fused_gdn_step_norm: invalid arguments\n");
        std::exit(1);
    }
    sync_gdn_state_round();   // STRATA_GDN_STATE_ROUND: push the probe mode before this kernel's state write-back
     ::strata::rt::launch_kernel(::strata::ace::unsupported_kernel("gdn_step_norm_kernel"), ::strata::rt::to_dim3(((unsigned) h_v)), ::strata::rt::to_dim3((strata::rt::Dim3(S, RG))), (size_t)(0), (::strata::rt::Stream)((strata::rt::Stream) stream), state, q, k, v, gate, beta,
                                                                                         z, gamma, eps, y, h_k, h_v);
    const strata::rt::Error e = strata::rt::last_error();
    if (e != strata::rt::Ok) {
        std::fprintf(stderr, "fused_gdn_step_norm: %s\n", strata::rt::error_string(e));
        std::exit(1);
    }
}
}  // namespace

void fused_gdn_step_norm(float* state, const float* q, const float* k, const float* v, const float* gate,
                         const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v,
                         void* stream) {
    step_norm<false>(state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v, stream);
}

void fused_gdn_step_norm_silu(float* state, const float* q, const float* k, const float* v, const float* gate,
                              const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k,
                              int h_v, void* stream) {
    step_norm<true>(state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v, stream);
}

}  // namespace strata::kernels
