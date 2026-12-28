// Qwen3.6-shaped copy of the legacy native fused prompt-expert entry points (fused_q36 namespace).
//
// Its gfx12 WMMA kernels were device specializations and are removed (ACE expert kernels handle prompt experts).
// With every DevInfo field false, native_supported / native_supported_ext / native_layer_ext always answered false,
// so no caller entered these launchers.  The definitions below preserve that observable contract.

#include "strata/prefill/moe_fused_q36.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

[[noreturn]] void removed_native_fused_q36() {
    std::fprintf(stderr, "strata: fused_q36 native prompt kernels are unavailable: legacy native kernels were removed (ACE backend handles experts)\n");
    std::fflush(stderr);
    std::abort();
}

void refuse_q36_types(const char* tag, int gu_type, int d_type) {
    std::fprintf(stderr, "prefill %s: types %d / %d are not covered here\n", tag, gu_type, d_type);
    std::fflush(stderr);
    std::exit(1);
}

}  // namespace

namespace strata::prefill::fused_q36 {

bool native_supported(int, int) { return false; }

void quantize_act_native(const float*, int64_t rows, int64_t cols, void*, void*) {
    if (rows <= 0 || cols <= 0) return;
    removed_native_fused_q36();
}

void experts_native(const Batch& b, const NativeGeom& g, int, int64_t n, const void*, const void*,
                    const int32_t*, void*, float*, void*) {
    if (b.e1 <= b.e0 || n <= 0) return;
    refuse_q36_types("fused experts (native)", g.gu_type, g.d_type);
}

bool native_supported_ext(int, int) { return false; }
bool native_layer_ext(int, int) { return false; }
int staged_blob_fallbacks() { return 0; }

void experts_native_ext(const Batch& b, const NativeGeom& g, int, int64_t n, const void*, const void*,
                        const int32_t*, void*, float*, void*) {
    if (b.e1 <= b.e0 || n <= 0) return;
    refuse_q36_types("fused experts (Qwen3.6)", g.gu_type, g.d_type);
}

}  // namespace strata::prefill::fused_q36
