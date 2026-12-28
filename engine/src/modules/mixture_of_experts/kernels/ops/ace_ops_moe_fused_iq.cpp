// Native-pack fused int8 prompt experts: legacy device-specialized entry points.
//
// All native WMMA / mma.sync / RDNA3 / RDNA4 / Strix Halo kernel bodies that used to live here were CUDA/HIP device
// specializations and are removed; prompt experts run through the generic ACE expert kernels (MMQ / i8 / grouped).
// The queries below keep the exact answers the post-cleanup DevInfo (all device fields false, ok == false) produced:
// native_supported() is false on every format pair, so Qwen4 prefill never selects these paths.  The launch entry points
// are retained only to satisfy the legacy header ABI and refuse if ever called directly.

#include "strata/prefill/moe_fused_iq.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

[[noreturn]] void removed_native_fused(const char* entry) {
    std::fprintf(stderr, "strata: %s is unavailable: legacy native fused prompt kernels were removed (ACE backend handles experts)\n",
                 entry);
    std::fflush(stderr);
    std::abort();
}

void refuse_unsupported_types(const char* tag, int gu_type, int d_type) {
    std::fprintf(stderr, "prefill %s: types %d / %d are not covered here\n", tag, gu_type, d_type);
    std::fflush(stderr);
    std::exit(1);
}

}  // namespace

namespace strata::prefill::fused {

bool native_supported(int, int) { return false; }

bool gfx12_iq2s_default() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_IQ2S");
        const char* all = std::getenv("STRATA_PF_FUSED");
        return !(v != nullptr && v[0] == '0') && !(all != nullptr && all[0] == '0');
    }();
    return on;
}

void quantize_act_native(const float*, int64_t rows, int64_t cols, void*, void*) {
    if (rows <= 0 || cols <= 0) return;
    removed_native_fused("fused::quantize_act_native");
}

void want_dm_f16(bool) {}
bool dm_f16_used() { return false; }

bool p1a_wanted() { return false; }
void p1a_input(const void*, size_t) {}
bool p1a_used() { return false; }
bool p1a_takes_pair(int, int) { return false; }
bool h11p_wanted() { return false; }
bool h11p_takes_pair(int, int) { return false; }

void set_down_rotation(bool, const float*) {}
void hadamard128_rows(float*, int64_t rows, int64_t cols, const float*, void*) {
    if (rows <= 0 || cols <= 0) return;
    removed_native_fused("fused::hadamard128_rows");
}

bool native_wide() { return false; }
int staged_blob_fallbacks() { return 0; }

void experts_native(const Batch& b, const NativeGeom& g, int, int64_t n, const void*, const void*,
                    const int32_t*, void*, float*, void*) {
    if (b.e1 <= b.e0 || n <= 0) return;
    refuse_unsupported_types("fused experts (native)", g.gu_type, g.d_type);
}

void experts_native(const WideBatch& b, const NativeGeom& g, int, int64_t n, const void*, const void*,
                    const int32_t*, void*, float*, void*) {
    if (b.e1 <= b.e0 || n <= 0) return;
    refuse_unsupported_types("fused experts (native, NT = 256)", g.gu_type, g.d_type);
}

}  // namespace strata::prefill::fused
