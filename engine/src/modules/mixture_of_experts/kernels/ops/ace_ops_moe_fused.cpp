// Legacy Q2_0-pack fused int8 prompt experts (strata::prefill::fused).
//
// The device kernels that launched here were native mma.sync specializations and are removed; on the ACE backend the
// Q2_0 fused route is not available (available() / enabled() / requested() are false, matching the previous DevInfo
// state in which cc stayed 0).  Pure buffer-size helpers keep their exact formulas for buffer layout accounting.

#include "strata/prefill/moe_fused.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

[[noreturn]] void refuse_legacy_q2_fused(const char* entry) {
    std::fprintf(stderr, "strata: %s is unavailable: legacy Q2_0 fused prompt kernels were removed (ACE backend handles experts)\n",
                 entry);
    std::fflush(stderr);
    std::exit(1);
}

constexpr size_t kActBlockBytes = 80;   // 64 codes + {d0, c0, d1, c1}

size_t tiles_at(int n_expert) { return ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16; }

}  // namespace

namespace strata::prefill::fused {

bool built() { return true; }
bool available() { return false; }
bool enabled() { return false; }
bool requested() { return false; }

size_t act_bytes(int64_t rows, int64_t cols) { return (size_t) rows * (size_t) (cols / 64) * kActBlockBytes; }
size_t group_bytes(int64_t n, int n_expert) {
    return tiles_at(n_expert) + ((size_t) (n + kTileRows - 1) / kTileRows + (size_t) n_expert) * (2 * sizeof(int32_t));
}

void quantize_act(const float*, int64_t rows, int64_t cols, void*, void*) {
    if (rows <= 0 || cols <= 0) return;
    refuse_legacy_q2_fused("fused::quantize_act");
}

void group(const int32_t*, int64_t, int, int n_expert, void*, int32_t*, int32_t*, void*) {
    if (n_expert < 1 || n_expert > 1024) {
        std::fprintf(stderr, "prefill fused experts: %d experts (the grouping takes 1 to 1024)\n", n_expert);
        std::exit(1);
    }
    refuse_legacy_q2_fused("fused::group");
}

void group_bounds(const int32_t*, int n_expert, void*, void*) {
    if (n_expert < 1 || n_expert > 1024) {
        std::fprintf(stderr, "prefill fused experts: a group of %d experts (the grouping takes 1 to 1024)\n", n_expert);
        std::exit(1);
    }
    refuse_legacy_q2_fused("fused::group_bounds");
}

void experts(const Batch& b, int, int64_t n, const void*, const void*, const int32_t*, void*, float*, void*) {
    if (b.e1 <= b.e0 || n <= 0) return;
    refuse_legacy_q2_fused("fused::experts");
}

}  // namespace strata::prefill::fused
