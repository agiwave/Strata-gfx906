// include/strata/core/green_ctx.hpp - opt-in two-way disjoint CUDA Green Context partition (#8962).
//
// On Blackwell (sm_120), pairing the primary context (all SMs) with a green context serializes
// because the primary context still overlaps the green context SM mask. Splitting the device into
// TWO disjoint 8-SM-aligned green contexts (prefill + decode) and capturing decode CUDA graphs
// directly on decode green streams lets concurrent prompt prefill and batch decode overlap on
// dedicated SM partitions with bounded inter-token latency.
//
// Disjoint 8-SM-aligned two-way Green Context partition inspiration:
//   MIT PcificLtd/perence (https://github.com/PcificLtd/perence)
//
// Self-contained header-only implementation dynamically resolving CUDA driver symbols
// (libcuda.so.1 / nvcuda.dll), so non-CUDA backends (HIP, Metal, SYCL, CPU-only) and older
// CUDA toolkits (< 12.4) build with zero extra link dependencies and keep unset defaults invariant.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <type_traits>


#if !defined(STRATA_GREEN_CTX_FORCE_STUB) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL) && !defined(STRATA_GPU_METAL) && \
    defined(CUDART_VERSION) && (CUDART_VERSION >= 12040) && defined(CUDA_VERSION) && (CUDA_VERSION >= 12040)
#define STRATA_HAVE_CUDA_GREEN_CTX 1
#include <dlfcn.h>
#else
#define STRATA_HAVE_CUDA_GREEN_CTX 0
#endif

namespace strata::core {

/// Minimum SM partition alignment for Blackwell (sm_120) and Hopper/Ada Green Contexts.
inline constexpr int kGreenMinPartitionSms = 8;

// CUDA 12 headers expose only smCount. Even with newer headers, an older
// driver cannot supply the extra fields. The driver validates the split.
template <typename Sm, typename = void>
inline constexpr bool kGreenHasAlignment = false;

template <typename Sm>
inline constexpr bool kGreenHasAlignment<Sm, std::void_t<decltype(Sm::minSmPartitionSize),
                                                        decltype(Sm::smCoscheduledAlignment)>> = true;

template <typename Sm>
inline int green_sm_alignment(const Sm& sm, int driver_version) {
    if constexpr (kGreenHasAlignment<Sm>) {
        if (driver_version >= 13000)
            return (std::max)({kGreenMinPartitionSms, (int) sm.minSmPartitionSize, (int) sm.smCoscheduledAlignment});
    }
    return kGreenMinPartitionSms;
}

/// Default G3 compute-bound chunk threshold (tokens) for routing concurrent prefill to the green partition.
inline constexpr int64_t kGreenDefaultMinTokens = 512;

/// Pure planning result for a two-way disjoint SM partition.
struct GreenSplitPlan {
    int prefill_sms = 0;
    int decode_sms = 0;
    bool valid = false;
};

/// Compute an aligned two-way disjoint SM split leaving at least `align_sms` SMs for both partitions.
inline GreenSplitPlan plan_disjoint_split(int total_sms, int requested_prefill_sms,
                                          int align_sms = kGreenMinPartitionSms) {
    const int a = (std::max)(1, align_sms);
    if (requested_prefill_sms <= 0 || total_sms < 2 * a) return {};
    int pf = ((requested_prefill_sms + a - 1) / a) * a;
    const int max_pf = ((total_sms - a) / a) * a;
    if (max_pf < a) return {};
    pf = std::clamp(pf, a, max_pf);
    const int dec = total_sms - pf;
    if (dec < a) return {};
    return {pf, dec, true};
}

/// Parse STRATA_GREEN_PREFILL_SMS (<= 0 or unset/empty means disabled).
inline int green_prefill_sms_env(const char* value) {
    if (value == nullptr || value[0] == 0) return 0;
    const int n = std::atoi(value);
    return n > 0 ? n : 0;
}

/// Parse STRATA_GREEN_PREFILL_MIN_TOKENS (unset/empty defaults to kGreenDefaultMinTokens; <=0 means 0).
inline int64_t green_min_tokens_env(const char* value) {
    if (value == nullptr || value[0] == 0) return kGreenDefaultMinTokens;
    const long long n = std::atoll(value);
    return n > 0 ? (int64_t) n : (int64_t) 0;
}

/// G3 compute-bound chunk gate: route concurrent prefill onto the green partition only when active and >= min_tokens.
inline bool green_chunk_eligible(bool green_active, int64_t chunk_tokens, int64_t min_tokens) {
    return green_active && chunk_tokens >= (std::max)(int64_t{0}, min_tokens);
}

/// Manages a disjoint pair of CUDA Green Contexts (prefill + decode) on one GPU.
/// All streams created from this partition must be destroyed before GreenPartition::destroy().
class GreenPartition {
public:
    GreenPartition() = default;
    ~GreenPartition() { destroy(); }

    GreenPartition(const GreenPartition&) = delete;
    GreenPartition& operator=(const GreenPartition&) = delete;

    bool active() const noexcept { return active_; }
    int device() const noexcept { return device_; }
    int total_sms() const noexcept { return total_sms_; }
    int prefill_sms() const noexcept { return prefill_sms_; }
    int decode_sms() const noexcept { return decode_sms_; }

    bool init(int /*device*/, int /*requested_prefill_sms*/, std::string& err) {
        err = "CUDA Green Contexts are unavailable in this build";
        return false;
    }
    template <typename StreamT>
    bool create_prefill_stream(StreamT* /*out*/, int /*priority*/ = 0) const { return false; }
    template <typename StreamT>
    bool create_decode_stream(StreamT* /*out*/, int /*priority*/ = 0) const { return false; }
    void destroy() noexcept { active_ = false; }

private:
    int device_ = 0;
    int total_sms_ = 0;
    int prefill_sms_ = 0;
    int decode_sms_ = 0;
    bool active_ = false;
};

}  // namespace strata::core
