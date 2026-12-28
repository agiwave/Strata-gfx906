#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace strata::scheduler {

/// The configured/request-provided pipeline ratio (r = t_copy / t_compute); < 0: not set.
inline double g_prefill_pipe = -1.0;
/// The `pipe=` request key; < 0: none.
inline double g_prefill_pipe_request = -1.0;

/// Pipeline ratio in force: request > configured > STRATA_PREFILL_PIPE > 0.
inline double prefill_pipe_value() {
    if (g_prefill_pipe_request >= 0.0) return g_prefill_pipe_request;
    if (g_prefill_pipe >= 0.0) return g_prefill_pipe;
    static const double env = [] {
        const char* v = std::getenv("STRATA_PREFILL_PIPE");
        return v != nullptr && v[0] != '\0' ? std::max(0.0, std::atof(v)) : 0.0;
    }();
    return env;
}

/// Smallest chunk the pipeline rule picks: STRATA_PREFILL_PIPE_FLOOR on the 256-token grid (256..4096, default 512).
inline int64_t prefill_pipe_floor() {
    static const int64_t f = [] {
        const char* v = std::getenv("STRATA_PREFILL_PIPE_FLOOR");
        const int64_t x = v != nullptr && v[0] != '\0' ? std::atoll(v) : 512;
        return std::clamp<int64_t>((x + 255) / 256 * 256, 256, 4096);
    }();
    return f;
}

/// b/a in whole tokens: 0 for none (or NaN), at most 2^20.
inline int64_t prefill_ratio_tokens(double ratio) {
    return ratio > 0.0 ? (int64_t) std::llround(std::min(ratio, 1048576.0)) : 0;
}

/// Pick a chunk size for a multi-stage prompt pipeline.
/// n: prompt tokens, cap: chunk limit, stages: pipeline stages, ratio: copy/compute ratio (<=1: equal chunks).
/// stream_all_min: below this a tail chunk only streams its routed experts.
int64_t prefill_pipeline_chunk(int64_t n, int64_t cap, int stages, double ratio,
                               int64_t stream_all_min, int64_t pipe_floor);

/// Default chunk floor from which a prompt chunk takes the streamed expert walk instead of the staged walk.
inline constexpr int64_t kStreamFloorDefault = 1024;
/// Floor for packs whose staged walk lacks a fast fused entry (non-native plain pack, or all-trellis fused-only pack).
inline constexpr int64_t kFusedOnlyFloor = 64;

/// Chunk floor without STRATA_PREFILL_STREAM_MIN or the CPU share: packs that have no fast staged entry stream from
/// kFusedOnlyFloor tokens, everything else from kStreamFloorDefault.
constexpr int64_t stream_floor_default(bool plain_pack_fused, bool trellis_fused) {
    return (plain_pack_fused || trellis_fused) ? kFusedOnlyFloor : kStreamFloorDefault;
}

/// Floor with the CPU share's chunk limit applied (share_limit <= 0: share not armed).
constexpr int64_t floor_with_share(int64_t share_limit, int64_t default_floor) {
    return share_limit > 0 ? share_limit : default_floor;
}

// ---- Host memory guard for an explicitly armed CPU expert share ----
constexpr uint64_t kShareRamMargin = 3ull << 30;     // RAM kept free beside the share's own buffers and the file pages
constexpr uint64_t kShareCommitFloor = 4ull << 30;   // Windows commit kept free
constexpr uint64_t kShareUnknown = ~uint64_t{0};

struct ShareMemory {
    uint64_t avail_ram = kShareUnknown;      ///< RAM this process can get (cgroup-aware); kShareUnknown: not known
    uint64_t avail_commit = kShareUnknown;   ///< Windows commit left; kShareUnknown elsewhere
    uint64_t buffer_bytes = 0;               ///< host bytes the share itself allocates
    uint64_t inplace_bytes = 0;              ///< expert bytes the CPU would read as file pages
};

struct ShareVerdict {
    bool ok = true;
    std::string why;   ///< when !ok: one-line explanation
};

ShareVerdict share_memory_verdict(const ShareMemory& m);

}  // namespace strata::scheduler
