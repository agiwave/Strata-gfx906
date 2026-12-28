// include/strata/core/uma_cache.hpp - sizing the GPU expert cache on a device whose memory IS the system RAM.
//
// On a Strix Halo (or any APU) "free VRAM" is the GPU-addressable pool: the BIOS carve-out plus the GTT, up to nearly all of the RAM when
// the kernel was told ttm.pages_limit (docs/STRIX_HALO.md recommends 112 GiB of a 128 GiB box).  The expert arena (every expert, in RAM) is
// already counted in what the OS has used, but the cache copies experts INTO that same RAM, so a cache sized from the pool alone can ask for
// more bytes than the OS has left - the OOM killer then takes the engine, or the desktop.  The auto cache is therefore sized from
// min(what the GPU says is free, the RAM the OS says is available - a reserve for the desktop).  Only the AUTO size: --expert-cache N is
// kept as asked (the engine warns).  STRATA_UMA_RESERVE_GIB=N sets the reserve (0 = no reserve: the old sizing).
#pragma once

#include <cstdint>
#include <cstdlib>

namespace strata::core {

/// The RAM an integrated GPU's expert cache leaves to the OS and the desktop: STRATA_UMA_RESERVE_GIB when set (0 = none), else the larger of
/// 8 GiB and 8% of the installed RAM (a desktop session with a browser needs ~6 GiB; 8% is ~10 GiB on 128 GB).
inline uint64_t uma_desktop_reserve_bytes(uint64_t total_ram, const char* env_gib = std::getenv("STRATA_UMA_RESERVE_GIB")) {
    constexpr uint64_t GiB = 1ull << 30;
    if (env_gib != nullptr && env_gib[0] != '\0') {
        char* end = nullptr;
        const double v = std::strtod(env_gib, &end);
        if (end != env_gib && v >= 0.0) return (uint64_t) (v * (double) GiB);
    }
    const uint64_t pct = total_ram / 100 * 8;
    return pct > 8 * GiB ? pct : 8 * GiB;
}

/// The bytes the auto cache may use: the RAM available now, less the reserve (0 when that is already gone).
inline uint64_t uma_cache_room_bytes(uint64_t available, uint64_t reserve) {
    return available > reserve ? available - reserve : 0;
}

/// #8724: MiB an integrated GPU's load allocates AFTER the auto cache, out of system RAM, that the device figures do not show.  Radeon 890M (gfx1150,
/// 64 GB, Linux, Qwen4-35B-A3B UD-Q4_K_XL, 262,144 context, MTP): MemAvailable fell 2.4-2.5 GiB from the cache's sizing to the end of the verify
/// windows' capture (almost all of it at the first, 1-token window), against the 256 MiB kLateAllocMib prices, and the start ended 3.3 GiB under
/// the desktop reserve.  STRATA_UMA_LATE_MIB=N sets it (0: only kLateAllocMib).
constexpr int64_t kUmaLateAllocMib = 2560;
inline int64_t uma_late_alloc_mib(const char* env_mib = std::getenv("STRATA_UMA_LATE_MIB")) {
    if (env_mib != nullptr && env_mib[0] != '\0') {
        char* end = nullptr;
        const long long v = std::strtoll(env_mib, &end, 10);
        if (end != env_mib && *end == '\0' && v >= 0) return (int64_t) v;
    }
    return kUmaLateAllocMib;
}

/// #10935: byte cap for the native-pack sizing loop on an integrated GPU whose auto cache was sized from system RAM.
/// Using `slots * blob` (where `blob` is the floored mean layer size) can be a few KiB below the true sum of per-layer
/// strided slot sizes when every expert fits, dropping the last expert (e.g. 10,239 of 10,240) and turning off the
/// all-resident paths and zero-doorbell verify graph.  Pricing the cap from the actual UMA room `auto_cache_slots`
/// itself used (`uma_free_b - reserve_b - post_cache_late_b`, or 0 when `auto_slots <= 0`) preserves the #8724 desktop
/// and late-allocation reserves while letting all-resident packs open every slot.
inline int64_t uma_auto_cache_cap_bytes(int64_t auto_slots, int64_t uma_free_b, int64_t reserve_b, int64_t post_cache_late_b) noexcept {
    if (auto_slots <= 0) return 0;
    const int64_t kept = reserve_b + (post_cache_late_b > 0 ? post_cache_late_b : 0);
    return uma_free_b > kept ? (uma_free_b - kept) : 0;
}

/// #8724: the byte cap of the native-pack sizing loop, which walks the profile's pairs with each layer's own slot size.  `asked_budget`: the
/// slots asked for, priced at the largest slot (an explicit --expert-cache N); `free_room`: the device's free figure less what stays free;
/// `uma_cache_b`: the bytes an integrated GPU's auto sizing gave the cache, -1 when that sizing did not run.  With auto the device figure is
/// the cap, except on an integrated GPU, whose device figure is the GTT pool (nearly all of the RAM): there the UMA bytes are kept, or the
/// loop fills the whole profile into the RAM the auto sizing left to the OS.
inline uint64_t native_cache_cap_bytes(bool auto_cache, uint64_t asked_budget, uint64_t free_room, int64_t uma_cache_b) {
    if (!auto_cache) return asked_budget < free_room ? asked_budget : free_room;
    if (uma_cache_b >= 0) return (uint64_t) uma_cache_b < free_room ? (uint64_t) uma_cache_b : free_room;
    return free_room;
}

}  // namespace strata::core
