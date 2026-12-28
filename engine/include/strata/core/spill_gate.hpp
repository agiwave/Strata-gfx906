#pragma once
// ACE handles all device types uniformly. Spill is allowed on all devices.
// Parameters are kept for API compatibility but ignored.
namespace strata {

#if defined(STRATA_GPU_METAL)
inline constexpr bool kSpillMetalBuild = true;
#else
inline constexpr bool kSpillMetalBuild = false;
#endif

inline constexpr bool spill_allowed(bool /*metal_build*/, bool /*integrated_gpu*/) { return true; }

}  // namespace strata
