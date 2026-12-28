#pragma once
// ACE handles all device types uniformly. Spill is allowed on all devices.
namespace strata {

inline constexpr bool spill_allowed(bool /*metal_build*/, bool /*integrated_gpu*/) { return true; }

}  // namespace strata
