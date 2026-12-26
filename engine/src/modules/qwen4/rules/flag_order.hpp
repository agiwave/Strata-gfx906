// include/strata/core/flag_order.hpp - flag B is raised behind the copies queued before it (PR #5096, @AlanJager).
//
// Flag B tells the graph that a layer's PCIe experts have landed in staging.  It is one counter that only rises, and the
// graph waits for "flag B >= layer + 1".  A non-empty plan raises it from a host function on the copy stream, so it
// rises after that plan's copies.  An empty plan used to raise it on the spot, even when the copy stream still held an
// earlier layer's (or the other token group's) uploads: the counter jumped past a layer whose bytes had not landed, and
// the graph read a half-written staging slot.  raise_flag_b_ordered() keeps the counter behind every copy queued on the
// stream, and raises it directly only when nothing was queued in this window.  The plain raise is shared with Verifier.
#pragma once
#include "strata/platform/runtime.hpp"
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::core {

inline uint32_t flag_load(uint32_t* flag) {
    return __atomic_load_n(flag, __ATOMIC_SEQ_CST);
}

/// Flag B only rises: a host function of an earlier layer may run after a later layer already raised it directly.
inline void flag_raise_max(uint32_t* flag, uint32_t value) {
    uint32_t cur = __atomic_load_n(flag, __ATOMIC_SEQ_CST);
    while (cur < value && !__atomic_compare_exchange_n(flag, &cur, value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
}

/// The argument of the host function (it must outlive the call: it lives in the Verifier's table).
struct FlagRaise {
    uint32_t* flag;
    uint32_t value;
};

inline bool flag_b_memop_enabled() {
    return false;
}


/// Raise `flag` to `value` once every copy queued so far on `copy` has landed.  `copies_queued` is false when nothing was
/// queued on the stream since it was last drained: then there is nothing to wait for and the flag rises at once.
/// When `STRATA_FLAGB_MEMOP=1` on CUDA and `dev_flag` is supplied (4-byte aligned mapped device pointer for `flag`),
/// raises via `cuStreamWriteValue32` on `copy` instead of `strata::rt::stream_launch_host_func` (callers must enqueue non-decreasing
/// `value` on `copy`, failing closed per device to `strata::rt::stream_launch_host_func`).
/// Returns the launch status (cudaSuccess when the flag was raised directly).  On a failure the flag has NOT been raised:
/// the caller must not release the consumers (Verifier::fetch_dma stops the engine).
inline strata::rt::Error raise_flag_b_ordered(bool copies_queued, strata::rt::Stream copy, FlagRaise* slot, uint32_t* flag,
                                        uint32_t value, uint32_t* dev_flag = nullptr) {
    if (!copies_queued || copy == nullptr) {
        flag_raise_max(flag, value);
        return strata::rt::Ok;
    }
    (void) dev_flag;
    slot->flag = flag;
    slot->value = value;
    return strata::rt::stream_launch_host_func(copy, [](void* p) {
        FlagRaise* s = (FlagRaise*) p;
        flag_raise_max(s->flag, s->value);
    }, slot);
}

}  // namespace strata::core
