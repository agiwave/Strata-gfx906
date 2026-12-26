#pragma once
#include "strata/platform/runtime.hpp"
// Multi-GPU: make `device` current for a scope and restore the caller's device after it.  An object that owns CUDA
// streams, graphs and buffers on one device (a verify stage, the drafter) wraps its public calls in this, so the
// caller's thread may be on any device.  A negative device, or the device already current, does nothing.
namespace strata::core {

struct OnDevice {
    int previous = -1;
    explicit OnDevice(int device) {
        int cur = 0;
        if (device >= 0 && strata::rt::get_device(&cur) == strata::rt::Ok && cur != device && strata::rt::set_device(device) == strata::rt::Ok)
            previous = cur;
    }
    ~OnDevice() { if (previous >= 0) strata::rt::set_device(previous); }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
};

}  // namespace strata::core
