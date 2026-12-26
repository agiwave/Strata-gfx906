#include "strata/platform/runtime.hpp"
#include "strata/ace/kernel_refs.hpp"
#include "strata/quant/host_blocks.hpp"
#include "strata/core/vmm.hpp"

// HIP (ROCm 6+): the same elastic range through hipMemAddressReserve / hipMemCreate / hipMemMap / hipMemSetAccess.  Available
// only where the device reports virtual memory management support (STRATA_HIP_VMM=0 turns it off): --kv-grow stays off
// otherwise, as before.  Everything else (Metal, gfx906, ROCm older than 6): no virtual memory, the elastic K/V stays off.

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 6
namespace strata::core {
namespace {
struct Api {
    bool ok = false;
    uint64_t gran = 0;
    int dev = -1;
};
void fail(const char* what, strata::rt::Error e) {
    static int n = 0;
    if (n++ < 8) std::fprintf(stderr, "strata: HIP virtual memory: %s failed: %s\n", what, strata::rt::error_string(e));
    (void) strata::rt::last_error();
}
hipMemAllocationProp alloc_prop(int dev) {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.requestedHandleType = hipMemHandleTypeNone;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    return p;
}
const Api& api() {
    static Api& a = *new Api;   // never destroyed: the K/V pools and the cache release their chunks from static destructors
    static std::once_flag once;
    std::call_once(once, [] {
        const char* env = std::getenv("STRATA_HIP_VMM");
        if (env != nullptr && env[0] == '0') return;
        if (strata::rt::get_device(&a.dev) != strata::rt::Ok) { (void) strata::rt::last_error(); return; }
        strata::rt::DeviceProps dev_prop{};
        const char* arch = nullptr;
        if (strata::rt::get_device_properties(&dev_prop, a.dev) == strata::rt::Ok) arch = dev_prop.gcnArchName;
        else (void) strata::rt::last_error();
        constexpr bool kLinuxHost = true;
        constexpr bool kWinHost = false;
        if (!hip_vmm_enabled(arch, kLinuxHost, kWinHost, env)) {
            if (kWinHost) {
                std::fprintf(stderr, "strata: HIP virtual memory: off by default on Windows HIP "
                                     "(set STRATA_HIP_VMM=1 to opt in)\n");
            } else {
                std::fprintf(stderr, "strata: HIP virtual memory: off by default on Linux %s "
                                     "(ROCm hipMemUnmap->hipMemMap UTCL2 fault, #7884; set STRATA_HIP_VMM=1 to opt in)\n",
                             arch != nullptr ? arch : "gfx103x");
            }
            return;
        }
        int vmm = 0;
        if (strata::rt::device_get_attribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, a.dev) != strata::rt::Ok || !vmm) {
            (void) strata::rt::last_error();
            return;
        }
        const hipMemAllocationProp prop = alloc_prop(a.dev);
        size_t g = 0;
        if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityMinimum) != strata::rt::Ok || g == 0) {
            (void) strata::rt::last_error();
            return;
        }
        // gfx1201 reports a 4 KiB minimum granularity; the elastic range works in 2 MiB chunks like CUDA's (any multiple of the minimum)
        const uint64_t want = 2ull << 20;
        a.gran = g >= want ? g : (want + g - 1) / g * g;
        a.ok = true;
    });
    return a;
}
}  // namespace

bool vmm_available() { return api().ok; }
uint64_t vmm_granularity() { return api().ok ? api().gran : 0; }

VmmChunk vmm_chunk_new() {
    const Api& a = api();
    if (!a.ok) return 0;
    const hipMemAllocationProp prop = alloc_prop(a.dev);
    hipMemGenericAllocationHandle_t h = nullptr;
    if (const strata::rt::Error e = hipMemCreate(&h, (size_t) a.gran, &prop, 0); e != strata::rt::Ok) { fail("hipMemCreate", e); return 0; }
    return (VmmChunk) (uintptr_t) h;
}

void vmm_chunk_free(VmmChunk h) {
    if (h != 0 && api().ok) (void) hipMemRelease((hipMemGenericAllocationHandle_t) (uintptr_t) h);
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    const Api& a = api();
    if (!a.ok || bytes == 0) return false;
    const uint64_t n = (bytes + a.gran - 1) / a.gran;
    void* p = nullptr;
    if (const strata::rt::Error e = hipMemAddressReserve(&p, (size_t) (n * a.gran), (size_t) a.gran, nullptr, 0); e != strata::rt::Ok) { fail("hipMemAddressReserve", e); return false; }
    base_ = (unsigned long long) (uintptr_t) p;
    h_.assign((size_t) n, 0);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    const Api& a = api();
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    (void) hipMemAddressFree((void*) (uintptr_t) base_, (size_t) ((uint64_t) h_.size() * a.gran));
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const Api& a = api();
    if (const strata::rt::Error e = hipMemMap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, 0,
                                      (hipMemGenericAllocationHandle_t) (uintptr_t) h, 0);
        e != strata::rt::Ok) {
        fail("hipMemMap", e);
        return false;
    }
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api();
    hipMemAccessDesc d{};
    d.location.type = hipMemLocationTypeDevice;
    d.location.id = a.dev;
    d.flags = hipMemAccessFlagsProtReadWrite;
    // #10938: map_one() maps each 2 MiB granule individually via hipMemMap; set RW access
    // per granule on ROCm/HIP so every newly mapped chunk updates its GPU page-table permissions
    // instead of spanning multiple separate mappings in one hipMemSetAccess call.
    for (int64_t i = lo; i < hi; ++i) {
        const strata::rt::Error e = hipMemSetAccess((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran),
                                             (size_t) a.gran, &d, 1);
        if (e != strata::rt::Ok) { fail("hipMemSetAccess", e); return false; }
    }
    return true;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const Api& a = api();
    const VmmChunk h = h_[(size_t) i];
    if (hipMemUnmap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran) != strata::rt::Ok) { (void) strata::rt::last_error(); return 0; }
    h_[(size_t) i] = 0;
    return h;
}
}  // namespace strata::core
#else


namespace strata::core {
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 0; }
VmmChunk vmm_chunk_new() { return 0; }
void vmm_chunk_free(VmmChunk) {}
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {}
int64_t VmmRange::mapped_count() const { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::set_access(int64_t, int64_t) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
VmmChunk VmmRange::unmap(int64_t) { return 0; }
}  // namespace strata::core

#endif
