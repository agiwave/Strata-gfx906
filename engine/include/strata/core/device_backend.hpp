// include/strata/core/device_backend.hpp - multi-device architecture, layer 0: the device abstraction
// (docs/MULTI_DEVICE_ARCHITECTURE.md section 3).
//
// Every device (CUDA, HIP, CPU, ...) implements DeviceBackend.  Upper layers (placement solver, device pool,
// scheduler policies) only see this interface: they never learn whether a device is CUDA or HIP.  The interface
// is header-only and has no GPU header, so the scheduler tests run on any CPU.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace strata::core {

/// Device kind.  Upper layers only use this enum, not CUDA/HIP.
enum class DeviceKind { Cuda, Hip, Cpu, Metal, Sycl, Unknown };

inline const char* device_kind_name(DeviceKind k) {
    switch (k) {
    case DeviceKind::Cuda: return "cuda";
    case DeviceKind::Hip: return "hip";
    case DeviceKind::Cpu: return "cpu";
    case DeviceKind::Metal: return "metal";
    case DeviceKind::Sycl: return "sycl";
    default: return "unknown";
    }
}

inline DeviceKind device_kind_from_name(std::string_view s) {
    if (s == "cuda") return DeviceKind::Cuda;
    if (s == "hip") return DeviceKind::Hip;
    if (s == "cpu") return DeviceKind::Cpu;
    if (s == "metal") return DeviceKind::Metal;
    if (s == "sycl") return DeviceKind::Sycl;
    return DeviceKind::Unknown;
}

/// Device capabilities (probed once; constant at run time).
struct DeviceCaps {
    DeviceKind kind = DeviceKind::Unknown;
    int ordinal = -1;                   ///< runtime index (cudaSetDevice / hipSetDevice argument)
    std::string name;                   ///< "NVIDIA GeForce RTX A3000", "gfx906", "x86_64"
    uint64_t mem_total = 0;             ///< usable device memory (VRAM or RAM)
    uint64_t mem_reserve = 0;           ///< engine reservation (context, staging, driver)
    double mem_bw_gbps = 0;             ///< measured memory bandwidth (mgpu probe)
    double link_gbps = 0;               ///< link bandwidth to the primary (0 = local)
    int compute_units = 0;              ///< SM / CU / physical cores
    double clock_ghz = 0;
    bool unified = false;               ///< UMA (iGPU shares host memory)
    std::string arch;                   ///< "sm_120", "gfx906", ""
    std::vector<std::string> features;  ///< ["q8_1_expert", "hadamard", "ple_iq4nl", ...]

    /// Memory this device can give to model blocks after its own reservation.
    uint64_t usable_bytes() const { return mem_total > mem_reserve ? mem_total - mem_reserve : 0; }
};

/// A block of device memory (opaque handle).
using DeviceBlock = void*;

/// One (layer, expert) task in a decode window.
struct ExpertTask {
    int layer = 0;
    int expert = 0;
    bool operator==(const ExpertTask& o) const { return layer == o.layer && expert == o.expert; }
};

/// One expert computation job.  `tasks` lists the (layer, expert) pairs this device owns in the window;
/// the engine maps them to ids/weights/rows.
struct ExpertJob {
    const float* x = nullptr;          ///< [n_tok][hidden] activations
    const int32_t* ids = nullptr;      ///< [n_tok][k] routed expert ids
    int64_t n_tok = 0;
    int64_t k = 0;
    float* out = nullptr;              ///< [n_tok][k][hidden] result rows, router order
    int64_t hidden = 0;
    std::vector<ExpertTask> tasks;     ///< pairs assigned to this device by the placement table
};

/// PLE row gather job.
struct PleJob {
    const uint32_t* rows = nullptr;
    size_t n_tokens = 0;
    float* out = nullptr;
    size_t width = 0;
};

/// One device backend.  All devices implement this; upper layers never call CUDA/HIP directly.
class DeviceBackend {
public:
    virtual ~DeviceBackend() = default;

    // ---- capability and memory ----
    virtual const DeviceCaps& caps() const = 0;
    virtual uint64_t free_bytes() = 0;              ///< current free bytes (cudaMemGetInfo / sysinfo)
    virtual bool reserve(uint64_t bytes) = 0;       ///< placement reservation (not a real allocation)
    virtual void release(uint64_t bytes) = 0;

    // ---- memory lifetime (each device manages its own) ----
    virtual DeviceBlock alloc(uint64_t bytes) = 0;
    virtual void free_block(DeviceBlock) = 0;
    virtual bool copy_h2d(DeviceBlock dst, const void* src, uint64_t bytes) = 0;
    virtual bool copy_d2h(void* dst, DeviceBlock src, uint64_t bytes) = 0;
    /// Pinned/aliased address a GPU can read, or nullptr when the device has none.
    virtual const void* device_alias(DeviceBlock) { return nullptr; }

    // ---- warm-up (each device manages its own) ----
    /// Bring `blocks` to the fastest computable state: GPU fills its VRAM cache, CPU warms page cache/pins.
    virtual void warm(const std::vector<DeviceBlock>& blocks) { (void) blocks; }
    /// Whether the device can compute zero-copy (CPU mmap / UMA GPU).
    virtual bool zero_copy_compute() const { return false; }

    // ---- compute ----
    /// Compute one batch of experts.  False means the device cannot compute it; the pool falls back.
    virtual bool compute_experts(const ExpertJob& job, std::string& err) = 0;
    /// PLE row gather (optional capability).
    virtual bool gather_ple_rows(const PleJob& job, std::string& err) { (void) job; (void) err; return false; }

    // ---- streams and synchronization ----
    virtual void* stream() = 0;
    virtual void sync() = 0;
    virtual bool record_event(void** ev) = 0;
    virtual bool wait_event(void* ev) = 0;
};

}  // namespace strata::core
