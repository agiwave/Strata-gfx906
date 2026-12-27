// include/strata/platform/runtime.hpp - Strata 唯一运行时抽象层（基于 AgierCompute / ACE）。
//
// Strata 运行时不再直接包含或调用 CUDA/HIP 头文件与库：设备、显存、流、事件、图与
// 内核启动全部经由本层调用 ACE。内核以 ACE_KERNEL 句柄执行，宿主机内存以 ACE 的
// host alloc/register 管理，设备指针保持裸指针形态以便与现有张量布局零拷贝互操作。
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <cstring>
#include <type_traits>
#include <utility>

#include "ace.h"
#include "ace_runtime.h"
#include "strata/platform/host_types.hpp"

namespace strata::rt {

using Device = ace_device_t;
using Stream = void*;
using Event = void*;
using Graph = void*;
using GraphExec = void*;
using Error = ace_error_t;

inline constexpr Error Ok = ACE_OK;
inline constexpr Error ErrorInvalid = ACE_ERROR_INVALID;
inline constexpr Error ErrorMemory = ACE_ERROR_MEM;
inline constexpr Error ErrorDevice = ACE_ERROR_DEVICE;
inline constexpr Error ErrorLaunch = ACE_ERROR_LAUNCH;
inline constexpr Error ErrorIo = ACE_ERROR_IO;
inline constexpr Error ErrorBackend = ACE_ERROR_BACKEND;
inline constexpr Error ErrorNotSupported = ACE_ERROR_NOT_SUPPORTED;
inline constexpr Error ErrorNotReady = ACE_ERROR_NOT_READY;
inline constexpr Error ErrorPeerAccessAlreadyEnabled = (Error)(-100);
inline constexpr unsigned HostRegisterReadOnly = 0u;

// ---- 错误状态（线程局部） ----
const char* error_string(Error e);
Error last_error();    // 返回并清除线程局部最后错误
Error peek_error();    // 仅查看
void clear_error();
void set_error(Error e);

// ---- 设备上下文与元信息 ----

// 宿主侧内核属性/占用率查询镜像：ACE 统一后端不向宿主暴露底层寄存器/共享内存细节，
// 这里返回保守默认值（仅供并发规划启发式使用）。
struct KernelAttributes {
    int numRegs = 16;
    size_t sharedSizeBytes = 0;
    size_t constSizeBytes = 0;
    size_t localSizeBytes = 0;
    int maxThreadsPerBlock = 256;
    int binaryVersion = 0;
    int cacheModeCA = 0;
    int ptxVersion = 0;
};
template <class... Rest>
inline Error func_get_attributes(KernelAttributes* out, const void* desc, Rest&&...) {
    (void) desc;
    if (out) *out = KernelAttributes{};
    return Ok;
}
template <class... Rest>
inline Error occupancy_max_active_blocks(int* out, const void* desc, Rest&&...) {
    (void) desc;
    if (out) *out = 1;
    return Ok;
}
template <class... Rest>
inline Error occupancy_max_potential_block_size(int* out, const void* desc, Rest&&...) {
    (void) desc;
    if (out) *out = 256;
    return Ok;
}

struct DeviceProps {
    int type = 0;
    char name[256] = {};
    char vendor[128] = {};
    char arch[64] = {};
    union { size_t total_memory; size_t totalGlobalMem; };
    union { int multi_processor_count; int multiProcessorCount; };
    int major = 0;
    int minor = 0;
    union { int warp_size; int warpSize; };
    unsigned long long luid = 0;
    unsigned max_threads = 0;
    union { size_t max_shared_memory; size_t sharedMemPerBlock; };
    union { size_t max_shared_memory_optin; size_t sharedMemPerBlockOptin; };
    union { size_t max_shared_memory_per_mp; size_t sharedMemPerMultiprocessor; };
    union { int max_threads_per_mp; int maxThreadsPerMultiProcessor; };
    union { size_t l2_cache_size; size_t l2CacheSize; };
    union { int memory_bus_width; int memoryBusWidth; };
    union { int clock_rate_khz; int clockRate; };
    int integrated = 0;
    union { int pci_domain; int pciDomainID; };
    union { int pci_bus; int pciBusID; };
    union { int pci_device; int pciDeviceID; };
    char gcnArchName[64] = {};
};

enum class DeviceAttr {
    ComputeMajor,
    ComputeMinor,
    MultiprocessorCount,
    Integrated,
    MaxSharedMemoryPerBlockOptin,
    MaxSharedMemoryPerMultiprocessor,
    L2CacheSize,
    ClockRate,
    ReservedSharedMemoryPerBlock,
    ClusterLaunch,
    MaxThreadsPerBlock,
    WarpSize,
};

Error init();
int device_count();
Error get_device_count(int* count);
Error set_device(int ordinal);
Error get_device(int* ordinal);
int current_device();
/// 进程级默认设备（新线程未显式 set_device 时继承），用于 STRATA_PRIMARY_DEVICE 多设备主设备。
void set_default_device(int ordinal);
Device device_handle(int ordinal = -1);
Error device_sync();
Error memory_info(size_t* free_bytes, size_t* total_bytes, int ordinal = -1);
Error get_device_properties(DeviceProps* props, int ordinal = -1);

/// 设备能力/性能估算快照（多设备放置与优化策略选择使用，不暴露底层后端细节）。
struct DeviceCapability {
    int ordinal = 0;
    int ace_type = 0;          ///< ACE 后端类型（CPU/CUDA/HIP/...）
    bool is_cpu = false;
    char name[256] = {};
    char vendor[128] = {};
    char arch[64] = {};
    std::uint64_t total_memory = 0;
    int compute_units = 0;
    int warp_size = 0;
    int clock_rate_khz = 0;
    int memory_bus_width = 0;
    double compute_score = 0.0;   ///< compute_units * warp_size * clock（相对估算）
    double bandwidth_score = 0.0; ///< 内存位宽 * 频率估算（相对估算）
};
Error get_device_capability(DeviceCapability* out, int ordinal = -1);
std::vector<DeviceCapability> device_capabilities();

/// 根据性能估算与容量选择设备：设备列表已按性能/容量排序，返回首个满足容量要求的设备序号；
/// require_accelerator=false 时允许回退到 CPU 后端。无满足设备返回 -1。
int select_device_by_capability(std::uint64_t min_bytes = 0, bool require_accelerator = true);
Error device_get_attribute(int* value, DeviceAttr attr, int ordinal = -1);
Error device_can_access_peer(int* supported, int peer_ordinal, int ordinal = -1);
Error device_enable_peer(int peer_ordinal, int ordinal = -1);
Error device_disable_peer(int peer_ordinal, int ordinal = -1);
Error device_get_stream_priority_range(int* least, int* greatest);
Error device_get_pci_bus_id(int ordinal, char* buf, int len);
Error device_set_flags(unsigned flags);
Error init_device(int ordinal, unsigned flags);
int driver_version();
int runtime_version();

// ---- 拷贝语义 ----
enum class CopyKind { Default, HostToHost, HostToDevice, DeviceToHost, DeviceToDevice };
inline constexpr CopyKind CopyDefault = CopyKind::Default;
inline constexpr CopyKind CopyHostToDevice = CopyKind::HostToDevice;
inline constexpr CopyKind CopyDeviceToHost = CopyKind::DeviceToHost;
inline constexpr CopyKind CopyDeviceToDevice = CopyKind::DeviceToDevice;

enum HostAllocFlags : unsigned {
    HostAllocDefault = 0,
    HostAllocPortable = ACE_HOST_ALLOC_PORTABLE,
    HostAllocMapped = ACE_HOST_ALLOC_MAPPED,
};
inline constexpr unsigned HostRegisterPortable = ACE_HOST_ALLOC_PORTABLE;
inline constexpr unsigned HostRegisterMapped = ACE_HOST_ALLOC_MAPPED;
enum EventFlags : unsigned {
    EventDisableTiming = ACE_EVENT_DISABLE_TIMING,
    EventBlockingSync = 0,
};
inline constexpr unsigned StreamNonBlocking = 0x1u;  // ACE 流天然非阻塞

enum class CaptureMode { Global, ThreadLocal, Relaxed };
inline constexpr CaptureMode CaptureModeGlobal = CaptureMode::Global;
inline constexpr CaptureMode CaptureModeThreadLocal = CaptureMode::ThreadLocal;
inline constexpr CaptureMode CaptureModeRelaxed = CaptureMode::Relaxed;

enum class CaptureStatus { None, Active };
inline constexpr CaptureStatus CaptureStatusNone = CaptureStatus::None;
inline constexpr CaptureStatus CaptureStatusActive = CaptureStatus::Active;

struct PointerAttributes {
    int device = -1;
    int type = 0;  // 0=host, 1=device, 2=mapped host
    void* device_pointer = nullptr;
    void* host_pointer = nullptr;
};

// ---- 内存 ----
Error malloc(void** ptr, size_t size, int ordinal = -1);
template <typename T>
Error malloc(T** ptr, size_t size, int ordinal = -1) {
    return malloc(reinterpret_cast<void**>(ptr), size, ordinal);
}
Error free(void* ptr);

Error host_alloc(void** host_ptr, size_t size, unsigned flags = HostAllocPortable,
                 int ordinal = -1);
template <typename T>
Error host_alloc(T** host_ptr, size_t size, unsigned flags = HostAllocPortable,
                 int ordinal = -1) {
    return host_alloc(reinterpret_cast<void**>(host_ptr), size, flags, ordinal);
}
Error malloc_host(void** ptr, size_t size, int ordinal = -1);
template <typename T>
Error malloc_host(T** ptr, size_t size, int ordinal = -1) {
    return malloc_host(reinterpret_cast<void**>(ptr), size, ordinal);
}
void free_host(void* ptr);
Error host_get_device_pointer(void** dev_ptr, void* host_ptr, int ordinal = -1);
template <typename T>
Error host_get_device_pointer(T** dev_ptr, void* host_ptr, int ordinal = -1) {
    return host_get_device_pointer(reinterpret_cast<void**>(dev_ptr), host_ptr, ordinal);
}
Error host_register(void* host_ptr, size_t size, unsigned flags = HostAllocPortable,
                    int ordinal = -1);
Error host_unregister(void* host_ptr);

Error memcpy(void* dst, const void* src, size_t size, CopyKind kind = CopyKind::Default);
Error memcpy_async(void* dst, const void* src, size_t size, CopyKind kind = CopyKind::Default, Stream stream = nullptr);
Error memcpy2d(void* dst, size_t dpitch, const void* src, size_t spitch,
               size_t width, size_t height, CopyKind kind = CopyKind::Default);
Error memcpy2d_async(void* dst, size_t dpitch, const void* src, size_t spitch,
                     size_t width, size_t height, CopyKind kind, Stream stream);
Error memset(void* dst, int value, size_t size);
Error memset_async(void* dst, int value, size_t size, Stream stream);
Error memset2d_async(void* dst, size_t dpitch, int value, size_t width, size_t height,
                     Stream stream);
Error memcpy_peer(void* dst, int dst_ordinal, const void* src, int src_ordinal, size_t size);
Error memcpy_peer_async(void* dst, int dst_ordinal, const void* src, int src_ordinal,
                        size_t size, Stream stream);
Error pointer_get_attributes(PointerAttributes* attr, const void* ptr);
Error pointer_get_device(int* ordinal, const void* ptr);

// ---- 流 ----
Stream stream_or_default(Stream stream);
Error stream_create(Stream* stream, unsigned flags = 0, int priority = 0, int ordinal = -1);
Error stream_create_with_priority(Stream* stream, unsigned flags, int priority);
Error stream_destroy(Stream stream);
Error stream_sync(Stream stream);
Error stream_query(Stream stream);
Error stream_wait_event(Stream stream, Event event, unsigned flags = 0);
Error stream_launch_host_func(Stream stream, void (*fn)(void*), void* user_data);
Error stream_begin_capture(Stream stream, CaptureMode mode = CaptureMode::Global);
Error stream_end_capture(Stream stream, Graph* graph);
Error stream_is_capturing(Stream stream, CaptureStatus* status);
Error stream_wait_value32(Stream stream, const void* addr, uint32_t value, unsigned flags = 0);

// ---- 事件 ----
Error event_create(Event* event, unsigned flags = 0);
Error event_create_with_flags(Event* event, unsigned flags);
Error event_destroy(Event event);
Error event_record(Event event, Stream stream = nullptr);
Error event_sync(Event event);
Error event_query(Event event);
Error event_elapsed_time(float* ms, Event start, Event end);

// ---- 图 ----
Error graph_instantiate(GraphExec* exec, Graph graph, unsigned long long flags = 0);
Error graph_launch(GraphExec exec, Stream stream = nullptr);
Error graph_upload(GraphExec exec, Stream stream = nullptr);
Error graph_destroy(Graph graph);
Error graph_exec_destroy(GraphExec exec);

// ---- 内核启动（宿主侧经由 ACE 网关路由到 ACE_KERNEL） ----
struct Dim3 {
    unsigned x = 1, y = 1, z = 1;
    constexpr Dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1)
        : x(x_), y(y_), z(z_) {}
};
inline Dim3 to_dim3(Dim3 d) { return d; }
template <typename T>
inline Dim3 to_dim3(const T& v) {
    return Dim3((unsigned)v, 1, 1);
}

}  // namespace strata::rt

extern "C" ace_error_t strata_ace_launch(const void* func,
                                         const size_t grid[3], const size_t block[3],
                                         void** args, size_t shared_mem, void* stream);

namespace strata::rt {

namespace detail {

struct LaunchArgs {
    static constexpr int kMaxArgs = 32;
    static constexpr size_t kStoreBytes = 4096;
    void* argv[kMaxArgs] = {};
    int sizes[kMaxArgs] = {};
    alignas(16) unsigned char store[kStoreBytes] = {};
    size_t off = 0;
    int n = 0;
    bool overflow = false;

    template <typename T>
    void push(const T& value) {
        if (n >= kMaxArgs) {
            overflow = true;
            return;
        }
        if constexpr (std::is_pointer_v<T>) {
            off = (off + alignof(void*) - 1) & ~(sizeof(void*) - 1);
            if (off + sizeof(void*) > kStoreBytes) {
                overflow = true;
                return;
            }
            std::memcpy(store + off, &value, sizeof(void*));
            argv[n] = store + off;
            sizes[n] = 0;
            off += sizeof(void*);
        } else {
            off = (off + alignof(T) - 1) & ~(size_t)(alignof(T) - 1);
            if (off + sizeof(T) > kStoreBytes) {
                overflow = true;
                return;
            }
            std::memcpy(store + off, &value, sizeof(T));
            argv[n] = store + off;
            sizes[n] = (int)sizeof(T);
            off += sizeof(T);
        }
        ++n;
    }
};

}  // namespace detail

template <typename F, typename... Args>
Error launch_kernel(F func, Dim3 grid, Dim3 block, size_t shared_mem,
                    Stream stream, Args... args) {
    detail::LaunchArgs la;
    (la.push(args), ...);
    if (la.overflow) return ErrorInvalid;
    const size_t grid3[3] = {grid.x, grid.y, grid.z};
    const size_t block3[3] = {block.x, block.y, block.z};
    Error e = strata_ace_launch(reinterpret_cast<const void*>(func), grid3, block3, la.argv,
                                shared_mem, stream_or_default(stream));
    if (e != Ok) set_error(e);
    return e;
}

}  // namespace strata::rt
