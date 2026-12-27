// src/platform/runtime.cpp - Strata 运行时抽象层的 ACE 实现。
#include "strata/platform/runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace strata::rt {
namespace {

constexpr int kMaxDevices = 64;

struct DeviceSlot {
    Device dev = nullptr;
    DeviceProps props;
};

struct RuntimeState {
    std::mutex mu;
    bool init_done = false;
    bool init_ok = false;
    std::vector<DeviceSlot> devices;
    std::unordered_map<Device, Stream> default_streams;
};

RuntimeState& state() {
    static RuntimeState s;
    return s;
}

// tls_device < 0 表示本线程尚未显式切换设备，沿用进程主设备（默认 0，可由 STRATA_PRIMARY_DEVICE
// 或 strata::core::set_primary_device 设置）；多设备时新线程因此默认落在主设备而非固定 device 0。
thread_local int tls_device = -1;
thread_local Error tls_error = Ok;
std::atomic<int> g_default_device{0};

int current_ordinal() { return tls_device >= 0 ? tls_device : g_default_device.load(std::memory_order_relaxed); }

const char* default_arch() {
    const char* env = std::getenv("STRATA_ACE_ARCH");
    return (env && *env) ? env : "";
}

// 设备后端过滤：默认暴露原生后端（HIP/CUDA/OpenCL/Metal）与 CPU，Vulkan 等重复物理设备或
// 软件光栅默认不暴露；需要时用 STRATA_ACE_BACKENDS=cpu,cuda,hip,vulkan 显式开启。
bool backend_allowed(int ace_type) {
    const char* env = std::getenv("STRATA_ACE_BACKENDS");
    auto named = [&](const char* name) -> bool {
        if (!env || !*env) return false;
        const char* p = env;
        const size_t n = std::strlen(name);
        while (*p) {
            const char* q = std::strchr(p, ',');
            const size_t len = q ? (size_t)(q - p) : std::strlen(p);
            if (len == n && std::strncmp(p, name, n) == 0) return true;
            p = q ? q + 1 : p + len;
        }
        return false;
    };
    if (env && *env) {
        if (named("all")) return true;
        if (named("cpu") && ace_type == ACE_DEVICE_CPU) return true;
        if (named("cuda") && ace_type == ACE_DEVICE_CUDA) return true;
        if (named("hip") && ace_type == ACE_DEVICE_HIP) return true;
        if (named("opencl") && ace_type == ACE_DEVICE_OPENCL) return true;
        if (named("metal") && ace_type == ACE_DEVICE_METAL) return true;
        if (named("vulkan") && ace_type == ACE_DEVICE_VULKAN) return true;
        return false;
    }
    (void)named;
    return ace_type == ACE_DEVICE_CPU || ace_type == ACE_DEVICE_CUDA || ace_type == ACE_DEVICE_HIP ||
           ace_type == ACE_DEVICE_OPENCL || ace_type == ACE_DEVICE_METAL;
}

// 设备性能/容量估计：用于运行时设备排序与多设备放置（性能优先、容量其次）。
double device_compute_estimate(const ace_device_props_t& p) {
    if (p.type == ACE_DEVICE_CPU) {
        // CPU 后端的 compute_units 为可用核心数（参考值）。
        return p.compute_units > 0 ? (double) p.compute_units : 1.0;
    }
    const double cu = p.compute_units > 0 ? (double) p.compute_units : 1.0;
    const double warp = p.warp_size > 0 ? (double) p.warp_size : 1.0;
    const double clk = p.clock_rate_khz > 0 ? (double) p.clock_rate_khz / 1.0e6 : 1.0;
    return cu * warp * clk;
}

DeviceProps convert_props(const ace_device_props_t& in) {
    DeviceProps p;
    p.type = (int)in.type;
    std::strncpy(p.name, in.name, sizeof(p.name) - 1);
    std::strncpy(p.vendor, in.vendor, sizeof(p.vendor) - 1);
    std::strncpy(p.arch, in.arch, sizeof(p.arch) - 1);
    p.total_memory = in.total_memory;
    p.multi_processor_count = in.compute_units;
    p.major = in.compute_major;
    p.minor = in.compute_minor;
    p.warp_size = (int)in.warp_size;
    p.max_threads = (unsigned)in.max_threads;
    p.max_shared_memory = in.max_shared_memory;
    p.max_shared_memory_optin = in.max_shared_memory_optin
                                    ? in.max_shared_memory_optin
                                    : in.max_shared_memory;
    p.max_shared_memory_per_mp = in.max_shared_memory_per_cu;
    p.max_threads_per_mp = in.max_threads_per_cu;
    p.l2_cache_size = in.l2_cache_size;
    p.memory_bus_width = (int)in.memory_bus_width;
    p.clock_rate_khz = in.clock_rate_khz;
    p.integrated = in.integrated;
    p.pci_domain = in.pci_domain;
    p.pci_bus = in.pci_bus;
    p.pci_device = in.pci_device;
    return p;
}

struct DevAlloc {
    size_t size = 0;
    ace_buffer_t buf = nullptr;
    Device dev = nullptr;
    int ordinal = 0;
};

struct HostAlloc {
    size_t size = 0;
    Device dev = nullptr;
    void* dev_ptr = nullptr;
    bool registered = false;
};

std::mutex g_mem_mu;
std::map<uintptr_t, DevAlloc> g_dev_allocs;
std::map<uintptr_t, HostAlloc> g_host_allocs;
std::map<uintptr_t, HostAlloc> g_reg_hosts;

std::mutex g_stream_mu;
std::unordered_map<Stream, Device> g_stream_devs;

Error note(Error e) {
    if (e != Ok) tls_error = e;
    return e;
}

inline ace_stream_t as_stream(Stream s) { return reinterpret_cast<ace_stream_t>(s); }
inline ace_event_t as_event(Event e) { return reinterpret_cast<ace_event_t>(e); }
inline ace_graph_t as_graph(Graph g) { return reinterpret_cast<ace_graph_t>(g); }

Error ensure_init_locked();

}  // namespace

void set_error(Error e) { tls_error = e; }

const char* error_string(Error e) { return ace_error_string(e); }
Error last_error() {
    Error e = tls_error;
    tls_error = Ok;
    return e;
}
Error peek_error() { return tls_error; }
void clear_error() { tls_error = Ok; }

Error init() {
    RuntimeState& rt = state();
    std::lock_guard<std::mutex> lk(rt.mu);
    return ensure_init_locked();
}

namespace {

Error ensure_init_locked() {
    RuntimeState& rt = state();
    if (rt.init_done) return rt.init_ok ? Ok : ErrorDevice;
    rt.init_done = true;

#ifdef STRATA_ACE_BACKEND_DIR
    if (!std::getenv("ACE_BACKEND_DIR") && STRATA_ACE_BACKEND_DIR[0])
        setenv("ACE_BACKEND_DIR", STRATA_ACE_BACKEND_DIR, 0);
#endif

    int total = 0;
    Error e = ace_device_count(ACE_DEVICE_ALL, &total);
    if (e != Ok || total <= 0) return ErrorDevice;

    struct Cand {
        Device dev;
        ace_device_props_t props;
    };
    std::vector<Cand> gpu_cands, all_cands;
    for (int i = 0; i < total && i < kMaxDevices * 8; i++) {
        Device dev = nullptr;
        if (ace_device_get(ACE_DEVICE_ALL, i, &dev) != Ok || !dev) continue;
        ace_device_props_t p;
        std::memset(&p, 0, sizeof(p));
        if (ace_device_props(dev, &p) != Ok) {
            ace_device_release(dev);
            continue;
        }
        Cand c{dev, p};
        if (!backend_allowed((int) p.type)) {
            ace_device_release(dev);
            continue;
        }
        if (p.type != ACE_DEVICE_CPU) gpu_cands.push_back(c);
        all_cands.push_back(c);
    }
    if (all_cands.empty()) {
        // 过滤后无设备时回退到全部 ACE 设备，保证纯 Vulkan 环境仍可用。
        for (int i = 0; i < total && i < kMaxDevices * 8; i++) {
            Device dev = nullptr;
            if (ace_device_get(ACE_DEVICE_ALL, i, &dev) != Ok || !dev) continue;
            ace_device_props_t p;
            std::memset(&p, 0, sizeof(p));
            if (ace_device_props(dev, &p) != Ok) { ace_device_release(dev); continue; }
            Cand c{dev, p};
            if (p.type != ACE_DEVICE_CPU) gpu_cands.push_back(c);
            all_cands.push_back(c);
        }
    }

    std::vector<Cand> chosen;
    const char* want_arch = default_arch();
    const size_t arch_len = std::strlen(want_arch);
    if (arch_len > 0) {
        for (const auto& c : gpu_cands) {
            if (std::strncmp(c.props.arch, want_arch, arch_len) == 0) chosen.push_back(c);
        }
    }
    if (chosen.empty()) chosen = gpu_cands;
    // 加速器存在时仍暴露 CPU 后端设备（capacity/ple/cpu expert 池等跨设备放置需要），CPU 在排序中位于加速器之后。
    if (!gpu_cands.empty()) {
        for (const auto& c : all_cands) {
            if (c.props.type != ACE_DEVICE_CPU) continue;
            bool dup = false;
            for (const auto& k : chosen) if (k.dev == c.dev) { dup = true; break; }
            if (!dup) chosen.push_back(c);
        }
    }
    if (chosen.empty()) chosen = all_cands;
    if (chosen.empty()) return ErrorDevice;
    // 统一按设备能力排序：加速器按 compute estimate 降序（再按容量），CPU 设备排在加速器之后。
    std::stable_sort(chosen.begin(), chosen.end(), [](const Cand& a, const Cand& b) {
        const bool ac = a.props.type == ACE_DEVICE_CPU;
        const bool bc = b.props.type == ACE_DEVICE_CPU;
        if (ac != bc) return !ac;
        const double sa = device_compute_estimate(a.props);
        const double sb = device_compute_estimate(b.props);
        if (sa != sb) return sa > sb;
        if (a.props.total_memory != b.props.total_memory) return a.props.total_memory > b.props.total_memory;
        return false;
    });

    for (const auto& c : all_cands) {
        bool kept = false;
        for (const auto& k : chosen) {
            if (k.dev == c.dev) { kept = true; break; }
        }
        if (!kept) ace_device_release(c.dev);
    }

    for (const auto& c : chosen) {
        DeviceSlot slot;
        slot.dev = c.dev;
        slot.props = convert_props(c.props);
        rt.devices.push_back(slot);
    }
    rt.init_ok = !rt.devices.empty();
    int def = 0;
    if (const char* pv = std::getenv("STRATA_PRIMARY_DEVICE")) {
        const int v = std::atoi(pv);
        if (v >= 0 && (size_t)v < rt.devices.size()) def = v;
    }
    g_default_device.store(def, std::memory_order_relaxed);
    tls_device = -1;
    return rt.init_ok ? Ok : ErrorDevice;
}

const DeviceSlot* slot_for(int ordinal) {
    RuntimeState& rt = state();
    std::lock_guard<std::mutex> lk(rt.mu);
    if (ensure_init_locked() != Ok) return nullptr;
    if (ordinal < 0) ordinal = current_ordinal();
    if (ordinal < 0 || (size_t)ordinal >= rt.devices.size()) return nullptr;
    return &rt.devices[(size_t)ordinal];
}

const DeviceSlot* current_slot() {
    RuntimeState& rt = state();
    std::lock_guard<std::mutex> lk(rt.mu);
    if (ensure_init_locked() != Ok) return nullptr;
    int ord = current_ordinal();
    if (ord < 0 || (size_t)ord >= rt.devices.size()) ord = 0;
    return &rt.devices[(size_t)ord];
}

Stream default_stream_for(Device dev) {
    RuntimeState& rt = state();
    std::lock_guard<std::mutex> lk(rt.mu);
    auto it = rt.default_streams.find(dev);
    if (it != rt.default_streams.end()) return it->second;
    ace_stream_t s = nullptr;
    if (ace_stream_wrap_native(dev, nullptr, &s) != Ok || !s) return nullptr;
    Stream sv = reinterpret_cast<Stream>(s);
    rt.default_streams[dev] = sv;
    return sv;
}

Stream resolve_stream(Stream s, Device fallback_dev) {
    if (s) return s;
    Device d = fallback_dev ? fallback_dev : (current_slot() ? current_slot()->dev : nullptr);
    return d ? default_stream_for(d) : nullptr;
}

Device stream_device(Stream s) {
    if (!s) return current_slot() ? current_slot()->dev : nullptr;
    std::lock_guard<std::mutex> lk(g_stream_mu);
    auto it = g_stream_devs.find(s);
    if (it != g_stream_devs.end()) return it->second;
    return current_slot() ? current_slot()->dev : nullptr;
}

bool find_dev_alloc(const void* ptr, DevAlloc* out, size_t* offset) {
    if (!ptr) return false;
    std::lock_guard<std::mutex> lk(g_mem_mu);
    auto it = g_dev_allocs.upper_bound((uintptr_t)ptr);
    if (it == g_dev_allocs.begin()) return false;
    --it;
    const uintptr_t base = it->first;
    const DevAlloc& a = it->second;
    const uintptr_t p = (uintptr_t)ptr;
    if (a.size == 0) {
        if (p != base) return false;
    } else if (p < base || p >= base + a.size) {
        return false;
    }
    if (out) *out = a;
    if (offset) *offset = p - base;
    return true;
}

struct BufferRef {
    ace_buffer_t buf = nullptr;
    size_t offset = 0;
    bool temp = false;
    Device dev = nullptr;
};

Error acquire_range(void* ptr, Device dev_hint, BufferRef* out) {
    *out = BufferRef{};
    if (!ptr) return ErrorInvalid;
    DevAlloc a;
    size_t off = 0;
    if (find_dev_alloc(ptr, &a, &off)) {
        out->buf = a.buf;
        out->offset = off;
        out->temp = false;
        out->dev = a.dev;
        return Ok;
    }
    Device dev = dev_hint ? dev_hint : stream_device(nullptr);
    if (!dev) return ErrorDevice;
    ace_buffer_t b = nullptr;
    Error e = ace_buffer_wrap_native(dev, ptr, (size_t)-1, &b);
    if (e != Ok || !b) return e != Ok ? e : ErrorMemory;
    out->buf = b;
    out->offset = 0;
    out->temp = true;
    out->dev = dev;
    return Ok;
}

void release_ref(BufferRef* ref) {
    if (ref->temp && ref->buf) ace_buffer_free(ref->buf);
    *ref = BufferRef{};
}

Error acquire_exact(void* ptr, Device dev_hint, BufferRef* out) {
    *out = BufferRef{};
    if (!ptr) return ErrorInvalid;
    DevAlloc a;
    size_t off = 0;
    if (find_dev_alloc(ptr, &a, &off) && off == 0) {
        out->buf = a.buf;
        out->offset = 0;
        out->temp = false;
        out->dev = a.dev;
        return Ok;
    }
    Device dev = dev_hint;
    if (!dev && find_dev_alloc(ptr, &a, &off)) dev = a.dev;
    if (!dev) dev = stream_device(nullptr);
    if (!dev) return ErrorDevice;
    ace_buffer_t b = nullptr;
    Error e = ace_buffer_wrap_native(dev, ptr, (size_t)-1, &b);
    if (e != Ok || !b) return e != Ok ? e : ErrorMemory;
    out->buf = b;
    out->offset = 0;
    out->temp = true;
    out->dev = dev;
    return Ok;
}

bool is_device_ptr(const void* ptr) {
    DevAlloc a;
    return find_dev_alloc(ptr, &a, nullptr);
}

CopyKind infer_kind(const void* dst, const void* src) {
    const bool d = is_device_ptr(dst);
    const bool s = is_device_ptr(src);
    if (d && s) return CopyKind::DeviceToDevice;
    if (d) return CopyKind::HostToDevice;
    if (s) return CopyKind::DeviceToHost;
    return CopyKind::HostToHost;
}

Error do_memcpy(void* dst, const void* src, size_t size, CopyKind kind, Stream stream) {
    if (size == 0) return Ok;
    if (!dst || !src) return ErrorInvalid;
    if (kind == CopyKind::Default) kind = infer_kind(dst, src);

    Device sdev = stream_device(stream);
    if (kind == CopyKind::HostToHost) {
        std::memcpy(dst, src, size);
        return Ok;
    }
    if (kind == CopyKind::HostToDevice) {
        BufferRef db;
        Error e = acquire_exact(dst, sdev, &db);
        if (e != Ok) return e;
        e = stream ? ace_buffer_write_async(db.buf, src, size, as_stream(resolve_stream(stream, db.dev)))
                   : ace_buffer_write(db.buf, src, size);
        release_ref(&db);
        return e;
    }
    if (kind == CopyKind::DeviceToHost) {
        BufferRef sb;
        Error e = acquire_exact(const_cast<void*>(src), sdev, &sb);
        if (e != Ok) return e;
        e = stream ? ace_buffer_read_async(sb.buf, dst, size, as_stream(resolve_stream(stream, sb.dev)))
                   : ace_buffer_read(sb.buf, dst, size);
        release_ref(&sb);
        return e;
    }
    BufferRef db, sb;
    Error e = acquire_range(dst, sdev, &db);
    if (e != Ok) return e;
    e = acquire_range(const_cast<void*>(src), sdev, &sb);
    if (e != Ok) {
        release_ref(&db);
        return e;
    }
    if (stream) {
        e = ace_buffer_copy_async(db.buf, db.offset, sb.buf, sb.offset, size,
                                  as_stream(resolve_stream(stream, db.dev)));
    } else {
        if (db.offset == 0 && sb.offset == 0) {
            e = ace_buffer_copy(db.buf, sb.buf, size);
        } else {
            // 同步带偏移拷贝：经临时子缓冲区包装到精确地址
            release_ref(&db);
            release_ref(&sb);
            BufferRef dex, sex;
            e = acquire_exact(dst, sdev, &dex);
            if (e == Ok) e = acquire_exact(const_cast<void*>(src), sdev, &sex);
            if (e == Ok) e = ace_buffer_copy(dex.buf, sex.buf, size);
            release_ref(&dex);
            release_ref(&sex);
            return e;
        }
    }
    release_ref(&db);
    release_ref(&sb);
    return e;
}

}  // namespace

// ---------------------------------------------------------------------------
// 设备
// ---------------------------------------------------------------------------

int device_count() {
    (void)init();
    return (int)state().devices.size();
}

Error get_device_count(int* count) {
    if (!count) return note(ErrorInvalid);
    *count = device_count();
    return *count > 0 ? Ok : note(ErrorDevice);
}

Error set_device(int ordinal) {
    Error e = init();
    if (e != Ok) return note(e);
    if (ordinal < 0 || (size_t)ordinal >= state().devices.size())
        return note(ErrorInvalid);
    tls_device = ordinal;
    return Ok;
}

Error get_device(int* ordinal) {
    if (!ordinal) return note(ErrorInvalid);
    *ordinal = current_ordinal();
    return Ok;
}

int current_device() { return current_ordinal(); }

void set_default_device(int ordinal) {
    if (init() != Ok) return;
    RuntimeState& rt = state();
    if (ordinal < 0 || (size_t)ordinal >= rt.devices.size()) ordinal = 0;
    g_default_device.store(ordinal, std::memory_order_relaxed);
}

Device device_handle(int ordinal) {
    const DeviceSlot* s = slot_for(ordinal);
    return s ? s->dev : nullptr;
}

Error device_sync() {
    const DeviceSlot* s = current_slot();
    if (!s) return note(ErrorDevice);
    return note(ace_device_sync(s->dev));
}

Error memory_info(size_t* free_bytes, size_t* total_bytes, int ordinal) {
    const DeviceSlot* s = slot_for(ordinal);
    if (!s) return note(ErrorDevice);
    Error e = ace_device_memory_info(s->dev, free_bytes, total_bytes);
    if (e == ErrorNotSupported) {
        // 不支持空闲查询的后端：至少返回总内存
        if (total_bytes) *total_bytes = s->props.total_memory;
        if (free_bytes) *free_bytes = 0;
        return Ok;
    }
    return note(e);
}

Error get_device_properties(DeviceProps* props, int ordinal) {
    if (!props) return note(ErrorInvalid);
    const DeviceSlot* s = slot_for(ordinal);
    if (!s) return note(ErrorDevice);
    *props = s->props;
    std::strncpy(props->gcnArchName, props->arch, sizeof(props->gcnArchName) - 1);
    return Ok;
}

Error get_device_capability(DeviceCapability* out, int ordinal) {
    if (!out) return note(ErrorInvalid);
    const DeviceSlot* s = slot_for(ordinal);
    if (!s) return note(ErrorDevice);
    const DeviceProps& pr = s->props;
    DeviceCapability c;
    c.ordinal = ordinal < 0 ? current_ordinal() : ordinal;
    c.ace_type = pr.type;
    c.is_cpu = pr.type == ACE_DEVICE_CPU;
    std::strncpy(c.name, pr.name, sizeof(c.name) - 1);
    std::strncpy(c.vendor, pr.vendor, sizeof(c.vendor) - 1);
    std::strncpy(c.arch, pr.arch, sizeof(c.arch) - 1);
    c.total_memory = pr.total_memory;
    c.compute_units = pr.multi_processor_count;
    c.warp_size = pr.warp_size;
    c.clock_rate_khz = pr.clock_rate_khz;
    c.memory_bus_width = pr.memory_bus_width;
    if (c.is_cpu) {
        c.compute_score = c.compute_units > 0 ? (double) c.compute_units : 1.0;
        c.bandwidth_score = 0.0;
    } else {
        const double cu = c.compute_units > 0 ? (double) c.compute_units : 1.0;
        const double warp = c.warp_size > 0 ? (double) c.warp_size : 1.0;
        const double clk = c.clock_rate_khz > 0 ? (double) c.clock_rate_khz / 1.0e6 : 1.0;
        c.compute_score = cu * warp * clk;
        c.bandwidth_score = c.memory_bus_width > 0 && c.clock_rate_khz > 0
                                ? (double) c.memory_bus_width * (double) c.clock_rate_khz * 2.0 / 8.0
                                : (double) c.total_memory;
    }
    *out = c;
    return Ok;
}

std::vector<DeviceCapability> device_capabilities() {
    std::vector<DeviceCapability> out;
    const int n = device_count();
    if (n <= 0) return out;
    out.reserve((std::size_t) n);
    for (int i = 0; i < n; ++i) {
        DeviceCapability c;
        if (get_device_capability(&c, i) == Ok) out.push_back(c);
    }
    return out;
}

int select_device_by_capability(std::uint64_t min_bytes, bool require_accelerator) {
    const std::vector<DeviceCapability> caps = device_capabilities();
    for (const DeviceCapability& c : caps) {
        if (require_accelerator && c.is_cpu) continue;
        if (c.total_memory < min_bytes) continue;
        return c.ordinal;
    }
    return -1;
}

Error device_get_attribute(int* value, DeviceAttr attr, int ordinal) {
    if (!value) return note(ErrorInvalid);
    const DeviceSlot* s = slot_for(ordinal);
    if (!s) return note(ErrorDevice);
    const DeviceProps& p = s->props;
    switch (attr) {
        case DeviceAttr::ComputeMajor: *value = p.major; break;
        case DeviceAttr::ComputeMinor: *value = p.minor; break;
        case DeviceAttr::MultiprocessorCount: *value = p.multi_processor_count; break;
        case DeviceAttr::Integrated: *value = p.integrated; break;
        case DeviceAttr::MaxSharedMemoryPerBlockOptin:
            *value = (int)p.max_shared_memory_optin; break;
        case DeviceAttr::MaxSharedMemoryPerMultiprocessor:
            *value = (int)p.max_shared_memory_per_mp; break;
        case DeviceAttr::L2CacheSize: *value = (int)p.l2_cache_size; break;
        case DeviceAttr::ClockRate: *value = p.clock_rate_khz; break;
        case DeviceAttr::ReservedSharedMemoryPerBlock: *value = 0; break;
        case DeviceAttr::ClusterLaunch: *value = 0; break;
        case DeviceAttr::MaxThreadsPerBlock: *value = (int)p.max_threads; break;
        case DeviceAttr::WarpSize: *value = p.warp_size; break;
        default: *value = 0; break;
    }
    return Ok;
}

Error device_can_access_peer(int* supported, int peer_ordinal, int ordinal) {
    if (!supported) return note(ErrorInvalid);
    const DeviceSlot* a = slot_for(ordinal);
    const DeviceSlot* b = slot_for(peer_ordinal);
    if (!a || !b) return note(ErrorDevice);
    return note(ace_device_can_access_peer(a->dev, b->dev, supported));
}

Error device_enable_peer(int peer_ordinal, int ordinal) {
    const DeviceSlot* a = slot_for(ordinal);
    const DeviceSlot* b = slot_for(peer_ordinal);
    if (!a || !b) return note(ErrorDevice);
    return note(ace_device_enable_peer(a->dev, b->dev));
}

Error device_disable_peer(int peer_ordinal, int ordinal) {
    (void)peer_ordinal;
    (void)ordinal;
    return Ok;
}

Error device_get_stream_priority_range(int* least, int* greatest) {
    if (least) *least = 0;
    if (greatest) *greatest = 0;
    return Ok;
}

Error device_get_pci_bus_id(int ordinal, char* buf, int len) {
    if (!buf || len <= 0) return note(ErrorInvalid);
    const DeviceSlot* s = slot_for(ordinal);
    if (!s) return note(ErrorDevice);
    std::snprintf(buf, (size_t)len, "%04x:%02x:%02x.0",
                  s->props.pci_domain, s->props.pci_bus, s->props.pci_device);
    return Ok;
}

Error device_set_flags(unsigned flags) {
    (void)flags;
    return Ok;
}

Error init_device(int ordinal, unsigned flags) {
    (void)flags;
    return set_device(ordinal);
}

int driver_version() { return ACE_VERSION_MAJOR * 1000 + ACE_VERSION_MINOR * 10; }
int runtime_version() { return ACE_VERSION_MAJOR * 1000 + ACE_VERSION_MINOR * 10; }

// ---------------------------------------------------------------------------
// 内存
// ---------------------------------------------------------------------------

Error malloc(void** ptr, size_t size, int ordinal) {
    if (!ptr) return note(ErrorInvalid);
    *ptr = nullptr;
    const DeviceSlot* s = slot_for(ordinal);
    if (!s) return note(ErrorDevice);
    ace_buffer_t buf = nullptr;
    Error e = ace_buffer_alloc(s->dev, size ? size : 1, &buf);
    if (e != Ok) return note(e);
    void* raw = nullptr;
    e = ace_buffer_native_ptr(buf, &raw);
    if (e != Ok || !raw) {
        ace_buffer_free(buf);
        return note(e != Ok ? e : ErrorMemory);
    }
    DevAlloc a;
    a.size = size;
    a.buf = buf;
    a.dev = s->dev;
    a.ordinal = ordinal < 0 ? current_ordinal() : ordinal;
    {
        std::lock_guard<std::mutex> lk(g_mem_mu);
        g_dev_allocs[(uintptr_t)raw] = a;
    }
    *ptr = raw;
    return Ok;
}

Error free(void* ptr) {
    if (!ptr) return Ok;
    DevAlloc a;
    {
        std::lock_guard<std::mutex> lk(g_mem_mu);
        auto it = g_dev_allocs.find((uintptr_t)ptr);
        if (it == g_dev_allocs.end()) return ErrorInvalid;
        a = it->second;
        g_dev_allocs.erase(it);
    }
    ace_buffer_free(a.buf);
    return Ok;
}

Error host_alloc(void** host_ptr, size_t size, unsigned flags, int ordinal) {
    if (!host_ptr) return note(ErrorInvalid);
    *host_ptr = nullptr;
    const DeviceSlot* s = slot_for(ordinal);
    if (!s) return note(ErrorDevice);
    void* h = nullptr;
    void* dp = nullptr;
    Error e = ace_host_alloc(s->dev, size ? size : 1, flags, &h, &dp);
    if (e != Ok) return note(e);
    HostAlloc a;
    a.size = size;
    a.dev = s->dev;
    a.dev_ptr = (flags & HostAllocMapped) ? dp : nullptr;
    a.registered = false;
    {
        std::lock_guard<std::mutex> lk(g_mem_mu);
        g_host_allocs[(uintptr_t)h] = a;
    }
    *host_ptr = h;
    return Ok;
}

Error malloc_host(void** ptr, size_t size, int ordinal) {
    return host_alloc(ptr, size, HostAllocPortable | HostAllocMapped, ordinal);
}

void free_host(void* ptr) {
    if (!ptr) return;
    HostAlloc a;
    {
        std::lock_guard<std::mutex> lk(g_mem_mu);
        auto it = g_host_allocs.find((uintptr_t)ptr);
        if (it == g_host_allocs.end()) return;
        a = it->second;
        g_host_allocs.erase(it);
    }
    if (a.dev) ace_host_free(a.dev, ptr);
}

Error host_get_device_pointer(void** dev_ptr, void* host_ptr, int ordinal) {
    if (!dev_ptr || !host_ptr) return note(ErrorInvalid);
    *dev_ptr = nullptr;
    (void)ordinal;
    const DeviceSlot* cur = current_slot();
    if (!cur) return note(ErrorDevice);
    std::lock_guard<std::mutex> lk(g_mem_mu);
    auto lookup = [&](std::map<uintptr_t, HostAlloc>& m) -> bool {
        auto it = m.upper_bound((uintptr_t)host_ptr);
        if (it == m.begin()) return false;
        --it;
        const uintptr_t base = it->first;
        const HostAlloc& a = it->second;
        if (a.size == 0) {
            if ((uintptr_t)host_ptr != base) return false;
        } else if ((uintptr_t)host_ptr < base || (uintptr_t)host_ptr >= base + a.size) {
            return false;
        }
        if (!a.dev_ptr || a.dev != cur->dev) return false;   // 另一后端的映射设备指针在本设备上无效
        *dev_ptr = (void*)((unsigned char*)a.dev_ptr + ((uintptr_t)host_ptr - base));
        return true;
    };
    if (lookup(g_host_allocs)) return Ok;
    if (lookup(g_reg_hosts)) return Ok;
    return note(ErrorInvalid);
}

Error host_register(void* host_ptr, size_t size, unsigned flags, int ordinal) {
    if (!host_ptr || size == 0) return note(ErrorInvalid);
    const DeviceSlot* s = slot_for(ordinal);
    if (!s) return note(ErrorDevice);
    void* dp = nullptr;
    Error e = ace_host_register(s->dev, host_ptr, size, flags, &dp);
    if (e != Ok) return note(e);
    HostAlloc a;
    a.size = size;
    a.dev = s->dev;
    a.dev_ptr = (flags & HostAllocMapped) ? dp : nullptr;
    a.registered = true;
    {
        std::lock_guard<std::mutex> lk(g_mem_mu);
        g_reg_hosts[(uintptr_t)host_ptr] = a;
    }
    return Ok;
}

Error host_unregister(void* host_ptr) {
    if (!host_ptr) return note(ErrorInvalid);
    HostAlloc a;
    {
        std::lock_guard<std::mutex> lk(g_mem_mu);
        auto it = g_reg_hosts.find((uintptr_t)host_ptr);
        if (it == g_reg_hosts.end()) return note(ErrorInvalid);
        a = it->second;
        g_reg_hosts.erase(it);
    }
    return note(ace_host_unregister(a.dev, host_ptr));
}

Error memcpy(void* dst, const void* src, size_t size, CopyKind kind) {
    return note(do_memcpy(dst, src, size, kind, nullptr));
}

Error memcpy_async(void* dst, const void* src, size_t size, CopyKind kind, Stream stream) {
    return note(do_memcpy(dst, src, size, kind, stream));
}

Error memcpy2d_async(void* dst, size_t dpitch, const void* src, size_t spitch,
                     size_t width, size_t height, CopyKind kind, Stream stream) {
    if (width == 0 || height == 0) return Ok;
    if (!dst || !src) return note(ErrorInvalid);
    if (dpitch < width || spitch < width) return note(ErrorInvalid);
    if (kind == CopyKind::Default) kind = infer_kind(dst, src);
    if (kind == CopyKind::HostToHost) {
        for (size_t r = 0; r < height; r++)
            std::memcpy((unsigned char*)dst + r * dpitch,
                        (const unsigned char*)src + r * spitch, width);
        return Ok;
    }
    Device sdev = stream_device(stream);
    if (kind == CopyKind::HostToDevice || kind == CopyKind::DeviceToHost) {
        for (size_t r = 0; r < height; r++) {
            Error e = do_memcpy((unsigned char*)dst + r * dpitch,
                                (const unsigned char*)src + r * spitch,
                                width, kind, stream);
            if (e != Ok) return note(e);
        }
        return Ok;
    }
    BufferRef db, sb;
    Error e = acquire_range(dst, sdev, &db);
    if (e != Ok) return note(e);
    e = acquire_range(const_cast<void*>(src), sdev, &sb);
    if (e != Ok) {
        release_ref(&db);
        return note(e);
    }
    e = ace_buffer_copy_2d_async(db.buf, db.offset, dpitch, sb.buf, sb.offset, spitch,
                                 width, height, as_stream(resolve_stream(stream, db.dev)));
    release_ref(&db);
    release_ref(&sb);
    return note(e);
}

Error memcpy2d(void* dst, size_t dpitch, const void* src, size_t spitch,
               size_t width, size_t height, CopyKind kind) {
    if (width == 0 || height == 0) return Ok;
    if (!dst || !src) return note(ErrorInvalid);
    if (dpitch < width || spitch < width) return note(ErrorInvalid);
    if (kind == CopyKind::Default) kind = infer_kind(dst, src);
    if (kind == CopyKind::HostToHost) {
        for (size_t r = 0; r < height; r++)
            std::memcpy((unsigned char*)dst + r * dpitch,
                        (const unsigned char*)src + r * spitch, width);
        return Ok;
    }
    if (kind == CopyKind::HostToDevice || kind == CopyKind::DeviceToHost) {
        for (size_t r = 0; r < height; r++) {
            Error e = do_memcpy((unsigned char*)dst + r * dpitch,
                                (const unsigned char*)src + r * spitch, width, kind, nullptr);
            if (e != Ok) return note(e);
        }
        return Ok;
    }
    BufferRef db, sb;
    Error e = acquire_range(dst, nullptr, &db);
    if (e != Ok) return note(e);
    e = acquire_range(const_cast<void*>(src), nullptr, &sb);
    if (e != Ok) {
        release_ref(&db);
        return note(e);
    }
    e = ace_buffer_copy_2d(db.buf, db.offset, dpitch, sb.buf, sb.offset, spitch, width, height);
    release_ref(&db);
    release_ref(&sb);
    return note(e);
}

Error memset2d_async(void* dst, size_t dpitch, int value, size_t width, size_t height,
                     Stream stream) {
    if (width == 0 || height == 0) return Ok;
    if (!dst) return note(ErrorInvalid);
    if (dpitch < width) return note(ErrorInvalid);
    for (size_t r = 0; r < height; r++) {
        Error e = memset_async((unsigned char*)dst + r * dpitch, value, width, stream);
        if (e != Ok) return e;
    }
    return Ok;
}

Error memcpy_peer(void* dst, int dst_ordinal, const void* src, int src_ordinal, size_t size) {
    if (size == 0) return Ok;
    if (!dst || !src) return note(ErrorInvalid);
    Device ddev = device_handle(dst_ordinal);
    Device sdev = device_handle(src_ordinal);
    if (!ddev || !sdev) return note(ErrorDevice);
    BufferRef db, sb;
    Error e = acquire_range(dst, ddev, &db);
    if (e != Ok) return note(e);
    e = acquire_range(const_cast<void*>(src), sdev, &sb);
    if (e != Ok) {
        release_ref(&db);
        return note(e);
    }
    Stream st = resolve_stream(nullptr, ddev);
    e = ace_buffer_copy_async(db.buf, db.offset, sb.buf, sb.offset, size, as_stream(st));
    if (e == Ok) e = ace_stream_sync(as_stream(st));
    release_ref(&db);
    release_ref(&sb);
    return note(e);
}

Error memset(void* dst, int value, size_t size) {
    if (size == 0) return Ok;
    if (!dst) return note(ErrorInvalid);
    BufferRef b;
    Error e = acquire_range(dst, nullptr, &b);
    if (e != Ok) return note(e);
    e = ace_buffer_memset(b.buf, b.offset, value, size);
    release_ref(&b);
    return note(e);
}

Error memset_async(void* dst, int value, size_t size, Stream stream) {
    if (size == 0) return Ok;
    if (!dst) return note(ErrorInvalid);
    Device sdev = stream_device(stream);
    BufferRef b;
    Error e = acquire_range(dst, sdev, &b);
    if (e != Ok) return note(e);
    e = ace_buffer_memset_async(b.buf, b.offset, value, size, as_stream(resolve_stream(stream, b.dev)));
    release_ref(&b);
    return note(e);
}

Error memcpy_peer_async(void* dst, int dst_ordinal, const void* src, int src_ordinal,
                        size_t size, Stream stream) {
    if (size == 0) return Ok;
    if (!dst || !src) return note(ErrorInvalid);
    Device ddev = device_handle(dst_ordinal);
    Device sdev = device_handle(src_ordinal);
    if (!ddev || !sdev) return note(ErrorDevice);
    Stream st = resolve_stream(stream, ddev);
    BufferRef db, sb;
    Error e = acquire_range(dst, ddev, &db);
    if (e != Ok) return note(e);
    e = acquire_range(const_cast<void*>(src), sdev, &sb);
    if (e != Ok) {
        release_ref(&db);
        return note(e);
    }
    e = ace_buffer_copy_async(db.buf, db.offset, sb.buf, sb.offset, size, as_stream(st));
    release_ref(&db);
    release_ref(&sb);
    return note(e);
}

Error pointer_get_attributes(PointerAttributes* attr, const void* ptr) {
    if (!attr) return note(ErrorInvalid);
    *attr = PointerAttributes{};
    if (!ptr) return Ok;
    DevAlloc a;
    size_t off = 0;
    if (find_dev_alloc(ptr, &a, &off)) {
        attr->type = 1;
        attr->device = a.ordinal;
        attr->device_pointer = const_cast<void*>(ptr);
        return Ok;
    }
    std::lock_guard<std::mutex> lk(g_mem_mu);
    for (auto* m : {&g_host_allocs, &g_reg_hosts}) {
        auto it = m->upper_bound((uintptr_t)ptr);
        if (it != m->begin()) {
            --it;
            const HostAlloc& h = it->second;
            const uintptr_t base = it->first;
            if ((h.size == 0 && base == (uintptr_t)ptr) ||
                (h.size > 0 && (uintptr_t)ptr >= base && (uintptr_t)ptr < base + h.size)) {
                attr->type = h.dev_ptr ? 2 : 0;
                attr->host_pointer = const_cast<void*>(ptr);
                if (h.dev_ptr)
                    attr->device_pointer =
                        (void*)((unsigned char*)h.dev_ptr + ((uintptr_t)ptr - base));
                return Ok;
            }
        }
    }
    attr->type = 0;
    attr->host_pointer = const_cast<void*>(ptr);
    return Ok;
}

Error pointer_get_device(int* ordinal, const void* ptr) {
    if (!ordinal) return note(ErrorInvalid);
    DevAlloc a;
    if (find_dev_alloc(ptr, &a, nullptr)) {
        *ordinal = a.ordinal;
        return Ok;
    }
    *ordinal = -1;
    return Ok;
}

// ---------------------------------------------------------------------------
// 流 / 事件 / 图
// ---------------------------------------------------------------------------

Error stream_create(Stream* stream, unsigned flags, int priority, int ordinal) {
    (void)flags;
    if (!stream) return note(ErrorInvalid);
    *stream = nullptr;
    const DeviceSlot* s = slot_for(ordinal);
    if (!s) return note(ErrorDevice);
    ace_stream_t st = nullptr;
    Error e = ace_stream_create_with_priority(s->dev, priority, &st);
    if (e != Ok) return note(e);
    Stream sv = reinterpret_cast<Stream>(st);
    {
        std::lock_guard<std::mutex> lk(g_stream_mu);
        g_stream_devs[sv] = s->dev;
    }
    *stream = sv;
    return Ok;
}

Error stream_create_with_priority(Stream* stream, unsigned flags, int priority) {
    return stream_create(stream, flags, priority, -1);
}

Error stream_destroy(Stream stream) {
    if (!stream) return Ok;
    {
        std::lock_guard<std::mutex> lk(g_stream_mu);
        g_stream_devs.erase(stream);
    }
    ace_stream_destroy(as_stream(stream));
    return Ok;
}

Stream stream_or_default(Stream stream) { return resolve_stream(stream, nullptr); }

Error stream_sync(Stream stream) {
    Stream s = resolve_stream(stream, nullptr);
    if (!s) return note(ErrorDevice);
    return note(ace_stream_sync(as_stream(s)));
}

Error stream_query(Stream stream) {
    Stream s = resolve_stream(stream, nullptr);
    if (!s) return note(ErrorDevice);
    return ace_stream_query(as_stream(s));
}

Error stream_wait_event(Stream stream, Event event, unsigned flags) {
    if (!event) return note(ErrorInvalid);
    Stream s = resolve_stream(stream, nullptr);
    if (!s) return note(ErrorDevice);
    return note(ace_stream_wait_event(as_stream(s), as_event(event), flags));
}

Error stream_launch_host_func(Stream stream, void (*fn)(void*), void* user_data) {
    if (!fn) return note(ErrorInvalid);
    Stream s = resolve_stream(stream, nullptr);
    if (!s) return note(ErrorDevice);
    return note(ace_stream_launch_host_func(as_stream(s), fn, user_data));
}

Error stream_begin_capture(Stream stream, CaptureMode mode) {
    (void)mode;
    Stream s = resolve_stream(stream, nullptr);
    if (!s) return note(ErrorDevice);
    return note(ace_graph_begin_capture(as_stream(s)));
}

Error stream_end_capture(Stream stream, Graph* graph) {
    if (!graph) return note(ErrorInvalid);
    Stream s = resolve_stream(stream, nullptr);
    if (!s) return note(ErrorDevice);
    *graph = nullptr;
    ace_graph_t g = nullptr;
    Error e = ace_graph_end_capture(as_stream(s), &g);
    *graph = reinterpret_cast<Graph>(g);
    return note(e);
}

Error stream_is_capturing(Stream stream, CaptureStatus* status) {
    if (!status) return note(ErrorInvalid);
    Stream s = resolve_stream(stream, nullptr);
    if (!s) return note(ErrorDevice);
    int cap = 0;
    Error e = ace_stream_is_capturing(as_stream(s), &cap);
    if (e != Ok) return note(e);
    *status = cap ? CaptureStatus::Active : CaptureStatus::None;
    return Ok;
}

Error stream_wait_value32(Stream stream, const void* addr, uint32_t value, unsigned flags) {
    Stream s = resolve_stream(stream, nullptr);
    if (!s) return note(ErrorDevice);
    return note(ace_stream_wait_value32(as_stream(s), addr, value, flags));
}

Error event_create(Event* event, unsigned flags) {
    if (!event) return note(ErrorInvalid);
    *event = nullptr;
    const DeviceSlot* s = current_slot();
    if (!s) return note(ErrorDevice);
    int f = (flags & EventDisableTiming) ? ACE_EVENT_DISABLE_TIMING : 0;
    ace_event_t ev = nullptr;
    Error e = ace_event_create(s->dev, f, &ev);
    *event = reinterpret_cast<Event>(ev);
    return note(e);
}

Error event_create_with_flags(Event* event, unsigned flags) {
    return event_create(event, flags);
}

Error event_destroy(Event event) {
    ace_event_destroy(as_event(event));
    return Ok;
}

Error event_record(Event event, Stream stream) {
    if (!event) return note(ErrorInvalid);
    Stream s = resolve_stream(stream, nullptr);
    if (!s) return note(ErrorDevice);
    return note(ace_event_record(as_stream(s), as_event(event)));
}

Error event_sync(Event event) {
    if (!event) return note(ErrorInvalid);
    return note(ace_event_sync(as_event(event)));
}

Error event_query(Event event) {
    if (!event) return note(ErrorInvalid);
    return ace_event_query(as_event(event));
}

Error event_elapsed_time(float* ms, Event start, Event end) {
    if (!start || !end || !ms) return note(ErrorInvalid);
    return note(ace_event_elapsed_time(as_event(start), as_event(end), ms));
}

Error graph_instantiate(GraphExec* exec, Graph graph, unsigned long long flags) {
    (void)flags;
    if (!exec || !graph) return note(ErrorInvalid);
    *exec = nullptr;
    return note(ace_graph_instantiate(as_graph(graph), exec));
}

Error graph_launch(GraphExec exec, Stream stream) {
    if (!exec) return note(ErrorInvalid);
    Stream s = resolve_stream(stream, nullptr);
    if (!s) return note(ErrorDevice);
    return note(ace_graph_launch(as_stream(s), exec));
}

Error graph_upload(GraphExec exec, Stream stream) {
    if (!exec) return note(ErrorInvalid);
    Stream s = resolve_stream(stream, nullptr);
    if (!s) return note(ErrorDevice);
    return note(ace_graph_upload(as_stream(s), exec));
}

Error graph_destroy(Graph graph) {
    if (!graph) return Ok;
    ace_graph_destroy(as_graph(graph));
    return Ok;
}

Error graph_exec_destroy(GraphExec exec) {
    if (!exec) return Ok;
    ace_graph_exec_destroy(exec);
    return Ok;
}

}  // namespace strata::rt
