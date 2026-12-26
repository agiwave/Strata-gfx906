// src/core/device.cpp - 运行时设备查询与设备端分配区（基于 strata::rt / ACE）。
#include "strata/core/device.hpp"

#include "strata/platform/runtime.hpp"

#include <cstdio>
#include <cstring>

namespace strata::core {

namespace {

void check(rt::Error e, const char* what) {
    if (e != rt::Ok) {
        throw DeviceError(std::string(what) + ": " + rt::error_string(e), (int)e);
    }
}

bool arch_in_list(const std::string& arch, const char* list) {
    if (!list || !*list) return true;
    const std::string s(list);
    size_t a = 0;
    while (a <= s.size()) {
        size_t b = s.find(',', a);
        if (b == std::string::npos) b = s.size();
        if (!arch.empty() && s.compare(a, b - a, arch) == 0 && b - a == arch.size()) return true;
        a = b + 1;
    }
    return false;
}

}  // namespace

const char* compiled_gpu_archs() {
#if defined(STRATA_ACE_TARGET_ARCH)
    return STRATA_ACE_TARGET_ARCH;
#else
    return "";
#endif
}

int device_count() { return rt::device_count(); }

static int g_primary_device = 0;

void set_primary_device(int ordinal) { g_primary_device = ordinal; }
int primary_device() { return g_primary_device; }

bool device_summary(int ordinal, std::string& name, std::string& detail) {
    if (ordinal < 0 || ordinal >= device_count()) return false;
    rt::DeviceProps p;
    if (rt::get_device_properties(&p, ordinal) != rt::Ok) return false;
    char buf[160];
    std::snprintf(buf, sizeof(buf), "arch %s, %.1f GiB, wave%d",
                  p.arch[0] ? p.arch : "unknown",
                  (double)p.total_memory / (1024.0 * 1024 * 1024), p.warp_size);
    name = p.name;
    detail = buf;
    return true;
}

std::string gpu_arch_problem(int ordinal) {
    const char* list = compiled_gpu_archs();
    if (!list || !*list) return "";
    if (ordinal < 0 || ordinal >= device_count()) return "";
    rt::DeviceProps p;
    if (rt::get_device_properties(&p, ordinal) != rt::Ok) return "";
    const std::string arch(p.arch);
    if (arch.empty() || arch_in_list(arch, list)) return "";
    return "GPU " + std::to_string(ordinal) + " (" + p.name + ", " + arch +
           ") is not an architecture this Strata engine was compiled for (" + list + ")";
}

std::string device_code_error() { return ""; }

DeviceInfo device_info(int ordinal) {
    int count = device_count();
    if (count == 0) {
        throw DeviceError("no ACE device is present (check ACE_BACKEND_DIR / driver)", -1);
    }
    if (ordinal < 0 || ordinal >= count) {
        throw DeviceError("device ordinal " + std::to_string(ordinal) + " is out of range (have " +
                              std::to_string(count) + ")",
                          -1);
    }
    DeviceInfo d;
    d.ordinal = ordinal;
    check(rt::set_device(ordinal), "set_device");

    rt::DeviceProps p;
    check(rt::get_device_properties(&p, ordinal), "get_device_properties");
    d.name = p.name;
    d.cc_major = p.major;
    d.cc_minor = p.minor;
    d.multi_processor_count = p.multi_processor_count;
    d.arch = p.arch;

    size_t free_b = 0, total_b = 0;
    check(rt::memory_info(&free_b, &total_b, ordinal), "memory_info");
    d.free_bytes = free_b;
    d.total_bytes = total_b;
    d.driver_version = rt::driver_version();
    d.runtime_version = rt::runtime_version();

    if (const std::string why = gpu_arch_problem(ordinal); !why.empty()) {
        throw DeviceError(why, -1);
    }
    return d;
}

DeviceArena::DeviceArena(uint64_t bytes, int ordinal, bool poison)
    : capacity_(bytes), ordinal_(ordinal), poison_(poison) {
    if (bytes == 0) throw DeviceError("DeviceArena of 0 bytes", -1);
    check(rt::set_device(ordinal), "set_device");
    check(rt::malloc(&base_, (size_t)bytes, ordinal), "malloc");
    if (poison_) {
        // 0xFFFFFFFF 是浮点 NaN；同步填充后即可视为已初始化。
        check(rt::memset(base_, 0xFF, (size_t)bytes), "memset poison");
    }
}

DeviceArena::~DeviceArena() {
    if (base_) (void)rt::free(base_);
}

void* DeviceArena::alloc(uint64_t bytes, uint64_t align) {
    if (bytes == 0) return nullptr;
    if (align == 0 || (align & (align - 1)) != 0) {
        throw DeviceError("DeviceArena::alloc alignment must be a power of two", -1);
    }
    const uint64_t start = (used_ + align - 1) & ~(align - 1);
    if (start + bytes > capacity_) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "DeviceArena out of memory: asked for %llu B at offset %llu (align %llu) in a %llu B "
                      "region",
                      (unsigned long long)bytes, (unsigned long long)start, (unsigned long long)align,
                      (unsigned long long)capacity_);
        throw DeviceError(msg, -1);
    }
    used_ = start + bytes;
    return (char*)base_ + start;
}

}  // namespace strata::core
