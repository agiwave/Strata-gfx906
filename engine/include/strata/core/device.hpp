// include/strata/core/device.hpp - 运行时设备信息与设备端分配区（基于 ACE）。
//
// `DeviceArena` 对每个规划区只做一次设备分配，其下以 bump 方式切分子区间且不做释放：
// 启动时内存规划已固定，运行时不需要通用的可回收分配器。
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::core {

struct DeviceInfo {
    int ordinal = -1;
    std::string name;
    int cc_major = 0, cc_minor = 0;
    uint64_t total_bytes = 0;
    uint64_t free_bytes = 0;
    int driver_version = 0, runtime_version = 0;
    int multi_processor_count = 0;
    std::string arch;  // 规范架构标识（如 "gfx906" / "sm_89" / "cpu"）
};

// 设备架构是否与本二进制编译目标一致；不一致时返回原因，否则返回空串。
std::string gpu_arch_problem(int ordinal);

// 本二进制编译目标架构列表（如 "gfx906"）；未指定时为空。
const char* compiled_gpu_archs();

int device_count();
bool device_summary(int ordinal, std::string& name, std::string& detail);

// STRATA_PRIMARY_DEVICE：引擎会话默认使用的设备序号（0 为默认设备）。
void set_primary_device(int ordinal);
int primary_device();

DeviceInfo device_info(int ordinal = 0);
std::string device_code_error();

class DeviceError : public std::runtime_error {
public:
    DeviceError(const std::string& what, int code) : std::runtime_error(what), code_(code) {}
    int code() const { return code_; }

private:
    int code_;
};

// 一次设备分配 + bump 子分配；`poison` 用 NaN 模式填充新内存以便尽早暴露未初始化读取。
class DeviceArena {
public:
    explicit DeviceArena(uint64_t bytes, int ordinal = 0, bool poison = false);
    ~DeviceArena();
    DeviceArena(const DeviceArena&) = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;

    // `align` must be a power of two; 256 keeps every sub-allocation at a sector boundary.
    void* alloc(uint64_t bytes, uint64_t align = 256);

    uint64_t capacity() const { return capacity_; }
    uint64_t used() const { return used_; }
    uint64_t peak() const { return used_; }        // no frees, so used IS the peak
    int ordinal() const { return ordinal_; }
    void* base() const { return base_; }

private:
    void* base_ = nullptr;
    uint64_t capacity_ = 0, used_ = 0;
    int ordinal_ = 0;
    bool poison_ = false;
};

}  // namespace strata::core
