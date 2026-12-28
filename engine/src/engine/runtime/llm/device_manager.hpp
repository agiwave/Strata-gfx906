// device_manager.hpp - 设备管理抽象
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::runtime::llm {

struct DeviceInfo {
    int id;
    std::string name;
    uint64_t total_memory;
    uint64_t free_memory;
    uint32_t compute_units;
    uint32_t clock_rate_khz;
    int pci_domain;
    int pci_bus;
    int pci_device;
};

class DeviceManager {
public:
    virtual ~DeviceManager() = default;
    
    // 列出所有可用设备
    virtual std::vector<DeviceInfo> list_devices() = 0;
    
    // 选择主设备（根据 STRATA_PRIMARY_DEVICE 环境变量）
    virtual int select_primary_device() = 0;
    
    // 检查设备能力
    virtual bool check_device_capability(int device_id) = 0;
};

// 工厂函数：创建 ACE 设备管理器
DeviceManager* create_device_manager();

} // namespace strata::runtime::llm

namespace strata::runtime::llm {

// 打印设备能力快照到 stderr（诊断输出）
void print_device_capability_snapshot();

} // namespace strata::runtime::llm
