#pragma once
/**
 * 设备管理抽象
 * 
 * 从 Qwen4 模块提取的设备管理逻辑
 */

#include <vector>
#include <string>

namespace strata::runtime::llm {

struct DeviceInfo {
    int id;
    std::string name;
    uint64_t total_memory;
    uint64_t free_memory;
};

class DeviceManager {
public:
    virtual ~DeviceManager() = default;
    
    // 获取可用设备列表
    virtual std::vector<DeviceInfo> list_devices() = 0;
    
    // 选择主设备
    virtual int select_primary_device() = 0;
    
    // 检查设备能力
    virtual bool check_device_capability(int device_id) = 0;
};

} // namespace strata::runtime::llm
