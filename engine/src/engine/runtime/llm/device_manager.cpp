// device_manager.cpp - 设备管理实现
#include "device_manager.hpp"
#include "strata/platform/runtime.hpp"

namespace strata::runtime::llm {

class AceDeviceManager : public DeviceManager {
public:
    std::vector<DeviceInfo> list_devices() override {
        std::vector<DeviceInfo> devices;
        int n_dev = 0;
        if (strata::rt::get_device_count(&n_dev) != strata::rt::Ok) {
            return devices;
        }
        
        for (int i = 0; i < n_dev; ++i) {
            DeviceInfo info;
            info.id = i;
            
            strata::rt::DeviceProps props{};
            if (strata::rt::get_device_properties(&props, i) == strata::rt::Ok) {
                info.name = props.name.empty() ? "ACE Device" : props.name;
                info.total_memory = props.total_memory;
                info.free_memory = props.free_memory;
            } else {
                info.name = "Unknown Device";
                info.total_memory = 0;
                info.free_memory = 0;
            }
            
            devices.push_back(info);
        }
        
        return devices;
    }
    
    int select_primary_device() override {
        // 检查环境变量
        const char* env = std::getenv("STRATA_PRIMARY_DEVICE");
        if (env != nullptr && env[0] != '\0') {
            int id = std::atoi(env);
            int n_dev = 0;
            if (strata::rt::get_device_count(&n_dev) == strata::rt::Ok && id >= 0 && id < n_dev) {
                return id;
            }
        }
        
        // 默认使用设备 0
        return 0;
    }
    
    bool check_device_capability(int device_id) override {
        strata::rt::DeviceProps props{};
        return strata::rt::get_device_properties(&props, device_id) == strata::rt::Ok;
    }
};

DeviceManager* create_device_manager() {
    return new AceDeviceManager();
}

} // namespace strata::runtime::llm
