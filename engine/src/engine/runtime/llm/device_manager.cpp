// device_manager.cpp - 设备管理实现
#include "device_manager.hpp"
#include "strata/platform/runtime.hpp"
#include <cstdlib>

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
            DeviceInfo info{};
            info.id = i;
            
            strata::rt::DeviceProps props{};
            if (strata::rt::get_device_properties(&props, i) == strata::rt::Ok) {
                info.name = props.name;
                info.total_memory = props.total_memory;
                info.free_memory = 0;  // Not available in DeviceProps
                info.compute_units = props.multi_processor_count;
                info.clock_rate_khz = props.clock_rate_khz;
                info.pci_domain = props.pci_domain;
                info.pci_bus = props.pci_bus;
                info.pci_device = props.pci_device;
            } else {
                info.name = "Unknown Device";
                info.total_memory = 0;
                info.free_memory = 0;
                info.compute_units = 0;
                info.clock_rate_khz = 0;
                info.pci_domain = -1;
                info.pci_bus = -1;
                info.pci_device = -1;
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

namespace strata::runtime::llm {

void print_device_capability_snapshot() {
    int n_dev = 0;
    if (strata::rt::get_device_count(&n_dev) == strata::rt::Ok) {
        std::fprintf(stderr, "strata generate: ACE devices (%d visible):\n", n_dev);
        for (int d = 0; d < n_dev; ++d) {
            strata::rt::DeviceCapability cap{};
            if (strata::rt::get_device_capability(&cap, d) == strata::rt::Ok) {
                std::fprintf(stderr, "  [%d] %s (%s %s, type=%d) mem=%.2f GiB cu=%d warp=%d clk=%d kHz compute=%.2f bandwidth=%.2f\n",
                             d, cap.name, cap.vendor, cap.arch, cap.ace_type,
                             (double) cap.total_memory / (1024.0 * 1024.0 * 1024.0),
                             cap.compute_units, cap.warp_size, cap.clock_rate_khz,
                             cap.compute_score, cap.bandwidth_score);
            }
        }
    } else (void) strata::rt::last_error();
}

} // namespace strata::runtime::llm
