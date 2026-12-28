#include "strata/platform/runtime.hpp"
#include <iostream>

namespace strata::engine {

// ACE 运行时集成
// 封装现有的 strata::rt API，提供新架构需要的接口

class AceRuntime {
public:
    static bool initialize(int device_id) {
        // 初始化 ACE 设备
        if (strata::rt::set_device(device_id) != strata::rt::Ok) {
            std::cerr << "Failed to set device " << device_id << std::endl;
            return false;
        }
        
        int n_devices = 0;
        if (strata::rt::get_device_count(&n_devices) != strata::rt::Ok) {
            std::cerr << "Failed to get device count" << std::endl;
            return false;
        }
        
        std::cout << "ACE runtime initialized: " << n_devices << " device(s)" << std::endl;
        return true;
    }
    
    static bool allocate_memory(void** ptr, size_t size) {
        return strata::rt::alloc(ptr, size) == strata::rt::Ok;
    }
    
    static void free_memory(void* ptr) {
        strata::rt::free(ptr);
    }
    
    static bool copy_to_device(void* dst, const void* src, size_t size) {
        return strata::rt::memcpy(dst, src, size, strata::rt::MemcpyHostToDevice) == strata::rt::Ok;
    }
    
    static bool copy_from_device(void* dst, const void* src, size_t size) {
        return strata::rt::memcpy(dst, src, size, strata::rt::MemcpyDeviceToHost) == strata::rt::Ok;
    }
};

} // namespace strata::engine
