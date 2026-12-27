// src/engine/runtime/device_topology.cpp - 从 ACE 运行时能力快照构造通用设备拓扑。
#include "strata/platform/device_topology.hpp"
#include "strata/platform/runtime.hpp"

namespace strata::platform {

std::vector<DeviceCapabilities> discover_local_device_topology() {
    std::vector<DeviceCapabilities> topo;
    if (strata::rt::init() != strata::rt::Ok) return topo;
    const int n = strata::rt::device_count();
    for (int i = 0; i < n; ++i) {
        strata::rt::DeviceCapability cap{};
        if (strata::rt::get_device_capability(&cap, i) != strata::rt::Ok) continue;
        DeviceCapabilities d;
        d.name = cap.name[0] ? cap.name : ("device" + std::to_string(cap.ordinal));
        d.runtime_ordinal = cap.ordinal;
        d.kind = cap.is_cpu ? DeviceKind::HostCpu : DeviceKind::Accelerator;
        d.compute = true;
        d.holds_layers = !cap.is_cpu;
        d.holds_experts = true;
        // 当前 PLE row provider 由宿主 CPU（PleTable）与 peer helper（PeerAccelerator）提供；
        // 本机加速器 PLE provider 尚未实现，因此按能力声明为 false，后续 provider 注册后可打开。
        d.holds_ple = cap.is_cpu;
        d.holds_kv = !cap.is_cpu;
        d.supports_collective = false;  // ACE 跨设备 collective 执行尚未接入
        d.total_bytes = cap.total_memory;
        d.compute_units = cap.compute_units;
        d.warp_size = cap.warp_size;
        d.clock_rate_khz = cap.clock_rate_khz;
        d.memory_bus_width = cap.memory_bus_width;
        d.compute_score = cap.compute_score;
        d.bandwidth_score = cap.bandwidth_score;
        d.bandwidth_bytes_per_sec = cap.bandwidth_score;
        topo.push_back(d);
    }
    return order_devices_by_capability(std::move(topo));
}

}  // namespace strata::platform
