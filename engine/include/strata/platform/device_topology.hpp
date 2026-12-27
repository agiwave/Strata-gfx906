// include/strata/platform/device_topology.hpp - 由 ACE 运行时能力快照发现本机多设备拓扑。
#pragma once

#include "strata/platform/device_plan.hpp"

#include <vector>

namespace strata::platform {

/// 发现当前 ACE 运行时暴露的本机设备（按性能/容量排序），映射为通用 DeviceCapabilities：
/// - CPU 设备 -> HostCpu（可承载 PLE 表、CPU 专家池，不承载 dense 层/KV）；
/// - 加速器 -> Accelerator（可承载层/专家/KV；PLE 由 provider 能力决定，当前仅 CPU/peer 提供）。
std::vector<DeviceCapabilities> discover_local_device_topology();

}  // namespace strata::platform
