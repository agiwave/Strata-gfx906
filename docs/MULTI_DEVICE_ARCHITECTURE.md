# 多设备架构（通用设备拓扑与放置）

## 目标

多设备不再通过模型代码中的环境变量或角色字符串（`hot/cold/ple`、`STRATA_CUDA_HELPER_PLE`）分别决定，
而是统一抽象为：

1. **设备拓扑**（hot 加速器 → 冷加速器/peer → 宿主 CPU → RAM/文件回退层）；
2. **设备能力**（是否可承载层权重、专家、PLE、KV，是否支持 collective，容量与带宽）；
3. **资源放置计划**（dense 层、专家、PLE 表、KV 作为同类资源统一求解）；
4. **设备提供者**（按 owner 设备选择对应执行/读取路径）。

公共入口位于 `engine/include/strata/platform/device_plan.hpp`（纯宿主、无全局状态）：
`DeviceCapabilities`、`DevicePlanRequest`、`DevicePlan`、`solve_device_plan()`。

支持的放置模式：

- `Single`：单设备；
- `LayerSplit`：按层连续区间分阶段放置（层权重、KV 与专家随层 owner 放置）；
- `TensorShard`：按张量轴分片，要求设备声明 `supports_collective`；
- `ExpertHotCold`：dense 层/KV 在热设备，专家按 ranked 热→冷放置，可溢出到 peer/CPU/RAM；
- `Hybrid`：层切分与专家冷热混合；
- `Auto`：按资源尺寸与拓扑自动选择上述模式。

PLE 与层/专家/ KV 使用相同的容量记账和 `holds_ple` 能力约束，不存在“PLE 专属设备分支”；
`PlePlacementPolicy` 表达的是通用资源策略：

- `LatencyFirst`：PLE 与 dense 层一起先放；
- `CapacityFirst`：先放专家，再用剩余容量放 PLE；
- `HostOnExpertSpill`：专家已溢出到非加速器时，优先把 PLE 放到宿主 CPU，避免挤占加速器专家容量。

## 现状与已接入部分

- 当前本机运行时，模型 dense 权重、KV 与计算在 ACE gfx906 GPU 上，PLE 行表由宿主 CPU
  的 `PleTable` 直接读盘/mmap 并 gather 后 H2D 上传；这确实是两设备，但此前是模型代码中的特殊路径。
- Qwen4 的 PLE 自动放置已改由 `solve_device_plan()` 求解：拓扑由 `PeerAccelerator`（冷 GPU helper）
  与 `HostCpu`（PLE/CPU 专家池）组成，`PLE` 作为资源按 `holds_ple`、预算和 `HostOnExpertSpill` 策略
  决定落到 peer 还是 CPU；日志输出完整 `DevicePlan::describe()`。
- 既有多卡层切分、peer 冷专家、CPU 专家池执行路径继续工作；后续统一读取 `DevicePlan` 的 owner 表。
- `TensorShard` 目前完成放置计划与 collective 能力校验，运行时跨设备 collective 执行路径尚未接入
  （本机 ACE runtime 当前只暴露 1 个 gfx906 设备，无法实测）。

## 设备提供者模型（后续收敛方向）

每个 `DeviceKind` 提供者实现统一服务接口（PLE 行读取/解码、专家计算、层/KV 分配与拷贝、同步/流）：

- `Accelerator`：本机 ACE 设备（未来 PLE 表驻留 GPU 时的 GPU provider）；
- `PeerAccelerator`：peer helper 进程（冷专家/PLE provider，共享内存或 RPC）；
- `HostCpu`：宿主 CPU provider（`PleTable` 文件/mmap 读取、CPU MoE pool）；
- `HostRam`/文件层：溢出回退 provider，不承担计算。

典型模式示例：

- 热专家 A3000 + 冷专家 MI50 + PLE 在 MI50/CPU：拓扑按优先级列出 A3000(`holds_ple=false`)、
  MI50(`PeerAccelerator`, `holds_ple=true`)、HostCpu(`holds_ple=true`)；`ExpertHotCold` 求解器
  先按预算填热/冷专家，再按策略决定 PLE owner。
- 多层切分/混合：`LayerSplit`/`Hybrid` 自动给出连续层 owner 区间，阶段执行器按 `layer_owner`
  启动各设备计算；张量分片在 collective 运行时接入后使用 `shard_devices/shard_ranges`。

## 验证

`test_modules` 覆盖单设备、能力导向 PLE 归属、冷专家+PLE 预算、层切分、张量分片（含无 collective
拒绝）、混合模式等放置用例。
