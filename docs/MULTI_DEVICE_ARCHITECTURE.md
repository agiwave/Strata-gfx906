---
title: 设备拓扑与多设备计算
status: current
updated: 2026-12-27
---

# 多设备架构（设备拓扑、放置计划与进程内冷热执行）

## 目标

多设备不再通过模型代码中的环境变量或角色字符串（`hot/cold/ple`、`STRATA_CUDA_HELPER_PLE`）分别决定，
而是统一抽象为：

1. **设备拓扑**（热加速器 → 同进程 peer 冷加速器 → 宿主 CPU → RAM/文件回退层）；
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

PLE 与层/专家/KV 使用相同的容量记账和 `holds_ple` 能力约束，不存在“PLE 专属设备分支”；
`PlePlacementPolicy` 表达通用资源策略（`LatencyFirst` / `CapacityFirst` / `HostOnExpertSpill`）。

## 当前实现

- **ACE 运行时多设备暴露**：默认暴露 ACE 原生后端设备（HIP/CUDA/OpenCL/Metal 等）与 CPU，
  Vulkan 等重复/软件设备默认隐藏；可用 `STRATA_ACE_BACKENDS=cpu,cuda,hip,...` 显式选择，
  `STRATA_ACE_ARCH` 作为可选过滤。设备按能力估算排序（加速器优先，CPU 在后）。
  当前本机暴露三台设备：`[0]` AMD MI50(gfx906/HIP)、`[1]` NVIDIA RTX A3000(CUDA)、`[2]` CPU。
- **运行时能力与拓扑 API**：`rt::get_device_capability()`、`rt::device_capabilities()`、
  `rt::select_device_by_capability()`；`platform::discover_local_device_topology()` 将运行时能力映射为
  `DeviceCapabilities` 供通用放置求解器使用。
- **同一进程内冷热执行**：
  - 主设备（`STRATA_PRIMARY_DEVICE`，运行时默认设备，线程 TLS 回退继承）承载 dense 权重、KV 与热专家缓存；
  - 冷设备由 MoE 模块内部的 `PeerExpertTier` 进行冷专家放置与通过 ACE MoE 内核直接执行；
  - PLE 表由 `per_layer_embedding` 模块的 `PleTable::upload_to_device` 上传到指定设备，
    通过 ACE `ple_gather_iq4nl_raw` / `ple_iq4nl_dequant` 内核在设备上执行 gather/dequant；
  - 跨后端（如主设备 CUDA、冷/PLE 设备 HIP）时自动关闭 P2P direct/autonomous 绑定，改走宿主暂存路径，
    无需 helper 子进程、共享内存协议或后端专属 native 内核。
- **CPU 设备**：ACE CPU 后端已接入模块内核（内核源按 C++ 编译生成 CPU entry，共享设备库头展开，
  ACE 头提供 CPU helper 原语环境），可承载 CPU 专家池/回退计算；`test_module_kernels` 已覆盖 CPU 设备。
- **与 Qwen4 配置的衔接**：
  - `--device-order cuda:0,hip:0,cpu` / `--device-order hip:0,cuda:0,cpu` / `--device-order hip:0,cpu`：
    按用户列表优先级映射到运行时实际设备，第一个作为主设备，后续加速器作为同进程 peer 冷设备，
    CPU 必须位于最后；
  - `--device-budget cuda:0=10G,hip:0=30G,cpu=8G`（或对应字节数）：为每个设备设置容量上限，驱动模块/
    专家/PLE 的自动分配；
  - PLE 自动放置由 `solve_device_plan()` / `plan_qwen4_ple` 按冷设备容量与预算决定归属；
  - `--device-policy` 的冷加速器选项需要配合 `--device-order` 选择实际设备；
    `cpu` / `ram` 冷回退策略仍可直接使用。
- **`TensorShard`**：已完成放置计划与 collective 能力校验，运行时跨设备 collective 执行路径尚未接入。

## 设备提供者模型

每个 `DeviceKind` 提供者实现统一服务接口（PLE 行读取/解码、专家计算、层/KV 分配与拷贝、同步/流）：

- `Accelerator`：本机 ACE 设备（可承载 dense/KV/热专家/PLE 设备表）；
- `PeerAccelerator`：同进程 peer 冷设备（跨后端可用，承载冷专家/PLE 设备表）；
- `HostCpu`：宿主 CPU provider（PLE 文件/mmap 读取、CPU MoE pool、ACE CPU 内核）；
- `HostRam` / 文件层：溢出回退 provider，不承担计算。

典型模式示例：

- 热专家 A3000 + 冷专家 MI50 + PLE 在 MI50：拓扑按优先级列出 A3000、MI50(`PeerAccelerator`)、
  HostCpu；`ExpertHotCold` 求解器先按预算填热/冷专家，再按策略决定 PLE owner。
- 多层切分/混合：`LayerSplit`/`Hybrid` 自动给出连续层 owner 区间，按 `layer_owner` 启动各设备计算。

## 验证

- `test_modules` 覆盖单设备、能力导向 PLE 归属、冷专家+PLE 预算、层切分、张量分片（含无 collective
  拒绝）、混合模式等放置用例。
- `test_module_kernels` 在真实设备（含 CPU）上验证模块 compute op。
- 实际三设备组合已验证：`--device-order cuda:0,hip:0,cpu` 下 A3000 承载热专家、MI50 承载冷专家与 PLE 表
  并执行 PLE gather/dequant，prefill/verify/decode 完成且无 CPU 专家溢出；`hip:0,cpu` 单 GPU 基线保持通过。
