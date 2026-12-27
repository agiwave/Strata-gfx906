---
title: 计算模块契约与目录边界
status: current
updated: 2026-12-27
---

# Strata 计算模块架构

本文档记录当前计算模块化架构的契约、目录边界与验证方式。

## 核心原则

- **模块 = 计算架构单元**：模型、计算块、计算内核架构、模型计算子模块是模块；层编排属于模型模块内部实现，不是独立模块。
- **开发期平级**：所有计算模块位于 `engine/src/modules/<module-id>/` 平级目录，无嵌套目录。
- **运行期嵌套**：模块在 schema 中声明子模块槽位（按 module id），`create` 创建嵌套实例树，`compute` 驱动子模块。
- **公共头唯一**：计算模块只对外使用 `engine/include/strata/module/module.hpp`，不提供模块专属公共头。
- **唯一入口与自动发现**：每个模块通过 `STRATA_MODULE_ENTRY(id, interface)` 定义统一入口；构建期扫描
  `src/modules/*/` 自动生成模块 id → 入口索引，`module::get("id")` 获取接口。
- **非计算基础设施**：`runtime`、`memory`、`scheduler`、`policy`、`artifact`、`ace_backend`、`framework`、
  `program` 不是模块，不注册 module id、不进入 `src/modules/`，通过 `HostServices` 注入给计算模块。

## 统一接口

`strata::module::ModuleInterface` 只有四个职责：

1. `describe()`：返回静态 `ModuleSchema`（ops/端口/子模块槽位/状态/策略字段/并行能力）。
2. `create(CreateArgs)`：创建实例及子实例树，绑定资源；`CreateArgs` 含 `HostServices`、配置、artifact、策略、
   `DevicePlacement`、`ShardSpec`。
3. `destroy(Instance)`：递归释放。
4. `compute(Instance, ComputeCall)`：按 `OpId` 执行或驱动子模块。

## 当前模块清单

| 模块 id | Category | 说明 |
| --- | --- | --- |
| `qwen4` | Model | 根模型模块；`run_cli` 桥接主流程，层编排/会话/验证/prefill 规则为模块私有实现 |
| `hyper_connection` | Block | Hyper-Connections 多流残差 |
| `gated_deltanet` | Block | Gated DeltaNet（GDN） |
| `sparse_attention` | Block | Sparse Attention（QSA 实现） |
| `mixture_of_experts` | Block | Mixture-of-Experts（含跨设备冷专家 `PeerExpertTier` 策略） |
| `shared_expert` | Block | Shared Expert |
| `per_layer_embedding` | Block | Per-Layer Embedding（PLE）；自有 ACE 内核、n-gram 哈希/PLE 表（`PleTable`）、SSD/设备表读取与 PLE RAM 驻留策略 |
| `feed_forward` | Block | Dense FFN |
| `gemm` | Kernel | native 量化权重 MMVQ / prefill GEMM / 量化权重反量化 |
| `quantization` | Kernel | 激活与权重量化 |
| `elementwise` | Kernel | 逐元素、搬运、RoPE、广播、doorbell/scatter 等通用原语 |
| `sampler` | Compute | 采样与投机验证合并（贪心/温度/分布） |
| `speculative_decoding` | Compute | verify 快速路径/拒绝采样、draft 采样、proposal 门控 |

## 模块目录与私有内核

每个模块的私有实现随模块放置，构建期自动发现：

```
engine/src/modules/<id>/
  module.cpp                  # STRATA_MODULE_ENTRY 与 compute op
  block.hpp/.cpp 等            # 模块私有宿主逻辑（按需）
  include/strata/...          # 模块私有头（通过模块私有 include 根暴露虚拟路径）
  kernels/
    ace_kernels*.c            # ACE_KERNEL 共享计算内核（按 C++ 编译以生成 CPU entry）
    ace_kernel_table.cpp      # 本模块 AceKernelDesc 表、参数数组、过滤器与键表
    ops/ace_ops_*.cpp         # 宿主侧内核启动包装
    strata/kernels/...        # 模块私有内核接口头
    strata/prefill/...        # 模块私有 prefill 辅助头
```

- **唯一 ACE 内核**：同一内核只有一份 `ACE_KERNEL(...)` 实现，不增加按后端分叉的 native 内核；
  禁止 `.cu/.cuh`、CUDA/HIP/CPU 原生内核与 ggml。
- **设备库**：跨模块共享的设备基础函数位于 `engine/src/engine/ace_backend/device_lib/*.inl`。
  GPU 侧源码字符串由 CMake 根据同一份 `.inl` 预处理生成并注册；CPU 侧通过
  `engine/src/engine/ace_backend/strata_ace_device_lib.hpp` 在各内核 TU 展开。
- **描述符去全局注册**：`ace_backend/ace_launch.cpp` 只保留通用启动运行时；每个拥有内核的模块在
  `kernels/ace_kernel_table.cpp` 维护自己的 `AceKernelDesc` 表并导出查询入口，首次查询时惰性注册到 ACE 网关。
  构建期只生成模块 id → 查询入口的短表，不保存内核名/描述符全局映射。
- **跨模块共享基础头**：位运算、架构、RoPE、`kernel_refs.hpp` 与通用启动封装保留在
  `src/engine/ace_backend/kernels/`，不向公共 `include/strata/kernels` 暴露；公共 `include/strata/kernels`、
  `include/strata/ace`、`include/strata/prefill`、`include/strata/spec` 已移除。
- **qwen4 与共享类型**：qwen4 层编排、会话、验证、DFlash2/MTP、规则与调优头均收敛到 `src/modules/qwen4/`
  （含 `prefill/`、`rules/`、`include/`）；计算块模块与 qwen4 共用的纯数据结构位于
  `include/strata/core/block_types.hpp`（实现 `src/engine/scheduler/block_types.cpp`），共享 KV 池接口归 qwen4 模块
  `shared_kv_pool.hpp/.cpp`。
- **PLE 归属**：`ngram.cpp`、`ple_reader.cpp`、`ple_reader.hpp`、`ple_residency.hpp` 均在 `per_layer_embedding/`；
  通用专家 arena/RAM 策略在 `include/strata/core/arena_ram_policy.hpp`，通用 GGUF/量化读取在
  `src/engine/artifact/`。

## 基础设施分层

`engine/src/` 采用「计算模块 + 基础设施域」结构：

- `src/modules/<id>/`：唯一可注册 module id 的计算模块及其内核、描述符表、启动封装与私有头。
- `src/framework/module.cpp`：模块契约的构建期发现与运行期 `get`/`invoke` 框架。
- `src/engine/runtime/`：ACE 运行时封装（设备、流、图、VMM、pinned、设备拓扑、通信规划）。
- `src/engine/memory/`：权重表、专家缓存/专家源、远端多卡专家缓存、CPU MoE pool（helper 子进程模式已移除，冷专家由 MoE 模块进程内 peer 策略承载）。
- `src/engine/scheduler/`：计算计划、算子绑定、图/模型拓扑、布局/专家布局、CPU 池宿主适配、会话持久化。
- `src/engine/artifact/`：GGUF/Strata 权重读取、native dense/head、q4lite、host quant codecs、量化上游说明。
- `src/engine/policy/`：架构/后端默认策略。
- `src/engine/ace_backend/`：ACE 通用启动运行时、描述符基础设施、共享设备库与跨模块共享启动封装。
- `src/program/main.cpp`：CLI 入口。

旧顶层目录 `core/host/compute/model/graph/platform/backends/comm/ngram/quant/q4lite/artifact/module` 已移除；
测试对目录边界做了固化检查。公共 C++ 头保留在 `include/strata/<domain>/` 下，供宿主与模块通过框架契约使用。

## 热路径与模块 op 参数

- `module::invoke` 使用线程本地直接映射缓存把 `(module id, op name)` 解析结果缓存为模块接口与 op 编号，
  缓存按键内容校验，支持内容变更后的失效，并区分“模块不存在”和“模块存在但 op 不存在”。
- `strata_objs` 以 `-fvisibility=hidden` 编译，默认不导出模块内部符号，仅统一模块入口与框架必要接口参与链接。
- 无状态内核模块的 `compute` 通过 `ComputeCall::args` 接收统一 POD `KernelOpArgs`，使用 `TensorPort` 传递设备缓冲区、
  `kind` 选择子类型。模块只声明当前 ACE 后端确实有 `ACE_KERNEL` 实现的 op，不桥接空描述符遗留封装。
- `speculative_decoding` 的 `draft`/`verify` 支持贪心快速路径与耦合采样/拒绝采样，proposal gated measure 复用 ACE
  验证合并内核，非贪心 draft 走 ACE coupled draft 采样链路。

## 多设备接口

- `DevicePlacement`：设备列表、主设备索引、分片 rank/count、通信域 handle。
- `ShardSpec`：切分轴与分片范围。
- `module::make_placement` / `module::make_shard`：纯宿主放置/分片规划辅助。
- `ModuleSchema.parallelism`：模块声明支持的并行/切分能力。
- 模型模块 `create` 校验 `DevicePlacement`/`ShardSpec` 合法范围（设备索引、分片 rank、轴与区间），
  非法参数返回 `kInvalidArgument` 且不创建实例；`test_modules` 覆盖失败回滚与多实例隔离。
- 设备拓扑、放置求解、跨设备冷热专家/PLE 执行见 [MULTI_DEVICE_ARCHITECTURE.md](MULTI_DEVICE_ARCHITECTURE.md)。

## 验证

- `test_modules`：自动发现、schema 完整性、平级目录/统一入口边界、基础设施不混入模块、
  placement/shard 实例创建销毁与多设备放置用例。
- `test_module_kernels`：在可用设备（含 CPU）上验证模块 compute op 与跨设备放置实例。
- `test_compute_plan`：纯宿主调度规划（模型拓扑、阶段掩码、单请求/多路/多设备规划）回归。
- `qwen4_blocks` golden、Qwen4 精度工具与多轮 smoke 验证；Qwen4 基线问答 `bash /tmp/bisect_math.sh ""`
  期望 `SKIP=[] -> '2 + 2 = **4**.' R ''`。
- 多设备实际路径验证：`--device-order cuda:0,hip:0,cpu` 下热专家/PLE/冷专家按计划设备执行并完成 prefill/decode。
