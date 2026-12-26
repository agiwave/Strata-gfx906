# Strata 计算模块架构

本文档记录当前模块化核心架构的契约、目录边界与迁移状态。完整目标与阶段计划见 `/tmp/plan.md`。

## 核心原则

- **模块 = 计算架构单元**：模型、计算块、计算内核架构、模型计算子模块是模块；层编排属于模型模块内部实现，不是独立模块。
- **开发期平级**：所有计算模块位于 `engine/src/modules/<module-id>/` 平级目录，无嵌套目录。
- **运行期嵌套**：模块在 schema 中声明子模块槽位（按 module id），`create` 创建嵌套实例树，`compute` 驱动子模块。
- **公共头唯一**：计算模块只使用 `engine/include/strata/module/module.hpp`，不提供模块专属公共头。
- **唯一入口与自动发现**：每个模块通过 `STRATA_MODULE_ENTRY(id, interface)` 定义一个统一入口函数；构建期扫描 `src/modules/*/` 自动生成模块 id → 入口索引，`module::get("id")` 获取接口。
- **非计算基础设施**：`runtime`、`memory`、`scheduler`、`policy`、`artifact`、`ace_backend`、`serve`、`diagnostics` 不是模块，不注册 module id、不进入 `src/modules/`，通过 `HostServices` 注入给计算模块。

## 统一接口

`strata::module::ModuleInterface` 只有四个职责：

1. `describe()`：返回静态 `ModuleSchema`（ops/端口/子模块槽位/状态/策略字段/并行能力）。
2. `create(CreateArgs)`：创建实例及子实例树，绑定资源；`CreateArgs` 含 `HostServices`、配置、artifact、策略、`DevicePlacement`、`ShardSpec`。
3. `destroy(Instance)`：递归释放。
4. `compute(Instance, ComputeCall)`：按 `OpId` 执行或驱动子模块。

## 当前模块清单

| 模块 id | Category | 说明 |
| --- | --- | --- |
| `qwen4` | Model | 根模型模块；当前通过 `run_cli` 桥接 legacy 引擎主流程 |
| `hyper_connection` | Block | Hyper-Connections 多流残差 |
| `gated_deltanet` | Block | Gated DeltaNet（GDN） |
| `sparse_attention` | Block | Sparse Attention（当前 QSA 实现） |
| `mixture_of_experts` | Block | Mixture-of-Experts（MoE） |
| `shared_expert` | Block | Shared Expert |
| `per_layer_embedding` | Block | Per-Layer Embedding（PLE） |
| `feed_forward` | Block | Dense FFN |
| `gemm` | Kernel | GEMM/GEMV/量化投影内核架构 |
| `quantization` | Kernel | 量化/反量化 |
| `elementwise` | Kernel | 逐元素/归约 |
| `sampler` | Compute | 采样/接受拒绝 |
| `speculative_decoding` | Compute | 投机解码（DFlash2/MTP 为内部实现变体） |

## 多设备支持

- `DevicePlacement`：设备列表、主设备索引、分片 rank/count、通信域 handle。
- `ShardSpec`：切分轴与分片范围。
- `ModuleSchema.parallelism`：模块声明支持的并行/切分能力。
- 设备拓扑、流/事件/图捕获、peer 传输与集合通信由 `runtime`/`comm` 基础设施提供；权重/状态/workspace 按设备由 `memory` 分配。

## 验证

- `test_modules`：自动发现、schema 完整性、平级目录/统一入口边界、基础设施不混入模块、多设备字段与生命周期测试。
- `test_compute_plan`、Qwen4 块级 golden、smoke、长提示与 8K prefill 基线继续作为回归门槛。
