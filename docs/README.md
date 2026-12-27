# Strata 文档

本仓库是 Qwen4-35B-A3B + ACE-only 的本地分支，文档只保留与当前实现一致的部分。

| 文档 | 内容 |
| --- | --- |
| [../README.md](../README.md) | 项目概览、构建、运行、验证 |
| [INSTALL.md](INSTALL.md) | 从源码构建与启动 |
| [QWEN4_35B.md](QWEN4_35B.md) | Qwen4 模型资产、配置与运行说明 |
| [MODULE_ARCHITECTURE.md](MODULE_ARCHITECTURE.md) | 计算模块契约、目录边界、内核表与多设备接口 |
| [MULTI_DEVICE_ARCHITECTURE.md](MULTI_DEVICE_ARCHITECTURE.md) | 设备拓扑、资源放置、ACE 多设备暴露与配置 |
| [COMPUTE_FRAMEWORK.md](COMPUTE_FRAMEWORK.md) | 调度视角计算流程、通用/多路/多设备规划框架 |
| [KERNEL_OPTIMIZATION_ANALYSIS.md](KERNEL_OPTIMIZATION_ANALYSIS.md) | 逐类内核优化分析与优先级 |
| [QUALITY_GATE.md](QUALITY_GATE.md) | 质量门禁：阶段/判据/超时、位级 golden 规则、模块与量化格式覆盖矩阵 |
| [../AGENTS.md](../AGENTS.md) | 仓库开发约束 |
| [../engine/tests/qwen4/README.md](../engine/tests/qwen4/README.md) | Qwen4 精度测试工具 |
| [../engine/src/engine/artifact/quant/UPSTREAM.md](../engine/src/engine/artifact/quant/UPSTREAM.md) | 量化代码上游归属 |

旧的 CUDA/HIP/SYCL/Metal 指南、其它模型文档、历史基准与发布说明已删除。
`docs/data/release.json` 是发布脚本保留的机器可读发布清单，不是当前 Qwen4 运行时架构文档。

## 文档约定

- 每篇文档以 front-matter 开头：`title`（一句话主题）、`status`（current/superseded）、
  `updated`（最后核对日期）。
- 文档只写结论与用法，不写流水账；文档与代码不一致时以代码为准并修文档。
- 新增文档：加入本索引表；影响接口/行为/支持范围的改动同步更新对应文档。
- 质量门禁规范与覆盖矩阵见 [QUALITY_GATE.md](QUALITY_GATE.md)。
