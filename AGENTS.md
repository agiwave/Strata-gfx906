# AGENTS.md

仓库现状：Strata 本地分支，**Qwen4-35B-A3B + ACE-only**。

## 必须遵守

1. **ACE 是唯一计算后端**
   - 内核只能用 `ACE_KERNEL(...)` 写在 `engine/src/modules/<module-id>/kernels/*.c`（共享计算模块自有内核）中，由 ACE 运行时面向各后端统一执行；模块内核描述符表在对应 `kernels/ace_kernel_table.cpp`，不进入全局内核注册表。
   - 同一内核只保留一个 ACE 版本；不要增加按后端分叉的 native 内核。
   - 禁止引入：CUDA/HIP/CPU 原生内核、`.cu/.cuh`、ggml、`v8211.hpp`/`nv8211.hpp` 之类 GPU 专用直连代码。
   - 宿主侧只能调用 `strata::rt`（`engine/include/strata/platform/runtime.hpp`）或 ACE 公开 API。
2. **Qwen4 基线不能回退**
   - 构建：`cmake -S engine -B build-ace2 && cmake --build build-ace2 --target strata -j`
   - 基线验证：`bash /tmp/bisect_math.sh ""` 期望 `SKIP=[] -> '2 + 2 = **4**.' R ''`。
   - 正常配置带 DFlash2 草稿；改动后同时验证基线路径与带草稿服务路径。
3. **宿主与内核分层**
   - 纯宿主元数据/拓扑/布局在 `engine/include/strata/host/` 与 `engine/src/engine/scheduler/`，不包含数值计算内核。
   - 旧原生接口的兼容 stub 不得执行 CPU 数值计算；不可用路径应明确报错。
4. **依赖边界**
   - `/home/bing/agierCompute` 仅做通用计算库改动；业务逻辑留在 `/home/bing/strata`。
- modules 外基础设施按域分层在 `engine/src/engine/{runtime,memory,scheduler,policy,artifact,ace_backend}/`，模块框架在 `engine/src/framework/`，入口在 `engine/src/program/`；旧顶层 `core/host/compute/model/graph/platform/backends/comm/ngram/quant/q4lite/artifact/module` 不再使用。

## 目录

- `engine/src/modules/<id>/`：各计算模块私有内核、私有头与 ACE 描述符表（`kernels/ace_kernel_table.cpp`）、算子包装（`kernels/ops/`）；PLE/ngram/PleTable 归属 `per_layer_embedding/`，跨设备冷专家 `PeerExpertTier` 归属 `mixture_of_experts/`。
- `engine/src/framework/`：模块发现、`get`/`invoke` 框架。
- `engine/src/engine/runtime/`：ACE 运行时封装（设备、内存、流、图、VMM、pinned、设备拓扑、通信规划）。
- `engine/src/engine/memory/`：权重表、专家缓存/专家源、远端多卡专家缓存、CPU MoE pool。
- `engine/src/engine/scheduler/`：计算计划、算子绑定、图/模型拓扑、布局与 CPU 池宿主适配。
- `engine/src/engine/artifact/`：权重/量化/q4lite 读取与 native dense/head。
- `engine/src/engine/policy/`：架构默认策略。
- `engine/src/engine/ace_backend/`：ACE 通用启动运行时、描述符基础设施与共享设备库（`device_lib/*.inl`）；不保存全局内核表。
- `engine/src/program/`：命令行入口。
- `engine/tests/qwen4/`：Qwen4 精度测试工具。
- `tools/start-chat.sh`、`strata-gfx906-qwen4.json`：本地启动入口与 Qwen4 配置。
- `docs/`：仅保留当前 fork 的文档。

## 文档

- [README.md](README.md)
- [docs/README.md](docs/README.md)
- [docs/INSTALL.md](docs/INSTALL.md)
- [docs/QWEN4_35B.md](docs/QWEN4_35B.md)
- [docs/MODULE_ARCHITECTURE.md](docs/MODULE_ARCHITECTURE.md)
- [docs/MULTI_DEVICE_ARCHITECTURE.md](docs/MULTI_DEVICE_ARCHITECTURE.md)
- [docs/COMPUTE_FRAMEWORK.md](docs/COMPUTE_FRAMEWORK.md)
- [docs/KERNEL_OPTIMIZATION_ANALYSIS.md](docs/KERNEL_OPTIMIZATION_ANALYSIS.md)
- [docs/QUALITY_GATE.md](docs/QUALITY_GATE.md)
