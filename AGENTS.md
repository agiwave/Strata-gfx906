# AGENTS.md

仓库现状：Strata 本地分支，**Qwen4-35B-A3B + ACE-only**。

## 必须遵守

1. **ACE 是唯一计算后端**
   - 内核只能用 `ACE_KERNEL(...)` 写在 `engine/src/backends/ace/ace_kernels*.c` 中，由 ACE 运行时面向各后端统一执行。
   - 同一内核只保留一个 ACE 版本；不要增加按后端分叉的 native 内核。
   - 禁止引入：CUDA/HIP/CPU 原生内核、`.cu/.cuh`、ggml、`v8211.hpp`/`nv8211.hpp` 之类 GPU 专用直连代码。
   - 宿主侧只能调用 `strata::rt`（`engine/include/strata/platform/runtime.hpp`）或 ACE 公开 API。
2. **Qwen4 基线不能回退**
   - 构建：`cmake -S engine -B build-ace2 && cmake --build build-ace2 --target strata -j`
   - 基线验证：`bash /tmp/bisect_math.sh ""` 期望 `SKIP=[] -> '4' R ''`。
   - 正常配置带 DFlash2 草稿；改动后同时验证基线路径与带草稿服务路径。
3. **宿主与内核分层**
   - 纯宿主元数据/拓扑/布局在 `engine/include/strata/host/`、`engine/src/host/`，不包含数值计算内核。
   - 旧原生接口的兼容 stub 不得执行 CPU 数值计算；不可用路径应明确报错。
4. **依赖边界**
   - `/home/bing/agierCompute` 仅做通用计算库改动；业务逻辑留在 `/home/bing/strata`。

## 目录

- `engine/src/backends/ace/`：ACE 内核（`ace_kernels*.c`）、启动/描述符层（`ace_launch.cpp`）、预填充 GEMM 宿主包装（`ace_prefill_gemm.cpp`）与算子包装（`ops/`）。
- `engine/src/platform/`：ACE 运行时封装（设备、内存、流、图、启动）。
- `engine/src/host/`：宿主元数据、CPU 拓扑/计划、native 格式几何（无计算内核）。
- `engine/src/core/`、`prefill/`、`program/`、`spec/`、`ngram/`、`artifact/`、`q4lite/`、`quant/`：引擎宿主逻辑。
- `engine/tests/qwen4/`：Qwen4 精度测试工具。
- `tools/start-chat.sh`、`strata-gfx906-qwen4.json`：本地启动入口与 Qwen4 配置。
- `docs/`：仅保留当前 fork 的文档。

## 文档

- [README.md](README.md)
- [docs/README.md](docs/README.md)
- [docs/INSTALL.md](docs/INSTALL.md)
- [docs/QWEN4_35B.md](docs/QWEN4_35B.md)
