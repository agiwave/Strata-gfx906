# Strata（Qwen4 + ACE-only 分支）

这是 Strata 的本地分支：**计算后端只有 AgierCompute / ACE**，服务目标是 **Qwen4-35B-A3B（q4_lite 几何）**。

## 当前事实

- **唯一计算后端：ACE**
  - 所有计算内核都是共享计算模块 `kernels/*.c` 中的 `ACE_KERNEL(...)`，各模块自有描述符表
    `kernels/ace_kernel_table.cpp` 与启动包装 `kernels/ops/`，例如
    `engine/src/modules/gated_deltanet/`、`mixture_of_experts/`、`sparse_attention/`、`per_layer_embedding/`。
  - 设备库基础函数位于 `engine/src/engine/ace_backend/device_lib/*.inl`，GPU 侧由构建期生成的注册源注入，
    CPU 侧经 `strata_ace_device_lib.hpp` 在模块内核 TU 展开。
  - 宿主运行时通过 `engine/include/strata/platform/runtime.hpp` 与 `engine/src/engine/runtime/` 的 `strata::rt`
    封装 ACE 设备、内存、流、图与内核启动；通用启动适配位于 `engine/src/engine/ace_backend/`。
  - 同一内核只有一个 ACE 版本，由 ACE 运行时面向 CPU / CUDA / HIP / Vulkan 等后端统一编译执行。
  - 工程中不存在 CUDA/HIP/CPU 原生内核、`.cu/.cuh` 内核源文件或 ggml。
- **架构分层**：计算模块在 `engine/src/modules/<id>/`；宿主基础设施按域位于
  `engine/src/engine/{runtime,memory,scheduler,policy,artifact,ace_backend}/` 与 `engine/src/framework/`；
  入口在 `engine/src/program/`；详见 [docs/MODULE_ARCHITECTURE.md](docs/MODULE_ARCHITECTURE.md)。
- **多设备**：支持运行时设备枚举与 `--device-order` / `--device-budget`，热设备承载 dense/KV/热专家，
  同进程 peer 冷设备承载冷专家与 PLE 设备表，跨后端由 ACE 模块内核直接执行；不依赖 helper 子进程。
  详见 [docs/MULTI_DEVICE_ARCHITECTURE.md](docs/MULTI_DEVICE_ARCHITECTURE.md)。
- **依赖**：`/home/bing/agierCompute` 的 ACE 构建产物（默认 `build-main/lib/libace_core.so`）。

## 构建

```bash
cd /home/bing/strata
cmake -S engine -B build-ace2
cmake --build build-ace2 --target strata -j
```

产物：`build-ace2/strata`。ACE 根目录可通过 `-DSTRATA_ACE_ROOT=...` 覆盖。若并行编译遇到 GCC ICE，
可改用 `-j 1` 重试。

## 运行

正常服务（Qwen4 配置内置 DFlash2 草稿、gfx906 调优）：

```bash
cd /home/bing/strata
export STRATA_CONFIG=/home/bing/strata/strata-gfx906-qwen4.json
export STRATA_ENGINE_EXE=/home/bing/strata/build-ace2/strata
export STRATA_NO_BROWSER=1
bash tools/start-chat.sh
```

服务地址：`http://127.0.0.1:8080`；模型路径与参数见 `strata-gfx906-qwen4.json` 和
[docs/QWEN4_35B.md](docs/QWEN4_35B.md)。需要 MTP 草稿时可用 `strata-gfx906-qwen4-mtp.json`（见同一文档）。

多设备直接生成示例（CUDA A3000 热设备 + HIP MI50 冷/PLE 设备 + CPU 溢出层）：

```bash
./build-ace2/strata --device-order cuda:0,hip:0,cpu --pack <pack-trunk40> \
  --native <trunk40.gguf> --native-dense-gguf <trunk40.gguf> --ple-gguf <ple.gguf> \
  --expert-profile <expert-profile-40x256.bin> --expert-cache auto --vram-reserve-mib 512 \
  --max-context 262144 --kv int8 --kv-resident 20480 --spec 4 --prefill auto \
  --tokens 1,2,3 --max-new 4
```

## 验证

```bash
cd /home/bing/strata
cmake --build build-ace2 --target strata test_modules test_module_kernels test_compute_plan -j
./build-ace2/test_modules
./build-ace2/test_module_kernels   # 在可用设备（含 CPU）上运行模块内核
./build-ace2/test_compute_plan

# 基线问答（需要本地测试脚本指向 build-ace2/strata）
bash /tmp/bisect_math.sh ""      # 期望：SKIP=[] -> '2 + 2 = **4**.' R ''

# 或直接调用 OpenAI 兼容接口
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-ud-q4-k-m","messages":[{"role":"user","content":"What is 2+2? Answer briefly."}],"max_tokens":8,"temperature":0}'
```

## 文档

- [docs/README.md](docs/README.md)：文档索引
- [docs/INSTALL.md](docs/INSTALL.md)：源码构建与运行
- [docs/QWEN4_35B.md](docs/QWEN4_35B.md)：Qwen4 模型资产、配置与运行说明
- [docs/MODULE_ARCHITECTURE.md](docs/MODULE_ARCHITECTURE.md)：计算模块契约与目录边界
- [docs/MULTI_DEVICE_ARCHITECTURE.md](docs/MULTI_DEVICE_ARCHITECTURE.md)：设备拓扑、放置计划与多设备运行
- [docs/COMPUTE_FRAMEWORK.md](docs/COMPUTE_FRAMEWORK.md)：调度视角计算流程与规划框架
- [docs/KERNEL_OPTIMIZATION_ANALYSIS.md](docs/KERNEL_OPTIMIZATION_ANALYSIS.md)：内核优化分析
- [AGENTS.md](AGENTS.md)：仓库开发约束

上游项目与许可证见 [LICENSE](LICENSE)。
