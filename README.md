# Strata（Qwen4 + ACE-only 分支）

这是 Strata 的本地分支：**计算后端只有 AgierCompute / ACE**，服务目标是 **Qwen4-35B-A3B（q4_lite 几何，gfx906）**。

## 当前事实

- **唯一计算后端：ACE**
  - 所有算子都是 ACE 内核：`engine/src/backends/ace/ace_kernels*.c` 中的 `ACE_KERNEL(...)`。
  - 宿主运行时通过 `engine/src/platform/runtime.{hpp,cpp}` 的 `strata::rt` 封装 ACE 设备、内存、流、图和内核启动。
  - `engine/src/backends/ace/ace_launch.cpp` 负责参数打包/适配描述符；`engine/src/backends/ace/ops/*.cpp` 是宿主算子包装。
  - 同一内核只有一个 ACE 版本，由 ACE 运行时面向不同后端（CPU/CUDA/HIP/Vulkan 等）编译执行。
  - 工程中不存在 CUDA/HIP/CPU 原生内核、`.cu/.cuh` 内核源文件或 ggml。
- **依赖**：`/home/bing/agierCompute` 的 ACE 构建产物（默认 `build-main/lib/libace_core.so`）。
- **已删除**：其它模型家族、多后端构建系统、历史基准/发布文档、原生内核与独立测试。

## 构建

```bash
cd /home/bing/strata
cmake -S engine -B build-ace2
cmake --build build-ace2 --target strata -j
```

产物：`build-ace2/strata`。ACE 根目录可通过 `-DSTRATA_ACE_ROOT=...` 覆盖。

## 运行

正常服务（Qwen4 配置内置 DFlash2 草稿、gfx906 调优）：

```bash
cd /home/bing/strata
export STRATA_CONFIG=/home/bing/strata/strata-gfx906-qwen4.json
export STRATA_ENGINE_EXE=/home/bing/strata/build-ace2/strata
export STRATA_NO_BROWSER=1
bash tools/start-chat.sh
```

服务地址：`http://127.0.0.1:8080`；模型路径与参数见 `strata-gfx906-qwen4.json` 和 [docs/QWEN4_35B.md](docs/QWEN4_35B.md)。

## 验证

```bash
# 基线问答（需要本地测试脚本指向 build-ace2/strata）
bash /tmp/bisect_math.sh ""      # 期望：SKIP=[] -> '4' R ''

# 或直接调用 OpenAI 兼容接口
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-ud-q4-k-m","messages":[{"role":"user","content":"What is 2+2? Answer briefly."}],"max_tokens":8,"temperature":0}'
```

## 文档

- [docs/README.md](docs/README.md)：文档索引
- [docs/INSTALL.md](docs/INSTALL.md)：源码构建与运行
- [docs/QWEN4_35B.md](docs/QWEN4_35B.md)：Qwen4 模型资产、配置与 ACE 架构说明
- [AGENTS.md](AGENTS.md)：仓库开发约束

上游项目与许可证见 [LICENSE](LICENSE)。
