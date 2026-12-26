# Qwen4-35B-A3B（q4_lite / gfx906 / ACE-only）

## 引擎架构

- **后端**：AgierCompute / ACE 是唯一计算后端；同一内核只有一份 ACE 实现，由 ACE 运行时负责面向 CPU/CUDA/HIP/Vulkan 等后端的编译执行。
- **内核**：`engine/src/backends/ace/ace_kernels*.c` 中的 `ACE_KERNEL(...)`；当前包含注意力、GDN、GR、MoE、量化/GEMV、QSA、预填充 GEMM、router 等。
- **宿主运行时**：`strata::rt`（`engine/src/platform/runtime.cpp`）封装 ACE 设备、内存、流、图捕获与内核启动；`ace_launch.cpp` 负责描述符/参数适配。
- **宿主逻辑**：`engine/src/core`、`prefill`、`program`、`spec` 等只负责模型布局、调度与接口，不再包含 native 计算内核。
- **已删除**：CUDA/HIP/CPU 原生内核、`.cu/.cuh`、ggml、其它模型家族及历史多后端文档。

## 模型资产

默认目录：`/home/bing/文档/Strata/Models/qwen4-35b-a3b`

| 文件/目录 | 用途 |
| --- | --- |
| `pack-trunk40/` | 打包的 40 层 dense/专家权重与 `native_experts.txt`、tokenizer |
| `trunk40-UD-Q4_K_M.gguf` | `--native` / `--native-dense-gguf`，trim 后的 40 层主干 |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | `--ple-gguf`，提供 PLE 表 |
| `expert-profile-40x256.bin` | 40 层 × 256 专家热度排名 |
| `dflash2/qwen4-35b-a3b-dflash2.gguf-q8_0-selq4.pack` | DFlash2 草稿模型 |

Qwen4 几何：40 层、hidden 2048、256 专家、top-8，`q4_lite` shape（`STRATA_GEOMETRY=q4_lite`）。

## 配置

配置文件：`/home/bing/strata/strata-gfx906-qwen4.json`

关键参数：

- `--pack .../pack-trunk40`
- `--native`、`--native-dense-gguf`：`trunk40-UD-Q4_K_M.gguf`
- `--ple-gguf`：PLE 分片 2
- `--expert-profile`：40×256 排名，`--expert-cache auto`
- `--max-context 262144 --kv int8 --kv-resident 20480`
- `--draft dflash2 --draft-model ... --draft-tap block-input --draft-fallback none --spec 6 --draft-conf 0.35`
- `--vision`

`tuning/best.json` 提供 gfx906 的环境开关；`--tuning FILE` 可叠加其它调优。

## 启动

```bash
cd /home/bing/strata
export STRATA_CONFIG=/home/bing/strata/strata-gfx906-qwen4.json
export STRATA_ENGINE_EXE=/home/bing/strata/build-ace2/strata
export STRATA_NO_BROWSER=1
bash tools/start-chat.sh
```

启动时会加载专家缓存、捕获 verify 窗口图（1..8 及 12 token）并预热 ACE 内核。日志中的 `READY` 表示服务就绪。

## 验证

- 基线问答（无草稿服务路径）：`bash /tmp/bisect_math.sh ""` → `SKIP=[] -> '4' R ''`
- 带 DFlash2 草稿路径：请求 `What is 2+2? Answer briefly.` 返回 `2 + 2 = **4**.`，日志应出现 `drafts accepted ...`。
- Qwen4 精度工具见 [../engine/tests/qwen4/README.md](../engine/tests/qwen4/README.md)。
