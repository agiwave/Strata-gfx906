---
title: Qwen4 模型资产、配置与运行
status: current
updated: 2026-12-27
---

# Qwen4-35B-A3B（q4_lite / ACE-only）

## 引擎架构

- **后端**：AgierCompute / ACE 是唯一计算后端；同一内核只有一份 ACE 实现，由 ACE 运行时面向
  CPU / CUDA / HIP / Vulkan 等后端编译执行。
- **内核**：各计算模块 `engine/src/modules/<id>/kernels/*.c` 中的 `ACE_KERNEL(...)`，
  描述符表为同目录 `ace_kernel_table.cpp`，宿主包装在 `kernels/ops/`；例如注意力/GDN/GR/MoE/PLE/GEMM/
  量化/采样等能力均归属对应模块。设备库基础函数在
  `engine/src/engine/ace_backend/device_lib/*.inl`。
- **宿主运行时**：`strata::rt`（`engine/include/strata/platform/runtime.hpp`，
  实现于 `engine/src/engine/runtime/`）封装 ACE 设备、内存、流、图捕获与内核启动；
  `engine/src/engine/ace_backend/` 提供描述符查找与通用启动基础设施。
- **宿主逻辑**：`engine/src/modules/qwen4/` 负责层编排、会话、验证窗口、DFlash2/MTP 与 prefill 规则；
  `engine/src/engine/{memory,scheduler,policy,artifact}/` 提供专家/权重、调度规划、策略与文件读取。
  这些宿主层只做布局、调度与接口，不包含 native 计算内核。
- **多设备**：`--device-order` / `--device-budget` 驱动设备拓扑与放置；热设备承载 dense/KV/热专家，
  同进程 peer 冷设备承载冷专家与 PLE 设备表，跨后端由 ACE 模块内核执行。详见
  [MULTI_DEVICE_ARCHITECTURE.md](MULTI_DEVICE_ARCHITECTURE.md)。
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

默认配置文件：`/home/bing/strata/strata-gfx906-qwen4.json`（MTP 变体：`strata-gfx906-qwen4-mtp.json`）。

关键参数：

- `--pack .../pack-trunk40`
- `--native`、`--native-dense-gguf`：`trunk40-UD-Q4_K_M.gguf`
- `--ple-gguf`：PLE 分片 2
- `--expert-profile`：40×256 排名，`--expert-cache auto`
- `--max-context 262144 --kv int8 --kv-resident 20480`
- `--draft dflash2 --draft-model ... --draft-tap block-input --draft-fallback none --spec 6 --draft-conf 0.35`
- `--vision`

`tuning/best.json` 提供 gfx906 的环境开关；`--tuning FILE` 可叠加其它调优，`--no-tuning` 关闭内置调优。

## 启动

```bash
cd /home/bing/strata
export STRATA_CONFIG=/home/bing/strata/strata-gfx906-qwen4.json
export STRATA_ENGINE_EXE=/home/bing/strata/build-ace2/strata
export STRATA_NO_BROWSER=1
bash tools/start-chat.sh
```

启动时会加载专家缓存、捕获 verify 窗口图（1..8 及 12 token）并预热 ACE 内核。日志中的 `READY` 表示服务就绪。

多设备运行（示例）：

```bash
./build-ace2/strata --device-order cuda:0,hip:0,cpu \
  --pack /home/bing/文档/Strata/Models/qwen4-35b-a3b/pack-trunk40 \
  --native /home/bing/文档/Strata/Models/qwen4-35b-a3b/trunk40-UD-Q4_K_M.gguf \
  --native-dense-gguf /home/bing/文档/Strata/Models/qwen4-35b-a3b/trunk40-UD-Q4_K_M.gguf \
  --ple-gguf /home/bing/文档/Strata/Models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --expert-profile /home/bing/文档/Strata/Models/qwen4-35b-a3b/expert-profile-40x256.bin \
  --expert-cache auto --vram-reserve-mib 512 --max-context 262144 --kv int8 --kv-resident 20480 \
  --spec 4 --prefill auto --tokens 1,2,3 --max-new 4
```

## 验证

- 基线问答（无草稿服务路径）：`bash /tmp/bisect_math.sh ""` → `SKIP=[] -> '2 + 2 = **4**.' R ''`
- 带 DFlash2 草稿路径：请求 `What is 2+2? Answer briefly.` 返回 `2 + 2 = **4**.`，日志应出现
  `drafts accepted ...`。注意：带 `--spec` / DFlash2 pack 时需同时提供 `--spec` 与 `--prefill` 参数。
- 模块/内核/调度测试：`test_modules`、`test_module_kernels`（含 CPU 设备）、`test_compute_plan`。
- Qwen4 精度工具见 [../engine/tests/qwen4/README.md](../engine/tests/qwen4/README.md)。
