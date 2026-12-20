# 模型资产目录说明

本仓库支持的两个本地模型，各自的**模型文件、tokenizer、draft pack、运行配置**
都集中在模型自己的目录下；仓库内只保留配置 JSON（gitignored，机器相关）与
引擎构建产物（build-*/）。

启动方式：`./tools/start.sh`（交互菜单）或 `./tools/start.sh qwen4|muse`。

---

## Qwen4-35B-A3B

**模型目录**：`/home/bing/文档/Strata/Models/qwen4-35b-a3b/`（58 GB）

| 资产 | 路径（相对模型目录） | 说明 |
|---|---|---|
| 主干 GGUF | `trunk40-UD-Q4_K_M.gguf` | native + dense 共用 |
| 分片 GGUF | `Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf` | 00002 作 PLE |
| pack | `pack-trunk40/` | 引擎数据（index/dense.bin 等） |
| tokenizer | `pack-trunk40/tokenizer/` | vocab=248320（与仓库 terminal/pack/full/tokenizer 逐字节一致） |
| DFlash2 pack | `dflash2/qwen4-35b-a3b-dflash2.gguf-q8_0-selq4.pack` | 投机解码 drafter |
| DFlash2 源 | `dflash2-src/` | pack 的构建源（config.json + parts） |
| MTP | `mtp-bf16/` | MTP 回退用张量 |
| 专家 profile | `expert-profile-learned.bin` / `expert-profile-40x256.bin` | 运行时学习/静态 |
| 视觉 | `mmproj-BF16.gguf` | 多模态投影（861 MB；配置 `vision` 段的 `mmproj` 指向这里） |

**draft vocab**（共享资产，留仓库）：`terminal/data/draft_vocab.bin`
—— 由 serve 的 drafting 模块按语言自动选择，属引擎组件而非模型私有。

**运行配置**（仓库根，gitignored）：
- `strata-cuda-hip-qwen4.json` — cuda-hip 双卡（A3000+dflash2），默认
- `strata-gfx906-qwen4.json` — 纯 MI50
- `strata-gfx906-qwen4-mtp.json` — 纯 MI50 MTP 回退（无 dflash2）
- 调优叠加：`tuning/cuda-hip-best.json` 等（进 git）

**引擎二进制**（仓库 build 目录，构建产物）：`build-cuda13/strata`（CUDA）、
`build-906-merged/strata`（HIP）、`build-vision/bin/strata-vision`（CPU 图片读取器，
`cmake -S terminal/tools/vision -B build-vision && cmake --build build-vision`）。

**图片（vision）配置**：`strata-cuda-hip-qwen4.json` 的 args 带 `--vision`，
并含 `vision` 段（exe=`build-vision/bin/strata-vision`，mmproj=上述文件，
gpu=false 走 CPU 读取器，max_tokens=1024）。serve 启动时报
"images on" 并常驻 strata-vision 进程（约 900 MB 内存）。

---

## Muse-Glimmer-1.5-30B

**模型目录**：`/home/bing/.lmstudio/models/unsloth/Muse-Glimmer-1.5-30B-GGUF/`（25 GB）

| 资产 | 路径（相对模型目录） | 说明 |
|---|---|---|
| 模型 GGUF | `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | 15.7 GB，Q4_K |
| tokenizer | `tokenizer/` | o200k/inkling2，vocab=202048（配置 JSON 的 `tokenizer` 字段指向这里） |
| DFlash2 pack（生产） | `dflash-Muse-Glimmer-1.5-30B-q8_0-bf16cb.df2p` | 3.0 GB，窗口测试用 |
| DFlash2 源 | `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | drafter 权重 |
| DFlash2 实验 pack | `df2p/` | 量化实验产物（q4_0 / q4_0-lossless / qwen4 对照），2026-12-20 从 /tmp 归拢 |
| 视觉 | `mmproj-Muse-Glimmer-1.5-30B-{BF16,Q4_K_M}.gguf` | 多模态投影 |

**运行配置**（仓库根，gitignored）：
- `strata-muse-hip.json` — MI50 原生（`build-cuda13/strata-muse` 经 CUDA shim；
  纯 HIP 内核剖析用 `build-906-merged/strata-muse`，见 tools/muse-*-window.sh）

注意：Muse 与 Qwen4 争抢 MI50 显存，互斥运行；`tools/start.sh` 切换时自动先停旧服务。

---

## 历史核对（2026-12-20 整理）

- 四个配置 JSON 均已显式带 `tokenizer` 字段，不再依赖 serve 默认的
  `terminal/pack/full/tokenizer`（该默认只适用于 Qwen 系 vocab）。
- `/tmp` 下的 3 个 df2p 实验文件已移入 Muse 模型目录 `df2p/`，仓库内无代码引用旧路径。