# 本机多硬件利用可行性评估（2026-12-17）

本文记录对本机 RTX A3000 / Intel 集显 / Intel NPU 在 Strata 中利用可行性的静态评估。
结论来自阅读源码与配置（静态分析），**未经实测的收益数字一律标注为估算或未验证**。

## 本机硬件

| 设备 | 型号 | 内存/状态 | Strata 后端 |
|---|---|---|---|
| AMD GPU | Vega 20 / Instinct MI50 32GB (gfx906) | 当前主力，跑 Qwen4-35B-A3B | HIP（`STRATA_HIP_GFX906` 兼容层） |
| NVIDIA GPU | RTX A3000 Mobile (GA104, sm_86) | 12GB，空闲 | CUDA |
| Intel 集显 | Arrow Lake-S iGPU | 与系统共享内存 | SYCL |
| Intel NPU | Arrow Lake NPU | `/dev/accel0` | **无后端** |
| CPU | Core Ultra 7 265K（20 核） | 45GB RAM | CPU pool |

## Strata 的多后端架构（关键约束）

Strata 有四个互斥的引擎后端：CUDA、HIP、SYCL、Metal。它们各自把 `.cu` 源文件编译成对应
GPU 指令集，**一次构建只启用一个 GPU 后端**（`engine/CMakeLists.txt`、`cmake/backends/`）。

- `STRATA_ENABLE_CUDA` / `STRATA_ENABLE_HIP` / `STRATA_ENABLE_SYCL` 三者互斥。
- gfx906 走的是 HIP 路径上的 CUDA 兼容层（`STRATA_HIP_GFX906`），`strata_hip.h` 把 `cuda*`
  API 映射成 `hip*`。它是 HIP 构建的一种特例，不是独立的第五后端。

**推论 1：无法在同一引擎进程里同时加载 HIP 内核和 CUDA 内核。**
MI50 的 gfx906 优化内核和 RTX A3000 的 CUDA 内核不能"叠加"进同一个并行计算流。

## 多 GPU 分工的现状

Strata 有两种多卡机制，都要看它们的后端限制：

1. **层切分（layer split，`docs/MULTI_GPU.md`）**：把模型按层放到多张卡。文档开宗明义
   "two or more graphics cards of the same make"；helper/main 的角色分配按同一套驱动枚举。
   跨后端（AMD + NVIDIA 混插）不在其支持范围。
2. **helper / peer 专家缓存（`docs/SECOND_GPU.md`）**：`CUDA1..3` 的专家缓存把部分 MoE 专家
   放到第二/三/四张卡，decode 时并行计算、经 pinned host buffer 回传。源码
   `engine/src/core/peer_experts.cpp` 全程用 `cudaSetDevice` / `cudaMemcpy` / `cudaMemcpyPeerAsync`
   等 CUDA API，helper 必须是同后端设备。

**推论 2：MI50（HIP）+ RTX A3000（CUDA）不能互为 helper 或做层切分。**
现有 `strata-gfx906-qwen4.json` 里 `backend: hip` + `gpu: [0]` 是唯一受支持的组合。

## 三条利用路径的评估

### A. RTX A3000 分担专家计算（跨后端 helper）—— 不可行（当前架构）
需要把 `peer_experts.cpp` 抽象成后端无关的 device 接口，并为 HIP/CUDA 各写一套专家内核和
跨后端传输（HIP→host→CUDA）。这是一次引擎级重构，**收益未经实测，风险高，不建议现在做**。
此外 RTX A3000 只有 12GB，装下 35B-MoE 的专家分片后所剩无几，需实测显存预算。

### B. Intel 集显 / NPU 辅助（采样、KV 压缩等）—— 需新增后端，收益存疑
- NPU：Strata 四个后端里没有 NPU 路径，也没有任何 NPU 相关代码（全仓检索无 `npu`/`xrt` 后端）。
  要用它需从零实现推理算子并接入运行时，属于新后端开发，不是"优化"。
- 集显：SYCL 后端面向 Intel Arc A/B 系列（`docs/INTEL.md`），Arrow Lake 集显未被文档列为
  验证卡；即使能跑，把采样/KV 这类小任务从 MI50 搬到集显， PCIe 往返与同步开销很可能
  抵消收益。采样在本机 CPU 上本就很便宜（微秒级），卸载几乎没有空间。

### C. 继续深挖 gfx906 内核（当前路线）—— 已验证有效
`engine-0.1.82-gfx906` 的 16 个本地提交已把 prefill 1K/4K 优化到约 1074/1395 tok/s、
decode 约 119-120 tok/s（`tuning/best.json`，实测）。这条路线收益可测、风险低、且改动都是
`#ifdef STRATA_HIP_GFX906` 包裹的 opt-in 开关，天然保持对其他卡的适应性。

## 建议

1. **合并优先**：把 gfx906 的 16 个优化合并进主 engine（0.1.83），共享同一份源码树。
2. **多硬件暂缓**：A/B 两条路都需要引擎级新后端或跨后端重构，收益未经验证；在没有
   同型号第二张 AMD 卡之前，多卡分工缺少低风险落点。若坚持探索，应先做小规模验证
   （如用两张同后端卡复现 peer helper 的收益），再决定是否投入跨后端改造。
3. **适应性**：所有 gfx906 优化保持 opt-in（环境变量开关 + `STRATA_HIP_GFX906` 守卫），
   在其他 GPU 上默认走原路径，字节级行为不变。

## 合并与验证状态（已完成）

把 16 个 gfx906 提交合并进主 engine/ 0.1.83：构建通过（`build-906-merged/strata`，
版本 0.1.83）。合并时保留了上游 RTX30/Ampere 代码，并补齐 4 处 0.1.83 新代码的 gfx906
兼容适配：`kv_fp8.hpp`（hip_runtime include）、`strata_hip.h`（6 个 cuda→hip 宏）、
`peer_experts.cpp` 与 `session.cpp`（`STRATA_HIP_GFX906` 守卫）。

**验证（实机 MI50，同一模型 Qwen4-35B-A3B，tuning/best.json 全开关）：**

| 指标 | 专用 gfx906 引擎 (0.1.82, build-906-o3) | 合并后主引擎 (0.1.83, build-906-merged) |
|---|---|---|
| decode 中位 (160 tok × 9) | 119.3 tok/s | 117.9 tok/s |
| ms/window | 18.72 | 18.99 |
| draft 接受率 | 0.575 | 0.575 |
| 逐请求 draft 命中数 | 82/144, 89/141, … | 82/144, 89/141, …（9/9 完全相同） |
| prefill 1K / 4K / 16K | 1074 / 1395 / 1480（历史记录） | 1070.8 / 1394.7 / 1470.6 |

- **输出一致性**：9/9 请求的 draft 命中数与生成模式逐一完全相同，证明两引擎产出的 token
  序列一致，合并未改变计算语义。s2_gemv_parity 通过（0 rows over tolerance）。
- **性能一致性**：decode 差 1.2%（单次波动范围 111–126 tok/s），prefill 差 <1%，
  均在噪声内。结论：合并版与专用版性能持平。
- 所有 18 个 gfx906 调优开关在合并版配置中确认生效，rocBLAS 调优表与 FP16 路径日志正常。

原始数据：`bench/results/decode-merged-{base,new}.json`、`bench/results/prefill-merged-new.json`。

## 后续跟进（2026-12-17，合并后第二轮）

### 默认配置已切到合并版
- `strata-gfx906-qwen4.json` 的 `exe` → `build-906-merged/strata`（本地 gitignored 文件）。
- `tuning/best.json` 注释同步更新。`start-chat.sh` 生成的 `logs/run-best.json` 已验证指向合并版。

### 多卡可用性的实测确认（2026-12-17）
前述评估此前为静态分析，本轮做了实测，结论不变且更明确：
- `rocm-smi` 只见 1 张 AMD GPU（GPU[0]，Device ID 0x66a1，gfx906）；`nvidia-smi -L` 见 1 张
  RTX A3000 12GB。**每层切分/helper 都要求 ≥2 张同后端卡，本机不满足。**
- `which nvcc` 为空、无 CUDA 构建目录 → 无法构建 CUDA 引擎，也就无法起第二个后端实例。
- `SPLIT_SERVE.md` 的跨品牌 hand-over（RTX 读 prompt + MI50 解码，issue #4000 的方案）明确
  标注 **"not built, not measured"**：session 文件指纹绑定后端、需两个同版本引擎构建、需 KL
  一致性验证而非字节比对、角色需实测选择。这是引擎级功能开发，不是调参。
- 唯一现实的多卡落点是"两张同型号 AMD 卡"，本机没有第二张 MI50。
- 结论：在当前硬件与工具链下，不存在低风险的多卡性能叠加路径。

### 多卡复查工具（2026-12-17，第二轮）
新增只读脚本 `bench/multi_gpu_probe.py`：枚举 ROCm/CUDA 设备、gfx 架构、显存和
`nvcc` 可用性，按同后端卡数给出明确结论与可执行配置片段。当前实测输出：
- AMD/HIP：1 张 gfx906 32 GiB；NVIDIA/CUDA：1 张 RTX A3000 12 GiB；`nvcc`：无。
- 状态 `NOT_READY_CROSS_BACKEND`：同一 Strata 进程不能混驱 HIP/CUDA，且缺少 CUDA
  工具链，既不能做层切分也不能做 helper 专家缓存。
- 若未来插入第二张同型号 MI50，脚本会转为 `READY_HIP_SPLIT`，并给出
  `gpu:[0,1] + layer_split:auto` 与 `STRATA_SPLIT_OVERLAP=1` 的起点配置，再按
  `docs/MULTI_GPU.md` 做 4K/16K/32K sweep。这样多卡路径有可复现的准入检查，
  而不是每次重新人工判断。

### 进一步优化的空间盘点（2026-12-17）
对源码中 201 个 `STRATA_*` 开关做了盘点：18 个已在 `tuning/best.json` 启用；其余绝大多数
- 属于其他架构（gfx12/RDNA3-4、CUDA sm80/sm90、WMMA）、或是 A/B 对照开关（`*_UNFUSED`、
  `*_TRACE`、`*_PROF`）；gfx906 专属的开关（`GR_W64`、`GR_DOWN_MAX4` 等）源码注释里都带着
  MI50 实测结论，多为"测过更慢，默认关"。
- 历史 A/B（`bench/results/decode-d-fuse.json` 等）显示融合开关组曾被测过，且已被后续 4 轮
  优化覆盖；当前 best 是该迭代链的终点。
- **结论**：继续叠加开关属盲目试错，违反项目"无测量无结论"规范且边际收益递减。除非有新
  内核改动，否则不再做纯 env 层面的 A/B。

### 发现并修复的适应性缺口
合并版的引擎日志暴露：rocBLAS 调优表里 `f16o 256 8192 256 526` 的 solution 在运行时被拒
（status 6），回退默认内核。校准工具 `tune_rocblas` 本可重测该表，但它的 CMake target 只在
`STRATA_ENABLE_HIP=ON` 时定义，而 gfx906 构建用的是 `STRATA_HIP_GFX906=ON`——**能消费解表却
无法重生成**。已将 target 守卫扩展为 `STRATA_ENABLE_HIP OR STRATA_HIP_GFX906`
（commit `0a0b694`）。验证：`tune_rocblas` 现可在 MI50（gfx906, rocBLAS 5.10.0.ffa945c6e）
构建并校准，probe 确认该 shape 的最优 solution 有效（gain 2.30）。该 solution 的拒绝只出现
在启动 warm-up、未触发"三次回退"阈值，非持续损失；修复的意义在于让这张表今后可在 gfx906
上自主维护。
