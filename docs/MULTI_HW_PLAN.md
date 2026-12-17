# 多卡 / 异构并行实现方案规划（2026-12-17）

本文是本机（MI50 gfx906 32 GiB + RTX A3000 12 GiB + Intel 集显/NPU）多卡并行工作的规划基线。
所有现状结论来自源码与文档阅读（静态分析）+ 本机实测日志；未实测的收益一律标注为估算。

## 1. 现状盘点：仓库里已有什么

### 1.1 四种互斥的引擎后端（硬约束）

`engine/CMakeLists.txt`：CUDA / HIP / SYCL / Metal 四个后端**一次构建只启用一个**
（`STRATA_ENABLE_CUDA/HIP/SYCL` 互斥；gfx906 是 HIP 构建上的 `STRATA_HIP_GFX906` 兼容特例，
不是第五后端）。**同一个引擎进程无法同时加载 HIP 与 CUDA 内核。**

### 1.2 已成熟、可直接用的多卡能力（同后端）

| 能力 | 机制 | 文档/入口 |
|---|---|---|
| **层切分（layer split）** | 模型按层放到多张同后端卡，Main/Helper 角色，`--layer-split auto` 自动搜索切分点 | `docs/MULTI_GPU.md` |
| **Helper 专家缓存** | `--expert-cache-device1..3`，CUDA1..3 分担 MoE 专家 | `docs/SECOND_GPU.md`、`generate.cpp:1708` |
| **Peer 专家缓存层** | `--peer-device N`：第二卡作为自适应专家缓存层，经 P2P/pinned 回传 | `generate.cpp:1714`、`core/peer_experts.cpp` |
| **管线窗口** | `--pipeline-windows 2`：前后级重叠（AMD 默认开） | `docs/MULTI_GPU.md` |
| **重叠 hand-off** | `STRATA_SPLIT_OVERLAP=1`：AMD 实测有效 | `docs/MULTI_GPU.md` |

### 1.3 已铺好但**未接入主引擎**的基础设施（上游 P0 阶段）

`engine/src/mgpu/`（`cmake/backends/mgpu.cmake` 注释：**"phase P0: nothing in the engine calls it yet"**）：

- **拓扑探测**（`probe.cpp` + `strata-topo`）：实测卡间链路带宽、P2P 可达性、doorbell，不假设。
- **放置规划器**（`placement.cpp`，纯 CPU 可单测）：一个 decode 窗口的代价模型，决定每个专家放哪张卡
  （替代现在写死的 `STRATA_PEER_HOT=0.45`），支持 Rows/OrderedPartials/SumPartials 三种传输精确度
  （对应 PLAN-MULTIGPU.md 3.3 的 level 0/1/2）。
- **传输选择**（`transport_choice.cpp`、`device_set.hpp` 的 Path: P2PNvlink/P2PDirect/HostStaged/None）。
- **专家并行调度**（`engine/src/comm/uniep.hpp`）：expert-parallel dispatch、每目的卡一份拷贝的
  multicast、固定槽 combine（`STRATA_UNIEP_*` 开关，默认全关）。
- **分布式张量并行雏形**（`engine/src/tp/`）：`mpi_runtime.cpp`（MPI）+ `nccl_session.cpp`（NCCL），
  有单测，无主引擎入口。

**结论：上游已经为多卡写了 60% 的"零件"，缺的是把这些零件接进 `generate.cpp` 的主循环
（P1/P2 阶段），而不是从零设计。**

## 2. 三条路线的可行性分析

### 路线 A：ROCm 双 AMD 卡（同后端，成熟路径）—— 收益最大、风险最低，但本机缺硬件

- 代码路径全部就绪（1.2 节），插入第二张 MI50 后 `bench/multi_gpu_probe.py` 会自动转 `READY_HIP_SPLIT`。
- **gfx906 特有限制**：无原生 P2P（Vega 20 的 xgmi/PCIe P2P 在 MI50 上不可用或极慢），跨卡传输全部走
  pinned host bounce buffer，实测链路 ~26.9 GB/s（本机会话已测）。这决定了两件事：
  - **层切分可行**（每窗口只传一次激活，几 KB/层，链路开销可忽略）；
  - **专家切分收益有限**（专家并行要传行级激活，慢链路会吃掉收益；`placement.cpp` 的代价模型正是为此
    设计——链路慢时自动把专家分片趋于 0，即退化为层切分）。
- 预期收益（估算，未实测）：32+32=64 GiB 可装下全模型专家 + 256K KV 全驻，`--split-skip-if-fits`
  可能直接单卡跑；真正收益在 **prefill 提速**（两卡流水）与 **容量**（更大 batch 的 KV 全驻）。
  decode 受层切分串行性限制，提升有限（上游实测：单卡装得下时 split 不赚）。

### 路线 B：CUDA 双 N 卡 / CUDA 多卡 —— 代码成熟，本机缺硬件与工具链

- 本机已用本地无 root 的 CUDA 13.2 工具链构建 `build-cuda13/strata`（sm_86, `q4_lite`），完成冒烟与跨后端 hand-over 测试。
- 若未来加第二张 N 卡：层切分 + peer 专家缓存在 CUDA 上是最成熟的路径（上游主要测试平台），
  `docs/MULTI_GPU.md` 的 2×RTX 5090 实测数据（16K prompt 11.2→8.7 s）可参考。
- **结论：本机只有一张 N 卡；双 N 卡仍是纯硬件驱动的选项。**

### 路线 C：CUDA + ROCm 异构混合（MI50 + RTX A3000 同进程）—— 架构级重构，当前不建议

- 需要把 `peer_experts.cpp` 等全程 CUDA API 的代码抽象成后端无关 device 接口，并为跨后端传输
  （HIP→host→CUDA）写新内核路径。`LOCAL_MULTIHW_ASSESSMENT.md` 结论：**风险高、收益未经验证、不建议现在做**。
- 折中方案：`SPLIT_SERVE.md` 的跨品牌 hand-over（RTX 读 prompt + MI50 解码，issue #4000）已作为 opt-in 实现：
  `prefill_backend/decode_backend` 不同时使用 `cross` 会话指纹与每角色引擎程序。实测恢复后 state hash 一致，
  但 RTX A3000 预填充（1203–1280 tok/s）低于调优 MI50（1311–1417 tok/s），交接另加约 0.28 s，
  单请求慢 12%–23%（见 `docs/SPLIT_SERVE.md`）。未做 teacher-forced KL。

### 路线 D：SYCL 统一异构（用 oneAPI 同时驱动 AMD + Intel + NVIDIA）—— 上游已有独立引擎，但定位不同

- `engine/sycl/` 已是一个 201 文件的完整 SYCL 引擎（`STRATA_ENABLE_SYCL`），但它是**面向 Intel Arc**
  的社区移植（`docs/INTEL_ARC.md`），GPU 代码从 SPIR-V 编译，实测平台是 Arc A750 / Pro B65 / B70。
- 关键事实：
  1. SYCL 后端**独立于 CUDA/HIP 构建**，不能与 HIP 引擎叠加；用它等于放弃 gfx906 的全部 16 个
     本地优化内核（那些是 HIP 专属的 `#ifdef STRATA_HIP_GFX906` 代码）。
  2. gfx906（Vega 20）**不在 SYCL 后端的验证/支持列表**里（oneAPI 对 gfx906 的支持本就边缘）。
  3. Intel 集显（Arrow Lake iGPU）未验证；NPU 无任何后端（全仓无 npu/xrt 代码）。
- **结论：SYCL 统一异构是"换引擎"而不是"加并行"，与当前 gfx906 优化路线互斥，投入产出比最差。**

## 3. 推荐路线：分阶段落地

### 阶段 0（现在，零成本）：把已有零件接上电源

1. **保持单卡最优**（当前已完成）：batch=2 + KV 全驻 VRAM + 全部 gfx906 开关，
   `tuning/best.json` 定版。单卡 decode 101-106 tok/s 已是本机硬件上限附近。
2. **运行拓扑探测（已完成）**：`build-906-merged/strata-topo --json --mib 16 --reps 3` 在 gfx906 实测通过：
   mem 804 GB/s、H2D 26.3 / D2H 28.0 GB/s、mapped 25.0/25.8 GB/s、PCIe gen4 x16。未来插卡即有对照基线。
3. **把 P0 零件接进决策的最小切口（已完成第一版）**：新增纯 CPU 工具 `strata-place --topology <topo.json> ...`，
   读取 `strata-topo --json` 的实测 `DeviceSet` 并调用 `plan_layers` / `plan_experts`，打印建议 `--layer-split K1,K2`
   与专家放置预测（以及"额外卡是否划算"的对照）。不打开 GPU、不改执行路径；输出 JSON 可脚本化。
   （下一步：把同样的建议接到主引擎启动期的 `--layer-split auto` 决策里。）

### 阶段 1（第二张同后端卡到位时）：ROCm 层切分 A/B

- 前置：第二张 MI50（或同代 AMD 卡）+ ROCm 7 社区镜像（`mixa3607/rocm-gfx906:7.14`）。
- 步骤：`gpu:[0,1] + layer_split:auto + STRATA_SPLIT_OVERLAP=1` → `docs/MULTI_GPU.md` 的
  4K/16K/32K prefill sweep + decode A/B（全部 ≤32K prompt，遵守用户约定）。
- 验证标准：同口径 `bench/concurrent_ab.py`，聚合吞吐与单流 decode 分别记录，输出一致性用
  draft 命中数逐请求比对（上游标准做法）。
- 预期：prefill 提速（两卡流水）+ 容量翻倍（KV 全驻 batch=4 可行）；decode 预期持平或略升。

### 阶段 2（多卡稳定后）：激活 mgpu P1/P2

- 把 `placement.cpp` 从"决策建议"升级为"执行"：专家分片自动放置（替代 `--expert-cache-device*` 手调）、
  `uniep` 专家并行 dispatch 接入主循环。这一步依赖阶段 1 的实测链路数据校准代价模型。
- `tp/`（MPI+NCCL）仅当跨节点时才需要，单机多卡用不到，**不建议投入**。

### 阶段 3（已做初版验证）：跨后端 hand-over

- 已完成 opt-in 跨后端 hand-over，并用 HTTP 端到端实测；单请求比 MI50 单机慢，暂不作为默认路径。
- 下一步：把 gfx906 的有效内核优化默认开启，并评估向 CUDA 与其它 HIP 卡的可移植部分（见 `docs/GFX906_BRANCH.md`）。

## 4. 明确不做的事（及原因）

| 不做 | 原因 |
|---|---|
| SYCL 统一异构 | 换引擎 = 放弃 16 个 gfx906 优化内核；gfx906 不在 SYCL 验证列表 |
| MI50+RTX 同进程混合 | 后端互斥是硬约束；跨后端重构风险高、收益未验证 |
| NPU 利用 | 无任何后端代码，属全新引擎开发，超出优化范畴 |
| MPI/NCCL 张量并行 | 单机多卡用不到，跨节点才需要；投入产出比低 |
| 纯 env 开关盲测 | 201 个开关已盘点（`LOCAL_MULTIHW_ASSESSMENT.md`），无测量无结论 |

## 5. 本机硬件约束速查（2026-12-17 实测）

- MI50 gfx906 32 GiB（VRAM 34.3 GB 总量，当前全驻模式余量 ~0.6 GiB）
- 卡间链路（若未来双卡）：无 P2P，pinned host bounce，~26.9 GB/s
- RTX A3000 12 GiB：已构建 CUDA 13.2 引擎；预填充 1203–1280 tok/s，低于调优 MI50
- 系统内存 45 GB：当前引擎 RSS 34.6 GiB，available 14 GiB
- 单卡已达成：prefill 1K/4K ≈ 1074/1395 tok/s，decode 101-106 tok/s（KV 全驻），
  4 路并发聚合 86-102 rows/s（batch=2）
