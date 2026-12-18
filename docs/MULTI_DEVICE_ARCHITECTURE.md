# 多设备架构改进方案（Multi-Device Architecture）

**状态**：设计稿 v2（待评审，取代 v1《设备分层架构》）　**日期**：2026-12-18　**关联**：[MULTI_HW_PLAN.md](MULTI_HW_PLAN.md)、[DEVICE_POLICY.md](DEVICE_POLICY.md)、[SECOND_GPU.md](SECOND_GPU.md)、[DISJOINT_EXPERT_CACHE.md](DISJOINT_EXPERT_CACHE.md)

> **v2 变更说明（相对 v1）**：v1 把架构限定为"分层（tier）"——每设备一个队列、按层流水线、前面的设备优先计算。
> 评审意见：调度完全可以并行，架构不应在结构层限定计算形态。v2 因此把"分层"从**架构约束**降级为**策略选项**：
> 架构只保留一个核心概念——**带优先级的设备池（DevicePool）**；"分层计算"、"并行计算"都是调度策略，
> 策略可以替换、可以按场景切换，架构不变。全文已去除"分层"结构性语义。

---

## 0. 一页摘要

当前引擎把"专家/PLE 放在哪个设备、谁负责加载、谁负责预热、谁负责计算"这套逻辑**散落**在
`generate.cpp`（32.5K 行）、`expert_source.cpp`（8K 行）、`expert_cache.cpp`、`remote_experts.cpp`、
`peer_experts.cpp`、`peer_helper_client.cpp`、`hip_peer_helper.cu`、`prefill.cpp`、`verify.cpp`、`ngram.cpp`
等十几个文件里，靠 `expert_cache_remote[3]` 固定三槽、`--device-policy hot-cold[-ple]` 字符串、
551 个 `STRATA_*` 环境变量拼装而成。这直接造成了本轮已修复的那类缺陷：

- **计算在 HIP、加载和磁盘读取却在 CUDA/主机内存**（cuda-hip 会话里 file tier 的 io prefetch / RouterLookahead
  仍在为"没人消费的字节"预热页缓存与跑 router 点积）；
- **只能两设备**（`expert_cache_remote` 是 `std::array<int,3>`，且 `multi_remote` 直接禁用大部分自动策略）；
- **必须手工指定**（`--device-policy cuda-hip` 要人写出 hot/cold/ple 三个角色，`--expert-cache-device1..3` 要人填槽位数）。

本方案引入**多设备架构**：设备是平等的执行单元，按**优先级**排队；模型块（专家、PLE、层）的归属由**放置求解**
在设备池上得出；运行时按**调度策略**把计算分派到设备。**架构与调度策略无关**——分层只是当前首选策略之一。

```
┌────────────────────────────────────────────────────────────────────┐
│  EnginePolicy    用户意图：设备优先级列表、预算、偏好（声明式、少量）  │
├────────────────────────────────────────────────────────────────────┤
│  PlacementSolver 放置求解：设备池 × 内存预算 → 归属表（纯函数、可单测）│
│      复用并扩展现有 mgpu/placement.cpp                               │
├────────────────────────────────────────────────────────────────────┤
│  DevicePool      运行时核心：每设备一个执行器，统一提交/等待/报错      │
│      结构固定；"怎么算"由调度策略决定（策略可替换）                    │
├────────────────────────────────────────────────────────────────────┤
│  DeviceBackend   设备抽象：能力、内存、预热、内核、搬运                │
│      CudaDevice / HipDevice / CpuDevice（实现同一接口）              │
└────────────────────────────────────────────────────────────────────┘
        ▲ 每层只依赖下一层的接口；DevicePool 不感知调度策略的具体形态
```

**核心不变量**：
1. 上层永远不知道"设备是 CUDA 还是 HIP"，只认识 `DeviceBackend*`；
2. **设备优先级列表（`DeviceOrder`）是唯一的结构性输入**；"谁先算"、"怎么算"是策略，不是架构；
3. 放置表（`PlacementTable`）是**唯一**的归属真相，任何"该谁算"的判断都查它，不允许散落 `if (peer_helper)`；
4. 每个设备**自己负责**自己的内存预热/缓存/搬运，上层只声明"我要这个块常驻在我这"；
5. **架构不限定计算形态**：分层、并行、混合都是策略；切换策略不改架构、不改放置表；
6. 无 hip / 无 helper / 单设备时，系统**逐位等价**于现有 `cuda-cpu` 默认路径（零回归）。

---

## 1. 现状盘点（问题根因）

### 1.1 设备表示：三套并存、互不认识

| 表示 | 位置 | 问题 |
|---|---|---|
| `DeviceInfo`（CUDA 视角） | `core/device.hpp` | 只有 CUDA 字段（cc_major、multi_processor_count），HIP 靠 `arch` 字符串硬塞 |
| `mgpu::DeviceInfo`（拓扑探测） | `mgpu/device_set.hpp` | 有 `Backend{Cuda,Hip,Sycl,Metal}`，但**只用于探测**，不参与执行 |
| `expert_cache_remote[3]`（执行层） | `generate.cpp:1140` | 固定 3 槽，`int` 表示"槽位数"，语义是"第几块 CUDA 卡"，与设备种类无关 |

**后果**：`device.hpp` 的 `DeviceInfo` 无法描述 HIP helper；`mgpu` 探测到的能力没有进入执行路径；
执行层只能硬编码"CUDA0 热、CUDA1..3 或 HIP helper 冷"。

### 1.2 专家放置：五条互斥路径

| 路径 | 入口 | 计算设备 | 加载/预热 |
|---|---|---|---|
| GPU 命中路径 | `ExpertCache` + `expert_pool_dispatch_multi` | CUDA0 | `fill_slot_blocking`（同步拷贝） |
| CPU 池 | `ExpertPool` + `blob()` | CPU | `FileExpertSource`/`ArenaExpertSource` 预读 |
| CUDA1..3 helper | `RemoteExperts`（非 peer） | CUDA 卡 | `fill_slot_blocking` 经 `source.blob()` |
| HIP peer helper | `RemoteExperts`（`peer_helper_`）+ `peer::` | **HIP 子进程** | helper 自己 `hipMemcpy` |
| PCIe 共享 | `GpuPlanSink` / `pcie_share` | CUDA0 读 pinned RAM | `device_alias` |

**后果**：
- `cold_mode`（0/1/2/3/4）在 `expert_pool_dispatch_multi` 里用 `#if` 与 `if` 区分五条路径，
  零拷贝（mode 4）的 `zc_roles` 把"整层 blob 大小"记进 `file_read_bytes_`，造成 9–19 GB/请求的统计假象；
- `RemoteExperts::open` 的 `peer_helper_` 分支把**所有**非 resident 专家一次性标 `peer_holds_`，
  但 `peer_holds_` 之后**不再更新**，adaptive tier 换入/换出专家时覆盖判据会失真（本轮已用实时 `holds()` 查询修补）；
- PLE 的放置是**第六套**逻辑：`ple_set_remote_hooks` 全局函数指针 + `PleTable::gather_batch` 里的 `if (g_ple_remote_gather)`，
  与专家放置完全解耦，导致"专家在 HIP、PLE 在 CPU"这类组合要靠 `--ple-device` 单独指定。

### 1.3 配置体系：字符串 + 环境变量

`--device-policy hot-cold[-ple]` 是一个**位置编码的字符串**（`generate.cpp:4767-4896`），
解析后通过 `policy_env()` 写回 `setenv`，再由下游 20+ 处 `getenv("STRATA_*")` 读取。
`expert_cache_remote_auto[3]`、`expert_cache_remote_placement`、`STRATA_DISJOINT_ADAPT`、
`STRATA_HIP_HELPER_PLE`、`STRATA_PREFILL_CPU_SHARE`……彼此交叉，没有单一真相。

**后果**：新增一种设备组合（如"CUDA0 热 + CUDA1 冷 + CPU 兜底"）需要改 5+ 处字符串解析与 env 协商。

### 1.4 已有但未被利用的资产

`engine/src/mgpu/` 已经写好了**纯 CPU、可单测**的放置规划器（`engine/tests/mgpu/placement_test.cpp` 覆盖）：
- `device_set.hpp`：`Backend{Cuda,Hip,Sycl,Metal}` + 实测带宽/延迟/链路；
- `placement.hpp/cpp`：`plan_experts()` 代价模型（`t_window = Σ max(t_primary, t_peer+xfer, t_host)`），
  `Capacity first` 填充 + 加权轮询分配，`Exact::{Rows,OrderedPartials,SumPartials}`；
- `transport.hpp`：`PeerCopy / HostStaged / Doorbell` 三种传输选择。

**但这些零件没有接入主引擎**（`cmake/backends/mgpu.cmake` 注释："phase P0: nothing in the engine calls it yet"）。
本方案的核心思路是**把 mgpu 的规划器提升为放置求解层，把 expert_source/expert_cache 封装为设备后端**，而不是再发明一套。

---

## 2. 设计目标与约束

### 2.1 目标（对应用户四点 + v2 新增一点）

| # | 目标 | 验收标准 |
|---|---|---|
| G1 | **设备与能力抽象** | 新增一种设备只需实现 `DeviceBackend` 接口，不改上层 |
| G2 | **CUDA / HIP / CPU 三种设备实现** | 同一套代码在 `cuda-cpu`、`cuda-hip`、`hip-cpu`、`cuda-hip-cpu` 下均可运行 |
| G3 | **设备池 + 优先级 + 内存预算** | 用户只给"设备优先级列表 + 预算"，放置由引擎自动求解；前面的设备优先获得内存与预热 |
| G4 | **专家/PLE 多设备 + 自动溢出** | 设备列表前部内存不足时，自动拆分到后部设备；每设备自管预热 |
| G5 | **架构与调度策略无关**（v2 新增） | 切换"分层/并行/混合"策略不改架构、不改放置表；至少两种策略可在同一构建中运行 |

### 2.2 硬约束（不可违背）

| # | 约束 | 原因 |
|---|---|---|
| C1 | **单后端构建** | CUDA/HIP/SYCL/Metal 一次构建只启用一个（`MULTI_HW_PLAN.md` 1.1）；跨后端只能走"进程内接口"或"子进程"，不能直接调对方内核 |
| C2 | **零回归** | 无 hip / 无 helper / 单设备时，行为与输出与现有 `cuda-cpu` 默认路径**逐位一致** |
| C3 | **机制化** | 所有"默认值自动决策"必须是**纯函数 + 单元测试**（沿用 `low_vram_rules.hpp` 模式），显式配置恒优先 |
| C4 | **不破坏现有 env** | 551 个 `STRATA_*` 中已被调优覆盖的（`tuning/*.json`）必须继续生效；新机制只新增，不改语义 |
| C5 | **gfx906 特例保留** | `STRATA_HIP_GFX906` 的 16 个本地优化内核不得因抽象而失效 |
| C6 | **策略可插拔**（v2 新增） | 调度策略实现 `SchedulerPolicy` 接口即可注册；新增策略不改 `DevicePool` 与放置表 |

---

## 3. 核心抽象（DeviceBackend）

### 3.1 接口定义

新增 `engine/include/strata/core/device_backend.hpp`：

```cpp
namespace strata::core {

/// 设备种类。上层只认这个枚举，不认 CUDA/HIP。
enum class DeviceKind { Cuda, Hip, Cpu, Metal, Sycl, Unknown };

/// 设备能力（探测得到，运行期不变）。
struct DeviceCaps {
    DeviceKind kind = DeviceKind::Unknown;
    int ordinal = -1;                 // 运行时编号（cudaSetDevice / hipSetDevice 的参数）
    std::string name;                 // "NVIDIA GeForce RTX A3000" / "gfx906" / "x86_64"
    uint64_t mem_total = 0;           // 该设备的可用内存总量（VRAM 或 RAM）
    uint64_t mem_reserve = 0;         // 引擎自留（上下文、staging、驱动开销）
    double mem_bw_gbps = 0;           // 实测内存带宽（mgpu 探测）
    double link_gbps = 0;             // 到 primary 的链路带宽（0 = 本地）
    int compute_units = 0;            // SM / CU / 物理核数
    double clock_ghz = 0;
    bool unified = false;             // UMA（iGPU 与主机共享内存）
    std::string arch;                 // "sm_120" / "gfx906" / ""
    std::vector<std::string> features;// ["q8_1_expert","hadamard","ple_iq4nl",...]
};

/// 设备内存块句柄（不透明）。
using DeviceBlock = void*;

/// 一个设备后端。所有设备实现这个接口；上层通过它操作设备，不直接调 CUDA/HIP。
class DeviceBackend {
public:
    virtual ~DeviceBackend() = default;

    // ---- 能力与内存 ----
    virtual const DeviceCaps& caps() const = 0;
    virtual uint64_t free_bytes() = 0;              // 当前可用（cudaMemGetInfo / sysinfo）
    virtual bool reserve(uint64_t bytes) = 0;       // 预留（放置求解用，不真正分配）
    virtual void release(uint64_t bytes) = 0;

    // ---- 内存生命周期（每设备自管）----
    virtual DeviceBlock alloc(uint64_t bytes) = 0;
    virtual void free_block(DeviceBlock) = 0;
    virtual bool copy_h2d(DeviceBlock dst, const void* src, uint64_t bytes) = 0;
    virtual bool copy_d2h(void* dst, DeviceBlock src, uint64_t bytes) = 0;
    virtual const void* device_alias(DeviceBlock) { return nullptr; }  // GPU 可读的 pinned 地址

    // ---- 预热（每设备自管）----
    /// 把 `blocks` 的内容预热到"最快可算"状态：GPU 预热 VRAM 缓存，CPU 预热页缓存/pinned。
    /// 这是"设备自己负责预热"的落点；上层只声明"这些块归我"。
    virtual void warm(const std::vector<DeviceBlock>& blocks) { (void) blocks; }
    /// 是否支持零拷贝计算（CPU mmap / UMA GPU）。
    virtual bool zero_copy_compute() const { return false; }

    // ---- 计算 ----
    /// 在本设备上计算一批专家。`job` 描述 (activation, expert ids, weights, out)。
    /// 返回 false 表示本设备不能算（能力不足），调度器会回退到设备池中的其他设备。
    virtual bool compute_experts(const ExpertJob& job, std::string& err) = 0;
    /// 计算 PLE 行 gather（可选能力；不支持则返回 false）。
    virtual bool gather_ple_rows(const PleJob& job, std::string& err) { (void) job; (void) err; return false; }

    // ---- 流与同步 ----
    virtual void* stream() = 0;
    virtual void sync() = 0;
    virtual bool record_event(void** ev) = 0;
    virtual bool wait_event(void* ev) = 0;
};

} // namespace strata::core
```

### 3.2 三个实现

| 实现 | 文件 | 说明 |
|---|---|---|
| `CudaDevice` | `engine/src/core/device_cuda.cpp` | 包装现有 `device.hpp` + `expert_cache.cpp` 的 CUDA 逻辑；`compute_experts` 调 `native_moe` / `moe_hit_grouped` 内核 |
| `HipDevice` | `engine/src/core/device_hip.cpp` | **两种形态**：(a) 同进程 HIP 构建（`STRATA_USE_HIP`）直接调 HIP 内核；(b) 跨进程 helper（现有 `peer_helper_client`）通过共享内存代理 |
| `CpuDevice` | `engine/src/core/device_cpu.cpp` | 包装 `ExpertPool` + `FileExpertSource`/`ArenaExpertSource`；`zero_copy_compute()=true`（mmap） |

**关键设计**：`HipDevice` 的跨进程形态（b）把现有 `peer_helper_client.cpp` 的共享内存协议封装成
`DeviceBackend` 接口，**上层不再感知"helper 是子进程"**。这解决了"计算在 HIP、加载在 CUDA"的不一致：
加载（`copy_h2d`）和预热（`warm`）都由 `HipDevice` 自己在 helper 进程内完成。

### 3.3 设备注册表

新增 `DeviceRegistry`（单例），启动时枚举所有可用设备并按优先级排序：

```cpp
class DeviceRegistry {
public:
    static DeviceRegistry& instance();
    /// 枚举：CUDA 设备（本进程）+ HIP 设备（本进程或 helper 子进程）+ CPU 池。
    /// 返回按 `priority` 排序的设备列表（用户指定的顺序优先）。
    std::vector<DeviceBackend*> enumerate(const DeviceOrder& order);
    DeviceBackend* find(DeviceKind kind, int ordinal);
private:
    std::vector<std::unique_ptr<DeviceBackend>> owned_;
};
```

`DeviceOrder` 是用户意图的结构化表达（见第 6 节），替代 `--device-policy` 字符串。

---

## 4. 放置求解（PlacementSolver）

### 4.1 复用 mgpu/placement.cpp

现有 `plan_experts()` 已经是纯函数代价模型，**直接复用**，只做三处扩展：

1. **输入扩展**：`PlanInput` 增加 `ple_bytes`（PLE 表大小）与 `ple_capable`（每设备是否支持 PLE gather）；
2. **输出扩展**：`Placement` 增加 `ple_owner`（PLE 表归属设备）与 `warm_order`（每设备的预热顺序）；
3. **约束扩展**：`PlanOptions` 增加 `device_order`（用户优先级列表）与 `min_free_per_device`（每设备必须留的余量）。

### 4.2 放置表（唯一真相）

```cpp
struct PlacementTable {
    // 每 (layer, expert) 的归属设备索引（-1 = SSD/文件兜底）
    std::vector<int8_t> expert_owner;          // [n_layers * n_experts]
    // 每层的 PLE 归属（PLE 是整表，通常单设备）
    int ple_owner = -1;
    // 每设备的预热块列表（启动时按此预热）
    std::vector<std::vector<DeviceBlock>> warm_plan;
    // 预测的窗口耗时（诊断用）
    double est_window_ms = 0;

    int owner(int layer, int expert) const { return expert_owner[layer * n_experts + expert]; }
    bool is_local(int device, int layer, int expert) const { return owner(layer, expert) == device; }
};
```

**所有"该谁算"的判断都查 `PlacementTable::owner()`**，禁止再写 `if (peer_helper)` / `if (multi_remote)`。

**注意（v2）**：放置表只回答"**块归谁**"，不回答"**什么时候算、怎么算**"——后者是调度策略的事。
现有 `mgpu` 的 `Tier` 结构（`Primary/Peer/PinnedRam/Ssd`）在实现时改名为 `Slot`（或保留名字但注释为
"存储位置类别"），避免"层"语义渗入新架构。

### 4.3 溢出机制（G4）

放置求解遵循用户设备列表顺序：
```
for device in device_order:          # 前面的设备优先获得内存
    budget = device.free_bytes() - device.mem_reserve - other_overhead
    pick = hottest_pairs_not_yet_placed().take_while(fits_budget(budget))
    placement.assign(pick, device)
# 剩余专家 → 队尾设备 / CPU / SSD 兜底
```
- **前面的设备内存不足时，剩余专家自动落到后面设备**（不是"拆分单个专家"，而是"剩余专家整体后移"——
  专家是原子单位，拆分单个专家会破坏 `moe_combine` 的加权顺序，代价远高于收益）；
- PLE 表同理：先给队首能容纳它的设备，容纳不下则给下一个，都容纳不下则回退到 CPU/SSD；
- **拆分粒度**：若连队尾设备都装不下全部剩余专家，则按 `plan_experts` 的 `mass`（路由概率）
  把最冷的专家留在 SSD（`FileExpertSource` 按需读），这是现有 `cold_mode=4` 零拷贝路径的语义。

### 4.4 与现有 `auto_cache_slots` 的关系

`low_vram_rules.hpp` 的 `auto_cache_slots` / `l3_pf_auto_default` / `file_tier_pf_auto_default` **保留**，
作为放置求解后的**细化规则**（例如"某设备缓存槽位数"、"file tier 是否预读"）。
放置求解决定"专家归谁"，这些规则决定"归我的专家怎么加载"。两者是**先后**关系，不冲突。

---

## 5. 运行时核心（DevicePool）与调度策略

### 5.1 DevicePool：结构固定，策略可换

`DevicePool` 是运行时唯一核心，**只定义结构**：每设备一个执行器，统一提交、等待、报错。
"一个 decode 窗口里谁先算、怎么算"由**调度策略**（`SchedulerPolicy`）决定：

```cpp
/// 一个调度策略：决定一个窗口内各设备执行器如何组织与提交。
/// 实现此接口即可注册新策略；DevicePool 与放置表不感知策略细节（约束 C6）。
class SchedulerPolicy {
public:
    virtual ~SchedulerPolicy() = default;
    /// 给定本窗口的 (layer, expert) 任务集与放置表，产出每个设备的执行计划。
    /// 计划 = 该设备的任务列表 + 提交顺序 + 等待语义（是否等其它设备）。
    virtual Plan plan_window(const WindowJobs& jobs,
                             const PlacementTable& table,
                             const std::vector<DeviceBackend*>& pool) = 0;
    virtual const char* name() const = 0;
};

class DevicePool {
public:
    explicit DevicePool(std::vector<DeviceBackend*> devices,
                        std::unique_ptr<SchedulerPolicy> policy);

    /// 一个 decode 窗口的入口（替代 expert_pool_dispatch_multi 的设备分派部分）。
    /// 把任务交给当前策略求计划，然后逐设备提交；结果仍按 router 顺序落回 parts。
    void dispatch_window(const float* x, const int32_t* ids, int64_t n_tok, int64_t k,
                         float* out, NativeArithmetic arith);

    /// PLE 行 gather（按 ple_owner 分派；策略可决定是否需要搬运）。
    bool gather_ple(const uint32_t* rows, size_t n_tokens, float* out);

    /// 启动预热：每设备按自己的 warm_plan 自管预热（与策略无关）。
    void warm_all();
};
```

### 5.2 不变量：分派结果按 router 顺序落回

现有 `expert_pool_dispatch_multi` 的核心是"**按 router 索引分派，各设备算自己持有的，结果按 router 顺序落回 `parts`**"。
任何策略都必须保留这个不变量：`parts` 缓冲区布局不变（`n_tok × k × n_embd`，按 router 顺序），
每行的生产者从"GPU 或 CPU"变成"设备池里的某一个"，`moe_combine` 完全不用改。

### 5.3 调度策略库（策略是配置，不是架构）

| 策略 | 名称 | 行为 | 适用场景 |
|---|---|---|---|
| 分层策略 | `layered`（默认） | 按设备优先级顺序逐设备提交：队首设备先算，算完再下一台；前面设备内存优先 | 当前 cuda-hip 会话的既定形态 |
| 并行策略 | `parallel` | 所有设备的执行器同时提交，最后统一等待；各设备按放置表各算各的 | 链路快、设备间无强依赖时 |
| 混合策略 | `hybrid` | 队首设备优先 + 其余设备并行补位（队首等待时其它设备已开始） | 折中；未来按实测自动切换 |

**策略选择**：`--scheduler layered|parallel|hybrid`（默认 `layered`，与当前行为一致）；
无该参数时行为与现状逐位一致。策略之间**共享同一放置表与同一 DevicePool**，切换零成本。

> **v2 要点**：v1 的 `TierScheduler`（每设备一个队列 + 按层流水线）在这里降级为 `layered` 策略的一种实现。
> 架构层不再有"每设备一个队列"的结构性承诺——队列/执行器的组织方式属于策略内部细节。

### 5.4 预热（每设备自管，与策略无关）

启动时 `DevicePool::warm_all()` 调用每设备的 `warm()`：
- `CudaDevice::warm`：把归属专家 `fill_slot_blocking` 进 VRAM 缓存（现有逻辑）；
- `HipDevice::warm`（同进程）：`hipMemcpy` 进 VRAM；（跨进程）：通知 helper 子进程自己加载；
- `CpuDevice::warm`：`madvise(MADV_WILLNEED)` / `readahead` 预热页缓存，或 `mlock` pinned（现有 `ArenaExpertSource` 逻辑）。

**运行期补热**：adaptive tier 换入专家时，调用**目标设备**的 `warm()`，而不是全局的 `fill_slot_blocking`。
这解决了"adaptive tier 换入 HIP 持有的专家时，预热走 CUDA 路径"的不一致。

---

## 6. 配置体系（EnginePolicy）

### 6.1 结构化意图（替代字符串）

```cpp
struct DevicePolicySpec {
    std::vector<std::string> device_order;   // ["cuda:0", "hip:0", "cpu"]，空 = 自动探测排序
    int64_t expert_budget_gib = -1;          // -1 = 自动（按每设备 free_bytes）
    int64_t ple_budget_gib = -1;
    bool allow_cpu_fallback = true;          // 队尾设备装不下时是否允许 CPU 兜底
    bool allow_ssd_fallback = true;          // 是否允许 SSD 兜底（cold_mode=4 零拷贝）
    std::string placement_hint;              // "capacity_first" | "latency_first"（默认 capacity_first）
    std::string scheduler;                   // "layered" | "parallel" | "hybrid"（默认 layered）
};
```

### 6.2 向后兼容

- `--device-policy cuda-hip` **继续可用**：解析成 `DevicePolicySpec{device_order=["cuda:0","hip:0"]}`；
- `--expert-cache-device1 N` **继续可用**：作为 `device_order` 里对应设备的显式预算；
- 所有 `STRATA_*` env **语义不变**，新机制只读取它们，不改写它们；
- **新增** `--device-order "cuda:0,hip:0,cpu"` 与 `--scheduler` 作为推荐入口（声明式，可扩展到 N 设备、任意策略）。

### 6.3 自动探测（G3）

无 `--device-order` 时，`DeviceRegistry::enumerate` 按以下规则自动排序：
1. 本进程 CUDA 设备（按 `cudaMemGetInfo` free 降序）；
2. 本进程 HIP 设备（同后端构建时）或 helper 子进程可服务的 HIP 设备；
3. CPU 池（永远最后，作为兜底）；
4. 每设备 `mem_reserve` 扣除上下文/staging/驱动开销（复用 `auto_cache_slots` 的 reserve 逻辑）。

---

## 7. 迁移路线（分四阶段，每阶段独立可验证）

### 阶段 A：抽象层落地（不改行为）

- 新增 `device_backend.hpp` + `CudaDevice` / `CpuDevice` / `HipDevice`（同进程形态）；
- `DeviceRegistry::enumerate` 只读取现有 `device.hpp` 信息，**不调用任何新内核**；
- **验收**：`cuda-cpu` / `hip-cpu` 默认路径的输出与基线**逐位一致**（用 `bench/parity` 校验）。

### 阶段 B：放置表接入（替换散落判断）

- 新增 `PlacementTable`，启动时用 `mgpu::plan_experts` 求解（输入从现有 `expert_profile` 与 `auto_cache_slots` 构造）；
- `expert_pool_dispatch_multi` 的 `kind[]`（-1 CPU / 0 VRAM / 1 PCIe）改为查 `PlacementTable::owner()`；
- **验收**：`cuda-hip` 会话的专家归属与现有 `peer_holds_` **一致**；`helpers_complete_cold` 判据由 `PlacementTable` 直接给出，不再需要 `file_tier_pf_auto_default` 的启发式。

### 阶段 C：设备池与策略统一（N 设备）

- 新增 `DevicePool` + `SchedulerPolicy` 接口 + `layered` 策略（即 v1 的 TierScheduler 语义），
  替换 `expert_pool_dispatch_multi` 的设备分派部分；
- `RemoteExperts` 的 `peer_helper_` 分支封装为 `HipDevice`（跨进程形态）；
- PLE 的 `g_ple_remote_gather` 全局钩子改为 `PlacementTable::ple_owner` + `DevicePool::gather_ple`；
- **验收**：`cuda-hip` / `cuda-hip-cpu` 输出与基线一致；新增 `cuda:0,hip:0,cpu` 三设备组合可运行；
  `--scheduler parallel` 在双 GPU 上可运行（性能允许时输出一致）。

### 阶段 D：配置与文档

- `--device-order` / `--scheduler` 入口 + `DevicePolicySpec` 解析；
- 更新 `DEVICE_POLICY.md` / `SECOND_GPU.md` / `MULTI_GPU.md`；
- 移除已废弃的 `--device-policy` 字符串解析（保留一个版本的过渡期）。

---

## 8. 测试与验证

| 测试 | 类型 | 内容 |
|---|---|---|
| `placement_test.cpp`（已有） | 单元 | `plan_experts` 代价模型，合成拓扑 |
| `device_backend_test.cpp`（新） | 单元 | `DeviceRegistry::enumerate` 在无 GPU / 单 GPU / 双 GPU 下的排序 |
| `placement_table_test.cpp`（新） | 单元 | `owner()` 查询与 `peer_holds_` 等价性 |
| `device_pool_test.cpp`（新） | 单元 | `dispatch_window` 的分派正确性（mock 设备 + mock 策略） |
| `scheduler_policy_test.cpp`（新） | 单元 | `layered` / `parallel` / `hybrid` 三种策略对同一任务集的提交顺序与等待语义 |
| `parity_cuda_cpu`（已有） | 回归 | `cuda-cpu` 输出逐位一致 |
| `parity_cuda_hip`（已有） | 回归 | `cuda-hip` 输出与基线一致 |
| `bench/run_ab.sh` | 性能 | 16K prompt / 1000 decode A/B，确认无回退 |

**零回归门禁**：阶段 A/B/C 每阶段结束前，`cuda-cpu` 与 `cuda-hip` 两个默认路径的
`bench/concurrent_ab.py` 结果不得劣于基线 1%。

---

## 9. 风险与对策

| 风险 | 等级 | 对策 |
|---|---|---|
| gfx906 特例内核被抽象层吞掉 | 高 | `HipDevice` 保留 `STRATA_HIP_GFX906` 分支；`features` 字段显式声明能力，缺能力时回退 |
| 跨进程 helper 的 `DeviceBackend` 封装引入延迟 | 中 | 共享内存协议不变，只改封装层；阶段 C 前用 `peer_helper_client` 基线对比 |
| 放置求解在启动期耗时过长 | 低 | `plan_experts` 是 O(n_pairs × n_devices)，10240 对 × 4 设备 < 1 ms；预热才是耗时大头，已有异步机制 |
| 新增 `--device-order` 与旧 `--device-policy` 冲突 | 低 | 同时给出时以 `--device-order` 为准，并打印警告 |
| 551 个 env 中部分依赖旧的散落判断 | 中 | 阶段 B 保留所有旧 env 的读取点，只把"决策"集中到 `PlacementTable`；旧 env 作为 override 注入 |
| 策略切换导致输出不一致（v2 新增） | 中 | 所有策略必须遵守 5.2 的 router 顺序不变量；`scheduler_policy_test` 用同一放置表对比三策略的输出一致性 |

---

## 10. 明确不做的事

| 不做 | 原因 |
|---|---|
| 拆分单个专家到多设备 | 破坏 `moe_combine` 加权顺序；专家是原子单位，代价 > 收益 |
| 用 SYCL 统一 CUDA+HIP | 换引擎 = 放弃 gfx906 优化内核（`MULTI_HW_PLAN.md` 路线 D 结论） |
| 把 `mgpu` 的 `Transport` Doorbell 模式落地 | P0 stub，依赖 #7310 评审，本方案不涉及 |
| 引入 MPI/NCCL 张量并行 | 单机多卡用不到（`MULTI_HW_PLAN.md` 阶段 2 结论） |
| 重写 `expert_source.cpp` 的 IO 层 | `FileExpertSource`/`ArenaExpertSource` 的 mmap/pinned 逻辑成熟，只封装不改 |
| 在架构层固定"分层"或"并行"（v2 新增） | 计算形态是策略；架构只定义设备池与放置表，策略可替换（G5/C6） |

---

## 11. 与现有文档的关系

- **[MULTI_HW_PLAN.md](MULTI_HW_PLAN.md)**：本方案是其"阶段 2：激活 mgpu P1/P2"的**具体设计**，
  但把范围从"多卡同后端"扩展到"异构多设备 + PLE + 自动溢出"；
- **[DEVICE_POLICY.md](DEVICE_POLICY.md)**：本方案的 EnginePolicy 配置层是其超集，旧 policy 字符串继续可用；
- **[SECOND_GPU.md](SECOND_GPU.md)**：`--expert-cache-device1..3` 继续可用，映射到 `DevicePolicySpec` 的显式预算；
- **[DISJOINT_EXPERT_CACHE.md](DISJOINT_EXPERT_CACHE.md)**：`STRATA_DISJOINT_ADAPT` 的"helper 持有的专家不交换"
  规则由 `PlacementTable::owner()` 天然表达，不再需要独立的 env 协商。

---

## 12. 下一步行动

1. **评审本方案**（重点：DevicePool/SchedulerPolicy 的接口边界是否清晰；G5"策略无关"是否落实；阶段划分的回归门禁是否足够）；
2. 若通过，从**阶段 A**开始：新增 `device_backend.hpp` + 三个实现 + `DeviceRegistry`，不改任何现有行为；
3. 阶段 A 完成后跑 `parity_cuda_cpu` / `parity_cuda_hip` 确认零回归，再进入阶段 B。

**预计工作量**：阶段 A ~2 天，阶段 B ~3 天，阶段 C ~5 天（含两种策略），阶段 D ~2 天（含文档与测试）。