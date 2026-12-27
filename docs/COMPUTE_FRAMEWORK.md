---
title: 调度视角计算流程与规划框架
status: current
updated: 2026-12-27
---

# 计算框架与调度规划

本文从调度视角梳理当前推理计算流程、问题与新的 `strata::compute` 调度框架。框架本身与模型无关，当前
Qwen4-35B-A3B 只是通过 `model_spec_from_geometry` 适配器接入；多路请求与多设备在规划层是一等概念，
内核保持不变。

## 1. 当前计算流程（调度视角）

### 1.1 请求级流程

```
prompt tokens
   │  plan: chunked prefill（按 token 预算切块）
   ▼
Prefill  ──► 建立每层状态（PagedKv 层写 KV/索引池；Recurrent 层初始化 GDN state+conv history）
   │
   ▼
decode round（自回归循环）
   ├─ Draft（可选：DFlash2 / MTP 先生成候选窗口）
   ├─ Verify（可选：anchor + 草稿作为一个多行窗口一次前向）  或 单 token Decode（captured graph）
   ├─ 采样 / 接受-拒绝 / commit（写回 KV、GDN state，推进 pos）
   └─ lm_head + sample ──► next token
```

### 1.2 单层（block）执行阶段

每层固定为 7 个阶段（`LayerStage`，同时对应 timing slot 0..6）：

| slot | 阶段 | 内容 |
| --- | --- | --- |
| 0 | `GrAttnRead` | 读/混合残差流（超连接 gated residual） |
| 1 | `Mixer` | mixer：Recurrent（GDN：qkv/gate + 递推 + state 提交）或 PagedKv（QSA：K/V + indexer + 注意力） |
| 2 | `GrAttnWrite` | 写回注意力结果 |
| 3 | `GrFfnRead` | 读 FFN 前残差 |
| 4 | `Router` | 路由 logits → softmax/top-k/renormalize，并准备共享专家 |
| 5 | `Combine` | 专家输出加权合并 + 共享专家 gate |
| 6 | `GrFfnWrite` | 写回 FFN 结果 |

`block_layer_pre` 允许按 `half`（0 全量、1 mixer 半、2 FFN 前+router 半）或 `stage_prefix=1..5`
只执行前若干阶段，供 graph capture、分阶段 profiling 和流水切分使用。

### 1.3 资源调度要点

- **每层状态**：QSA 层持有 paged KV（按 cell 页表索引，带 indexer 池）；GDN 层持有独立的 recurrent state
  slice 与 conv history。它们的全局 ordinal 决定在 session 状态数组中的位置。
- **专家分流**：热专家常驻 VRAM cache，冷专家经 doorbell 交由 CPU/侧池计算；decode 的专家计算与专家搬运
  在不同流/线程上重叠。
- **图捕获/重放**：decode 单 token 走按层捕获的 graph；verify 窗口走多行图；prefill 走分块路径。
- **多路请求**：批量槽位（batch slot）共享 session arena，但每个请求有各自的 KV/状态 slot、位置与阶段
  （prefill / decode / verify）。
- **多设备**：当前代码中已有 layer split、peer expert 等实现，但"哪个 stage/row 在哪个设备、依赖谁"没有
  统一描述。

### 1.4 当前问题

1. 调度事实分散：`is_qsa_layer`、层区间与 ordinal（`layer_lo / qsa_interval`、`qsa_ord0`）在
   `session.cpp` 多处重复计算；块阶段开关是 `layer.cpp` 内的 5 个布尔表达式；阶段名在 `generate.cpp`
   再抄一份；没有统一的模型描述。
2. 模型耦合：现有几处代码假设 Qwen4 的 stride 模式（`layer % qsa_interval == interval - 1`）与
   layer-1 PLE，换模型或换混合布局需要改调度代码。
3. 多路/多设备隐含在宿主逻辑中：没有可单测的 batch tick 规划、行预算、verify 窗口分配、按设备展开和
   流水依赖。
4. 难以脱离设备回归测试：调度错误只能在完整模型运行中暴露。

## 2. 新框架：`strata::compute`

头文件：`engine/include/strata/compute/plan.hpp`，实现：`engine/src/engine/scheduler/plan.cpp`。纯宿主逻辑，
不调用设备、不启动内核。

### 2.1 模型描述（模型无关）

```cpp
enum class StateKind { None, Recurrent, PagedKv };
enum class LayerHook { None, Ple = 1u << 0 };

struct LayerSpec { StateKind state; uint32_t hooks; };
struct ModelSpec {
    int64_t layers;
    std::vector<LayerSpec> per_layer;   // 可缺省，回落到 default_layer
    LayerSpec default_layer;
    int64_t hidden, vocab, experts, experts_used;
};
```

- 稠密 transformer：所有层 `PagedKv`；纯 SSM/线性注意力：所有层 `Recurrent`；混合模型：任意
  `per_layer` 列表，无状态层用 `None`。
- `ModelTopology` 预计算前缀和，O(1) 给出每层的 `StateKind`、同类状态中的**全局 ordinal** 与 hooks。
- `model_spec_from_geometry` 只是当前引擎 `ModelGeometry` 的适配器：按 `qsa_interval` stride 生成
  `PagedKv/Recurrent`，默认把 PLE hook 放在 layer 1（可传 `ple_layers` 覆盖或清空）。

### 2.2 块阶段与掩码

`LayerStage` / `pre_stage_mask(half, stage_prefix)` / `post_stage_mask()` / `stage_name()` 作为执行、
图捕获与 timing 的统一来源；`block_layer_pre` 与 `generate.cpp` 的 stage 名称已改为从这里取。

### 2.3 单轮计划 `RoundPlan` 与请求行 `RowSpan`

```cpp
struct RowSpan { RequestId request; SlotId slot; int64_t pos0, rows, row0; };

struct RoundPlan {
    RoundKind kind;             // Prefill / Decode / Verify / Draft
    DeviceId device;
    int64_t pos0, rows;
    int64_t layer_lo, layer_hi;
    std::vector<DeviceId> depends_on;
    std::vector<RowSpan> spans;
};
```

- 一个 `RoundPlan` 对应一个 executor 在一条计算流上执行的一轮；`spans` 把每一批行映射回请求、KV/状态
  slot、请求内位置与该行在批次中的偏移（`row0`）。
- 单请求辅助函数：`plan_prefill_chunks`、`plan_decode_round`、`plan_verify_round`、`plan_draft_round`；
  verify 行数 = `1 + drafts`，受 `max_window` 限制。

### 2.4 运行时分层（当前实现）

- **模型/图/计算模块**：`strata::model` 为单一模型描述源；`strata::graph` 提供整模型规范图与张量槽校验；
  计算块已统一迁入平级计算模块 `engine/src/modules/<id>/`（`gated_deltanet`、`sparse_attention`、
  `mixture_of_experts`、`shared_expert`、`hyper_connection`、`per_layer_embedding`、`feed_forward`、`gemm`、
  `quantization`、`elementwise`、`sampler`、`speculative_decoding`、`qwen4`），层编排由 `qwen4` 模型模块内部管理；
  `strata::compute::op_binding` 把每个 `OpKind` 静态绑定到模块/计算块与 pre/external/post 位置。
- **执行器**：`qwen4` 模块私有的 `exec::BlockRunner` 构造时构建并校验模型图与绑定，按层扫描 `OpNode` 推导
  `LayerStagePlan`（pre/post 阶段掩码、PLE、外部专家），`pre/post/block` 由该图计划驱动并跳过空阶段；
  `qwen4` 的 `block_layer_pre/post` 接受显式阶段掩码，兼容原有 `half/stage_prefix` 调用；块调用经统一模块接口
  `strata::module::invoke` 路由到对应模块 `compute`。
- **内存所有权**：`memory::WeightStore`、`memory::KvStore`、`memory::Workspace`（owner）与 `WorkspaceView`（view）
  表达独占/借用生命周期；`SessionState` 保存其切分 arena 的视图，`qwen4` 的 `generate.cpp` 会话 arena 由
  `Workspace` 持有。
- **策略**：`qwen4` 模块私有的 `RuntimeConfig::resolve` 从命名 preset（`PolicyPresetProfile`，覆盖 selector/prefill/
  schedule/memory/spec）取默认规则表，再由环境变量逐项覆盖；通用 prefill/selector 调度策略位于
  `include/strata/scheduler/`，模型调优头位于 `src/modules/qwen4/include/strata/core/`。
- **文件组织**：`qwen4` 模型编排（`layer`/`session`/`verify`/`dflash2`/`mtp`/`prefill`/`generate` 及规则头）位于
  `src/modules/qwen4/`（含 `prefill/`、`rules/`、私有 `include/`）；`verify.cpp` 拆出窗口/批量/流水线 TU 与内部头；
  `prefill.cpp` 拆出初始化、layer-major/suffix-batch、顶层运行入口；`generate.cpp` 的辅助类型/全局声明与实现
  拆入内部头与 support TU。公共计算契约仅保留 `include/strata/module/module.hpp`。

### 2.5 多设备：`DeviceTopology`

- `single(layers, device)`：单设备全层。
- `pipeline(layers, devices)`：按设备数均分为连续层分片（余数给前面的设备），`expand_over_devices` 为
  shard `i` 生成 `depends_on = {device[i-1]}` 的流水依赖。
- `expert_parallel(layers, devices)`：每个设备覆盖全部层，但持有不同专家分片；各 shard 共享同一批行，
  激活交换由执行器 all-gather 完成。
- 规划结果按设备分片展开：每个分片保留相同的 `kind`/`spans`/`rows`，各自持有 `device` 与
  `layer_lo..layer_hi`。

### 2.5 多路请求：连续批处理 tick

```cpp
struct RequestCursor { RequestId request; SlotId slot; int64_t pos, prefill_left, draft_tokens; bool active; };
struct SchedulePolicy { prefill_chunk, prefill_rows, decode_rows, max_verify_window, verify; };
TickPlan plan_tick(cursors, policy, devices);
```

`plan_tick` 按 FIFO 公平顺序规划一个 tick：

1. 活跃且 `prefill_left > 0` 的请求按 `prefill_chunk` 切块，共享全局 `prefill_rows` 预算；
2. `prefill_left == 0` 的请求生成 decode 或 verify 轮：`verify` 开启且 `draft_tokens > 0` 时尝试
   `1 + drafts` 行验证窗口（受 `max_verify_window` 与剩余 `decode_rows` 预算约束），否则 decode 1 行；
3. 按 `RoundKind` 分组聚合 `spans`，再按 `DeviceTopology` 展开成每设备 `RoundPlan`。

`plan_tick` 不修改 cursor；执行完成后调用 `consume_prefill` / `commit_generated` 推进位置并清理 drafts。
这样调度决策可单测、可重放，执行器只需按 `RoundPlan` 执行。

## 3. 已完成的代码整理

| 文件 | 改动 |
| --- | --- |
| `engine/include/strata/compute/plan.hpp`、`engine/src/engine/scheduler/plan.cpp` | 新增通用调度规划层（模型描述、拓扑、阶段掩码、轮次/多设备/多请求规划） |
| `engine/src/modules/qwen4/session.cpp` | `gdn_point_at`/capture/loop/token 与状态分配全部改用 `ModelTopology` 的 `StateKind`、`state_ord` 和前缀和；不再直接按 `qsa_interval` 推 QSA/GDN ordinal |
| `engine/src/modules/qwen4/layer.cpp` | `block_layer_pre` 阶段开关改用 `pre_stage_mask`；QSA 判定与 PLE hook 改用 `LayerSlot` |
| `engine/src/modules/qwen4/generate.cpp` | stage timing 名称由 `compute::stage_name` 统一提供 |
| `engine/CMakeLists.txt` | 增加 `test_compute_plan` 目标与 CTest 注册 |

内核（`engine/src/modules/*/kernels/ace_kernels*.c`）未改动。

## 4. 测试与验证

```bash
cmake -S engine -B build-ace2
cmake --build build-ace2 --target strata test_compute_plan -j
ctest --test-dir build-ace2 --output-on-failure
bash /tmp/bisect_math.sh ""            # Qwen4 现有基线，期望 SKIP=[] -> '4' R ''
```

`engine/tests/compute/test_compute_plan.cpp` 覆盖（当前 4913 项断言）：

- 通用 `ModelSpec`/`ModelTopology`：显式混合层、默认层回落、空模型、全局 state ordinal、hooks、元数据；
- `model_spec_from_geometry` 适配：Qwen4 40 层 stride、48 层、全注意力、自定义 PLE 层；
- `pre_stage_mask` 与旧 `half`/`stage_prefix` 语义逐枚举一致，post 掩码与 7 个阶段名唯一；
- 单请求 prefill/decode/verify/draft 规划、行数裁剪、层区间夹取、`spans` 一致性；
- 设备拓扑：single / 不均匀 pipeline / 设备多于层 / 重复设备去重 / expert parallel / 非法拓扑；
- 多路调度：prefill 聚合与行预算公平切分、per-request slot/pos/row0、decode 合批、verify 窗口与预算、
  `consume_prefill`/`commit_generated` 状态推进；
- 多设备展开：pipeline 分片层区间与 `depends_on` 链、expert parallel 全层共享行、非法拓扑返回空。

## 5. 后续接入路径

1. **多路调度接入**：把连续批处理/服务循环中的分块与窗口选择改为调用 `plan_tick`，执行器按
   `RoundPlan.spans` 组装批次行；保持现有 graph capture 与内核启动不变。
2. **多设备接入**：把 layer split / peer expert 的层映射改为 `DeviceTopology`，执行器按
   `RoundPlan` 的 `device`/`layer_lo..layer_hi`/`depends_on` 分发与同步。
3. **模型泛化**：新模型只需提供 `ModelSpec`；内核侧仍需逐步去掉硬编码几何（如 GDN 的 `S=128`、
   `HV=32`），见 `docs/KERNEL_OPTIMIZATION_ANALYSIS.md`。
4. **内核回归**：在 `test_compute_plan` 的纯宿主测试之上，后续按 `RoundPlan` 形状补内核级正确性与性能
   基准，确保内核优化不改变调度契约。
