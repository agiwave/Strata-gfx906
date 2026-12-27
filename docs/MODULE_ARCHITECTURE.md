# Strata 计算模块架构

本文档记录当前模块化核心架构的契约、目录边界与迁移状态。完整目标与阶段计划见 `/tmp/plan.md`。

## 核心原则

- **模块 = 计算架构单元**：模型、计算块、计算内核架构、模型计算子模块是模块；层编排属于模型模块内部实现，不是独立模块。
- **开发期平级**：所有计算模块位于 `engine/src/modules/<module-id>/` 平级目录，无嵌套目录。
- **运行期嵌套**：模块在 schema 中声明子模块槽位（按 module id），`create` 创建嵌套实例树，`compute` 驱动子模块。
- **公共头唯一**：计算模块只使用 `engine/include/strata/module/module.hpp`，不提供模块专属公共头。
- **唯一入口与自动发现**：每个模块通过 `STRATA_MODULE_ENTRY(id, interface)` 定义一个统一入口函数；构建期扫描 `src/modules/*/` 自动生成模块 id → 入口索引，`module::get("id")` 获取接口。
- **非计算基础设施**：`runtime`、`memory`、`scheduler`、`policy`、`artifact`、`ace_backend`、`serve`、`diagnostics` 不是模块，不注册 module id、不进入 `src/modules/`，通过 `HostServices` 注入给计算模块。

## 统一接口

`strata::module::ModuleInterface` 只有四个职责：

1. `describe()`：返回静态 `ModuleSchema`（ops/端口/子模块槽位/状态/策略字段/并行能力）。
2. `create(CreateArgs)`：创建实例及子实例树，绑定资源；`CreateArgs` 含 `HostServices`、配置、artifact、策略、`DevicePlacement`、`ShardSpec`。
3. `destroy(Instance)`：递归释放。
4. `compute(Instance, ComputeCall)`：按 `OpId` 执行或驱动子模块。

## 当前模块清单

| 模块 id | Category | 说明 |
| --- | --- | --- |
| `qwen4` | Model | 根模型模块；`run_cli` 桥接完整主流程，`sample` 委托 `sampler` |
| `hyper_connection` | Block | Hyper-Connections 多流残差 |
| `gated_deltanet` | Block | Gated DeltaNet（GDN） |
| `sparse_attention` | Block | Sparse Attention（当前 QSA 实现） |
| `mixture_of_experts` | Block | Mixture-of-Experts（MoE） |
| `shared_expert` | Block | Shared Expert |
| `per_layer_embedding` | Block | Per-Layer Embedding（PLE）；自有 ACE 内核、n-gram 哈希/PLE 表（`PleTable`）、SSD/设备表读取与 PLE RAM 驻留策略 |
| `feed_forward` | Block | Dense FFN |
| `gemm` | Kernel | native 量化权重 MMVQ（FP32 激活先量化 Q8_1），`gemm`/`gemv` 真实执行 |
| `quantization` | Kernel | Q8_1 激活量化（`quantize`，kind 0/1）真实执行 |
| `elementwise` | Kernel | ACE 已移植的 `cast_bf16`/`rms_norm`/`gate_apply` 真实执行 |
| `sampler` | Compute | `sample` 真实执行；`verify_sample` 在投机内核缺失时安全返回错误 |
| `speculative_decoding` | Compute | `verify` 贪心快速路径 / 非贪心拒绝采样 / proposal 门控 measure；`draft` 贪心 argmax 与非贪心耦合草稿采样 |

### qwen4 模型私有头与共享宿主类型

- qwen4 的层编排、会话状态、验证、DFlash2/MTP、prefill 规则、运行时配置与调度/调优规则头已收敛到 `src/modules/qwen4/`（含 `prefill/`、`rules/`、`layer.hpp`、`session.hpp`、`block_runner.hpp`、`runtime_config.hpp`、`conversation_snapshot.hpp` 等），不再从 `include/strata/` 暴露模型内部头。
- 计算块模块、`memory`/`session` 宿主基础设施与 qwen4 共用的纯数据结构（`GdnBuffers`/`MoEBuffers`/`QsaState`/`QsaBuffers`/`BlockBuffers`/`PleRun` 与 `qsa_kv_format`/`qsa_attn_pools`/`qsa_kv_resolve`）统一放在框架头 `include/strata/core/block_types.hpp` + `src/engine/scheduler/block_types.cpp`。
- 共享分页 KV 池的数据结构定义统一在 `include/strata/core/block_types.hpp`，池操作接口与实现归入 qwen4 模块 `shared_kv_pool.hpp` / `shared_kv_pool.cpp`，不再从公共 include 暴露 qwen4 池 API。
- `artifact`/`platform`/`memory`/`runtime`/`policy` 等基础设施头继续留在 `include/strata/` 下，由框架通过 `HostServices` 提供给计算模块。
- PLE/ngram 专属宿主实现（`ngram.cpp`、`ple_reader.cpp`、`ple_reader.hpp`、`ple_residency.hpp`）归属 `src/modules/per_layer_embedding/`；通用专家 arena/RAM 策略保留在 `include/strata/core/arena_ram_policy.hpp`，通用 GGUF/量化读取仍在 `src/engine/artifact/`。
- Qwen4 专属的 DFlash2 pipeline tap 转发规划头 `split_dflash2.hpp` 已从通用 `src/comm/` 迁入 `src/modules/qwen4/rules/`；`src/engine/runtime/uniep.hpp` 作为通用专家并行通信规划保留在运行时基础设施中。
- Qwen4 调优/几何头（`q4_opt.hpp`、`q4_arch_switch.hpp`、`halo_q4.hpp`、`r9700_q4*.hpp`、`xtx_q4.hpp`、`tap_plan.hpp`）从公共 `include/strata/core/` 迁入 `src/modules/qwen4/include/strata/core/`；投机概率契约头（`coupled_draft.hpp`、`spec_prob.hpp`、`spec_proposal.hpp`）迁入 `src/modules/speculative_decoding/include/strata/core/`。两者通过模块私有 include 根保持虚拟路径，但不再属于公共框架头。
- 预填充 GEMM / 本地量化权重反量化的 ACE 宿主包装 `ace_prefill_gemm.cpp` 从 `src/engine/ace_backend/` 迁入 `src/modules/gemm/kernels/ops/`，由模块自动发现编译，后端目录仅保留通用设备/流/描述符/内存/launch 基础设施。

### 模块私有内核与 ACE 启动封装

- 67 个模块专属内核头已迁入各模块 `src/modules/<id>/kernels/strata/kernels/`（QSA/KV、GDN、MoE/共享专家、GR、PLE、GEMM/量化、采样、DFlash2/验证等），59 个对应 ACE 启动封装 `.cpp` 迁入 `src/modules/<id>/kernels/ops/`；采样、GDN、GEMM、Router 四个纯 `ACE_KERNEL` C 源迁入对应模块 `kernels/`。
- CMake 在内部构建时把各模块 `kernels/` 根目录加入 include path，保持 `strata/kernels/...` 虚拟路径兼容，不向公共 `include/strata/kernels` 暴露模块专属头。
- 公共 `include/strata/kernels` 与 `include/strata/ace` 目录已完全移除；剩余跨模块共享基础头（位运算、架构、RoPE、`kernel_refs.hpp`、公共启动封装等）与 4 个通用启动封装 `.cpp` 位于 `src/engine/ace_backend/kernels/` 后端内部目录，不对模块公共接口暴露。
- 9 个模块专属 prefill 支持头迁入 `src/modules/<id>/kernels/strata/prefill/`（MoE 融合/量化/MoE MMQ 与 GDN chunk 布局）；其余跨模块共享 prefill 工具头随后迁入后端内部 include 根，公共 `include/strata/prefill` 已完全移除。
- `ace_kernels_attn/gemv/gr/moe.c` 四个混合 ACE C 编译单元已按模块拆分为各模块 `kernels/ace_kernels_split_module.c`（103 个 ACE_KERNEL 及 getter）：GDN 2、GEMM 2、HyperConnection 21、MoE 19、PLE 4、qwen4 4、sampler 1、sparse_attention 17、speculative_decoding 11，原 22 个通用内核不再留在后端：搬运/RoPE/广播/逐元素内核归入共享计算模块 `elementwise` 的 `kernels/ace_kernels_elementwise.c`，QSA append 内核归入共享计算模块 `sparse_attention`；CMake 自动发现各模块 `kernels/*.c`。`ace_kernels_tq.c` 按模块拆分为 gemm（bf16 MMVF NT 变体）、mixture_of_experts（TQ down/record）、sparse_attention（block score/topk）三个模块的 `kernels/ace_kernels_tq_module.c`；`ace_kernels_quant.c` 整体归入 quantization 模块 `kernels/`。后端全局仅保留共享设备库 `ace_kernels.c`（供各模块 ACE_KERNEL 引用的设备基础函数），不再保留通用内核 C 文件。公共 `include/strata/prefill` 中剩余 9 个跨模块共享工具头（融合 tile 规则、GDN chunk/probe、prefill GEMM/内核辅助、MMQ margin、MoE fused/iq、QSA query rows）迁入 `src/engine/ace_backend/kernels/strata/prefill/`；与公共 `include/strata/kernels`、`include/strata/ace` 一样，头文件路径统一并入后端内部 include 根。公共 `include/strata/spec` 的 10 个投机解码头与 `src/spec` 的 6 个实现文件整体迁入 `speculative_decoding` 模块（`include/strata/spec/` 与 `spec/`）；CMake 为 `src/modules/*/include` 建立模块私有 include 根，模块私有头通过虚拟 `strata/...` 路径解析但不进入公共 include。旧 `include/strata/operations/` 的 4 个通用 prefill/selector 调度策略头迁入 `include/strata/scheduler/` 并统一到 `strata::scheduler` 命名空间，`operations/` 目录移除；空目录 `include/strata/exec` 清理。

### modules 外的目录整理（基础设施分层）

`engine/src/` 已从历史平铺目录收敛为「计算模块 + 基础设施域」结构：

- `src/modules/<id>/`：唯一可注册 module id 的计算模块；模块自有内核（`kernels/*.c`）、内核描述符表（`kernels/ace_kernel_table.cpp`）、启动封装（`kernels/ops/`）与私有头全部随模块放置。
- `src/framework/module.cpp`：模块契约的构建期发现与运行期 `get`/`invoke` 框架。
- `src/engine/runtime/`：ACE 运行时封装、设备/流/图/VMM/pinned/文件与专家通信规划（原 `src/platform/`、`src/core/device|vmm|pinned|graph|peer_helper_client`、`src/comm/uniep.hpp`）。
- `src/engine/memory/`：权重表、专家缓存/专家源、远端与 peer 专家、CPU MoE pool（原 `src/core/` 存储相关实现）。
- `src/engine/scheduler/`：计算计划、算子绑定、图/模型拓扑、布局/专家布局、CPU 池宿主适配、会话持久化（原 `src/compute/`、`src/model/`、`src/graph/`、`src/host/` 与部分 `src/core/`）。
- `src/engine/artifact/`：GGUF/Strata 权重读取、native dense/head、q4lite、host quant codecs、ngram/PLE reader（原 `src/artifact/`、`src/q4lite/`、`src/quant/`、`src/ngram/` 与 `src/core/native_*`）。
- `src/engine/policy/`：架构/后端默认策略（原 `src/core/arch_defaults.cpp`、`nv_defaults.cpp`）。
- `src/engine/ace_backend/`：ACE 通用后端启动运行时、描述符基础设施、共享设备库与 4 个跨模块共享启动封装（原 `src/backends/ace/`）。
- `src/program/main.cpp`：CLI 入口。

旧顶层目录 `core/host/compute/model/graph/platform/backends/comm/ngram/quant/q4lite/artifact/module` 已移除；测试对目录边界做了固化检查。公共 C++ 头仍保留在各 `include/strata/<domain>/` 下，避免业务模块直接依赖后端实现。

### 内核描述符去全局注册

- `ace_backend/ace_launch.cpp` 只保留通用启动运行时（参数适配、过滤器、ACE 网关调用与一类指标），不再包含全局 `kDescs`/`kKeys` 表。
- 每个拥有内核的模块在 `kernels/ace_kernel_table.cpp` 内维护自己的 `AceKernelDesc` 表、参数数组、适配器/过滤器与局部键表，并导出 `strata_ace_module_lookup_<module_id>`；首次查询时由 `strata_ace_table_lookup_lazy` 惰性注册本模块描述符到 ACE 网关，模块外不维护内核清单。
- 共享内核不再放入全局后端：通用搬运/RoPE/广播/逐元素放入共享计算模块 `elementwise`，QSA append 放入共享计算模块 `sparse_attention`，各类量化/GEMM/注意力/GDN/MoE 内核分别归属对应共享计算模块。
- 构建期自动生成 `kernel_modules_index.cpp`，全局只保存模块到查询入口的短表（当前 11 个模块入口），供 `kernel_refs.hpp` 在跨模块共享计算服务引用时解析；不再保存任何内核名/描述符的全局映射。后续可继续把跨模块直接内核引用迁移为模块 compute op 调用，使共享完全经由共享计算模块服务出口。

### 热路径与符号可见性

- `module::invoke` 使用线程本地直接映射缓存把 `(module id, op name)` 解析结果缓存为模块接口与 op 编号，避免每 token/每层的模块索引与 schema 字符串扫描；缓存按键内容校验，支持同一缓冲换内容后的正确失效，并区分“模块不存在（`kNotFound`）”与“模块存在但 op 不存在（`kNotSupported`）”的负结果。
- `strata_objs` 以 `-fvisibility=hidden` 编译，默认不导出模块内部符号，仅统一模块入口与框架必要接口参与链接。

### 内核模块 op 参数

无状态内核模块的 `compute` 通过 `ComputeCall::args` 接收统一 POD `KernelOpArgs`（定义在 `module.hpp`），使用
`TensorPort` 传递设备缓冲区、`kind` 选择子类型。模块只声明当前 ACE 后端确实有 `ACE_KERNEL` 实现的 op，
不桥接空描述符遗留封装，避免运行期致命失败。`speculative_decoding` 的 `draft` 在贪心模式下按 logits 逐行 argmax
生成草稿；`verify` 在贪心目标下使用逐行 argmax 等价快速路径（目标分布为 argmax 点质量，拒绝残差仍只落在
argmax；proposal gated measure 不走该捷径），非贪心 verify（`kind=0`）走 ACE `sampler_spec_verify_merge`
拒绝采样内核，支持点质量草稿、q/mu 列表、proposal 的 NULL tail 与错误包契约；proposal gated measure（`kind=1`）
同样复用该 ACE 内核。非贪心 `draft` 走 ACE coupled draft 采样链路（stage/penalize/split/merge，共享验证 Philox counter 与惩罚窗口）。

## 多设备支持

- `DevicePlacement`：设备列表、主设备索引、分片 rank/count、通信域 handle。
- `ShardSpec`：切分轴与分片范围。
- `module::make_placement` / `module::make_shard`：纯宿主放置/分片规划辅助，供模型/框架在 `create` 前构造。
- `ModuleSchema.parallelism`：模块声明支持的并行/切分能力。
- 模型模块 `create` 校验 `DevicePlacement`/`ShardSpec` 合法范围（设备索引、分片 rank、分片轴与区间），非法参数返回 `kInvalidArgument` 且不创建实例；`test_modules` 覆盖失败回滚与多实例隔离。
- 设备拓扑、流/事件/图捕获、peer 传输与集合通信由 `runtime`/`comm` 基础设施提供；权重/状态/workspace 按设备由 `memory` 分配。

## 验证

- `test_modules`：自动发现、schema 完整性、平级目录/统一入口边界、基础设施不混入模块、多分片 placement/shard 实例创建销毁测试。
- `test_module_kernels`：有可用设备时在真实设备上验证 `elementwise`/`quantization`/`gemm`/`sampler` 的 compute op，无设备时打印跳过并返回成功。
- `test_compute_plan` 4913 项、`test_modules` 820 项、`test_module_kernels` 111 项、`qwen4_blocks` golden 41/41 项、多轮 smoke `MULTI_TURN_OK`（覆盖 `speculative_decoding` 贪心验证窗口、非贪心拒绝采样 verify、q 列表接受、proposal mu/NULL tail/error、贪心草稿逐行 argmax、非贪心耦合草稿采样与历史惩罚窗口，以及 `coupled_draft_stage` 映射拷贝与 `spec_draft_sample` q 列表设备测试）全部通过；Qwen4 块级 golden 41 项通过；多轮 smoke 输出 `MULTI_TURN_OK`；重构后 8K prefill 复测 8084 fresh tokens 为 1041.4 tok/s（不低于约 1040 tok/s 基线），decode 107 tok/s。
- qwen4 进程内模型会话 API：新增 `src/modules/qwen4/model_session.{hpp,cpp}`，调用方绑定已加载的 `WeightTable/ModelGeometry/SessionState/Prefill`（及可选 `NativeHead`）后即可在进程内调用 `prefill`/`decode`（设备侧 int64 token/position 输入，末 token 设备侧 float logits 输出）；`qwen4` 模块 `create` 支持 `ModelSessionConfig` 绑定资源，`compute` 的 `prefill`/`decode` op 已接入同一实现。未绑定会话返回 `kNotSupported`，配置尺寸不符或资源缺失返回 `kInvalidArgument`；实际权重加载仍复用既有引擎路径。
- 本机 `mtp-bf16/tensors` 旁路目录仅完成 10/31 个 tensor 拉取（约 129 MB / 1.72 GB），但不能据此判断缺少 MTP 数据：完整 MTP 层位于主模型分片 `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` 的 `blk.40.*`（30 个 tensor，含 `nextn.eh_proj`）。使用 `qwen4_mtp_rt.py --gguf .../00001-of-00002.gguf --out /tmp/mtp-rt-native --experts native` 生成约 593 MB 的原生格式运行包（`gu_type=13/d_type=13`；`iq4_nl` 类型 20 没有对应的 ACE 原生专家内核，不在当前支持范围）。
- 以该运行包启动 `--mtp /tmp/mtp-rt-native --mtp-draft-vocab .../draft_vocab.bin --prefill auto` + `STRATA_SPEC_COUPLED=1`，MTP draft head 加载、验证窗口 warm-up、贪心与温度 0.8 多轮请求均返回 HTTP 200，日志统计草稿接受（如 `drafts accepted 24 of 35`）；已补齐的 ACE 缺口包括 `ring_kernel`、`norm_grouped`、`add_streams_broadcast_kernel`、`window_ids_floor/window_ids_floors`、`dense_steps_kernel`、`group_resident/group_resident_wide`、`row_top_prob_kernel`、`copy_row_to_first_kernel`、`mtp_select_kernel`、`force_token_kernel`、`map_ids_kernel`、`ident_hits_kernel`、`or_u32_rows_kernel`、`copy_from_mapped_multi_kernel`，以及 GGUF Q8_0 MMVQ 回退与融合 `native_mmvq_pair` 回退。实际默认多拷贝路径已通过，不再依赖 `STRATA_MTP_MULTI_COPY=0`。
- 多设备测试块已加入 `test_module_kernels`（`device_count()>1` 时在其余设备创建设备放置实例并执行 elementwise）；本机 ACE runtime 当前暴露 1 个设备，故该块跳过、未新增检查计数，真实多设备执行路径仍未实测。
- `HostServices` 增加 `kHostServicesApiVersion` 常量，qwen4 模块 `create` 校验注入服务表版本并拒绝不兼容版本；`test_modules` 增至 778 项。
