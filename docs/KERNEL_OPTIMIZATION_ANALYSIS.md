---
title: 逐类内核优化分析与优先级
status: current
updated: 2026-12-27
---

# 内核优化分析

参考来源：`agierCompute/include/ace_qwen4_kernels.h`、`agierCompute/tests/test_qwen4_kernels.c`、
`agierCompute/tests/bench_qwen4.c`、`agierCompute/docs/QWEN4_BACKEND_ANALYSIS.md`。

本文按 Qwen4 推理热路径逐类分析 Strata 当前 ACE 内核的实现、与 agierCompute 中 Qwen4 调优研究成果的
差距，以及可落地的优化项。内核实现统一在各计算模块 `engine/src/modules/<id>/kernels/*.c`，描述符表在
`kernels/ace_kernel_table.cpp`，宿主包装在 `kernels/ops/`；共享设备库在
`engine/src/engine/ace_backend/device_lib/*.inl`。

> 说明：本轮未在设备上重跑性能基准；agierCompute 的加速比是其文档记录值，用于确定优化方向和
> 验证方法。Strata 侧落地每项优化前应先补对应基准与正确性用例。

## 1. 量化 GEMV / MMVQ（decode 投影，权重带宽主导）

当前实现：

- `ace_ops_native_mmvq.cpp`：AMD wave64 布局，一条 wavefront 负责一行、一个 block 4 条 wavefront，
  按列数 `NCOLS=1..8` 编译期特化；另有 packed Q8_0 wave/smem 变体、BF16/量化专家内核。
- `ace_kernels_quant.c`：`ace_mmvq_wave_q80_nc{1..8}_r1` 等，仅 `R=1`（wave 每行单行）；
  `engine/src/modules/quantization/kernels/ace_kernels_quant.c` 与模块描述符表中没有 `R=2/4` 的实例（描述表仅
  `SmallTraits<Q80Block,8>,N,1`，`engine/src/modules/quantization/kernels/ace_kernel_table.cpp`）。
- `ace_ops_native_mmvq.cpp:677-701` 已预留 `STRATA_MMVQ_WAVE_R=2/4` 的启动分支与
  `n_out >= 2560` 阈值，但默认 `R=1`，且 ACE 侧缺少对应内核/描述符，当前无法真正启用。

agierCompute Qwen4 研究结论：

- `q4_gemv_q8_4rows` / `q4_gemv_gguf_4rows`：每 block 处理 4 行、共享激活、每线程 8/16 K 元素；
  Q8_PACKED、Q8_0、Q4_K、Q5_K、Q6_K 有效带宽提升约 1.5~1.7×（HIP gfx906：Q8_PACKED 187→233 GB/s，
  Q8_0 130→187 GB/s，Q4_K 39→72 GB/s）。
- 量化多格式可共用同一 GEMV 骨架（块循环/归约/写回一份，格式解码放进多函数源码的 decode helper）。
  代价：单内核运行时 `fmt` 分派对 Q4_0 约 -23%、Q8_0 约 -3%，Q4_K/Q5_K/Q6_K 持平或更快；热点格式
  仍建议保留专用内核。

优化建议（按收益排序）：

1. **补齐 R=2/4 多行 wave 内核与描述符**：在 `engine/src/modules/quantization/kernels/ace_kernels_quant.c` 增加
   `native_mmvq_wave_kernel<F,NCOLS,R>` 的 R=2/4 实例（gfx906 wave64），在模块 `kernels/ace_kernel_table.cpp` 注册描述符，
   并用 `STRATA_MMVQ_WAVE_R` 实测阈值后决定是否默认开启。R 增大不改变每行求和顺序，可保持逐位一致，
   同时把 wave 数减少、让多条权重加载在途。
2. **向量化与打包点积**：统一使用 32/64/128-bit 权重与激活加载（当前部分内核按字节/16-bit 读取并逐
   元素 `k_f16_to_f32`），引入 half2/bf16x2 解包与点积、`k_ldcg` 流式加载，减少指令数并降低 L1 压力。
3. **格式策略**：保留 Q8_0/Q4_K/Q5_K/Q6_K 等热点格式专用内核；冷门格式（Q4_0/IQ4 等）合并到公共骨架
   的 decode helper，降低 kernel 数量、描述符维护量与迁移成本。
4. **多列与多行结合**：verify 窗口（T=4/8）和多请求批处理同时增加 `ncols` 与行数，需避免列循环重复
   读取权重；按 `RoundPlan` 的行批形状选择 R/NCOLS 组合，纳入基准矩阵。

验证：按 agierCompute `mmvq_multi_parity` 思路校验 R=1/2/4、NCOLS=1..8、各格式输出逐位一致；
基准覆盖 `N=K=4096` 的 GB/s 与 Qwen4 实际投影形状（2048→6144/2048 等）。

## 2. QSA 注意力（decode / verify / prefill）

当前实现：

- `engine/src/modules/sparse_attention/kernels/ace_kernels_split_module.c`：`ace_qsa_attn_chunk_f16` / `ace_qsa_attn_chunk_q8` 以 CHUNK=64 cell 分块、
  256 线程、每 kvh 8 个 query head，配合 `ace_qsa_attn_merge` 做 split-KV 合并；KV append/gather、
  indexer key append 独立内核。
- `engine/src/modules/sparse_attention/kernels/ops/ace_ops_qsa_decode_attn.cpp`：按 KV 模式、槽位、批量窗口选择不同模板实例，响应 batch/window。
- 从 `ace_qsa_attn_chunk_f16` 可见 K 侧逐元素 `const unsigned short b = base[j]; k_f16_to_f32(b)`，
  并以 `sq[8*256]`、`sp[8*64]` 共享内存保存 query/score。

agierCompute Qwen4 研究结论：

- split-KV flash attention（block=512，每 block 4 个 query token 共享 K/V，tile=128 在线 softmax，
  split 部分结果再 merge）HIP prefill 9.524→2.277 ms（4.2×），decode 0.355→0.256 ms（1.4×）。
- 可移植 tiled 版本（32 行共享 KV、BK=16、LDS 约 27KB）HIP prefill 2.277→1.390 ms（1545 GFLOPS），
  仍是 Qwen4 分支（128 行共享 KV + half2 打包点积，gfx906 0.290 ms / 7167 GFLOPS）的约 4.8×；
  decode 参考 0.123→0.057 ms。
- 结论：attention 剩余差距主要来自 **KV 复用行数（32→128）** 与 **标量 FP32 原语 vs half2 打包点积**。

优化建议：

1. **half2/bf16x2 打包点积**：K 装载改为 16B 向量读 + half2/bf16x2 解包点积（替换逐元素转换），
   V 侧同理；score 归约保持现有 16-lane reduce-scatter 类型化实现，避免改变求和顺序。
2. **KV 复用与 tile 几何**：评估 128-cell tile（或两级 64-cell 预取）下 LDS 占用与 gfx906 occupancy；
   若共享内存受限，可降低 BK 或只缓存 K/V 的一半精度/tile，在保持逐位路径独立的前提下增加实验开关。
3. **融合 merge 与输出后处理**：把 split-KV merge 与输出归一化/gate 融合，减少一次读写；decode 的
   nsplit 按 gfx906 实测扫描 `cap`/`nsplit` 组合。
4. **verify 窗口路径**：确保多行窗口（T=4/8）使用窗口化 kernel（`qsa_decode_attn_slots`/
   `batch_rows`），由新的 `RoundPlan.spans`/`rows` 直接驱动 slot/step 数组，避免按 token 逐次启动。
5. **KV 模式分支外提**：保持模板化 KV_MODE（Strata 已按模式实例化），避免把 FP8/int8 分支编入热点
   实例造成 VGPR 溢出（`qsa_decode_attn.cpp` 注释已记录此问题），新增变体前先检查寄存器占用。

验证：覆盖 M=1/2/4/8、N=33/140/2048、causal/sliding window、各 KV 格式；对比 FP32 参考；verify 窗口
与逐 token 结果一致；基准记录 prefill GFLOPS 与 decode µs。

## 3. GDN 递推（recurrent mixer）

当前实现（`engine/src/modules/gated_deltanet/kernels/ace_kernels_gdn.c`）：

- `ace_gdn_step_norm_multi`：固定 `S=128`、4 个 row-group、每线程 32 行 state 常驻寄存器，
  grid=(h_v)、block=(S,4)，每 token 双缓冲预取 `k/q` 并用共享内存归约 `red_kv/red_o`，含多个
  `BARRIER()`；忽略 `n_keep`/`t_out_begin`。
- 另有 `ace_gdn_step_norm_groups`、`ace_gdn_gates4`、`conv_pre`、`l2_pre`、`ab`、
  `ace_gdn_rec_quad_pp`（4-token chunk，烘入 q4_lite 几何 S=128/HK=16/HV=32/C=8192/HT=4）、
  `out_norm_loop`、`commit_layers` 等。

agierCompute 研究结论：

- `q4_gdn_step`：block=(32,8)（32 连续列 × 8 row-group），S<=128 时每线程把 S/8 行 state 放局部数组
  （只读写一次状态），S>128 走两遍通用路径；pair_mode 0/1 覆盖不同 head 映射；work[256] 做跨组归约；
  测试覆盖 S=64 寄存器路径与 S=136 两遍路径。Qwen4 分支 gfx906 S=128 记录 19.2→8.2 µs。

优化建议：

1. **去硬编码几何**：`S=128`、`HK/HV`、`C=8192`、`HT=4` 等常量绑定 q4_lite；应与通用 `ModelSpec`
   配合，按几何生成特化实例（计算机可保留一套通用运行时路径），避免换模型即失效。
2. **归约与 barrier 精简**：每 token 的 `red_kv`/`red_o` 共享归约改为 warp/子组 shuffle（列宽 32
   对齐时可避免整块 barrier），或把 4/8 个 row-group 映射到同一 wave 的子组；比较 8 row-group
   （agierCompute block=(32,8)）与当前 4 row-group 的寄存器/占用权衡。
3. **多 token chunk 路径**：`ace_gdn_rec_quad_pp` 目前每 4 token 一组、标量装载 `p[0..3]`；改为
   float4 16B 装载、增大 chunk 到 8/16 并双缓冲 LDS，预取下一 chunk 与当前计算重叠。
4. **流水融合**：梳理每层 GDN 的启动序列（conv_pre/gates4/step/out_norm/commit），合并可融合的
   归一化、gate、commit 步，减少全局内存往返与启动开销。
5. **多 token/verify 一致性**：保证 n_tok>1 的批量 GDN 与逐 token 递推逐位一致（含 state 提交），
   这是 verify 窗口正确性的关键。

验证：S=64/128/136、pair_mode 0/1、T=1..8 多 token，比对输出与更新后 state；与逐 token 调用结果
一致；微基准记录每 token µs 与 state 读写带宽。

## 4. MoE 路由专家与共享专家

当前实现：

- `engine/src/modules/mixture_of_experts/kernels/ace_kernels_split_module.c`：格式特化的 decode 专家内核族（`ace_native_gu_kq`、`ace_native_down_kq`、
  `ace_native_down_multi_kq`、`ace_native_down_lds_*` 覆盖 Q4_K/Q5_K/Q6_K/IQ4_XS）、LDS 暂存
  多 token 路径、共享专家 combine（vec4）、`ace_native_swiglu_quantize_q8_1`（SwiGLU+q8_1）。
- `ace_kernels_quant.c`：i8 预填充专家内核按 `(FT,GU,TM,NR)` 编译期特化（`STRATA_ACE_I8_DEFINE`），
  含 `ace_i8_tiles` 专家分组 tile 偏移计算。
- `engine/src/modules/mixture_of_experts/kernels/` 还含 `ace_native_gu_q4k/q5k/q6k` 及 PLE/QSA norm 等辅助内核。

agierCompute 研究结论：

- `q4_moe_gate_up_i8`：gate/up 融合 int8 dp4a GEMM + SwiGLU，使用 `k_vload4u`/`k_vdot4_i8`；
  Qwen4 分支记录 gfx906 MoE gate/up prefill 28.62→2.41 ms（afmt=INT8 0.56→5.47 TFLOPS）。
- `q4_gemv_gguf_4rows` 的 4 行共享激活对专家 GEMV 同样适用（decode 多行/verify 窗口）。
- `bench_gemm_grouped` 已具备按专家分组的 int8 tile GEMM（含转置 B 布局与正确性校验），但激活量化
  融合、权重预取流水和按专家 tile 调度尚未迁入 Qwen4 基准。

优化建议：

1. **融合激活量化与 SwiGLU**：routed 专家路径确认 gate/up 输出后直接用 `SwiGLU + q8_1 量化` 融合
   内核（`ace_native_swiglu_quantize_q8_1` 已存在），省去独立 swiglu + 量化两次访存；down 的输入
   量化同样检查是否可前移到上一内核输出。
2. **多行共享激活**：decode/verify 的专家 GEMV 增加 R=2/4（或多 token）激活共享实例，与第 1 节的
   MMVQ wave R 变体协同，降低激活读与小矩阵启动开销。
3. **grouped prefill tile 调度**：基于 `ace_i8_tiles` 的 tile 偏移，按专家分组做 64×64/128×64 tile
   GEMM，LDS 双缓冲 + 权重预取；核对 tile 尺寸与 wave64 的匹配（128 线程 vs wave64 的占用）。
4. **减少启动碎片**：一个 batch tick 内按 `RoundPlan.spans` 汇总所有 token/专家的任务，避免每专家/
   每行逐次启动；长期可用持久化/任务队列内核消除启动开销。
5. **代码收敛**：审核 `ace_ops_*` 中大量 `unsupported_kernel` 占位与旧变体，热路径以外明确标记或
   删除，避免优化时误选未移植路径。

验证：按专家/格式比对 CPU 反量化参考（含 top-k 路由、group 边界、空组）；T=1..16 多 token 与逐
token 一致；prefill/decode 基准按格式记录有效带宽/GFLOPS。

## 5. Router（softmax/top-k/renormalize）

当前实现：

- q4_lite 256/8 快速路径 `ace_route_topk_w64`（`mixture_of_experts/kernels/`）：64-lane wavefront/ token，
  每 lane 4 个 key，保序整数键（NaN→-FLT_MAX、-0 合并）做 8 轮 XOR 树 top-k，只对选中的 8 个 logit
  做 expf 并归一化（两个 32-lane 子组归约）；由 `native_router_topk_logits` 启动（`mixture_of_experts/kernels/ops/`）。
- 通用回退 `ace_router_top10_wave`（`mixture_of_experts/kernels/ace_kernels_router.c`）：全专家 softmax（double 串行求和）+
  k 轮串行选择，每轮 2 次 `BARRIER()`；对 256/8 而言 exp 数量与 barrier 数明显偏多。
- `ace_route_top8`（早期单 warp/token 版本）；`native_router_topk` 的通用 256/8 分支
  `route_topk` 仍是 `unsupported_kernel` 占位。

优化建议：

1. **统一走 logits-only top-k**：为任意 `(n_expert, k)` 提供与 `ace_route_topk_w64` 相同语义的
   logits 直接 top-k（只对选中 logit 做 softmax），消除全专家 exp 与串行 double 求和；q4_lite 路径
   保持优先选择它。
2. **选择网络优化**：当前 k 轮串行 XOR 树（8 轮 × 双 shuffle）可改为寄存器内插入/双调排序网络或
   每 lane 处理多 key 的批量归约，减少 shuffle 与循环开销；注意保持"同值取小索引"的稳定平局语义。
3. **合并后处理**：router 输出与专家任务 gather/profile 索引计算融合，减少一次全局读写。
4. **补齐/清理路径**：实现或移除 `route_topk` 等占位，补充路由路径选择的覆盖测试。

验证：平局、NaN、-0.0、不同 expert/k、全部 8192 行逐位对比参考；测量单 token/多 token 延迟（µs）。

## 6. Fused GR / norm / residual / PLE

当前实现：`engine/src/modules/hyper_connection/kernels/` 提供 `gr_norm_split_fast`、`gr_up_fast`、`gr_down_split/staged/single`、
`gr_down_multi`、`gr_post_multi`、`gr_mix_r`、`gr_write_norm_rs`、`gr_pre_gated_*`、`to_bf16*` 等；
`per_layer_embedding/kernels/ops/ace_ops_native_ple_postops.cpp` 提供 PLE 的 cast/gate/conv/norm 融合链。

优化建议：

1. **按层阶段合并**：以 `LayerStage` 为边界审计每层内核启动序列，合并相邻的 norm/转精度/量化
   （如 norm+to_bf16、write+下一次 read），减少器间全局内存往返与 graph 节点数。
2. **减少特化爆炸**：`gr_down_multi/staged/split/single` 多套阈值分支并存；用基准数据固定每设备
   选择规则，统一到少量实例，降低维护与描述符风险。
3. **向量化 16-bit 访存**：共享/残差流多用 bf16/f16，检查逐元素转换是否可用 half2/bf16x2 打包。
4. **PLE 融合**：layer-1 的 PLE 表读取与 post-ops 已部分融合，进一步检查是否可与 gr_read 合并，
   避免额外一次激活读写。

验证：按 stage 边界做小形状/大形状数值对比；结合每阶段计时验证收益。

## 7. Prefill GEMM

当前实现：`engine/src/modules/gemm/kernels/` 的 `ace_prefill_gemm` 为 32×32 tile、block=(16,16)、共享内存
32×16 X/W、K 步长 16、每线程 2×2 累加器、标量读写与每 K 步 2 次 barrier；支持 X/W 的 F16/BF16
标志。

问题与优化：

- 标量装载与 FP32 FMA 远低于向量/矩阵单元峰值；agierCompute 的 int8 dp4a 融合 GEMM
  （`q4_moe_gate_up_i8`，128 线程）与 grouped tile GEMM 显示更高吞吐（gfx906 Qwen4 分支 MoE
  gate/up prefill 2.41 ms，5.47 TFLOPS）。建议：
  1. 增加 half2/bf16x2 打包点积路径与 int8 dp4a 路径（激活量化 + 权重 int8 布局）；
  2. 增大 block tile（64×64）与 K tile（32），寄存器 tile 4×4/8×4，LDS 双缓冲 + 16B 向量装载；
  3. 对 Qwen4 固定形状做编译期特化（`n_in`/`n_out` 常量），去掉 K 边界判断与 `x==0` 检查；
  4. 与专家 grouped GEMM 共用 tile 调度与量化输出（SwiGLU+q8_1）融合。

验证：覆盖 M/N/K 边界、beta=0/1、F16/BF16 标志的正确性对比；基准记录 GFLOPS 与带宽。

## 8. DFlash2 / draft 与 verify 窗口内核

- `speculative_decoding/kernels/ops/` 下的 dflash2 包装 已有 conv+quant、conv+rms+quant、norm_rope_qk、kv_ring、swiglu_quant、
  gemm_rows、topk_part/merge、select_pair_q4 等融合内核；`speculative_decoding/kernels/ops/ace_ops_verify_kernels.cpp` 覆盖多 token
  GDN、resident plan、append/merge、logits 非有限检测。
- 优化建议：draft head 的 GEMV 复用多行 R=2/4 变体；top-k/merge 的规约改为 warp 内完成并减少
  scratch 往返；verify 窗口按 `RoundPlan`（`rows=1+drafts`）批处理，commit 与状态写回融合；
  dflash2/verify 各 draft 长度（1..6）纳入固定基准。
- 验证：draft logits 与参考一致、接受率不退化、verify 多 token 与逐 token 结果逐位一致。

## 9. 机制与通用性缺口

1. **未移植路径规模**：`ace_ops_*.cpp` 中约 996 处 `unsupported_kernel` 占位。热路径主实例已移植，
   但策略开关（如 `STRATA_MMVQ_WAVE_R`、部分格式/形状分支）可能命中空描述符。建议生成覆盖测试，
   在 Qwen4 路径枚举所有 op 分支并断言描述符非空，清理不可达分支。
2. **几何硬编码**：GDN、QSA、GR、MoE 多个内核写死 `S=128`、头数、`n_embd` 等 q4_lite 常量。
   与 `compute::ModelSpec`/`ModelTopology` 对齐：按模型几何编译期特化，保留通用运行时回退，
   支撑非 Qwen4 模型。
3. **设备原语统一**：补 `k_ldcg`、half2/bf16x2 打包点积、16B 向量装载/存储、warp 归约等公共原语，
   避免各 模块 `kernels/*.c` 重复实现标量转换（当前热点中仍可见逐元素 `k_f16_to_f32`）。
4. **多请求/多设备**：内核启动形状应按 `compute::plan` 的 `RowSpan`/`DeviceTopology` 组织：
   同一 tick 同 kind 的多请求行合并为一次批处理启动；pipeline/expert-parallel 分片按设备展开，
   避免为每个请求/每层重复启动。
5. **回归测试体系**：把 agierCompute 的 21 类 Qwen4 内核正确性用例与基准迁入 Strata 的 ACE 测试：
   量化 GEMV 多格式/多行、MoE gate/up int8、flash split/tile/merge、GDN step（寄存器/两遍路径）、
   router、KV append/quant、norm/rope/swiglu 等；每次内核优化必须同时通过正确性、逐位兼容性
   （允许的优化路径）与性能基准。

## 10. 优先级建议

| 优先级 | 项 | 预期收益 | 验证方式 |
| --- | --- | --- | --- |
| P0 | MMVQ wave R=2/4 内核/描述符 + 向量打包点积 | 权重带宽型投影和专家 GEMV（decode 主导） | 多格式/多行逐位 parity + GB/s 基准 |
| P0 | QSA attention half2 打包点积与 tile/nsplit 调参 | decode/verify 注意力延迟、prefill GFLOPS | M/N/窗口/KV 格式正确性 + 微基准 |
| P1 | MoE 激活量化/SwiGLU 融合 + grouped tile | prefill MoE（占比高）与多 token verify | 按格式参考对比 + prefill/ decode 基准 |
| P1 | GDN 去硬编码 + barrier/row-group 调优 + chunk 预取 | GDN 层每 token µs 与多 token 吞吐 | S/T/pair 组合正确性 + 微基准 |
| P1 | Router 通用 logits-only top-k + 选择网络简化 | 每层 router 固定开销 | 平局/NaN/全专家逐位对比 + µs |
| P2 | Prefill GEMM tile/打包/int8 优化 | 非专家 prefill 路径 | 形状矩阵正确性 + GFLOPS |
| P2 | GR/PLE 融合收尾与启动数压缩 | 每层固定开销、graph 节点数 | stage 级计时 |
| P2 | 占位核清理、几何泛化、公共原语库 | 稳定性与后续优化效率 | 描述符覆盖测试 + 新模型构建 |

## 11. 采样器路径（本轮运行时审计修复）

**根因**：Web/API 请求默认走模型卡的非贪心采样（例如 instruct：temperature=0.7、top_p=0.8、
top_k=20、presence_penalty=1.5；thinking：1.0/0.95/20）。`sampler/kernels/ops/` 中非贪心路径的
`sampler_split_part_kernel`、`sampler_split_merge_kernel`、`sampler_one_block_kernel` 仍是
`unsupported_kernel` 占位，ACE 启动空描述符返回 `Invalid argument`，引擎以退出码 1 结束，表现为
“the engine stopped unexpectedly … sample_tokens launch: Invalid argument”。此前只测贪心（temperature=0）
掩盖了该问题。

**已修复**：

- `sampler/kernels/`：移植 `ace_sampler_split_part`、`ace_sampler_split_merge`、
  `ace_sampler_one_block`，覆盖 penalties（bitmap+history）→ logits top-k（稳定平局）→ top_p →
  min_p → temperature → Philox/gumbel pick；warp 归约统一使用固定 32-lane
  `k_shuffle_xor_w/k_shuffle_down_w`，兼容 wave64；共享候选用分离的 id/value 数组，不依赖 `int2` 设备
  类型；公共 helper（history_count/Philox/gumbel）放入 `strata_ace_sampler` 设备库。
- 注册三个内核描述符与 `kernel_refs`；sampler 内核改为静态共享内存并设置 `drop_shared=true`，
  避免与宿主传入的动态 `shmem` 重复占用 LDS（贪心内核同步修改）。
- `sample_tokens_slots` 在 ACE 后端按行回退到标准 `sample_tokens`（多请求批路径不再启动空描述符）。
- `sample_tokens_spec_impl` 曾未移植 `spec_verify_merge_kernel` 时返回 false；后续已移植 ACE
  `spec_verify_merge` 与 `coupled_*`/`spec_draft_*` 内核，并补齐 proposal/耦合草稿设备测试。
  `sample_tokens_slots` 仍按行回退标准 `sample_tokens`。

**验证**：400 token 流式短篇小说生成成功（content 624 字，DFlash2 drafts accepted 132/368，
KV streaming 99.71% VRAM 命中）；非贪心 160 token 流式、并发请求、带 presence_penalty 的贪心请求
均成功；贪心基线仍为 `2 + 2 = **4**`；此后 `logs/engine.log` 无新的 `launch: Invalid argument`。
