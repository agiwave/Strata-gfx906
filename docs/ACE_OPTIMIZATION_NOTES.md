# ACE 后端优化参考：已删除的卡型专用逻辑

本文件记录从 Strata 宿主与模块中删除的设备/架构专用计算逻辑，供后续把这些通用能力下沉到
agierCompute（ACE）时参考。ACE 是唯一计算后端，以下条目不应在 Strata 内按卡型分支实现，
而应由 ACE 原语或 ACE 调度器统一提供。

## 已删除项与对应优化知识

### 精度相关原语
- **显式舍入乘加**：`__fmul_rn`/`__fadd_rn`（contract(off)）用于阻断 FMA 融合、保持与参考内核逐位一致。
  ACE 层应提供无设备分支的显式舍入乘加原语（当前为 `strata_ace_fmul_rn`/`strata_ace_fadd_rn`）。
- **快速指数**：`__expf` 在 GPU 上比 `expf` 快但精度低；SwiGLU、softmax、DFlash2 量化等路径使用。
  ACE 应提供可选的快速指数原语，并注明精度边界。
- **整数舍入转换**：`__float2int_rn`（IEEE round-to-nearest-even）用于 int8 量化；
  ACE 应提供跨后端一致的 `float->int` RNE 原语（替代宿主侧 `nearbyintf` 推断）。
- **24 位整数乘**：`__mul24`（gfx906 `v_mul_i32_i24`）用于 i8 专家索引/量化乘加，操作数在 24 位内。
  现代后端可提供等价快速整数乘原语。
- **FP16/FP32/BF16 位级转换**：`k_f32_to_f16`、`k_bf16x2_to_f32`、`strata_ace_bf16_from_f32` 等
  要求 RNE 与次正规数逐位一致，属于量化内核的公共基础。

### 访存与归约
- **非对齐 32 位读**：AMD GCN 支持非对齐 dword global load，可用单条 load 替代 4 次字节拼装；
  CUDA/其它后端用 `memcpy`/对齐读。ACE 应提供 `ld_u32`/`ld_u16`/`ld_u64` 统一非对齐读原语。
- **wave32 子组 shuffle**：RDNA 的 `v_permlanex16_b32` + DPP `row_xmask` 蝶形归约，
  与 CUDA `__shfl_xor_sync`、wave64 子组 shuffle 语义相同但延迟更低（无 LDS 往返）。
  ACE 已抽象为 `k_shuffle_xor_w`/`k_shuffle_w`/`k_subgroup_reduce_sum`，后续应优化各后端映射。
- **32-lane 子组归约**：wave64 后端需显式 32-lane 子组，避免把两个 warp 的结果混在一起。
- **FMA 归约顺序**：i8/Q8 内核依赖固定 XOR 归约树顺序（如 16,8,4,2,1）保证逐位一致；
  并行化时不能改变归约结合顺序。
- **LDS bank 配置**：RDNA3/3.5 用 `ld=80`、RDNA4 用 `ld=72` 避免 `ds_read_b128`/`ds_read_b64` 冲突；
  ACE 后端应根据硬件自动选择共享内存布局。

### 张量核 / 矩阵乘
- **WMMA 片段布局**：gfx11 与 gfx12 的 16x16x16 FP16 WMMA 片段布局不同
  （gfx11 每 lane 16 个 half，gfx12 每 lane 8 个 half，K 维分半）。
  ACE 应屏蔽片段布局，向内核暴露统一矩阵乘原语。
- **RDNA2/RDNA3/RDNA4 INT8 矩阵核**：Q8_0/Q4_K/Q5_K/IQ4_XS 的 0-ULP 精确树内核利用
  Wave32 INT8 WMMA 与固定 warp 升序归约树；GPU 端省去标量量化循环。
- **NVIDIA Tensor Core / FP4**：`sm_120` NVFP4 grouped decode、FP16/BF16 TC 投影、
  `sm_70+` Q4S 精确整数 FP16 分裂（hi+lo）方案；相关路径需由 ACE 后端统一提供。

### 调度与多卡
- **层/张量并行与 PCIe 传输**：R9700 的 128K SAM 多阶后缀查询、双卡流水线窗口、
  peer 专家缓存等逻辑曾按 AMD/NVIDIA 卡型分别判断；后续应作为 ACE 通用多设备调度能力。
- **CUDA Green Contexts**：SM 分区并发 prefill/decode 的 CUDA 专有机制（已删除）。
- **WDDM 防护**：AMD Windows 驱动超时防护（`wall_clock64` 自旋上限）属平台层问题，
  不应放在计算模块。
- **Windows HIP 风险开关**：`STRATA_WIN_HIP_RISKY` 平台拒绝逻辑（已删除）。

### 默认值与诊断开关
- 各卡型性能默认（`sm120_series`、`sm75_series`、`r9700_q4`、`rdna23_opt`、`halo_q4`、
  `kqp_amd`、`kqp_cuda`、`kqp_parallel` 等）及大量环境变量分支正在清理。
  后续 ACE 应提供统一的性能调度策略，而非在模型模块内按 `gfx11/gfx12/sm_86/sm_120` 判断。
- 设备专用诊断开关（`STRATA_PATTN_SM60`、`STRATA_EXPERIMENTAL_SM60` 等）已逐步移除。

## 2026-12-28 简化第三批（无条件删除设备架构代码与 SDK 宏）
- 删除全部纯设备架构头文件：`sm120_series.hpp`、`sm75_series.hpp`、`bw_dense_defaults.hpp`、`bw_q4.hpp`、`xtx_q4.hpp`、`q4_arch_switch.hpp`、`q4_opt.hpp`、`rdna23_opt.hpp`、`halo_q4.hpp`、`kqp_*.hpp`、`r9700_q4*.hpp`、`amd_community.hpp`、`gfx_arch.hpp`、`r9700_suffix_sam.hpp`、`emulate.hpp`、`fused_tq_hip.hpp`、`rdna3_wddm_guard.hpp`、`gdn_chunk.hpp`、`gfx12_platform_defaults.hpp`。
- 删除设备实现/stub：`ace_ops_rdna_gr.cpp`、`ace_ops_rdna_mmvq.cpp`、`ace_ops_r9700_suffix_sam.cpp`、`ace_ops_gdn_chunk.cpp`、`ace_ops_qsa_pattn.cpp`、`green_ctx.hpp`、`nv_chunk.hpp`、`pending_cuda_error.hpp`、`win_hip_risky.hpp`。
- 删除/简化设备分支与 SDK 宏：Green Context、WinHipRisky、PATTN、NVFP4 sm120、RDNA2/RDNA3/RDNA4 Q4S WMMA/sdot4/fdot2、WMMA 张量核、q8_sm60、q8 rows1 卡型选择、r9700 teacher dumper、r9700 suffix SAM、HIP/WDDM 防护、CUDA/HIP 编译宏分支。
- 新增 `engine/include/strata/scheduler/prompt_rules.hpp`，保留仍有用的通用提示规则（prefill layer-major、route prior、window warm、small-card prompt path）。
- 简化 `pcie_share_rule.hpp`，仅显式 `STRATA_PCIE_FRAC_DEFAULT=auto` 开启；`grid_pad.hpp` 简化为恒等返回。
- 验证：`strata` 与 `test_modules` 构建通过（曾遇 GCC ICE，按先 `-j 2` 两次、后 `-j 1` 策略重试）；`ctest` 5/5；`bisect_math.sh ""` 基线 4。

## 2026-12-28 简化第四批（剩余设备路径 stub/C++ 分支）
- 删除 `wmma_gemm.h`（RDNA3 WMMA FP16/BF16 GEMM 声明，无调用）及 include。
- 删除 DFlash2 `df2_attn_wmma_g12_enabled` / `df2_attn_wmma_enabled` 与 gfx11/gfx12 WMMA attention 发射分支，`df2_attention_rows` 统一走 ACE `ace_kref_attn_part_kernel_v0`；`df2_bf16_ring_supported` 返回 false；BF16/gfx12 sparse 入口明确报错不再指向设备内核。
- 删除 QSA prompt attention 的 `qsa_hip_wmma_active`、`qsa_prompt_attn_matrix_cores_gfx12` 设备命名桩及声明；`gfx12_iq2s_default` 改为 false。

## 2026-12-28 简化第五批（SAM/R9700 与选择器设备分支）
- 删除 `SuffixDrafter` 的 128K Incremental SAM 引擎（`SamEngine`、`SamProposal`/`SamBranch`、`STRATA_R9700_Q4_SAM` 默认与 `sam_mode_` 分支）；保留原有 n-gram 后缀路径。SAM 的 O(1) 摊还后缀自动机与多分支概率标定思路属于 R9700 专用优化，后续若需要应由 ACE/引擎通用调度层按数据规模统一实现。
- 清理 `ace_ops_qsa_select.cpp` 中 gfx11/gfx12 WMMA 宏与常量、`sel_gfx12_device`/`sel_gfx103_device` 卡型判断、`rdna2_tiles` 双分支、`STRATA_SELECT_WMMA`/`STRATA_HALO_Q4_SELECT_WMMA` 开关与 `hip_wmma_used` 死分支；SIMT 选择统一使用 32/64 分块。
- `vmm.hpp` 去掉 Linux gfx103 特例判断（该 VMM 层已是纯运行时能力查询的桩）。

## 2026-12-28 简化第六批（删除 VMM 与弹性 KV/GDN 驱动依赖）
- 删除 `engine/include/strata/core/vmm.hpp` 与 `engine/src/engine/runtime/vmm.cpp`：设备虚拟内存的预留/映射/解映射应由 ACE 运行时提供，Strata 不再暴露 VMM 接口。
- 删除 `ExpertCache::set_vmm`/`vmm_range`/VMM 分支，专家缓存统一走 ACE 运行时普通分配与分段分配。
- 删除 `SuffixDrafter` 的 SAM 后，进一步移除 Qwen4 弹性 KV/GDN 的 VMM 实现：`ElasticPool`、`GdnElasticRegistry`、`qsa_kv_elastic_*`/`qsa_state_elastic_*`/`session_gdn_elastic_*` 保留为静态 KV 兼容桩（返回非弹性默认值），`kvg` 弹性路径降级为空操作。
- 删除 `STRATA_SLOT_GDN_ELASTIC`/`STRATA_KV_GROW` 的 VMM 内存借用实现；短期 KV 采用静态分配，后续在 ACE 内存接口之上实现分页 KV 与多设备放置。
- 删除 `expert_cache.hpp` 中 `STRATA_USE_HIP` 条件成员。

## 2026-12-28 简化第七批（移除 MoE 冷/热专家的 CPU/PCI 份额区分）
- 结论：ACE 是唯一计算后端，主机 CPU 专家执行路径已不存在；冷/热专家与 miss 全部由 ACE 设备处理。
- 删除 `cpu_moe_pool.{hpp,cpp}`（`CpuMoeMissPool`、`plan_cpu_moe_activation`、`CpuExpertsConfig`）与 `pcie_share_rule.hpp`（`PcieAuto` 份额公式），以及 `defaults_026.hpp` 的 `pcie_start_frac`。
- `expert_source.cpp`：删除 `PcieModel`、`ExpertDispatch::pcie_num`、`GpuPlanSink::device_hits_only`、reference placement 校验、PCIe 份额排序选择与全部主机 CPU 执行代码；miss 统一经 ACE 设备 staging（`kind=1`），staging 容量/未 pin 时显式失败；verify 窗口 staging 容量 `kStagingBlobs` 16 -> 64。
- `verify.{hpp,cpp}`/`verify_window.cpp`：删除 PCIe 余额采样（`m_bal_`/`h_bal_`/`set_pcie_balance`/`pause_pcie_balance`/`pcie_balance_on`）、`no_pcie_share`/`pcie_only_share` 与 `STRATA_VERIFY_DEVICE_HITS` 纯设备命中计划（无 CPU 执行后语义失效）。
- `generate.cpp` 等：删除 `--pcie-frac`/`--cpu-experts`、`pcie_num`/`pcie_frac`/`pcie_probe_gbps`、serve 侧 `CpuMoeMissPool`/`PcieAuto` 在线校准、请求参数 `pcie_frac`、draft-costs 中的 `pcie` 份额；保留 `probe_pcie_h2d_gbps`（prompt 规划与层拆分链路代价模型）与 `STRATA_DEVICE_PCIE_FILL` 设备端 fill。
- 验证（CUDA 后端）：`test_compute_plan` 4751 全过；`test_modules` 840/1、`test_module_kernels` 116/31、`test_module_bitwise` 42/7、`qwen4-block-test` 21/24，与既有基线失败集合一致，无回归。
- 后续清理（`544093250`）：删除 `resident_hits_plan` 声明/实现、`device_hits_env_on`/`build_device_hits_plan` 与 `device_hits_plan.hpp` 过时注释；重跑门禁与基线一致。

## 2026-12-28 简化第八批（任务2：删除设备相关无效代码）
- 删除仅 CUDA VMM 可用的分段专家缓存（`--vram-elastic`/`--vram-segment-mib`、`open_segmented`/`shrink`/`grow`、
  `VRAM` 命令、`expert_cache_refuse.hpp`、`reader_room.hpp`），专家缓存统一为一次连续设备分配。
- 删除旧多设备抽象头 `device_backend.hpp`/`device_policy.hpp`/`placement_table.hpp`/`kpack_path.hpp`、
  `staged_group_rule.hpp`（HIP 构建开关）、`dense_fp4_tc.hpp`（无实现的 Blackwell 声明）；
  `--device-order`/`--device-budget` 直接映射到 ACE 设备能力，删除 `--device-policy`/`--cold-device`/`--scheduler`/`--gpu` 与
  legacy HOT-COLD[-PLE] 角色解析；`test_modules.cpp` 同步去掉已不存在的 `src/engine/policy` 断言（现全过）。
- 删除 NVML 进程查询（`gpu_report.hpp` 的 dlopen/libnvidia-ml.so）、UMA 卡型专属死规则（`wddm_auto_reserve_mib`、
  `uma_carveout_all_vram_default`、`uma_pinned_complement_*`）、`own_only_switches.hpp` 的 `hip` 构建参数、
  `nvfp4_recipe.hpp` 的 `sm_major >= 10` 派发、`batch_groups.hpp` 的两卡 NVIDIA 串行组与 `prefill_cap_warn_skip`。
- 删除 R9700 QSA 稀疏 KV 池与 landmark tap 死子系统（`sparse_kv_on_`/`mtp_sparse_kv_on_` 恒 false）：
  `dflash2.cpp/hpp`、`mtp.cpp/hpp`、`prefill.cpp/hpp`、`generate.cpp`、`co_read.hpp` 及
  `ace_ops_dflash2.cpp` 中 7 个 unsupported 内核包装、`df2_tap_rows_strided_bf16` 共减 441 行。
- 验证（CUDA 后端）：`test_compute_plan` 4751 全过；`test_modules` 830 全过；`test_module_kernels` 116/31、
  `test_module_bitwise` 42/7、`qwen4-block-test` 21/24，与基线失败集合一致，无回归。

## 2026-12-28 简化第九批（任务1：decode/prefill 通用机制下沉到 engine scheduler）
- 将模型无关的提示分块规划规则从 `src/modules/qwen4/prefill` 迁到 `include/strata/scheduler`：
  `prefill_fit_out.hpp`、`prefill_equal_cut.hpp`、`prefill_loan.hpp`（统一 `strata::scheduler::*` 命名空间）。
- 删除恒假的小卡提示路径（`pf_small_hip = true` 导致 `small_card_prompt_path` 恒返回空）、`spill_lm_auto` 死分支、
  `pf_fused_override.hpp` 以及 `prompt_rules.hpp` 的冗余设备参数与 `own_only_user_named`。
- 下沉 `borrowed_pool_tracker.hpp`（借用缓存写入追踪）、`decode_window.hpp`（验证窗口选择）、
  `decode_batch_rows.hpp`（批次行布局与压缩）。
- 将 `decode_window_planner.hpp`、`decode_batch_direct_slot.hpp`、`decode_batch_groups.hpp` 统一收拢到
  `include/strata/scheduler`，使 batch/window 规划、准入与分组流水线成为 runtime 层能力。
- 验证（CUDA 后端）：`test_compute_plan` 4751 全过；`test_modules` 830 全过；
  `test_module_kernels` 116/31、`test_module_bitwise` 42/7、`qwen4-block-test` 21/24，与基线失败集合一致。
- 提交：`0a45236`、`62cbf341a`、`efb79997c`。

## 2026-12-28 简化第十批（任务4：恒假设备常量与死 helper 清理）
- 删除 `#1630` Windows HIP `auto_chunk_cap` / `warn_user_chunk` 整套失效机制与 `host_limits.hpp`，
  清除 `Options::prefill_auto_cap` / `prefill_auto_bare` / `prefill_cap_warn` 及 6 处恒假守卫；
  `fallback_safety_headroom(bool windows)` 收敛为固定 4 GiB。
- 删除无调用或恒定的设备构建标志：`metal_window_slim`、`metal_spec_batch`/`metal_extra`、
  `win_hip`、`kMmqBuilt`、`kWindowsHost`、`ckpt_default_build`、`cond_graph_on`、
  `layer_ar_metal`、`grp_conv_commit`、`pcie_ov_metal`、`l2pf_cuda`、`kKvaBackend` 的 Metal 分支。
- 删除 `SelectorOp::active_bound` 与 `SelectorOp::reg7` 两个无调用方法。
- 验证（CUDA 后端）：`test_compute_plan` 4751 全过；`test_modules` 830 全过；
  `test_module_kernels` 116/31、`test_module_bitwise` 42/7、`qwen4-block-test` 21/24，与基线失败集合一致。
- 提交：`00098a47b` 及本批 selector 清理。
