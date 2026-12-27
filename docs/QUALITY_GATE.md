---
title: 质量门禁与位级正确性验证
status: current
updated: 2026-12-27
---

# 质量门禁（Quality Gate）

门禁入口：[`tools/gate.sh`](../tools/gate.sh)。任何触及计算内核、模块桥接、量化路径或
调度计划的改动，提交前必须跑通门禁；门禁失败不得提交。

## 1. 阶段与判据

| 阶段 | 命令 | 判据 | 默认超时 |
| --- | --- | --- | --- |
| build | cmake 配置 + 构建 `strata` 与 4 个测试二进制 | 编译零错误 | 1800s |
| compute_plan | `test_compute_plan` | 全部检查通过 | 1200s |
| modules | `test_modules` | 全部检查通过 | 1200s |
| module_kernels | `test_module_kernels` | 全部检查通过（松散容差数值） | 1200s |
| module_bitwise | `test_module_bitwise` | 全部用例与 golden 一致 | 1200s |
| qwen4_blocks | `strata --qwen4-block-test` | 45 项块级哈希与 golden 一致 | 1200s |

用法：

```bash
tools/gate.sh                      # 全部阶段
tools/gate.sh --only build,module_bitwise
tools/gate.sh --skip module_bitwise
tools/gate.sh --list
tools/gate.sh --timeout 1800       # 覆盖单阶段超时
```

每个阶段独立硬超时（`timeout -k 30`），禁止无限运行；日志按轮落盘
`logs/gate/<时间戳>/<阶段>.log`，失败时自动打印尾部（`GATE_FAIL_TAIL`，默认 30 行）。
环境变量：`GATE_BUILD_DIR`、`GATE_TIMEOUT`（或分阶段 `GATE_TIMEOUT_BUILD`/`GATE_TIMEOUT_TEST`）、
`GATE_LOG_DIR`、`GATE_FAIL_TAIL`。

## 2. 位级验证方法

两套互补的位级 golden，输入/权重全部由**固定种子确定性 RNG 合成**（不加载真实模型权重），
输出逐字节计算 128-bit 双哈希与 golden 比对：

1. **模块级**：[`engine/tests/module/test_module_bitwise.cpp`](../engine/tests/module/test_module_bitwise.cpp)
   → golden [`engine/tests/module/module_bitwise_golden.txt`](../engine/tests/module/module_bitwise_golden.txt)。
   通过模块统一接口（`module::get` + `compute`）真实执行，验证模块桥接契约。
2. **块级**：[`engine/src/modules/qwen4/qwen4_blocks.cpp`](../engine/src/modules/qwen4/qwen4_blocks.cpp)
   （`strata --qwen4-block-test`）→ golden [`engine/tests/qwen4/block_golden.txt`](../engine/tests/qwen4/block_golden.txt)。
   直接调用生产宿主 op 原语，验证内核位级行为。

模型类验证（`model/one_layer_gdn_t1/t3`）随机构造**单层、无 PLE** 的 Qwen4 GDN 前向：
x → Q8_0 合成权重 MMVQ qkv/z 投影 → conv1d → ab(gate/beta) → recurrent step(rms_norm)
→ Q8_0 合成权重 MMVQ 输出投影。不运行完整 Qwen4 模型。

## 3. golden 基线规则

- **基线以当前程序计算结果为准**：`--update-golden` 重新生成。
- 更新 golden 必须经过人工复核：diff 中每一处哈希变化都要能解释（内核改动、装置修正），
  并在提交信息中说明；不得用"重新生成"掩盖回归。
- 任一方向的行为变化都会使门禁失败并强制复核：内核移植完成（ERR/ABORT → 哈希）、
  已支持类型回归（哈希 → ERR/ABORT）。
- 测试失败要定位根因，不靠删断言、改期望值或跳过用例来"通过"。

## 4. 计算模块覆盖矩阵

| 模块 | 位级覆盖 | 位置 |
| --- | --- | --- |
| elementwise | ✓ 哈希（cast_bf16/rms_norm/gate_apply） | module_bitwise |
| quantization | ✓ 哈希（quantize q8_1 行/列布局） | module_bitwise |
| gemm | ✓ 哈希 + 错误契约（18 种 MMVQ 类型 × 单列/三列） | module_bitwise |
| sampler | ✓ 哈希（greedy/惩罚/随机采样定种子） | module_bitwise |
| speculative_decoding | ✓ 哈希（draft greedy/采样、verify spec/proposal） | module_bitwise |
| qwen4 | ✓ 哈希（单层无 PLE GDN 前向，t1/t3） | qwen4_blocks `model/` |
| gated_deltanet | ✓ 哈希（conv/ab/step，t1/t3，commit/verify） | qwen4_blocks `gdn/` |
| sparse_attention | ✓ 哈希（QSA 打分/选择/decode 注意力） | qwen4_blocks `qsa/` |
| mixture_of_experts | ✓ 哈希（router top-k + 专家 FFN 12/13/14/23） | qwen4_blocks `moe_*` |
| shared_expert | ✓ 哈希（native Q8_0 gate/up/down，t1/t3） | qwen4_blocks `shared_expert/` |
| per_layer_embedding | ✓ 哈希（PLE 表构建/查询） | qwen4_blocks `ple/` |
| hyper_connection | ✓ 哈希（GR read/write/apply） | qwen4_blocks `gr/` |
| feed_forward | 模块 compute 桥接未实现（返回 kNotSupported）；稠密块本身由 `dense/` 覆盖 | qwen4_blocks `dense/` |

DFlash2 草稿路径由 `df2/` 覆盖；非贪心采样的 split/merge 内核由 sampler 用例间接覆盖。

## 5. 量化数据格式覆盖

`native_mmvq` 声明支持 18 种 GGUF 量化类型。门禁以"现状覆盖 + 错误契约"方式全覆盖：

| 状态 | 类型 | golden 记录 |
| --- | --- | --- |
| ACE 内核已映射，位级哈希 | Q8_0 (8) | 输出哈希 |
| 未映射，模块桥接干净报错 | Q4_0 (2)、Q5_0 (6)、IQ4_NL (20)、Q2_0 (42)、Q3_K (11)、Q4_K (12)、Q5_K (13)、Q6_K (14)、IQ4_XS (23) | `ERR` |
| 未映射，内核层 exit（子进程隔离） | Q5_1 (7)、IQ2_XXS (16)、IQ2_XS (17)、IQ3_XXS (18)、IQ1_S (19)、IQ3_S (21)、IQ2_S (22)、IQ1_M (29) | `ABORT` |

- MoE 专家内的 Q4_K/Q5_K/Q6_K/IQ4_XS 由专家融合内核覆盖（qwen4_blocks `moe_experts/`，位级哈希）。
- F16/BF16/F32 不走 MMVQ，由 `dense/`、`gdn/` 等用例中的 BF16 权重路径覆盖。
- MMVQ 结构上不支持的类型（Q4_1、Q8_1、Q8_K、Q1_0、MXFP4、NVFP4 等）不在 gemm 模块契约内。
- **遗留项**：上表 `ERR`/`ABORT` 的 17 种类型如需进入生产单列 GEMV 路径，必须先移植
  ACE wave 内核并对照 CUDA 参考实现验证位级一致，然后将其 golden 从契约记录升级为输出哈希。

## 6. 新增用例方法

1. 模块级：在 `test_module_bitwise.cpp` 添加 `add_case`（固定种子、合成输入、哈希输出区域），
   `--update-golden` 生成基线，复核 diff 后提交 golden。
2. 块级：在 `qwen4_blocks.cpp` 添加 `register_*_cases`，同上。
3. 用例必须可在门禁超时内完成；不得依赖真实模型资产；不得引入跨运行非确定性
   （未初始化内存、并行归约竞态等——发现即修复，不得绕过）。