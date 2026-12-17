# MI50 内核耗时占比分析（2026-12-17）

本文用引擎**内建的阶段计时**实测 Strata 在 MI50（gfx906）上跑 Qwen4-35B-A3B 时，
时间花在哪些内核/阶段上，用于定位进一步优化的重点。所有数字是实测，附测量条件。

## 测量方法

- 引擎开关：`STRATA_PREFILL_TIMING=1`（prefill 路径按 GPU event 分 26 个 phase）、
  `STRATA_DECODE_TIMING=1`（decode 每窗口按阶段分解）。两者对正常路径无副作用，
  实测 prefill/decode 吞吐与基线一致（见下）。
- 配置：合并版引擎 `build-906-merged/strata` + `tuning/best.json` 全部 18 个开关，
  日志单独写到 `logs/engine-profile.log`。
- 采集：`bench/prefill_ab.py`（1K/4K/16K 各 3 次）+ `bench/decode_ab.py`（4 提示×3，共 12 次）。
  得到 10 条 prefill timing、23 条 decode timing 样本。
- 复现：`bench/parse_kernel_timing.py logs/engine-profile.log`
  （完整输出存于 `bench/results/kernel-timing-breakdown.txt`）。
- 无副作用核验：本次采集 prefill 1K/4K/16K = 1078/1386/1471 tok/s、decode 中位 115.3 tok/s，
  与 `tuning/best.json` 基线（≈1074/1395/1480、119–120）在波动范围内一致。

## Prefill：各阶段 GPU 时间占比

按 phase 的绝对 ms 跨样本求和再算占比（GPU timeline 各 phase 之和 ≈ 总时间）。

| phase | 全部长度 | ~1K | ~4K | ~16K |
|---|---:|---:|---:|---:|
| **gemm gate/up**（MoE 门控+上投影） | **30.6%** | **49.3%** | 31.9% | 28.1% |
| **qsa attn**（注意力） | **18.5%** | 5.1% | 16.1% | **20.6%** |
| gdn（GDN 主体） | 13.5% | 11.1% | 13.5% | 13.8% |
| gdn recurrence（循环） | 8.1% | 5.6% | 8.2% | 8.4% |
| qsa proj | 5.1% | 4.6% | 5.3% | 5.2% |
| gdn out proj | 4.2% | 4.3% | 4.5% | 4.1% |
| hc read: down+silu | 4.1% | 5.9% | 5.1% | 3.6% |
| hc read: up | 3.8% | 3.6% | 3.9% | 3.8% |
| router+shared | 3.3% | 4.3% | 3.9% | 3.1% |
| qsa select | 2.3% | 0.1% | 0.8% | 2.9% |
| 其余 16 项 | < 2% 每项 | — | — | — |

**归类占比（全部长度）**：
- MoE GEMM 类（gemm gate/up + gemm down + router+shared + dequant + gather + combine）≈ 35%
- 注意力类（qsa attn + qsa proj + qsa select + qsa indexer gemms）≈ 26%
- GDN 类（gdn + recurrence + out proj + conv+gates）≈ 27%
- HC 读取类（down+silu + up + inject + mix + write）≈ 11%

## Decode：每窗口 19.9 ms 的去向

| 阶段 | ms/window | 占比 |
|---|---:|---:|
| **verify**（验证窗口，GPU） | 17.01 | **84.9%** |
| **draft**（DFlash2 草稿） | 3.02 | **15.1%** |
| commit/emit | 0.01 | ~0% |
| adapt wait / join / other | ~0 | ~0% |

verify 内部：GPU 计算 16.91 ms（99.4%），host 侧 stage 仅 0.10 ms（0.6%）。
即 decode 的瓶颈几乎全在 GPU 验证窗口，host 调度、专家分组、PCIe 等待都可忽略
（per layer-window 的 CPU experts / VRAM hits / PCIe 全为 0，说明专家全在 VRAM、无换入换出）。

## 结论与优化重点（按收益潜力排序）

1. **MoE `gemm gate/up` 是最大单点**：全部长度 30.6%，短 prompt 高达 49.3%。
   这是 prompt 阶段每个专家的门控+上投影 GEMM。若还有空间，优化它的收益最直接；
   当前已用 `STRATA_HIP_PROMPT_F16`（rocBLAS FP16）+ 校准解表 + `RDNA2_SGEMM`。
   注意：日志显示解表里 `f16o 256 8192 256 526` 的 solution 在运行时被拒、
   回退默认内核（仅启动 warm-up 出现 2 次，未触发三次回退阈值）。校准工具现已可在
   gfx906 上构建（`tune_rocblas`），可重跑该 shape 确认是否有更优解。
2. **注意力是长上下文的第二热点**：`qsa attn` 从 1K 的 5.1% 升到 16K 的 20.6%，
   `qsa select` 也从 0.1% 升到 2.9%。优化长 prompt 应盯 attention（已启用
   `ATTN_QUERY_SWIZZLE` + `ATTN_REDUCE12` + `PREFILL_RING=256`），短 prompt 无需再投。
3. **GDN 是稳定的第三块（~27%）**：`gdn` + recurrence + out proj 合计约 27%，
   各长度占比稳定。已启用 `GDN_HEAD/PP/NOY/CONVL2/COMMIT_HI`，剩余开关源码注释多标
   "测过更慢"。除非重写内核，边际收益有限。
4. **Decode 优化要盯 verify 而非 draft**：verify 占 85%，draft 仅 15%。继续优化草稿器的
   收益上限只有 15%；verify 内部才是主战场，但它由 48 层 MoE/GDN/QSA 内核堆叠而成，
   即前面 prefill 分析的那些热点在 decode 的复用。
5. **host 侧已无优化空间**：decode 的 adapt wait / per-layer host / PCIe 全是 0，
   prefill 的 host staging 仅 236 ms（占 wall 的 ~8% 且非 GPU 瓶颈）。不要再投 CPU 调度。

## 局限与诚实说明

- phase 占比来自 GPU event 区间：区间空隙被计入前一个 phase（源码注释明示），因此
  "等待专家/host" 类开销会摊到相邻 phase。本配置专家全在 VRAM，这类空隙很小。
- `STRATA_VERIFY_PROFILE=1` 能给出 verify 内部 35 个 kernel 的逐 ms，但它会关闭
  df_branch / side_mixer / fuse 等快速路径、只在 bench 模式输出，改变执行路径，
  故**未**用它做代表性测量。verify 内部的相对构成推断自 prefill 的同类内核占比。
- 所有占比是本配置（Qwen4-35B-A3B、UD-Q4_K_M、KV int8、全调优开关、MI50）下的实测，
  换模型/量化/KV 策略需重测。

## 第二轮针对性优化尝试（2026-12-17，合并版之后）

按上面的占比，直接对前三类热点做了可回退的 A/B；所有实验都从同一个合并版引擎出发，
prefill 用 1K/4K/16K × 3 次（唯一 nonce 强制全量 fresh），decode 用 3 提示 × 9 次 =
27 个样本。基线是 `build-906-merged/strata` + `tuning/best.json`。

| 尝试 | 作用点 | prefill 1K / 4K / 16K (tok/s) | decode 中位 (tok/s) | 结论 |
|---|---|---:|---:|---|
| 基线（同场重测） | 现有最优 | 1088.3 / 1396.5 / 1473.8 | 115.9 | 对照 |
| `STRATA_I8_TM=2` | MoE gate/up int8 tile 2 | 1056.4 / 1288.5 / 1299.6 | — | 明显变慢，放弃 |
| `STRATA_I8_TM=4` | MoE gate/up int8 tile 4 | 1086.9 / 1372.8 / 1360.3 | — | 16K -7.7%，放弃 |
| `STRATA_GDN_PP=2` | GDN recurrence 每 lane 两列 | 1028.0 / 1307.8 / 1396.0 | — | 各长度均变慢，保留 PP=1 |
| attention value loop `#pragma unroll 4` | QSA attention（长上下文第二热点），gfx906 专属编译 | 1082.8 / 1392.8 / 1474.1 | 115.6 | 在噪声内且略慢，改动已回退 |
| `I8_BLK_UNROLL=2` | MoE gate/up 的 32 值子块双展开，gfx906 构建 | 1071.3 / 1395.8 / 1473.6 | 115.7 | 在噪声内且略慢，改动已回退 |

要点：
- `STRATA_I8_TM` 不设时引擎按每组专家数自动选 tile（本配置对应 8）；显式降到 2/4
  会减少每个 block 的专家条目，反而损失吞吐。这说明当前自动 tile 选择已是最优档。
- GDN PP=2 是给 RDNA4 调的两列布局，在 gfx906 上不如 PP=1；此前 `PP=1` 的选择得到确认。
- 两个编译级展开尝试都保持数值语义，但实测没有正向收益，源码已恢复原状；**不要把这些
  当作“已合并优化”**。当前 `best.json` 仍是实测最优点，不再叠加无收益开关。

原始数据（本轮新增，gitignored）：
- `bench/results/prefill-merged-baseline2.json`、`decode-merged-baseline2.json`
- `bench/results/prefill-i8-tm2-new.json`、`prefill-i8-tm4-new.json`、`prefill-gdn-pp2-new.json`
- `bench/results/prefill-attn-unroll4.json`、`decode-attn-unroll4.json`
- `bench/results/prefill-i8-unroll2.json`、`decode-i8-unroll2.json`

## 第三轮内核算法尝试（2026-12-17，针对最大两类热点的新内核）

第二轮全部是参数/展开级尝试，第三轮改为真正的算法级改动，均只编译进 gfx906 路径、
带环境变量开关或可整体回退，与同一基线（`build-906-merged/strata` + `tuning/best.json`）
同场对比。prefill 1K/4K/16K × 3，decode 27 样本。

| 尝试 | 作用点 | prefill 1K / 4K / 16K (tok/s) | decode 中位 (tok/s) | 结论 |
|---|---|---:|---:|---|
| 基线（同场重测） | 现有最优 | 1088.3 / 1396.5 / 1473.8 | 115.9 | 对照 |
| `attn_online_kernel`（在线 softmax 单遍注意力，`STRATA_GFX906_ATTN_ONLINE=1`） | QSA attention：单 CTA 持 query tile + 运行 (M,L,acc) 走完所选 cell，替代 64-cell chunk split-K + merge | 1078.3 / 1290.1 / 1366.1 | 113.5 | 各长度均明显变慢（4K -7.6%、16K -7.3%），放弃 |
| `i8b_block_dot` 满波快路径（tile 8 无分支展开，在线注意力关闭时复测） | MoE gate/up int8 tile 8：满 16-entry 波去尾判断 | 1092.9 / 1349.3 / 1454.4 | — | 1K 持平、4K -3.4%、16K -1.3%，无收益，放弃 |

要点：
- 在线 softmax 单遍在 MI50 上输给现有 split-K：一次 64-cell chunk 的 `attn_chunk_kernel`
  分数/价值访存已经被 QUERY_SWIZZLE + REDUCE12 调到位，单遍版本的每 chunk 两次
  `__syncthreads()` 与串行 tile 遍历反而拖慢；merge v2 早已跳过空 chunk，scratch 往返
  并非实际瓶颈。
- i8 tile 8 的尾波分支在源码层面看似可省，但去掉后编译器调度变差（4K 组平均专家数
  正好落在满/非满波交界），实测负收益。当前 `i8b_kernel` 保持原样即最优。
- 两处改动均已从源码回退，仓库回到基线 `beaf10a`；`build-906-i8u2` 中的实验二进制
  仅作留档，服务已恢复 `build-906-merged/strata` + `tuning/best.json`。
- 结论更新：注意力与 i8 gate/up 的“重写内核”方向在 gfx906 上两次尝试均未超过现有
  实现，剩余空间更可能在 rocBLAS 解表补行（dense 路径）或同后端第二张 AMD 卡的分片
  （见 `bench/multi_gpu_probe.py`），后者本机暂不具备硬件条件。

原始数据（本轮新增，gitignored）：
- `bench/results/prefill-opt-online.json`、`decode-opt-online.json`、`prefill-opt-offline.json`
