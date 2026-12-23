# ace（AgierCompute）接入实验

状态：实验，未启用。默认路径不受影响（构建开关默认 OFF，运行期开关默认 0）。

## 怎么开

```sh
cmake -S engine -B build-906-merged -DSTRATA_USE_ACE=ON      # 只多一个 ace_gdn_ab 目标
cmake --build build-906-merged --target ace_gdn_ab
STRATA_USE_ACE=1 ACE_BACKEND_DIR=/home/bing/agierCompute/build/lib \
  LD_LIBRARY_PATH=/home/bing/agierCompute/build/lib:/opt/rocm/lib ./build-906-merged/ace_gdn_ab
```

`STRATA_USE_ACE` 不设或为 0 时只跑 Strata 侧（= 现在的默认路径，不碰 ace）。
`ace_gdn_ab` 是唯一新增的东西：同一进程、同一张卡、同一批缓冲区，同一个算子分别用
Strata 的内核和 ace 的内置内核跑。引擎源码、默认路径、发布产物都没有改动。
ace 是 ASAN 构建时，运行时需要 `LD_PRELOAD` ASAN 运行库（见 ace 仓库的 bench 说明）。

## 第五次实测：MoE 专家 FFN（MI50 gfx906 60 CU，2026-12-23，同一次运行）

decode 的阶段消融里专家段占 37%（ace 侧 `bench_qwen4_decode`），之前一直没进这个 A/B。
现在加进来了：**一个 token、一层、top-8、H=2048 / I=512**（Qwen4-35B-A3B 的专家几何），
8 个专家各 1 个 entry，slot→专家的映射故意打乱（5,0,7,2,6,1,4,3）以验证 gather 语义。
两边吃**同一批 int8 权重值、同一个缩放**：

- Strata：GGUF Q8_0 块（每 32 值 34 字节，fp16 d + 32 int8），一个专家一个
  `[gate | up | down]` blob。`native_expert_grouped` 一次调用跑完所有专家的 gate/up、
  SwiGLU、h 的 q8_1 量化与 down，输出每个 entry 一行；加权聚合是第二个调用
  `native_moe_combine`（k=8）。所以 Strata 的合计是这两个调用。
- ace：Q8_PACKED（行主序 int8 + 每 32 一个 float 缩放）。`ace_llm_moe_gu`
  （gate/up + SwiGLU 一个内核）、`ace_llm_moe_down`（down + 加权聚合一个内核）。
- 激活：Strata 吃 q8_1（输入量化在内核外，单独计时，不计入任何一边），ace 吃 F16。

| 侧 | 专家权重格式 | 每层权重字节 | 时间 | GB/s |
| --- | --- | --- | --- | --- |
| Strata `native_expert_grouped` + `native_moe_combine` | Q8_0 / Q8_0 | 26.74 MB | **70.4 us** | 380 |
| Strata 同上 | Q4_K / Q5_K（Qwen4 的 UD-Q4_K_M 专家正是这组类型） | 15.20 MB | **62.4 us** | 244 |
| ace `moe_gu` + `moe_down`（默认路径：每次调用同步） | int8 | 28.31 MB | 69.3 us（净 69.0） | 408 |
| ace 同上，两次调用入同一条流、一批一次 sync | int8 | 28.31 MB | **61.9 us** | 458 |
| Strata 的输入激活量化 `native_quantize_q8_1`（1 token） | — | 0.07 MB | 10.7 us | — |

结论：

1. **同精度（int8）、同几何：ace 快 1.14 倍**（61.9 对 70.4 us）。把 Strata 还必须做的
   输入 q8_1 量化也算上，是 81.1 对 61.9，**1.31 倍**。ace 的权重字节还多 5.9%
   （float 缩放对 fp16 缩放），所以它是在多读 1.6 MB 的情况下赢的。
2. **ace 的浪费全在同步**：默认路径每次调用同步，两次调用 69.3 us，入同一条流后
   61.9 us；差的 7.4 us（每次 3.7 us）与内核大小无关。集成必须走
   `ace_set_active_stream` + 一批一次 sync。
3. **但 Strata 在真实量化上更快**：Q4_K/Q5_K 的专家段 62.4 us，比 int8 的 70.4 us 快
   11%，因为字节少 43%。它只跑到 244 GB/s（4.5 bit 的解包是算力瓶颈，不是带宽）。
   ace **没有任何 Q4_K/Q5_K 专家内核**，所以「把专家段交给 ace」目前等于「权重必须是
   int8」，而 int8 比 UD-Q4_K_M 的专家多 74% 字节（26.74 对 15.20 MB）。两层代价叠
   起来：在真实模型上换 ace 的专家段不是免费的，要么收益被多读的字节吃掉，要么得让
   ace 补 Q4_K/Q5_K 的专家内核（或让模型换成 Q8_0 专家）。
4. **Strata 自己还有一块**：T=1 时每个专家只有一行激活，权重完全没有复用，grouped
   内核只跑到 380 GB/s，而 Strata 的 Q8_0 GEMV 在 4096→2048 上是 167 GB/s、在
   2048→8192 上是 500~682 GB/s——专家段既没有 GEMV 的发射地板问题，也没有接近带宽
   上限。这一格与 ace 无关，是 Strata 侧自己的优化点。
5. **数值**：同一批 int8 权重与同一个缩放，Strata 的聚合输出对 ace 的，最大绝对差
   2.1e2 / |最大输出| 1.9e4 = **1.1% 相对**。差别只来自 Strata 的 int8 激活量化（输入
   的 q8_1 与 down 前 h 的 q8_1），ace 用 F16 激活。这不是两条链算错：第一版把
   slot 与 expert 的对应关系接错时这个数是 69%，按引擎的 grouped 表对齐（group 按专家
   排序、entry 按 (token, slot) 写行）后才落到 1.1%。

计时口径：Strata 侧事件计时、100 次连续入队；ace 侧墙钟，一次一批（100 次）里每次调用
同步或一批一次 sync，两个数都列出来。同日两次运行之间重复性 ±2% 内
（70.42 / 70.66 / 71.10 us 为 Q8_0 那一行的三次读数）。

## 第四次实测（MI50 gfx906 60 CU，2026-12-23 晚，`ace_gdn_ab` 默认 200 次迭代）

ace 侧这一轮改的是 Q8_0 的 small-M batch（多列）几何：LDS 激活分块 + lane 在 K 上
协作读权重 + 2 字节对齐的 32 位解码（`ace_gemv_q8_0_batch_lds_body`，见 ace 仓库
`docs/BACKEND_STATUS.md` 的 v1.36.0）。GDN 那半边没有改动，数字与第三次的差别在
机器波动范围内（`fused_gdn_step_norm` 20.95 对 25.54 us）。

### Q8_0 GEMV（同一天、同一次运行；`strata/ace` 列小于 1 表示 ace 更快）

| 形状 | 列 | Strata `native_mmvq` | ace `builtin_gemv[_batch]` | 比值 |
| --- | --- | --- | --- | --- |
| 2048→8192（17.83 MB） | 1 | 31.3 us / 569.2 GB/s | 36.5 / 487.8 | 1.17x |
| | 4 | 53.6 / 332.3 | **80.3 / 221.9**（改前 218.8） | 1.50x |
| | 6 | 98.1 / 181.7 | **111.9 / 159.3**（改前 261.2） | 1.14x |
| 4096→2048（8.91 MB） | 1 | 53.3 / 167.1 | **27.6 / 322.6** | **0.52x** |
| | 4 | 46.5 / 191.5 | 53.2 / 167.6（改前 123.2） | 1.14x |
| | 6 | 46.7 / 191.0 | 74.8 / 119.1（改前 148.2） | 1.60x |
| 2048→512（1.11 MB） | 1 | 5.3 / 211.8 | 14.5 / 76.9 | 2.76x |
| | 4 | 8.4 / 132.3 | 23.3 / 47.8（改前 38.6） | 2.77x |
| | 6 | 10.7 / 104.1 | 28.1 / 39.7（改前 40.8） | 2.62x |

结论变了三处：

- **大形状的多列差距从 2.6~4.5 倍收到 1.1~1.5 倍**：2048→8192 的 6 列 261.2 →
  111.9 us，4096→2048 的 4/6 列 123.2/148.2 → 53.2/74.8 us。ace 侧自己的 bench
  同形状（异步、不含每次同步）是 118.9 与 52.9/73.9 us，与本表一致。
- **1 列 4096→2048 ace 反超 1.9 倍**（27.6 对 53.3 us），这一档第三次就是 ace 快，
  这轮没动它。
- **2048→512 仍是 2.6~2.8 倍**，且不随列数改善：ace 每次调用的固定开销约 4.7 us
  （ace 异步 23.4 us 对 A/B 里同步调用的 28.1 us），而整个内核只有 10~20 us 量级。
  这是发射地板，不是带宽或指令问题（见下面「下一步」第 4 条）。

**口径提醒**：Strata 的 `native_mmvq` 吃的是 `native_quantize_q8_1` 量化好的 int8
激活（量化在内核外、不计时），ace 的 Q8_0 batch 吃 F32 激活；同一份权重下 ace 的
激活字节是 Strata 的 4 倍。所以「ace 用 4 倍激活字节只慢 1.1~1.6 倍」是这轮真正
的结论，而不是两者算术效率相同。

## 第三次实测（MI50 gfx906 60 CU，2026-12-23，`ace_gdn_ab` 默认 200 次迭代）

前两次的数字已作废：ace 的 Q8 GEMV 与 GDN scan 都改过（单列快路径、`qkv_stride`），
表里只保留当天同一次运行的结果。两次运行之间数字重复性在 ±5% 内。

### GDN（S=128 h_k=16 h_v=32，state 2.10 MB）

| 调用 | 时间 | 语义 |
| --- | --- | --- |
| `kernels::gdn_step`（Strata，T=1） | 103.83 us | 递推 |
| `kernels::fused_gdn_step_norm`（Strata，T=1） | **25.54 us** | 递推 + out-norm，引擎实际用的单 token 调用 |
| `builtin_gdn_step`（ace，T=1） | 27.37 us | 只有递推，**无 out-norm** |
| `kernels::gdn_step_norm_multi`（Strata，T=8） | 82.38 us（10.30 us/token） | 递推 + out-norm |
| `builtin_gdn_scan`（ace，T=8） | 44.61 us（5.53 us/token） | **无 out-norm** |
| `kernels::gdn_out_norm`（Strata） | 13.94 us | rms × gamma × sigmoid(z)，一次发射 |
| `ace_llm_rmsnorm`（ace，稳态） | 13.27 us | rms × gamma，**无 sigmoid(z) 门** |

同语义组合（相加，因为 ace 侧没有融合）：

| 窗口 | ace 组合 | Strata | 比值 |
| --- | --- | --- | --- |
| T=1 | 27.37 + 13.94 = 41.31 us | 25.54 us | **慢 1.62x** |
| T=8 | 44.61 + 14.19 = 58.80 us | 82.38 us | **快 1.41x** |

结论：**验证窗口（T≥8）上 ace 的组合已经赢 Strata 1.4 倍，单 token 上仍慢 1.6 倍。**
单 token 慢的原因是 ace 的 step 只做递推（27.37 us 对 25.54 us 的「递推 + 归一化」整包），
差的那 14 us 正好是 Strata 融进同一个内核的 out-norm。T=8 时 Strata 的 multi 版本
随 token 数变慢（10.30 us/token），ace 的 scan 是 5.53 us/token，所以窗口越长 ace 越占优。

`ace_llm_rmsnorm` 第一次调用是 104 us（含模块加载），稳态 13.27 us 与 Strata 的
`gdn_out_norm` 13.94 us 同量级——注意 Strata 那个还多做了 sigmoid(z) 门。
两边输出的一致性检查：32 行 × 128，最大相对误差 2.91e-07。

### Q8_0 GEMV（GGUF Q8_0 block，34 B / 32 值）

`ncols` 是 verify 窗口的列数。

| 形状 | 1 列 | 4 列 | 6 列 |
| --- | --- | --- | --- |
| 2048→8192（GDN qkv / QSA q，17.83 MB） | Strata 31.7 us / **562.5 GB/s**，ace 39.3 / 454.1（1.24x） | Strata 53.6 / 332.6，ace 218.8 / 81.5（**4.08x**） | Strata 98.2 / 181.6，ace 261.2 / 68.2（2.66x） |
| 4096→2048（GDN/QSA out，8.91 MB） | Strata 53.5 / 166.7，ace 28.3 / **315.3**（**0.53x，ace 快 1.9 倍**） | Strata 46.7 / 191.0，ace 123.2 / 72.3（2.64x） | Strata 46.7 / 190.8，ace 148.2 / 60.1（3.17x） |
| 2048→512（QSA k/v，1.11 MB） | Strata 5.4 / 204.9，ace 16.0 / 69.7（2.94x） | Strata 8.5 / 130.3，ace 38.6 / 28.9（4.52x） | Strata 12.1 / 92.1，ace 40.8 / 27.3（3.37x） |

结论：

- **单列中等形状 ace 反超了**：4096→2048 上 ace 315.3 GB/s 对 Strata 166.7，快 1.9 倍。
  上一版文档里这一行是「ace 156.0，1.07x」，ace 侧改过单列快路径后结论变了。
- **单列仍有两条输**：大形状 2048→8192 慢 1.24 倍（454 对 562），小形状 2048→512 慢
  2.9 倍（69.7 对 204.9，1.11 MB 已经进入发射开销的地板）。
- **多列（DFlash2 验证窗口的形状）全线落后 2.6~4.5 倍**，4 列 81.5 GB/s、6 列 68.2 GB/s。
  原因是 ace 的 Q8_0 batch 还走旧实现（每 wave 一行、逐 token 顺序），ace 侧已经做好的
  small-M LDS 分块只接在 Q8_PACKED 上，没接到 Q8_0。这是当前最大的一块短板。

## 局限

- MoE 专家段只测了 **T=1（decode）**。验证窗口 / prompt 的专家段（T≥8，每个专家多行）
  没测：ace 的 `moe_gu` / `moe_down` 只支持 T=1，多行要走 `ace_llm_moe_ffn_i8` 的
  分组 GEMM（9 次发射），是另一条链，ace 侧自己测过 M=1 时一层 543 us。
- Q4_K / Q5_K 那一行只有 Strata 侧：ace 没有这两个格式的专家内核，所以它不能当成
  「同一精度的对比」，只是「真实模型上 Strata 现在付多少」。
- MoE 那两格的激活精度不同（Strata int8、ace F16），所以是 1.1% 的相对一致性，不是逐位相等。
- GDN 的 T=1 行语义不对等（ace 无 out-norm），表里已用「组合」行对齐，不拿 27.37
  直接对 25.54 说事。
- 计时用调用前后的事件/墙钟，含每次调用的同步开销（ace 侧每次约 0.26 us；但默认路径
  每次调用是一次完整同步，见 MoE 那一节的第 2 条）。
- 单卡，同日两次运行之间的重复性在 ±5% 内，没有跨日复测。
- Q8_0 的多列数字里 6 列 4096→2048 取自同日另一次运行（46.7/190.8 与 148.2/60.1），
  因为那次输出被截断。

## 下一步（按收益）

1. ~~**给 ace 的 Q8_0 batch 补 small-M LDS 分块**~~ —— 第四次实测已完成，大形状
   2.6~4.5 倍 → 1.1~1.6 倍。剩下的两块：**2048→512 的发射地板**（ace 每次调用
   固定 4.7 us，见下一条）和 **ace 的 F32 激活 ABI**（Strata 的 int8 激活字节数
   只有 1/4；要真正对齐，ace 需要一个「Q8_0 权重 × int8 激活」入口，目前
   int8 激活只有 Q8_PACKED 权重那条路）。
2. **小形状（2048→512）的发射地板**：ace 异步 23.4 us、A/B 里同步调用 28.1 us，
   Strata 5.3 us。差的不是带宽而是每次调用的固定开销（hsa 加载/参数打包/同步），
   要让集成走异步接口 + 常驻 kernel 句柄再测。
3. ~~MoE 专家 GEMM 进同一个 A/B~~ —— 第五次实测已完成（T=1）。
   **剩下的是窗口（T≥8）的专家段**：ace 只有 T=1 的两个内核，多行要先用
   `ace_llm_moe_ffn_i8` 的分组 GEMM，而它自己在 M=1 时一层 543 us；
   在它把 T=8 的几何做好之前，**decode 的专家段可以交给 ace，窗口留给 Strata**。
4. **专家段的权重格式**（第五次实测新增的最大一块）：ace 的专家内核只有 int8，
   而 Qwen4 的 UD-Q4_K_M 专家是 Q4_K / Q5_K，字节少 43%。要么 ace 补 Q4_K/Q5_K
   专家内核，要么集成时只对 Q8_0 专家权重的模型开放。
5. GDN 单 token 那一档：ace 的 step 没有 out-norm，T=1 用 Strata 的
   `fused_gdn_step_norm`、T≥8 用 ace 的 scan 仍是当前最优组合（同一天数据
   T=1 20.76 对 36.77、T=8 46.78 对 53.04 us，Strata 两侧都快）。
