# Prefill A/B 对比框架

目标：在**不影响运行中服务**的前提下，逐项验证 gfx906 预填充优化是否真正提速，
并把有效成果固化进 git（调优文件被跟踪，主配置被 gitignore 不受影响）。

## 文件

- `tuning/*.json` — 调优文件（git 跟踪）。只写要覆盖的部分：`env`（引擎环境变量）
  和 `user_args`（引擎命令行参数，经 serve 的 `user_args.merge` 覆盖同名 flag）。
  - `baseline.json` 对照组（无覆盖）
  - `prefill-auto.json` / `prefill-auto16k.json` — `--prefill auto`（chunk 自动选择）
  - `ring256.json` — 流式专家环加深
  - `io32.json` — 文件直读线程数
  - `grsplit.json` / `q4arch.json` / `v2k.json` / `attn906.json` — 单项内核开关
  - `prefill-combo.json` — 低风险 prefill 组合
  - `kvfull.json` — KV 全量驻留显存（无收益）
  - `attn-prefill.json` / `attn-prefill-ring.json` — attn906 叠加 prefill auto(+ring)
  - `gdnfast.json` — 最佳组合 + GDN 快速路径（HEAD/PP/NOY/CONVL2）
  - `sgemm.json` — 最佳组合 + `STRATA_RDNA2_SGEMM=all`（dense GEMM 走 FP32 SGEMM）
  - `best.json` — 当前默认（start-chat.sh 自动加载；`--no-tuning` 关闭）
  - `profile.json` / `profile-best.json` — 剖析（STRATA_PREFILL_TIMING/TRACE/MANIFEST）
- `make_config.py` — 把调优文件合并进生效配置，并强制写 `log` 字段（引擎计速日志）。
- `prefill_ab.py` — 对空闲服务发固定 prompt，从引擎日志解析 prefill tok/s，多次取中位数。
- `compare.py` — 汇总 `bench/results/*.json` 成对比表。
- `results/` — 各组结果（gitignore，不提交）。

## 为什么需要 `log` 字段

引擎的 `prefill ... tok/s` 计速行写在 stderr，由 serve 写入 **config 的 `log` 字段**
指定文件。主配置原本没有这个字段（stderr 进了 DEVNULL），所以计速行不落盘。
`make_config.py` 合并时总是把 `log` 设为 `logs/engine.log`，A/B 脚本据此解析。

## 标准流程（每次只改一个变量）

1. 停掉当前服务（Ctrl+C），用某调优组重启：
   ```bash
   /home/bing/strata/tools/start-chat.sh --tuning tuning/baseline.json
   ```
   等模型加载完成（`ready:` 行出现）。
2. 跑基准（服务必须空闲）：
   ```bash
   /home/bing/strata/.venv-strata/bin/python bench/prefill_ab.py \
     --label base --engine-log logs/engine.log --output bench/results/base.json
   ```
3. 换下一组调优，重复 1-2（`--tuning tuning/ring256.json`、`--label ring256` …）。
4. 汇总对比：
   ```bash
   /home/bing/strata/.venv-strata/bin/python bench/compare.py
   ```

## 注意

- 对比要**同机、同模型、同模板、服务空闲**；重启引擎介于两组之间（官方 bench 要求）。
- `q4arch` / `grsplit` / `v2k` / `attn906` 可能改变数值（非逐位一致），提速后务必
  抽查输出质量再决定是否保留。
- 有效的组，把它的 `env`/`user_args` 固化：要么合入 `prefill-combo.json`，要么在
  主配置 `strata-gfx906-qwen4.json` 里直接改（主配置被 gitignore，调优文件才进 git）。

## gfx906 实测结果（2026-12-17，MI50 32GB，Qwen4-35B-A3B UD-Q4_K_M，256K KV int8）

探测方法：每次 trial 在 prompt 开头插入唯一 nonce 强制全量 fresh prefill，
只统计 `fresh >= 0.9 * prompt_tokens` 的样本，取 3 次中位数（排除前缀缓存污染）。

| 调优组 | ~1024 | ~4096 | ~16384 | 相对基线（1K/4K/16K） |
|---|---:|---:|---:|---|
| baseline | 711 | 811 | 789 | — |
| attn906 | 738 | 882 | 868 | +3.8% / +8.8% / +10.0% |
| prefill-auto | 716 | 810 | 816 | +0.6% / -0.1% / +3.5% |
| ring256 | 729 | 816 | 791 | +2.5% / +0.6% / +0.3% |
| prefill-combo（auto+ring+io32） | 728 | 816 | 816 | +2.4% / +0.6% / +3.5% |
| io32 / v2k / q4arch / grsplit / kvfull | ~711-720 | ~808-814 | 773-793 | 无收益 |
| attn-prefill（attn+auto） | 740 | 880 | 902 | +4.0% / +8.5% / +14.4% |
| attn-prefill-ring（+ring） | 748 | 884 | 904 | +5.2% / +8.9% / +14.5% |
| gdnfast（再 +GDN 快速路径） | 751 | 896 | 916 | +5.6% / +10.5% / +16.1% |
| sgemm（+RDNA2_SGEMM=all） | 720 | 905 | 947 | +1.2% / +11.5% / +20.0% |
| **best（全部叠加）** | **729** | **916** | **962** | **+2.5% / +13.0% / +21.9%** |

结论与取舍：
- 真正有效：`attn906`（最大单项，gfx906 官方 opt-in INT8 注意力）、`--prefill auto`
  （长 prompt 单 chunk，主要利好 16K+）、`ring256`（小幅）、`gdnfast`（+1.3%）、
  `RDNA2_SGEMM=all`（长 prompt +3~5%，1K 短 prompt 略慢，权衡后保留）。
- 无效：io32、v2k、q4arch、grsplit、kvfull、prefill-auto16k（auto 已足够）。
- decode 速度各组无实质变化（均值 83–92 tok/s，噪声内）。
- sgemm / gdnfast / q4arch 等非逐位一致；已抽查输出正常。若需逐位一致请用
  `--tuning attn-prefill-ring.json`（纯 attn906+auto+ring，数值与官方内核等价路径）。
- 引擎剖析（STRATA_PREFILL_TIMING）：基线 4K prompt 4782 ms 中 qsa attn 21%、gemm gate/up
  21%、GDN 合计 ~26%、HC 读取 ~19%；attn906 把 qsa attn 从 1006→610 ms。
  清单（STRATA_MANIFEST）显示专家 prefill 走 fp16-gemm 路径（此构建无 MMQ prompt kernels）。

## 第二轮：内核级优化（2026-12-17，引擎 commit 42be6ff / debbe5e / 04da280）

第一轮结论里的 `best`（1K/4K/16K = 729/916/962）主要是调参与 attn906。这一轮先做内核级时间剖析
（rocprof trace + `STRATA_PREFILL_TIMING`），再按热点改内核/算法；每项先 A/B 再 git commit：

- **rocBLAS solution 表（gfx906）**：gfx906 构建原先没定义 `STRATA_ROCBLAS_AVAILABLE`，16-bit prompt GEMM
  实际在走 cuBLAS/HIPBLAS 默认 kernel。补上 cmake（`find_package(rocblas)` + `(STRATA_ENABLE_HIP OR
  STRATA_HIP_GFX906)`），并写 `bench/make_rocblas_table.py` 从 `rtune`（枚举 rocBLAS 全部 164 个 solution
  在各形状实测）日志生成 `tuning/rocblas/gfx906-rocblas-5.10.0.ffa945c6e.txt`（43 行、11 种形状、1.1–3.4x）。
  运行时用 `STRATA_ROCBLAS_TUNING=/home/bing/strata/tuning/rocblas` 加载（头 `STRATA_ROCBLAS_TUNING_V1
  gfx906 5.10.0.ffa945c6e`，启动日志会打印 "rocBLAS tuning enabled (43 rows ...)"）。
- **`f16_gemv_bf16w`（小 N / HC inject 等 N≤32）**：bf16 权重直接 GEMV，split-K（每列分多个 warp）+
  4x unroll，结果 FP16 舍入语义不变（bitwise 一致）；HC inject N=4 831→251us。
- **`widen_rows_f16_fast` / `_small`**：FP16→FP32 扩宽改成单次 barrier + half2/float2 向量化，小 N 用
  每线程一行无 sync 变体。
- **i8 expert kernel tile 8 覆盖 K-quants**：原先 `i8_tile8_type()` 把 Q4_K/Q5_K/Q6_K/Q5_1 排除在 variant B
  （128 entries/tile，LDS 读减半）之外；放开后 `native_i8_parity` 全形状（含 tm=8）逐位通过，4096 prefill
  1360→1395 tok/s。

对比（同机 MI50 32GB，`bench/prefill_ab.py` 中位数；GTX 行是旧 best）：

| 组 | ~1024 | ~4096 | 说明 |
|---|---:|---:|---|
| 第一轮 best（旧） | 729 | 916 | 仅调参+attn906 |
| p-gdnpp1（-O3 新二进制 + GDN_PP=1） | 919.2 | 1255.2 | 基线（含 HIP_PROMPT_F16/SIDE_MIXER 等） |
| + widen_fast + small-N GEMV | 967.3 | 1272.8 | 42be6ff 前半 |
| + rocBLAS solution 表 | 1048.2 | 1348.4 | 42be6ff；16384 1240→1291 |
| + split-K GEMV | 1084.5 | 1360.4 | debbe5e |
| + i8 tile8（当前 best） | **1074.3** | **1395.2** | 04da280；1024 略降因 tm<8 时不影响 |

解码：`decode_ab.py --max-tokens 160` 107.2 tok/s / 21.07 ms/window（与第一轮 106–107 持平，无回退）。
GDN_PP=1（quad_pp）比 PP=2（quad2c）快（1395 vs 1304 @4K），已写进 best；`STRATA_I8_N8=1` 无收益；
`STRATA_F16_F32_OUT`（rocBLAS 直接 FP32 输出跳过 widen）更慢，未采用。

当前 4K prefill 的内核时间分布（rocprof trace，4061 token，总 ~2.74s）：
Cijk(rocBLAS GEMM) 879ms 32% / i8 内核合计 854ms 31% / attn_chunk+merge 439ms 16% /
gdn_rec_quad_pp 214ms 8% / widen 60ms / f16_gemv 48ms / gr_write·gr_mix 74ms / 其余 ~170ms。
后续方向：i8 down kernel（K=512 短循环，吞吐低于 GU）与 attn_chunk（每 32 query 一次 launch + merge）。

注意：引擎侧改动在独立 git 仓库 `engine-0.1.82-gfx906/`（主仓库 .git/info/exclude 忽略），
调优表 `tuning/rocblas/`、生成脚本与 `tuning/best.json` 在主仓库提交。

## 第三轮：解码内核（HC / Q8_0 packed / 专家，2026-12-17，引擎 commit 0852f78 / 8c54e76 / d30b1ad）

本轮从预填充转向解码。先做 rocprof 解码 trace，再针对 HC（超连接）内核做 opt-in 融合优化；其余仍是负结果。

### 解码剖析与测量口径

- 解码每 window 约 81 次 HC read（40 层 × 2 + head）；HC 三内核真实约 **3.2 ms/window ≈ 15%**
  （window 约 21 ms）。`fused_gr_bench` cold 8-set stamps（fuse=1）：norm ~7.8–8.0 us、
  down ~13.3–19.7 us、up ~16.0–20.6 us（含每段一次 stamp kernel 的启动间隙）。
- 口径修正：`STRATA_VERIFY_PROFILE=1` 的 `gpu_stamp_kernel` 占比和 stage timing 含剖析开销且会禁用多个融合，
  不能当作真实 kernel 时间；rocprof trace 中 `gr_norm_split_fast_kernel` 的单行 525 ms 是假时间戳，已剔除。
- `fused_gr_bench` 改用编译期 `q4_lite` geometry（N=2048, HC=4, LR=256），与当前引擎一致。

### HC `STRATA_GR_FUSE`（已采用，写入 best）

- opt-in（要求 `STRATA_GR_SPLIT=1` 且 gfx906 fast 路径，默认不变）：down tile 转置消除 LDS bank conflict；
  up kernel 直接归约 `g_gr_part` 完成 lo silu 与 inject_out（仅 block 0 写全局 lo/inject_out），
  省去一次 `gr_down_finish_kernel` 启动。
- 正确性：`fused_gr_bench` 在 `STRATA_GR_SPLIT=1` 下 fuse off/on **逐位一致**（`bitwise equal`、hash 一致、
  `0 differing`）；默认 `gr_parity --selftest` 为 `0 failures / gr_parity OK`（带 split 时相对单 token 的 4 failures
  是既有的 K-slice 求和顺序约定，fuse 与旧 split 逐位一致）。服务输出
  `Say hello in one sentence.` 正常。
- 微基准（cold 8-set HC read）：T1 34.9→31.3 us，T2 41.7→34.6 us，T3 49.6→38.7 us，T4 56.0→42.7 us；
  非 cold T1 apply0 31.5→28.4 us，apply1+inject1 34.2→30.8 us。
- 服务 A/B（3 trials × 160 tokens，重启引擎）：fuse-off 中位 103.6 tok/s、20.88 ms/window
  （其中 p1#1 = 51.0 为异常单点，非异常中位 105.3）；fuse-on 中位 **110.7 tok/s**、20.19 ms/window；
  8/8 非异常配对请求提升 +3.2%..+4.2%。（结果：`bench/results/decode-fuse-off.json`、`decode-fuse-on.json`）

### HC `STRATA_GR_W9`（已采用，写入 best）

- opt-in（要求 `STRATA_GR_SPLIT=1`）：K-split down 改为 9-wave block（LR 256 时每 slice 29 block，
  共 116 block，60 CU 上两块/CU 一波），取代 8-wave 的 132 block（结尾 12 block 尾巴）；默认 8-wave 路径不变。
- `fused_gr_bench` 0 differing、hash 与 W9=0 完全一致；COLD 8-set T1 31.5→30.4 us，T4 42.4→39.9 us；
  T1 apply0/inject0 28.3→27.4 us，T4 apply0/inject1 40.3→37.8 us。
- 服务 A/B（同前，配对比较）：9/9 请求提升 +0.6%..+1.4%；中位 110.7→**112.2 tok/s**，
  ms/window 20.19→19.99。（`bench/results/decode-fuse-w9.json`）

### 负结果（未采用，默认不变）

- **HC up 8-col 变体**（`STRATA_GR_UP8`，128 线程/256 block，仅实验未保留在源码）：微基准更慢，
  COLD T1 30.1→30.5 us、T4 39.8→42.0 us。
- **Q8_0 packed wave 调度扫描**：`STRATA_Q8P_R=1/4`（104.8 / 99.7 tok/s）、`STRATA_Q8P_LANES=4`
  （102.4 tok/s）以及 l2r1/l2r4/l4r1/l4r2/new kernel 各变体（98.6–105.2 tok/s）均低于同轮基线 ~107 tok/s，
  未改默认。
- **down 投影 i8 独立 tile**：`STRATA_I8_DOWN_TM=2/4/4+N8` 4096 prefill 1322.3 / 1360.8 / 1353.0 tok/s，
  低于对照 1403.5（单次）；保持 `native_expert_i8` 原自适应 tm，未采用。

当前 `tuning/best.json` 在第二轮基础上加入 `STRATA_GR_FUSE=1` 与 `STRATA_GR_W9=1`，
decode 中位约 **112 tok/s**（prefill 维持 1K/4K ≈ 1074/1395 tok/s）。

### 长上下文预填充复测（当前 best，MI50）

同一 `best` 配置、每次唯一 nonce 强制全量 fresh（`bench/prefill_ab.py`，真实 prefill 样本取中位）：

| 目标长度 | 中位 prefill | 范围 | trials |
|---|---:|---|---:|
| ~16384 | **1480.3 tok/s** | 1475.2–1484.1 | 3 |
| ~32768 | **1446.7 tok/s** | 1442.5–1448.0 | 3 |
| ~131072 | **1240.1 tok/s** | 1233.2–1246.9 | 2 |

（结果：`bench/results/prefill-best-long.json`、`prefill-best-128k.json`；采样后服务已停止。）
16K 较第二轮记录的 1291 tok/s 提升，长上下文在 128K 仍保持 ~1.24K tok/s。

## 第四轮：解码 Q8_0 packed shared-memory 激活复用（2026-12-17，引擎 commit cb8c92a / e4571d4）

真实 rocprof 解码 trace 显示 Q8_0 packed 投影是 verify 最大类别（约 8.8 ms/window，250 个 packed 矩阵）。
每个 block 有 4 个 wave 共享同一组输入激活块，原来 4 个 wave 各自从 global/L1 读；新 kernel 在 shared memory
暂存当前 k-pass 的 Q8_1 激活块，4 个 wave 从 LDS 读取（权重 ownership、累加顺序与归约不变，逐位一致）。

### Q8_0 packed `STRATA_Q8P_SMEM`（已采用，写入 best）

- opt-in `STRATA_Q8P_SMEM=1`，默认不开时走原 kernel。仅对微基准有收益的形状/NCOLS 启用：
  `NCOLS > 1`，且排除 `n_in <= 512 && NCOLS < 5`、`n_out <= 512 && NCOLS < 4`（小矩阵低列数用原 kernel）。
- 微基准（`q8_gemv_bench --lite --packed`，MI50，15/30 iters，us，baseline → smem）：
  - 2048→8192：2col 47.7→38.7，3col 48.5→41.3，6col 81.5→55.6，8col 90.4→74.4
  - 2048→4096：2col 31.6→24.6，3col 34.2→27.0，4col 35.3→28.9，6col 48.5→32.6
  - 4096→2048：4col 48.9→38.3，6col 55.7→41.1，8col 69.6→44.2
  - head 2048→248320：6col 2764.7→1290.0，7col 3129.1→1866.3，8col 2356.6→2006.6
  - NCOLS=1 原 kernel 更快（2048→8192 29.2 vs 36.4；head 675.6 vs 719.6），因此保留原 kernel。
- 正确性：`q8_gemv_bench --lite --packed --cols 1..8 --hash` 在 adaptive 策略下与 baseline hash 全部一致
  （`ADAPT_HASH_IDENTICAL`）；服务输出正常。
- 服务 A/B（同机同日，重启引擎，3 trials × 160 tokens，配对请求，同 prompt）：
  中位 decode 111.4→**116.1 tok/s**，ms/window 20.09→19.24；9/9 配对请求提升 +3.8%..+5.4%。
  （结果：`bench/results/decode-best-rerun.json`、`decode-best-smem-adapt.json`；全 SMEM 版见
  `decode-best-smem.json`，中位 116.3 tok/s，与 adaptive 持平。）
- 负结果：`STRATA_Q8P_NW=8`（8 warps/block）微基准多数形状更慢，未保留；默认路径在 env 未设置时逐位不变。

当前 `tuning/best.json` 新增 `STRATA_Q8P_SMEM=1`，decode 中位约 **116 tok/s**（3 trials），
prefill 仍为 1K/4K ≈ 1074/1395 tok/s、16K/32K/128K ≈ 1480/1447/1240 tok/s。

### `STRATA_Q8P_R=1`（与 SMEM 同开，已写入 best）

- `R=1` 单独使用时在第三轮扫描中为负结果；本轮在 `STRATA_Q8P_SMEM=1` 基础上配对 A/B：
  9/9 请求提升 +0.4%..+0.9%，中位 116.1→**116.8 tok/s**，ms/window 19.24→19.14
  （结果：`bench/results/decode-best-smem-adapt.json`、`decode-best-smem-r1.json`）。
- 正确性：`q8_gemv_bench --lite --packed` 在 R=1+SMEM 与 R=2+SMEM 下所有形状 hash 一致
  （`R1_HASH_IDENTICAL`）。默认（env 未设置）仍是 R=2，路径不变。
- `tuning/best.json` 因此新增 `STRATA_Q8P_R=1`，decode 中位约 **116–117 tok/s**（3 trials）。

## 第五轮：GDN commit 内核去溢出（2026-12-17，引擎 commit 485df8e）

`gdn_step_commit_layers_kernel`（每 window 一次，commit 全部 GDN 层状态）在 `__launch_bounds__(128, 4)` 下
编译器为 4 waves/SIMD 压寄存器：64 VGPR、**72 个 VGPR 溢出**到 292 B/lane scratch。去掉 min-blocks 限界后
138 VGPR、0 溢出、1 wave/SIMD，每线程 32 个状态值常驻寄存器；计算顺序与函数体完全不变。

### `STRATA_GDN_COMMIT_HI`（opt-in，gfx906，已写入 best）

- 同一构建内配对 A/B（3 trials × 3 prompts × 160 tokens，重启服务）：
  `hi` 中位 **119.7 tok/s** / 18.68 ms/window，默认 `117.1 tok/s` / 19.09 ms/window；
  9/9 请求 +2.12%..+2.36%（中位 +2.27%）。（结果：`bench/results/decode-gdn-commit-hi.json`、
  `decode-gdn-commit-default.json`；同轮 `decode-commit-nospill.json` 为编译进默认时的复现 119.5 tok/s。）
- 对比试验：`__launch_bounds__(128, 2)`（128 VGPR、10 溢出、2 waves/SIMD）中位 118.8 tok/s，低于 1 wave 无溢出。
- 正确性：同一函数体算术不变；固定 prompt（temperature 0，64 tokens）在开关下输出**逐字节一致**
  （`SMOKE_TEXT_IDENTICAL`），服务正常。
- 默认（env 未设置）仍是原 kernel 与 `,4` launch bounds，路径不变；非 gfx906 构建不实例化新 kernel。

当前 `tuning/best.json` 新增 `STRATA_GDN_COMMIT_HI=1`，decode 中位约 **119–120 tok/s**（3 trials），
prefill 未变（1K/4K ≈ 1074/1395 tok/s、16K/32K/128K ≈ 1480/1447/1240 tok/s）。
