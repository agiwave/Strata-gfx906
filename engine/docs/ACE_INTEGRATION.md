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

- 只跑了 GDN 与 Q8_0 GEMV 两个候选。MoE 专家 GEMM（ace 的 Q8_PACKED 分组 GEMM 与
  Strata 的 int8 专家 GEMM）还没进这个 A/B——ace 侧 decode 的消融里 MoE 占 37%，
  是最值得量的一块。
- GDN 的 T=1 行语义不对等（ace 无 out-norm），表里已用「组合」行对齐，不拿 27.37
  直接对 25.54 说事。
- 计时用调用前后的事件/墙钟，含每次调用的同步开销（ace 侧每次约 0.44 us）。
- 单卡，同日两次运行之间的重复性在 ±5% 内，没有跨日复测。
- Q8_0 的多列数字里 6 列 4096→2048 取自同日另一次运行（46.7/190.8 与 148.2/60.1），
  因为那次输出被截断。

## 下一步（按收益）

1. **给 ace 的 Q8_0 batch 补 small-M LDS 分块**，把 4/6 列从 70~80 GB/s 抬到 300 GB/s
   以上；同语义重测。这是唯一一处 ace 落后 3 倍以上、且 shape 正是验证窗口的地方。
2. MoE 专家 GEMM 进同一个 A/B（decode 的 rows=64 与 prefill 的 rows=4096 两个形状）。
   ace 侧 MoE 在 decode 里是 294~324 GB/s，Strata 的 int8 专家 GEMM 是同量级还是更快，
   目前没有任何当天数据。
3. GDN 单 token 那一档：要么给 ace 的 scan 补 out-norm（含 z 门）融合，要么在 T=1 上
   直接用 Strata 的 `fused_gdn_step_norm`——现在是 T≥8 用 ace、T=1 用 Strata 的混合最优。
4. 小形状（2048→512）的发射地板：ace 侧 16.0 us 对 Strata 5.4 us，差的是固定开销，
   不是带宽；要看 ace 的启动路径（hsa 加载、参数打包）能不能再省。
