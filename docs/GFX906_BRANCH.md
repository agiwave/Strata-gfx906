# Strata-gfx906 分支：与上游的区别

本仓库（`agiwave/Strata-gfx906`）是上游 [Niko1221/Strata](https://github.com/Niko1221/Strata) 的
gfx906 优化分支。基线为上游 `main` 的 Release 0.2.33（Control 0.1.83，提交 `4f07a6b`），
在其之上叠加了针对 **AMD Instinct MI50 / Radeon VII（gfx906，wave64）** 的一整套内核与调优优化。
全部改动在真实硬件（**MI50 32 GB**，ROCm 5.10，Qwen4-35B-A3B UD-Q4_K_M、KV int8、256K 上下文、
DFlash2 投机解码）上经 A/B 实测验证。

上游的通用能力（模型、安装、UI、其他硬件支持）与本分支完全一致；本分支只增加 gfx906 专属
路径与工具，不改变其他硬件的行为。

## 性能提升要点（核心改动）

### Prefill（长文本吞吐）

| 要点 | 机制 | 效果 |
| --- | --- | --- |
| gfx906 专属 QSA 注意力内核 | `STRATA_GFX906_ATTN_QUERY_SWIZZLE`（query 的 LDS 交错布局消除 bank conflict）+ `STRATA_GFX906_ATTN_REDUCE12`（wave64 下用一条 shuffle 归约链完成 12 个 head 的 reduce-scatter，替代每 head 5 次 shuffle） | 16K prefill 中注意力占 ~20%，长上下文的主要收益之一 |
| rocBLAS solution 解表 | `tuning/rocblas/` 按 (arch, rocBLAS 版本) 逐 shape 固定实测最优 solution；rocBLAS 默认选解在部分 shape 慢达 6 倍，解表直接绕开 | FP16 prompt 路径（`STRATA_HIP_PROMPT_F16`）的 GEMM 稳定取最优解 |
| int8 专家内核自动 tile | 按每组激活专家数自动选 tile（tm=8/NR 变体），40/40 层专家走 int8 内核；显式降档实测更慢 | prefill 最大单点（gemm gate/up 占 ~30%）的基准吞吐 |
| GDN 快速路径 | `GDN_HEAD`/`PP=1`/`NOY`/`CONVL2` + `PREFILL_RING=256`（KV 环形写入） | GDN 类合计占 prefill ~27% |
| `-O3` 构建 | gfx906 工具链默认优化等级提升 | 全内核受益 |

### Decode（对话吞吐）

| 要点 | 机制 | 效果 |
| --- | --- | --- |
| Q8 packed 专家 GEMV | `STRATA_Q8_PACKED` + `Q8P_SMEM`/`Q8P_R`：专家权重打包读取，激活经共享内存复用 | decode 主路径内核，微基准实测 LDS 读取减半、端到端 A/B 验证 |
| GR split / fuse / w9 | `STRATA_GR_SPLIT`/`GR_FUSE`/`GR_W9`：decode 的 GR 归一化与卷积分拆、融合，权重 9 路特化 | 每窗口 GR/HC 读取代价下降 |
| GDN commit 高 VGPR 内核 | `STRATA_GDN_COMMIT_HI=1`：验证窗口的 GDN 提交内核 `__launch_bounds__` 放宽到 138 VGPR / 0 spill（默认 64 VGPR / 72 spill）；gfx906 默认开启，其它 HIP 与 CUDA 可用同名环境变量选择开启 | 116.8 → 119.5 tok/s |
| DFlash2 投机解码 | 沿用上游，配合上述内核使验证窗口（占 decode ~85%）更快 | decode ≈ 119–120 tok/s |

### 与无调优基线的对照（同引擎 A/B）

纯调优开关（不含内核/构建改动）：prefill 711/811/789 → 729/916/962 tok/s，
**+2.5% / +13.0% / +21.9%**（1K/4K/16K）。叠加 `-O3` 构建、FP16 prompt 路径、rocBLAS 解表与
内核优化后达到 1074/1395/1474 tok/s；decode 经 Q8P/GR/COMMIT_HI 三轮 107 → 119–120 tok/s
（**约 +12%**）。所有对比均为逐组重启引擎、强制 fresh 的 `bench/` A/B，负结果也如实记录
（见 `docs/KERNEL_TIMING_BREAKDOWN.md`：在线 softmax 注意力、i8 tile8 满波展开均无收益并已回退）。

## 与上游的差异总览

| 类别 | 上游 | 本分支 |
| --- | --- | --- |
| gfx906 内核优化 | 无（仅能 `-DSTRATA_HIP_GFX906=ON` 手工构建，注意力开关需手动开） | 上述内核路径 + 引擎内置的默认优化开关（无需设置环境变量） |
| 校准工具 | tune_rocblas 仅 STRATA_ENABLE_HIP 路径 | gfx906 构建同样生成 `tune_rocblas`（cmake 改动） |
| rocBLAS 解表 | 无 | `tuning/rocblas/` 实测解表 + `STRATA_ROCBLAS_TUNING` 加载 |
| A/B 基准框架 | 无 | `bench/`：prefill/decode A/B、内核计时、多卡探测 |
| 调优配置 | 无 | `tuning/`：best.json（已验证默认栈）+ 70 个实验配置 |
| 文档 | 无 | `docs/KERNEL_TIMING_BREAKDOWN.md`、`docs/LOCAL_MULTIHW_ASSESSMENT.md` |

## 提交结构（基线 4f07a6b 之上，共 6 个整理后提交）

| 提交 | 内容 |
| --- | --- |
| `1bd68ad0c` | engine 内核全部优化：`fused_gr.cu`（decode GR split 快速路径、HC fuse/w9）、`verify_kernels.cu`（GDN commit 高 VGPR 路径）、`native_mmvq.cu`（Q8 packed 专家 + SMEM/R 变体）、`gemm.cu`（FP16 prompt 路径、rocBLAS 解表消费）、`dflash2.cu`、`i8_expert.cuh` 及配套平台代码 |
| `31fc4c06d` | cmake：gfx906 构建（`STRATA_HIP_GFX906`）下生成 `tune_rocblas`；`hip.cmake` 探测 rocBLAS |
| `4cc13c44e` | bench：`prefill_ab.py` / `decode_ab.py`（强制 fresh 试验、git 跟踪的 tuning JSON）、`run_ab.sh` 一键驱动、`parse_kernel_timing.py`、`multi_gpu_probe.py`、`svc.sh` |
| `7e5718012` | 启动脚本（ROOT 按脚本位置推导，可移植）、DFlash2 打包工具 `gguf_dflash2_pack.py`、源码更新脚本 |
| `1dc76e0d6` | tuning：`best.json` + 70 个实验配置 + rocBLAS 解表；测量文档 |
| `525421e32` | gitignore：本机服务 venv |

## 实测性能（MI50 32 GB，Qwen4-35B-A3B UD-Q4_K_M，KV int8，256K 上下文）

引擎内置的 gfx906 默认栈（`arch_defaults.cpp`，20 个开关 + 自动发现仓库内 `tuning/rocblas/` 解表；无需设置环境变量，用户设置优先，`STRATA_GFX906_DEFAULTS=0` 关闭整套默认；`tuning/best.json` 仍可作为显式配置使用）：

| 阶段 | 速度 | 说明 |
| --- | ---: | --- |
| prefill 1K / 4K / 16K | ≈ 1074 / 1395 / 1474 tok/s | 3 trials 中位，`bench/prefill_ab.py` |
| prefill 32K / 128K | ≈ 1447 / 1240 tok/s | 长上下文 |
| decode | ≈ 119–120 tok/s | DFlash2 投机解码，27 样本中位 |

各内核占比与三轮 A/B 结果（含负结果）见 `docs/KERNEL_TIMING_BREAKDOWN.md`。

## 构建与使用

```bash
# 构建（与基线一致的参数；无 nvcc 环境必须关 INKLING2）
cmake -S engine -B build-906-merged -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_ENABLE_HIP=OFF -DSTRATA_HIP_GFX906=ON \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_AMD_COMMUNITY_TUNING=ON \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_INKLING2=OFF
cmake --build build-906-merged --target strata -j 8

# 服务（自动叠加 tuning/best.json；模型路径在 strata-gfx906-qwen4.json 中按机器修改）
STRATA_NO_BROWSER=1 ./tools/start-chat.sh
```

A/B 基准：`bench/run_ab.sh`（逐组重启引擎对比）或
`bench/prefill_ab.py --sizes 1024,4096,16384 --trials 3`。
rocBLAS 解表重新校准：构建目录中的 `tune_rocblas`（需 ROCm 开发环境）。

## 多卡说明

`bench/multi_gpu_probe.py` 为只读探测。同后端第二张 AMD 卡（如第二张 MI50）可走
`READY_HIP_SPLIT` 分片。跨后端（AMD + NVIDIA）已提供 opt-in 的 split hand-over（见
`docs/SPLIT_SERVE.md`）：本机 MI50 + RTX A3000 实测会话恢复成功，但 RTX 预填充慢于调优 MI50，
单请求慢 12%–23%，因此默认不启用。详见 `docs/LOCAL_MULTIHW_ASSESSMENT.md` 与 `docs/MULTI_GPU.md`。