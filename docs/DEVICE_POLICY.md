# Device-role policy

The engine has three roles for a model with routed experts and a PLE table:

- **hot**: the device that holds the dense weights, the KV cache and the hot expert cache.
- **cold**: where experts that do not fit on the hot device live and are computed.
- **PLE**: where the PLE table lives and its row gather / dequantization runs.

A policy names the roles as `HOT-COLD[-PLE]`:

| policy | hot | cold | PLE |
| --- | --- | --- | --- |
| `cuda-cpu` | CUDA VRAM | CPU pool (existing default) | CPU |
| `cuda-ram` | CUDA VRAM | CUDA pinned host RAM, computed on CUDA | CPU |
| `cuda-hip` | CUDA VRAM | local HIP peer helper VRAM and compute | HIP helper |
| `hip-cpu` | HIP VRAM | CPU pool | CPU |
| `hip-ram` | HIP VRAM | HIP pinned host RAM, computed on HIP | CPU |

`--device-policy` (or `STRATA_DEVICE_POLICY`) selects the policy. `--cold-device` and
`--ple-device` override one role; values are `cpu`, `ram`, `hip` (or `cuda` where a peer helper
exists). A third field is allowed, for example `cuda-ram-cpu`.

The default is still `cuda-cpu` / `hip-cpu`: no flag changes the existing path.

## What each role does

- `cpu` keeps the existing CPU expert pool and CPU PLE reads.
- `ram` enables the existing resident RAM expert mode (`--resident-experts`) for `cuda-ram`, sets
  the PCIe share to 1 so all misses are computed on the hot device, and turns off the prompt CPU
  share. No expert computation runs on the CPU. PLE stays on the CPU unless `--ple-device ram` is
  given.
- `hip` starts the local `strata-hip-helper` process for any HIP device (not only gfx906). The
  helper has its own HIP context, loads the cold expert blobs and the PLE table into its VRAM, and
  serves expert layers and PLE row gathers. `--ple-device cpu` keeps PLE on the CPU while experts
  stay on the HIP helper.
- The helper talks to the CUDA process through a POSIX shared-memory region (atomic sequence
  counters and fixed buffers). There is no socket, TCP or UDP traffic. Activations, ids and results
  cross through host memory, and the helper copies them to/from its VRAM over PCIe.

`cuda-hip` sets `STRATA_HIP_HELPER_BIN` to `strata-hip-helper` beside the engine when it exists.
Build the helper target in a HIP build: `cmake --build <hip-build> --target strata-hip-helper`.

## Measured on RTX A3000 Laptop (12 GB) + Radeon MI50 (32 GB), 2026-12-17

Model `qwen4-35b-a3b`, 255-token prompt, `--max-new 16`, `--spec 6`, `STRATA_PREFILL_CPU_SHARE=0`.
A3000 hot cache: 3513 experts (6.44 GiB). 6727 cold experts (12.33 GiB) and the PLE table
(160003584 rows, 10.73 GiB) fit in MI50 VRAM.

| policy | prefill tok/s (4095 tokens) | decode tok/s (256-token prompt, 96 new tokens) | CPU experts / layer | notes |
| --- | --- | --- | --- | --- |
| `cuda-cpu` (baseline) | 1294.0 | 52.28 | 5.19 distinct / 6.16 routed | CPU computes misses and reads PLE (408 ms of prefill) |
| `cuda-ram` | 1323.0 | 27.74 | 0.01 / 0.01 | all misses copied over PCIe, computed on A3000 (PLE 398 ms) |
| `cuda-hip` | 1386.9 | 102.79 | 0.00 / 0.00 | MI50 computes cold experts and gathers/dequantizes PLE (PLE 0.1 ms) |

`cuda-hip` output tokens matched `cuda-ram` (the A3000 GPU-miss path), not the CPU-miss baseline;
the two GPU paths use the same expert kernel arithmetic.

The decode numbers above come from a steady 96-token run after a warm-up prompt. A 16-token run right
after a cold start reports lower numbers (for example `cuda-hip` 53.95 tok/s) because the MI50 stays
at its idle clock (930 MHz sclk / 350 MHz mclk) until the workload runs long enough to boost. The
helper now serves PLE for the prompt path too, which removes the 404 ms PLE read from prefill and
moves it onto the helper (0.1 ms).

## Async helper pipeline (2026-12-17)

The helper command is split into `peer::submit_experts()` (host q8 quantization, staging,
and publishing `cmd_seq` only) and `peer::wait_experts()` (waiting for `done_seq` and
copying the owned rows). `RemoteExperts::begin()` submits; `RemoteExperts::finish()` waits
and copies before the verify window raises the host-rows flag, so the helper's round trip
overlaps the hot device's resident experts and the host's activation/job work.
`STRATA_HIP_ASYNC=0` restores the old synchronous behavior. The helper's per-call metadata
building uses fixed arrays instead of heap vectors.

Measured on the same A3000 + MI50 setup (4095-token prompt + 64 decode tokens, DFlash2):

| metric | before | after |
| --- | --- | --- |
| decode tok/s (64-token bench) | 56.58 | 57.30 |
| verify pool dispatch `plan` / `run` (ms/round) | 5.610 / 0.077 | 0.092 / 5.278 |
| verify window `pool` (ms/round) | 6.253 | 5.913 |
| serve 4964-token prompt, 128 generated | 73.3 tok/s (earlier run) | 86.0 tok/s |
| GPU stages GDN `waitCPU` / QSA `waitCPU` (ms/window) | 4.52 / 0.72 | 2.27 / 0.65 |
| GPU stages total (ms/window) | 27.95 | 25.33 |

Output tokens were bit-identical between `STRATA_HIP_ASYNC=0` and the async path.
The remaining helper cost is dominated by the MI50's grouped expert kernel (~89 us of a
~136 us round trip), which is largely HBM bandwidth bound on the cold expert weights.

## PLE helper fusion and remaining time split (2026-12-18)

The helper's PLE command now runs one fused IQ4_NL kernel: `gather_ple_iq4nl_dequant_kernel`
reads each requested 90-byte table row (five 18-byte blocks, 32 nibbles per block) and writes the
160 floats directly, replacing `gather_ple_rows_kernel` + `ple_iq4nl_dequant` + the intermediate
raw buffer and one extra kernel launch. The final stream wait polls `hipStreamQuery` like the
expert path (`STRATA_HIP_HELPER_SPIN=0` restores the blocking wait). The client now finishes an
in-flight async expert request before writing the PLE command into the single shared-memory
command slot (`peer_helper_client.cpp`), which also attributes the pending expert's profile
fields correctly. Output tokens are bit-identical to before (64-token bench SAME reference).

Measured on the same A3000 + MI50 setup (`STRATA_HIP_HELPER_TIMING=1`):

| PLE helper metric | before | after |
| --- | --- | --- |
| helper call total | 52.2 us | 44.1 us |
| stream sync wait | 33.4 us | 27.1 us |
| kernel event time | 31.7 us | 26.7 us |

The client-visible PLE round trip is still ~117-131 us/call because the helper sleeps between
bursts; `STRATA_PEER_PROFILE=1` shows the fused call count and total.

`STRATA_VERIFY_PROFILE=1` in the `--tokens-file` bench now prints the same `GPU stages` report as
serve (`generate.cpp`). A 128-token bench with `STRATA_DENSE_I8_TC_MIN_T=4 STRATA_VERIFY_QDEDUP=1
STRATA_VHEAD_BITPLANE=1` gave 69.36 tok/s, `total 22.12 ms/window over 71 windows`:
GDN `q8+qkv/q-idx gemv 3.65`, `head 1.95`, `waitCPU 1.55`, `VRAM hits 1.44`, `out-proj 1.35`,
`shared+quant 0.82`, `plan+bell 0.75`, `copy+combine 0.68`, `rec 0.52`; QSA `q8+kv-idx 0.80`,
`attention 0.56`, `out-proj 0.48`, `VRAM hits 0.40`, `k/v+norm-rope 0.33`, `shared+quant 0.27`,
`kv-resolve 0.26`, `scores+topk 0.25`. The helper's exposed cost is the `waitCPU` stage: the
async helper call is ~128 us (submit 12 us, MI50 grouped kernel ~100 us, D2H 9 us) and starts at
the plan doorbell, while the GPU has only ~100 us of shared-expert/hot-expert work before it needs
the CPU rows flag, leaving ~48 us per GDN layer uncovered.

A/B candidates checked on the 64-token bench (reference 57.88 tok/s, bit-exact SAME unless noted):

- `STRATA_DENSE_I8_TC_MIN_T=4` (58.69), `+ STRATA_DENSE_I8_TC_FUSE=1` (58.88),
  `+ STRATA_VERIFY_QDEDUP=1` (59.03), `+ STRATA_VHEAD_BITPLANE=1` (59.56, +277.6 MiB VRAM and
  the hot cache drops 3394 -> 3245 slots). `dense_i8_tc_test` now covers T=1..4,8,16; the TC
  kernels match mmvq to rel_rms ~1.2e-7, not bitwise. At `MIN_T=2/3` the model output diverges
  from token 13 (degenerate repetition) because verify argmax flips; `MIN_T=1` diverges at once.
  These stay opt-in so the default path remains bit-identical.
- `STRATA_FUSE_WAIT=1/2`, `STRATA_QFUSE=1`, `STRATA_QFUSE_HC=1` (HIP only), `STRATA_HEAD_WIDE2=1`
  (T>32 only), `STRATA_DENSE_I8_TC_Q8_ONLY=1`: 57.6-59.4 tok/s, within run-to-run noise; not
  enabled by default.
- `STRATA_QSA_SPLIT_ATTN=1/2` and `STRATA_FUSE_HEAD_GR=1`: wrong/repeated output tokens; not
  usable. `STRATA_SH_FORK_LATE=0`, `STRATA_DENSE_I8_TC_CPASYNC=0`, `STRATA_EXP_MODE=8`,
  `STRATA_KQ_SPLIT=1`, `STRATA_GU_NT512=1`, `STRATA_HIP_SWIGLU_FUSED=1`, `STRATA_GU_SWIGLU=1`
  and the `--native-*` switches showed no reproducible gain on the helper or hot path.

## Long-context re-measurement (16383-token prompt, 1000 generated; 2026-12-18)

The earlier 64-token A/B above was too short for an acceptance-heavy decode: the long prompt
settles into a repetitive continuation where DFlash2 accepts 97.3% of drafts (6.28 tokens per
round) and 140 of 160 verify windows are width 7. That saturates the dense T>=4 path, which the
64-token run barely exercised. Re-measured with a fresh engine process per row (same args as
`strata-cuda-hip-qwen4.json`, `--device-policy cuda-hip`, `/tmp/split-prompts/pp_16384.txt`,
`--max-new 1000`, `STRATA_PREFILL_CPU_SHARE=0`), matching the restart-per-group discipline of
`bench/run_ab.sh`:

| configuration | prefill tok/s | decode tok/s | decode vs base |
|---|---:|---:|---:|
| base (4 runs) | 1718-1730 | 167.37-168.60 | - |
| `STRATA_DENSE_I8_TC_MIN_T=4` (2 runs) | 1709-1722 | 178.45-178.95 | +6.6% |
| `MIN_T=4` + `STRATA_DENSE_I8_TC_FUSE=1` | 1719.83 | 177.65 | +6.0% |
| `MIN_T=4` + `STRATA_VERIFY_QDEDUP=1` | 1721.42 | 178.27 | +6.3% |
| `STRATA_VERIFY_QDEDUP=1` alone | 1717.99 | 167.51 | 0% |
| `STRATA_VHEAD_BITPLANE=1` alone | 1713.89 | 173.82 | +3.7% |
| `MIN_T=4` + `STRATA_VHEAD_BITPLANE=1` (2 runs) | 1707-1716 | 180.75-180.84 | +7.8% |
| `MIN_T=4` + `QDEDUP` + `BITPLANE` (2 runs) | 1706-1712 | 180.65-180.83 | +7.8% |
| + `STRATA_DENSE_I8_TC_FUSE=1` | 1706.97 | 179.82 | +7.3% |
| `STRATA_FUSE_WAIT=1` | 1725.45 | 159.01 | -5.2% |
| `STRATA_FUSE_WAIT=2` | 1727.13 | 167.34 | 0% |
| `STRATA_QFUSE=1` | 1717.74 | 166.29 | -0.8% |
| `STRATA_QFUSE_HC=1` | 1716.58 | 166.36 | -0.8% |
| `STRATA_DENSE_I8_TC_Q8_ONLY=1` | 1718.89 | 167.11 | 0% |
| `STRATA_HEAD_WIDE2=1`, `SH_FORK_LATE=0`, `CPASYNC=0`, `EXP_MODE=8`, `KQ_SPLIT=1`, `SWIGLU_FUSED=1`, `GU_SWIGLU=1` | 1715-1722 | 165.34-167.29 | noise |
| `STRATA_GU_NT512=1` | 1720.77 | 165.34 | -1.4% |
| `--native-router`, `--native-moe-combine`, `--native-gdn`, `--native-ple-key` | 1717-1724 | 166.99-167.13 | noise |

Conclusions:

- `STRATA_DENSE_I8_TC_MIN_T=4` is the real win at long decode (+6.6%): it selects the dense int8
  tensor-core path for the width-4..8 verify windows that dominate real acceptance. The 64-token
  test mostly hit widths 1..3, which hid the gain. TC output is not bitwise identical at logit
  level (unit test rel_rms ~1.2e-7), but the full 1000-token token sequence matched base; T=2/3
  still diverges (do not lower MIN_T below 4).
- `STRATA_VHEAD_BITPLANE=1` adds +1.2% over MIN_T=4 (180.8 vs 178.7) at +277.6 MiB VRAM and
  149 fewer hot-cache slots (3394 -> 3245; prefill streams 17334 vs 17036 experts, ~3058 vs 3353
  resident, ~0.5-0.8% slower prefill). Combined `MIN_T=4 + BITPLANE` is +7.8% decode.
- `STRATA_VERIFY_QDEDUP=1` is neutral once MIN_T=4 is on (180.7 vs 180.8); `FUSE=1` slightly
  lowers it (179.8). `FUSE_WAIT=1` is a clear regression, `FUSE_WAIT=2` neutral. All other
  switches are within the baseline/long-run noise (~±0.5-1%), and prefill is unchanged
  (1710-1730 tok/s across every configuration).
- The measured loss on prefill from bitplane is the hot-cache slot reduction, not the head kernel;
  if bitplane is adopted, keeping the hot cache at 3394 slots would need the ~278 MiB from
  elsewhere. For cuda-hip the recommended opt-in set is `MIN_T=4` alone (low risk, bit-stable
  output on the 1000-token probe) or `MIN_T=4 + BITPLANE` for +1.2% more decode at the VRAM cost.

Default adoption: `tuning/cuda-hip-best.json` sets `STRATA_DENSE_I8_TC_MIN_T=4`,
`STRATA_VHEAD_BITPLANE=1` and `--prefill auto`; `start-chat.sh` auto-loads it for
`strata-cuda-hip-*.json` (like `tuning/best.json` for gfx906; `--no-tuning` disables). The
explicit `--prefill 4096` in the base JSON was also measured: at 16383 tokens it runs 4 chunks
(32020 streamed experts, 11815 ms) and produced a degenerate repeated token sequence, while
`--prefill auto` (8192 chunks, 2 chunks, 8940 ms) matches the baseline 1000-token output.
Serve startup check after the change: bit-plane head enabled (+277.6 MiB), cache auto 3185
slots, `prompt chunk auto: 8192`, `/v1/models` loaded and a 30-token chat request returned
normal text.

## Limits

- The helper is POSIX-only (Linux). Windows builds keep the existing roles.
- The helper currently handles native GGUF expert packs with IQ4_NL PLE tables, and refuses
  Hadamard-folded or NVFP4-tail experts.
- In `cuda-hip`, the decode verify windows and single-token path compute cold experts on the HIP
  helper. The prompt (prefill) path still stages cold expert blobs on the hot device; it does not
  yet compute them on the HIP helper. PLE can run on the helper in both phases when `--ple-device
  hip` is used.
- `cuda-ram` uses the hot device's PCIe copy engine for every missed expert; on the 6.7 GB/s link
  above this is much slower in decode than the CPU pool or the HIP helper.

## Structured device order and scheduler (multi-device architecture core)

The architecture proposal in [MULTI_DEVICE_ARCHITECTURE.md](MULTI_DEVICE_ARCHITECTURE.md) has a new
core layer under `engine/include/strata/core/`:

- `device_backend.hpp` — `DeviceKind`, `DeviceCaps`, `ExpertJob`, `PleJob` and the `DeviceBackend` interface.
- `device_cpu.hpp` — `CpuDevice` (host memory backend, zero-copy).
- `device_policy.hpp` — `--device-order "cuda:0,hip:0,cpu"` and `--scheduler layered|parallel|hybrid`
  parsing into `DevicePolicySpec`; the old `--device-policy` string still works and maps to the same spec.
- `placement_table.hpp` — `PlacementTable` and the pure `solve_placement()` solver: earlier devices get
  the hottest blocks that fit, the rest overflow to later devices. Experts are atomic. Dense models use
  `layer_owner` (whole layers in priority order) because they have no routed experts.
- `device_pool.hpp` — `DeviceRegistry`, `DevicePool`, and the `layered` (default), `parallel` and `hybrid`
  `SchedulerPolicy` implementations. All policies share one placement table and keep router-order output.

The unit tests `device_backend_test`, `placement_table_test`, `device_pool_test` and `scheduler_policy_test`
run on a CPU runner without a GPU or a model. They cover the dense hip:0 (0.4 GiB) + cpu (10 GiB) overflow
case, a three-device dense Qwen3.5-0.8B case (`cuda:0` 0.3 GiB + `hip:0` 0.4 GiB + `cpu` 10 GiB: 9 / 12 / 4
layers, routed by the layered scheduler and dispatched through `DevicePool` mocks), and the Qwen4 35B
cuda/hip/cpu (40 layers x 256 experts) case.

The CLI flags are parsed in `generate.cpp`; the new policy layer is not yet connected to the existing
expert dispatch path (`expert_pool_dispatch_multi` still uses the legacy roles).

Dense Qwen3.5 (`qwen35`, e.g. Qwen3.5-0.8B Q8_0) now runs on the `qwen35` engine path.  The engine reads
its merged `attn_qkv_gate` / `ssm_beta_alpha` tensors, dense FFN weights and tied head (`output.weight`
absent uses `token_embd.weight`), and skips routed-expert placement.  Verified on an RTX A3000 12 GB
(CUDA 13.2, engine build 0.1.83): Qwen3.5-0.8B-Q8_0 with a 29-token prompt (prefill > 8 rows) generated
32 tokens at about 212 tok/s decode and 1130 tok/s prefill, with coherent English output.  The dense
model now also has a real GPU + CPU layered split in the `qwen35` engine: `--device-order cuda:0,cpu`
(or `hip:0,cpu`) with `--device-budget` assigns whole dense layers by `solve_placement` (priority order:
GPU first, CPU overflow) and runs the CPU-owned layers on the host.  Qwen3.5-0.8B-Q8_0 with 5 GPU layers
and 19 CPU layers generated the same first token as the all-GPU run on both CUDA and MI50; with forced
continuation tokens the split logits had KL 0.012-0.169 (CUDA) and 0.014-0.051 (MI50) against the
all-GPU logits, and the forced tokens matched top-1.  Greedy generation can diverge after a few tokens
because the CPU layer kernels use FP32 activations/math while the GPU uses its Q8_1 activation image.
A single qwen35 process still runs only one GPU backend, so a simultaneous CUDA + HIP dense layer split
is covered by the placement/scheduler unit tests and the existing Qwen4 CUDA+HIP helper path, not yet by
a real dense CUDA+HIP run.  The `qwen35` engine is also built in the gfx906 (MI50) HIP build;
Qwen3.5-0.8B-Q8_0 ran there as well (same 29-token prompt, 32 tokens generated, about 270 tok/s decode
and 806 tok/s prefill, coherent English).

## Device list and byte budgets (2026-12-18)

Qwen4 now accepts a device list with optional exact byte budgets instead of only the fixed
`cuda-hip` / `cuda-cpu` policy names:

```
--device-order cuda:0,hip:0,cpu
--device-budget cuda:0=10737418240,hip:0=21474836480
```

`--device-budget` takes integer bytes (or exact `KiB` / `MiB` / `GiB` suffixes); floats are refused.
A device without a budget is sized by the engine. The old `--hip-vram-budget-mib` flag is removed:
the HIP budget is the `hip:0` entry in the device list. `--device-policy` and `--ple-device` still
work; an explicit `--ple-device` is a constraint, otherwise Qwen4 chooses the PLE device.

Qwen4 allocates from the budgets:

- The hot device (`cuda:0` in the CUDA build, `hip:0` in the HIP build) holds dense weights, KV and
  the hot expert cache. A hot-device budget caps the hot expert cache slots.
- The cold HIP device holds PLE and cold experts. PLE is placed first when it fits; if the budget
  cannot hold PLE plus every cold expert, Qwen4 keeps PLE on the CPU and gives the HIP budget to cold
  experts. This is automatic unless `--ple-device hip` or `--ple-device cpu` is given.
- The CPU pool takes the overflow. `cpu` must be the last device in the list.
- `hip+cuda` is refused with a clear error: the CUDA build's hot device is `cuda:0`, and there is no
  CUDA cold helper. `cuda+hip` works; pure HIP is the gfx906 build with `hip:0,cpu`.

Measured on RTX A3000 12 GB + MI50 32 GB, 2026-12-18, Qwen4 35B, `--prefill auto`,
`STRATA_DENSE_I8_TC_MIN_T=4`, `STRATA_VHEAD_BITPLANE=1`. Decode: 3 prompts x 128 tokens, 1 trial;
prefill: 4096 and 16384 fresh tokens, 1 trial. All runs used the same model and flags except the
device budget / PLE choice.

| HIP budget | PLE | cold experts on HIP | overflow to CPU | decode tok/s | prefill 4K | prefill 16K |
| --- | --- | --- | --- | --- | --- | --- |
| none (baseline) | HIP | 7048 (12.92 GiB) | 0 | 91.8 | 1234 | 1700 |
| 24 GiB | HIP (auto) | 7048 | 0 | 91.2 | 1217 | 1691 |
| 20 GiB | CPU (auto) | 7048 | 0 | 90.2 | 1248 | 1679 |
| 20 GiB | HIP (forced) | 5058 | 1990 | 68.3 | 1230 | 1695 |
| 12 GiB | CPU (auto) | 6547 | 501 | 84.2 | 1178 | 1684 |
| 12 GiB | HIP (forced) | 692 | 6356 | 38.7 | 943 | 1549 |
| 8 GiB | CPU (auto) | 4364 | 2684 | 72.1 | 1266 | 1696 |

The key result: PLE on the CPU costs about 1-2% decode when all cold experts stay on HIP, while
putting PLE on HIP and pushing cold experts to the CPU costs 25-60% decode. PLE on HIP is only
worth it when the HIP budget holds PLE and every cold expert (24 GiB here). Prefill is much less
sensitive to cold-expert overflow than decode.

## Context (KV) placement

KV stays on the hot device that runs attention. For Qwen4 int8 KV is 1056 B per cell per QSA layer
(10 QSA layers): the full 262144-cell context is 2.58 GiB, and `--kv-resident 20480` keeps 20480
cells per layer in VRAM (about 216 MiB) with the full copy in pinned RAM. Measured KV streaming hit
rate at 20480 cells was about 98.4% (about 1.6% of block reads from RAM, ~192 MiB per request).
Spending another 2.36 GiB of hot VRAM to keep the whole context resident would cost roughly 1280
hot expert slots (1 GiB is about 545 experts at 1.88 MiB each) for that last 1.6% of KV reads, so
20480 resident cells is the better trade on this card. `--kv-grow` can allocate KV only as the
context grows and give slots back to the hot expert cache.

In the placement solver, context is reserved before experts (`PlacementDevice.context_bytes`), then
dense layers, then PLE, then routed experts. The CPU tests cover the context reserve and PLE
priority cases.

## Remote helper and the device queue

The remote helper is still the right transport for a cross-backend device: a CUDA process cannot
call HIP kernels directly (one backend per build), so the HIP helper process is wrapped as the
cross-process form of `HipDevice`. It is not the right place for placement policy. The device queue
/ `DevicePool` and `PlacementTable` should decide which device owns each block; the helper should
only load the blocks assigned to it and execute the jobs submitted to it. The current
`RemoteExperts::open` peer-helper branch still selects cold experts itself, but it now reads the
device budget and lets Qwen4 choose PLE placement; moving that selection into the placement solver
is the next step. `--scheduler layered|parallel|hybrid` is parsed and stored, but the Qwen4 runtime
still uses the existing async helper pipeline rather than three distinct schedulers.
