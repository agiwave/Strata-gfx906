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
