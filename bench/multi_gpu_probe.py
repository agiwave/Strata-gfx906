#!/usr/bin/env python3
"""只读探测本机多卡条件，给出 Strata 分层/helper 的可行性结论。

Strata 的一次构建只能驱动一个 GPU 后端；层切分和专家 helper 都要求同后端设备。
本脚本不修改任何配置，只输出可执行的建议，便于在换卡/装工具链后复查。

用法:
  python3 bench/multi_gpu_probe.py
  python3 bench/multi_gpu_probe.py --json
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from typing import Any


def run(cmd: list[str]) -> str | None:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout.strip() if p.returncode == 0 else None


def amd_devices() -> list[dict[str, Any]]:
    if not shutil.which("rocm-smi"):
        return []
    out = run(["rocm-smi", "--showid", "--showproductname", "--showmeminfo", "vram", "--json"])
    if not out:
        return []
    try:
        raw = json.loads(out)
    except json.JSONDecodeError:
        return []
    devs = []
    for key in sorted(raw, key=lambda k: int(k[4:]) if k.startswith("card") and k[4:].isdigit() else 9999):
        v = raw[key]
        if not isinstance(v, dict) or not str(key).startswith("card"):
            continue
        try:
            idx = int(key[4:])
        except ValueError:
            continue
        vram = v.get("VRAM Total Memory (B)") or "0"
        try:
            vram_gib = round(int(str(vram).split()[0]) / (1024 ** 3), 1)
        except ValueError:
            vram_gib = 0.0
        devs.append({
            "index": idx,
            "name": v.get("Device Name", "AMD GPU"),
            "gfx": v.get("GFX Version", "unknown"),
            "vram_gib": vram_gib,
        })
    return devs


def nvidia_devices() -> list[dict[str, Any]]:
    if not shutil.which("nvidia-smi"):
        return []
    out = run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"])
    if not out:
        return []
    devs = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx, mib = int(parts[0]), int(parts[2])
        except ValueError:
            continue
        devs.append({"index": idx, "name": parts[1], "vram_gib": round(mib / 1024, 1)})
    return devs


def assess(amd: list[dict[str, Any]], nvidia: list[dict[str, Any]], nvcc: bool) -> dict[str, Any]:
    hip, cuda = len(amd), len(nvidia)
    if hip >= 2:
        return {
            "status": "READY_HIP_SPLIT",
            "action": "Use a HIP build with --gpu 0,1 and --layer-split auto; keep both cards on the same backend.",
            "config": {
                "gpu": [d["index"] for d in amd],
                "layer_split": "auto",
                "gpu_order": "as_given",
            },
            "env": {
                "STRATA_SPLIT_OVERLAP": "1",
                "STRATA_SPLIT_OWN": "auto",
            },
            "reason": f"{hip} AMD/HIP devices detected; layer split and peer experts are supported on same-backend cards.",
        }
    if hip == 1 and cuda >= 1:
        return {
            "status": "NOT_READY_CROSS_BACKEND",
            "action": "Stay on one HIP device. Cross-make helper/layer split needs a new backend abstraction and is not supported.",
            "reason": (f"{hip} AMD/HIP and {cuda} NVIDIA/CUDA device(s): one Strata process cannot drive both backends. "
                       + ("nvcc is also missing, so a CUDA engine cannot be built here." if not nvcc else "")),
        }
    if hip == 0 and cuda >= 2 and nvcc:
        return {
            "status": "READY_CUDA_SPLIT",
            "action": "Build with STRATA_ENABLE_CUDA=ON and use --gpu with the CUDA device indices plus --layer-split auto.",
            "reason": f"{cuda} NVIDIA devices and nvcc available.",
        }
    if hip == 1:
        return {
            "status": "SINGLE_HIP_DEVICE",
            "action": "No multi-card speedup path on this machine; tune the gfx906 kernels instead.",
            "reason": "Only one HIP device is visible.",
        }
    return {
        "status": "NO_USABLE_MULTI_GPU_PATH",
        "action": "Check drivers/toolchain; no supported same-backend pair was found.",
        "reason": f"AMD devices: {hip}, NVIDIA devices: {cuda}, nvcc: {bool(nvcc)}.",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = ap.parse_args()

    amd, nvidia = amd_devices(), nvidia_devices()
    nvcc = shutil.which("nvcc") is not None
    report = {"amd": amd, "nvidia": nvidia, "nvcc": nvcc, **assess(amd, nvidia, nvcc)}

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    print("AMD / HIP devices:")
    for d in amd:
        print(f"  GPU{d['index']}: {d['name']} ({d['gfx']}, {d['vram_gib']} GiB)")
    print("NVIDIA / CUDA devices:")
    for d in nvidia:
        print(f"  GPU{d['index']}: {d['name']} ({d['vram_gib']} GiB)")
    print(f"nvcc: {'yes' if nvcc else 'no'}")
    print(f"\nStatus: {report['status']}")
    print(f"Reason: {report['reason']}")
    print(f"Action: {report['action']}")
    if "config" in report:
        print("Config fields: " + json.dumps(report["config"], ensure_ascii=False))
        print("Env: " + json.dumps(report["env"], ensure_ascii=False))


if __name__ == "__main__":
    main()
