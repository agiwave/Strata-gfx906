#!/usr/bin/env python3
"""Qwen4 计算块级位级测试与性能测量封装。

用法：
  python3 bench/qwen4_blocks.py test  [--filter S] [--update-golden] [--no-tuning-env]
  python3 bench/qwen4_blocks.py bench --label NAME [--iters N] [--warmup M] [--filter S]
  python3 bench/qwen4_blocks.py run   --label NAME [--iters N] [--warmup M]   # 先 test 再 bench
  python3 bench/qwen4_blocks.py compare [BASE_LABEL] [NEW_LABEL]

结果保存在 bench/results/qwen4_blocks_<label>.json；默认读取 tuning/best.json 的 env 并叠加到子进程。
"""
import argparse
import datetime
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "bench" / "results"
GOLDEN = ROOT / "engine" / "tests" / "qwen4" / "block_golden.txt"
TUNING = ROOT / "tuning" / "best.json"


def engine_exe(override):
    exe = override or os.environ.get("STRATA_ENGINE_EXE")
    if not exe:
        for cand in ("build-ace2/strata", "build/strata"):
            p = ROOT / cand
            if p.exists():
                exe = str(p)
                break
    if not exe:
        exe = str(ROOT / "build-ace2" / "strata")
    if not Path(exe).exists():
        sys.exit(f"找不到引擎可执行文件: {exe}（用 --exe 或 STRATA_ENGINE_EXE 指定）")
    return str(Path(exe).resolve())


def build_env(use_tuning):
    env = os.environ.copy()
    if use_tuning and TUNING.exists():
        try:
            data = json.loads(TUNING.read_text())
            for k, v in (data.get("env") or {}).items():
                env.setdefault(k, str(v))
        except Exception as e:
            print(f"[qwen4_blocks] 读取 {TUNING} 失败，忽略: {e}", file=sys.stderr)
    return env


def run_binary(args, env):
    print("+", " ".join(args), flush=True)
    return subprocess.run(args, cwd=str(ROOT), env=env).returncode


def do_test(args, env):
    cmd = [engine_exe(args.exe), "--qwen4-block-test", "--golden", str(GOLDEN)]
    if args.filter:
        cmd += ["--filter", args.filter]
    if getattr(args, "update_golden", False):
        cmd.append("--update-golden")
    return run_binary(cmd, env)


def do_bench(args, env):
    label = args.label or datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"qwen4_blocks_{label}.json"
    cmd = [
        engine_exe(args.exe),
        "--qwen4-block-bench",
        "--iters", str(args.iters),
        "--warmup", str(args.warmup),
        "--json", str(out),
    ]
    if args.filter:
        cmd += ["--filter", args.filter]
    rc = run_binary(cmd, env)
    if rc != 0:
        return rc
    if not out.exists():
        print(f"[qwen4_blocks] 基准未生成 {out}", file=sys.stderr)
        return 1
    data = json.loads(out.read_text())
    data["label"] = label
    data["when"] = datetime.datetime.now().isoformat(timespec="seconds")
    data["exe"] = engine_exe(args.exe)
    data["tuning_env"] = bool(not args.no_tuning_env and TUNING.exists())
    data["env"] = {k: v for k, v in env.items() if k.startswith("STRATA_")}
    try:
        data["git"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True
        ).strip()
    except Exception:
        data["git"] = ""
    out.write_text(json.dumps(data, indent=2) + "\n")
    # 按块汇总（median_us 求和），便于看大块耗时分布。
    totals = {}
    for c in data.get("cases", []):
        b = c.get("block", "?")
        totals[b] = totals.get(b, 0.0) + float(c.get("median_us", 0.0))
    print("\n按块汇总（sum median_us）:")
    for b in sorted(totals):
        print(f"  {b:<14} {totals[b]:10.3f} us")
    print(f"\n结果已写入 {out}")
    return 0


def load_result(label_or_path):
    if os.path.exists(label_or_path):
        p = Path(label_or_path)
    else:
        p = RESULTS_DIR / f"qwen4_blocks_{label_or_path}.json"
    if not p.exists():
        sys.exit(f"找不到结果文件: {p}")
    data = json.loads(p.read_text())
    data.setdefault("label", p.stem.replace("qwen4_blocks_", ""))
    return data


def do_compare(args):
    if args.base and args.new:
        base, new = load_result(args.base), load_result(args.new)
    else:
        files = sorted(glob.glob(str(RESULTS_DIR / "qwen4_blocks_*.json")), key=os.path.getmtime)
        if len(files) < 2:
            sys.exit("需要至少两个结果文件（或显式给出 BASE NEW）")
        base, new = load_result(files[-2]), load_result(files[-1])

    bmap = {c["name"]: c for c in base.get("cases", [])}
    nmap = {c["name"]: c for c in new.get("cases", [])}
    names = [n for n in bmap if n in nmap] + [n for n in nmap if n not in bmap]
    print(f"base: {base.get('label')} ({base.get('when', '?')})")
    print(f"new : {new.get('label')} ({new.get('when', '?')})")
    print(f"{'case':<38} {'base_us':>11} {'new_us':>11} {'speedup':>9} {'delta%':>9}")
    print("-" * 82)
    block_delta = {}
    for n in names:
        b = bmap.get(n, {}).get("median_us")
        w = nmap.get(n, {}).get("median_us")
        block = (nmap.get(n) or bmap.get(n) or {}).get("block", "?")
        if b is not None and w is not None:
            sp = b / w if w > 0 else float("inf")
            pct = (w - b) / b * 100.0 if b > 0 else 0.0
            print(f"{n:<38} {b:11.3f} {w:11.3f} {sp:9.3f} {pct:+8.2f}%")
            block_delta.setdefault(block, [0.0, 0.0])
            block_delta[block][0] += b
            block_delta[block][1] += w
        elif b is not None:
            print(f"{n:<38} {b:11.3f} {'-':>11} {'-':>9} {'-':>9}")
        else:
            print(f"{n:<38} {'-':>11} {w:11.3f} {'-':>9} {'-':>9}")
    if block_delta:
        print("\n按块汇总:")
        print(f"{'block':<18} {'base_us':>11} {'new_us':>11} {'speedup':>9} {'delta%':>9}")
        for block in sorted(block_delta):
            b, w = block_delta[block]
            sp = b / w if w > 0 else float("inf")
            pct = (w - b) / b * 100.0 if b > 0 else 0.0
            print(f"{block:<18} {b:11.3f} {w:11.3f} {sp:9.3f} {pct:+8.2f}%")
    return 0


def main():
    ap = argparse.ArgumentParser(description="Qwen4 计算块级位级测试与性能测量")
    sub = ap.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--exe", default=None, help="strata 可执行文件路径")
    common.add_argument("--no-tuning-env", action="store_true", help="不加载 tuning/best.json 的 env")
    common.add_argument("--filter", default="", help="用例名子串过滤")

    p_test = sub.add_parser("test", parents=[common], help="运行位级 golden 测试")
    p_test.add_argument("--update-golden", action="store_true", help="重新生成 golden 文件")

    p_bench = sub.add_parser("bench", parents=[common], help="运行块级性能基准")
    p_bench.add_argument("--label", default="", help="结果标签（保存为 qwen4_blocks_<label>.json）")
    p_bench.add_argument("--iters", type=int, default=10)
    p_bench.add_argument("--warmup", type=int, default=3)

    p_run = sub.add_parser("run", parents=[common], help="先测试通过再跑基准")
    p_run.add_argument("--label", default="", help="结果标签")
    p_run.add_argument("--iters", type=int, default=10)
    p_run.add_argument("--warmup", type=int, default=3)

    p_cmp = sub.add_parser("compare", help="比较两个基准结果")
    p_cmp.add_argument("base", nargs="?", default=None)
    p_cmp.add_argument("new", nargs="?", default=None)

    args = ap.parse_args()
    if args.cmd == "compare":
        return do_compare(args)
    env = build_env(not args.no_tuning_env)
    if args.cmd == "test":
        return do_test(args, env)
    if args.cmd == "bench":
        return do_bench(args, env)
    if args.cmd == "run":
        rc = do_test(args, env)
        if rc != 0:
            print("[qwen4_blocks] 测试未通过，跳过基准。", file=sys.stderr)
            return rc
        return do_bench(args, env)
    return 1


if __name__ == "__main__":
    sys.exit(main())
