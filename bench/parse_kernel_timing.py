#!/usr/bin/env python3
"""Parse Strata's built-in phase timing from an engine log and print占比 tables.

Source lines:
  prefill: "strata prefill timing: N tokens, GPU timeline X ms, wall Y ms, host staging Z ms: phase ms (pct%) ..."
  decode:  "strata decode timing: W windows, ... M ms/window = adapt wait A + verify V (...) + commit/emit C + draft D + ..."

Every line is one request/chunk. We aggregate the absolute ms of each phase across
all samples (weighted by the sample's own timeline), then rank by share.  This is a
measurement table, not a model: only phases that fired are listed.
"""
import re
import sys
import statistics
from collections import defaultdict


def parse_prefill(path):
    # "name 123 (4.5%)" pairs after the colon
    pair = re.compile(r"([\w:+/\-\. ]+?)\s+([\d.]+)\s+\(([\d.]+)%\)")
    rows = []
    for line in open(path, errors="replace"):
        if "strata prefill timing:" not in line or "host:" in line or "peer" in line or "layer-major" in line:
            continue
        m = re.search(r"(\d+) tokens, GPU timeline ([\d.]+) ms, wall ([\d.]+) ms, host staging ([\d.]+) ms:(.*)", line)
        if not m:
            continue
        n, tl, wall, host, rest = int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)), m.group(5)
        phases = {}
        for name, ms, pct in pair.findall(rest):
            name = name.strip()
            if name:
                phases[name] = phases.get(name, 0.0) + float(ms)
        if phases:
            rows.append({"tokens": n, "timeline": tl, "wall": wall, "host": host, "phases": phases})
    return rows


def parse_decode(path):
    rows = []
    for line in open(path, errors="replace"):
        if "strata decode timing:" not in line:
            continue
        # top-level components
        m = re.search(r"([\d.]+) ms/window = (.*?); per layer-window", line)
        if not m:
            continue
        perwin, rest = float(m.group(1)), m.group(2)
        comps = {}
        # verify V (GPU-reach wait ... + stage S)
        vm = re.search(r"verify ([\d.]+) \((.*?)\)", rest)
        if vm:
            comps["verify"] = float(vm.group(1))
            inner = vm.group(2)
            st = re.search(r"stage ([\d.]+)", inner)
            if st:
                comps["verify:stage(host)"] = float(st.group(1))
            comps["verify:GPU"] = comps["verify"] - comps.get("verify:stage(host)", 0.0)
        for key in ("adapt wait", "commit/emit", "draft", "adapt join", "other"):
            km = re.search(re.escape(key) + r" ([\d.]+)", rest)
            if km:
                comps[key] = float(km.group(1))
        if comps:
            rows.append({"ms_per_window": perwin, "comps": comps})
    return rows


def _prefill_table(rows, title):
    agg = defaultdict(float)
    for r in rows:
        for k, v in r["phases"].items():
            agg[k] += v
    phase_sum = sum(agg.values())
    print(title)
    print(f"{'phase':<34}{'ms(sample-sum)':>16}{'share%':>9}")
    for k, v in sorted(agg.items(), key=lambda x: -x[1]):
        print(f"{k:<34}{v:>16.1f}{100.0*v/phase_sum:>8.1f}%")
    print(f"{'TOTAL (sum of phases)':<34}{phase_sum:>16.1f}")


def report_prefill(rows):
    if not rows:
        print("no prefill timing samples"); return
    wall_med = statistics.median(r["wall"] for r in rows)
    host_med = statistics.median(r["host"] for r in rows)
    ntok = [r["tokens"] for r in rows]
    print(f"=== PREFILL: {len(rows)} samples, prompt tokens {min(ntok)}-{max(ntok)}, "
          f"median wall {wall_med:.0f} ms, host staging {host_med:.0f} ms ===")
    _prefill_table(rows, "-- all lengths --")
    # by prompt-length bucket: hotspots shift with length
    for label, lo, hi in (("~1K", 0, 2000), ("~4K", 2000, 8000), ("~16K", 8000, 10**9)):
        sub = [r for r in rows if lo <= r["tokens"] < hi]
        if sub:
            _prefill_table(sub, f"-- {label} ({len(sub)} samples) --")


def report_decode(rows):
    if not rows:
        print("no decode timing samples"); return
    agg = defaultdict(float)
    for r in rows:
        for k, v in r["comps"].items():
            agg[k] += v
    n = len(rows)
    perwin = statistics.median(r["ms_per_window"] for r in rows)
    print(f"=== DECODE: {n} samples, median {perwin:.2f} ms/window ===")
    print(f"{'component':<30}{'ms/window(mean)':>18}{'share%':>9}")
    base = agg.get("verify", 0) + agg.get("draft", 0) + agg.get("commit/emit", 0) + agg.get("adapt wait", 0) + agg.get("adapt join", 0) + agg.get("other", 0)
    for k in sorted(agg, key=lambda x: -agg[x]):
        if k.startswith("verify:"):
            continue  # nested, shown under verify
        mw = agg[k] / n
        print(f"{k:<30}{mw:>18.2f}{100.0*agg[k]/base if base else 0:>8.1f}%")
    # nested verify breakdown
    for k in ("verify:GPU", "verify:stage(host)"):
        if k in agg:
            print(f"  └ {k:<27}{agg[k]/n:>18.2f}{100.0*agg[k]/agg.get('verify',1):>8.1f}% of verify")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "logs/engine-profile.log"
    pre = parse_prefill(path)
    dec = parse_decode(path)
    report_prefill(pre)
    print()
    report_decode(dec)
