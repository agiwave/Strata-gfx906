#!/usr/bin/env python3
"""汇总 bench/results/*.json，输出各调优组的 prefill tok/s 对比表。

用法：python3 bench/compare.py [results目录，默认 bench/results]
"""
import glob
import json
import os
import sys


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), 'results')
    files = sorted(glob.glob(os.path.join(d, '*.json')))
    if not files:
        print(f"没有找到结果文件（{d}/*.json）。先跑 bench/prefill_ab.py 生成。")
        return
    rows = []
    for fp in files:
        with open(fp) as f:
            data = json.load(f)
        rows.append((data.get('label', os.path.basename(fp)), data.get('when', '?'), data.get('summary', {})))

    # 收集所有出现过的 size
    sizes = sorted({s for _, _, summ in rows for s in summ.keys()}, key=lambda x: int(x))
    if not sizes:
        print("结果里没有 summary（可能旧格式）。")
        return

    w = max(len(lbl) for lbl, _, _ in rows) + 2
    header = "调优组".ljust(w) + "".join(f"~{s}".rjust(14) for s in sizes) + "   时间"
    print(header)
    print("-" * len(header))
    for lbl, when, summ in rows:
        cells = []
        for s in sizes:
            if s in summ and summ[s].get('prefill_tps_median') is not None:
                cells.append(f"{summ[s]['prefill_tps_median']:.0f}".rjust(14))
            else:
                cells.append("-".rjust(14))
        print(lbl.ljust(w) + "".join(cells) + f"   {when}")
    print("\n（单元格为该 prompt 长度下 prefill tok/s 的中位数；'-' 表示该组没测这个长度）")


if __name__ == '__main__':
    main()