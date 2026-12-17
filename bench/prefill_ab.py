#!/usr/bin/env python3
"""Prefill A/B 对比：对空闲的本地 Strata 服务发固定 prompt，从引擎日志解析 prefill tok/s。

不启动/停止服务。每次对比前请重启引擎（换调优配置），保持模型/模板/设置一致。
引擎计速行（stderr，由 serve 写入 config 的 log 字段）形如：
    strata serve: prompt 4210 tokens = 0 reused + 4210 read in 5321 ms (791.2 tok/s), 128 generated in 1800 ms (71.1 tok/s), drafts accepted 90 of 120, 3 checkpoints
本脚本兼容该格式与官方 tools/hip/bench_prefill.py 的简化格式。

用法：
    python3 bench/prefill_ab.py --label base --engine-log logs/engine.log --output bench/results/base.json
"""
import argparse
import json
import os
import re
import statistics
import time
import urllib.request

# 引擎实际格式：prompt N tokens = R reused + F read in X ms (Y tok/s), G generated in ...
PATTERN = re.compile(
    r'prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([0-9.]+) tok/s\), '
    r'(\d+) generated in (\d+) ms \(([0-9.]+) tok/s\)')
FIELDS = ('prompt_tokens', 'reused', 'fresh', 'prefill_ms', 'prefill_tps',
          'generated', 'decode_ms', 'decode_tps')


def parse_log_new_lines(log_path, offset):
    """读取 log_path 从 offset 起新增的内容，返回解析出的计速行列表。"""
    with open(log_path, 'rb') as f:
        f.seek(offset)
        chunk = f.read().decode(errors='replace')
    return [dict(zip(FIELDS, map(float, m))) for m in PATTERN.findall(chunk)]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--url', default='http://127.0.0.1:8080')
    p.add_argument('--model', default='qwen4-35b-a3b-ud-q4-k-m')
    p.add_argument('--engine-log', required=True, help='config 的 log 字段指向的引擎日志文件')
    p.add_argument('--output', required=True, help='结果 JSON 输出路径')
    p.add_argument('--label', required=True, help='本组标签（如 base / ring256 / q4arch）')
    p.add_argument('--trials', type=int, default=3, help='每个 prompt 长度重复次数（取中位数）')
    p.add_argument('--sizes', default='1024,4096,16384', help='逗号分隔的 prompt token 数')
    args = p.parse_args()

    sizes = [int(s) for s in args.sizes.split(',') if s.strip()]
    results = []

    def request(messages, kind, trial, size):
        offset = os.path.getsize(args.engine_log)
        body = dict(model=args.model, messages=messages, max_tokens=64,
                    temperature=0, top_k=1, top_p=1, min_p=0, seed=42)
        headers = {'Content-Type': 'application/json'}
        if os.environ.get('STRATA_API_KEY'):
            headers['Authorization'] = 'Bearer ' + os.environ['STRATA_API_KEY']
        req = urllib.request.Request(args.url.rstrip('/') + '/v1/chat/completions',
                                     data=json.dumps(body).encode(), headers=headers)
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=600) as response:
            json.load(response)
        wall = time.monotonic() - start
        # 引擎的完成行可能略晚于 API 响应到达，等一小会儿
        deadline = time.monotonic() + 3
        matches = []
        while not matches and time.monotonic() < deadline:
            matches = parse_log_new_lines(args.engine_log, offset)
            if not matches:
                time.sleep(0.05)
        if not matches:
            raise RuntimeError('引擎日志中没有找到计速行；检查 --engine-log 是否指向 config 的 log 字段，且服务空闲')
        m = matches[-1]
        rec = dict(label=args.label, kind=kind, trial=trial, target_size=size,
                   wall_s=round(wall, 2), **m)
        results.append(rec)
        print(f"  [{args.label}] {kind} #{trial} size~{size}: "
              f"prefill {m['prefill_tps']:.0f} tok/s ({m['fresh']:.0f} fresh), "
              f"decode {m['decode_tps']:.0f} tok/s", flush=True)
        return rec

    def make_prompt(n_tokens, nonce=''):
        # 用重复但可区分的代码片段凑出接近 n_tokens 的 prompt（该片段约 2.5 token/char）
        # nonce 放在最前面，保证每次 trial 前缀缓存必然失效（否则引擎会复用整段前缀，
        # 只 prefill 末尾几个 token，把 tok/s 测成假值）。
        chars = max(64, int(n_tokens * 2.5))
        block = 'export function rule(i) { return i === 0 ? 1 : i - 1; }\n'
        text = (block * (chars // len(block) + 1))[:chars]
        lead = f'[run {nonce}]\nDescribe this code in one paragraph.\n' if nonce else 'Describe this code in one paragraph.\n'
        return [{'role': 'user', 'content': lead + text}]

    # 预热一次（让 KV/缓存进入稳定状态，不计入结果）
    request(make_prompt(512), 'warmup', 0, 512)

    import secrets
    for size in sizes:
        for trial in range(1, args.trials + 1):
            # 每次 trial 用唯一 nonce，强制全量 fresh prefill（绕过前缀缓存）
            request(make_prompt(size, nonce=secrets.token_hex(6)), 'fresh', trial, size)

    # 汇总：只统计真 prefill 样本（fresh >= 0.9 * prompt_tokens），取中位数
    summary = {}
    for size in sizes:
        all_recs = [r for r in results if r['kind'] == 'fresh' and r['target_size'] == size]
        valid = [r for r in all_recs if r['prompt_tokens'] > 0 and r['fresh'] >= 0.9 * r['prompt_tokens']]
        skipped = len(all_recs) - len(valid)
        tps = [r['prefill_tps'] for r in valid]
        if tps:
            summary[str(size)] = dict(
                n=len(tps),
                skipped_cached=skipped,
                prefill_tps_median=round(statistics.median(tps), 1),
                prefill_tps_min=round(min(tps), 1),
                prefill_tps_max=round(max(tps), 1),
            )
        else:
            summary[str(size)] = dict(n=0, skipped_cached=skipped,
                                      prefill_tps_median=None,
                                      prefill_tps_min=None, prefill_tps_max=None)

    out = dict(label=args.label, url=args.url, engine_log=args.engine_log,
               when=time.strftime('%Y-%m-%d %H:%M:%S'), summary=summary, results=results)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print(f"\n[{args.label}] 汇总（仅真 prefill 样本，prefill tok/s 中位数）：")
    for size, s in summary.items():
        if s.get('prefill_tps_median') is None:
            print(f"  ~{size} tokens: 无有效样本（跳过缓存命中 {s.get('skipped_cached', 0)} 次）")
        else:
            print(f"  ~{size} tokens: {s['prefill_tps_median']} tok/s "
                  f"(min {s['prefill_tps_min']}, max {s['prefill_tps_max']}, n={s['n']}, "
                  f"跳过缓存命中 {s.get('skipped_cached', 0)} 次)")
    print(f"结果已写入 {args.output}")


if __name__ == '__main__':
    main()