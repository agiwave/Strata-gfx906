#!/usr/bin/env python3
"""Decode A/B 对比：对空闲的本地 Strata 服务发固定 prompt，从引擎日志解析 decode tok/s、
draft 接受率，以及（若开启）decode timing / verify profile 行。

引擎计速行（config 的 log 字段）形如：
    strata serve: prompt 59 tokens = 0 reused + 59 read in 341 ms (172.9 tok/s), 128 generated in 1523 ms (84.1 tok/s), drafts accepted 71 of 123, 1 checkpoints
后面紧跟的剖析行（开启 STRATA_DECODE_TIMING / STRATA_VERIFY_PROFILE 时）：
    strata decode timing: ...
    strata decode GPU stages (ms/window): ...
    strata dflash2: timing ...
    strata serve: suffix drafts: ...

用法：
    python3 bench/decode_ab.py --label base --engine-log logs/engine.log --output bench/results/decode-base.json
"""
import argparse
import json
import os
import re
import secrets
import statistics
import time
import urllib.request

PATTERN = re.compile(
    r'prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([0-9.]+) tok/s\), '
    r'(\d+) generated in (\d+) ms \(([0-9.]+) tok/s\), drafts accepted (\d+) of (\d+),'
    r'(?: (\d+) checkpoints)?')
FIELDS = ('prompt_tokens', 'reused', 'fresh', 'prefill_ms', 'prefill_tps',
          'generated', 'decode_ms', 'decode_tps', 'accepted', 'offered')

PROMPTS = [
    "Write a detailed technical explanation of how a GPU executes a compute kernel, "
    "covering warps, the memory hierarchy, occupancy, latency hiding and scheduling. Be thorough and precise.",
    "Explain in depth how a modern HTTP/2 server handles thousands of concurrent connections, "
    "covering multiplexing, flow control, header compression and connection lifecycle. Be thorough and precise.",
    "Describe step by step how quicksort works, its partition schemes, average and worst-case complexity, "
    "cache behaviour and practical optimizations. Be thorough and precise.",
]


def read_new(log_path, offset):
    with open(log_path, 'rb') as f:
        f.seek(offset)
        return f.read().decode(errors='replace')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--url', default='http://127.0.0.1:8080')
    p.add_argument('--model', default='qwen4-35b-a3b-ud-q4-k-m')
    p.add_argument('--engine-log', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--label', required=True)
    p.add_argument('--trials', type=int, default=3, help='提示词重复次数（每个提示词一次为 1 组）')
    p.add_argument('--max-tokens', type=int, default=192)
    p.add_argument('--no-warmup', action='store_true')
    args = p.parse_args()

    def request(messages, kind, idx, max_tokens):
        offset = os.path.getsize(args.engine_log)
        body = dict(model=args.model, messages=messages, max_tokens=max_tokens,
                    temperature=0, top_k=1, top_p=1, min_p=0, seed=42)
        req = urllib.request.Request(args.url.rstrip('/') + '/v1/chat/completions',
                                     data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=600) as response:
            data = json.load(response)
        wall = time.monotonic() - start
        deadline = time.monotonic() + 3
        text = ''
        matches = []
        while not matches and time.monotonic() < deadline:
            text = read_new(args.engine_log, offset)
            matches = PATTERN.findall(text)
            if not matches:
                time.sleep(0.05)
        if not matches:
            raise RuntimeError('引擎日志中没有找到计速行')
        m = matches[-1]
        rec = dict(label=args.label, kind=kind, idx=idx, target_max=max_tokens,
                   wall_s=round(wall, 2))
        for k, v in zip(FIELDS, m):
            if v != '':
                rec[k] = float(v)
        # 剖析行（若存在）
        rec['extra_lines'] = [ln for ln in text.splitlines()
                              if re.search(r'decode timing|GPU stages|dflash2|verify profile', ln)]
        usage = (data or {}).get('usage') or {}
        rec['completion_tokens'] = usage.get('completion_tokens')
        rec['usage_prompt_tokens'] = usage.get('prompt_tokens')
        return rec

    results = []

    if not args.no_warmup:
        request([{'role': 'user', 'content': '[warmup] Say hello in one sentence.'}],
                'warmup', 0, 16)

    for idx, prompt in enumerate(PROMPTS):
        for trial in range(1, args.trials + 1):
            # 固定 nonce（跨组一致、组内唯一）→ 每组重启后都是全量 fresh prefill，且生成内容可比
            msgs = [{'role': 'user', 'content': f'[decode-bench {idx} {trial}] ' + prompt}]
            rec = request(msgs, 'bench', idx, args.max_tokens)
            rec['trial'] = trial
            results.append(rec)
            rate = rec.get('accepted', 0) / rec['offered'] if rec.get('offered') else 0.0
            print(f"  [{args.label}] p{idx} #{trial}: decode {rec['decode_tps']:.1f} tok/s, "
                  f"gen {rec['generated']:.0f} in {rec['decode_ms']:.0f} ms, "
                  f"drafts {rec.get('accepted', 0):.0f}/{rec.get('offered', 0):.0f} "
                  f"({rate * 100:.0f}%)", flush=True)

    bench = [r for r in results if r['kind'] == 'bench']
    tps = [r['decode_tps'] for r in bench]
    rate_all = [r['accepted'] / r['offered'] for r in bench if r.get('offered')]
    # tokens/window = generated / (generated - accepted)
    tpw = [r['generated'] / max(1.0, r['generated'] - r.get('accepted', 0)) for r in bench]
    windows = [r['generated'] - r.get('accepted', 0) for r in bench]
    summary = dict(
        n=len(bench),
        decode_tps_median=round(statistics.median(tps), 1),
        decode_tps_min=round(min(tps), 1),
        decode_tps_max=round(max(tps), 1),
        accept_rate_median=round(statistics.median(rate_all), 3) if rate_all else None,
        tokens_per_window_median=round(statistics.median(tpw), 2) if tpw else None,
        windows_median=round(statistics.median(windows), 1) if windows else None,
        ms_per_window_median=round(statistics.median([r['decode_ms'] / max(1.0, r['generated'] - r.get('accepted', 0)) for r in bench]), 2),
    )
    out = dict(label=args.label, url=args.url, engine_log=args.engine_log,
               when=time.strftime('%Y-%m-%d %H:%M:%S'), summary=summary, results=results)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print(f"\n[{args.label}] decode 汇总: {json.dumps(summary, ensure_ascii=False)}")
    print(f"结果已写入 {args.output}")


if __name__ == '__main__':
    main()
