#!/usr/bin/env python3
"""并发请求 A/B 对比：对本地 Strata 服务同时发 N 路请求，测聚合吞吐、每路吞吐、
首 token 延迟（stream）与缓存命中（引擎日志 reused 列）。

两种负载：
  fresh   —— 每路独立、互不相同的 prompt（nonce 唯一）：测「非缓存」并发。
  cache   —— 第 1 轮全量 prefill；第 2 轮每路重发完全相同的 messages（历史不变）：
             测「缓存」并发下每路的 reused 命中与续读速度。

指标来源：
  - HTTP 侧：非 stream 请求的 wall time 与 usage.completion_tokens；
             stream 请求的首 chunk 时间 = TTFT（近似，含网络）。
  - 引擎日志（config 的 log 字段）：`prompt N tokens = R reused + F read in X ms (Y tok/s),
             G generated in Z ms (W tok/s), ...` 计速行，按出现顺序与完成请求对齐。

用法：
  python3 bench/concurrent_ab.py --label s1-fresh --engine-log logs/engine.log \
      --output bench/results/s1-fresh.json --clients 2 --rounds 3 --max-tokens 128
  python3 bench/concurrent_ab.py --label s2-cache --cache-rounds 2 ...
"""
import argparse
import json
import os
import re
import statistics
import threading
import time
import urllib.error
import urllib.request

PATTERN = re.compile(
    r'prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([0-9.]+) tok/s\), '
    r'(\d+) generated in (\d+) ms \(([0-9.]+) tok/s\), drafts accepted (\d+) of (\d+),'
    r'(?: (\d+) checkpoints)?')
FIELDS = ('prompt_tokens', 'reused', 'fresh', 'prefill_ms', 'prefill_tps',
          'generated', 'decode_ms', 'decode_tps', 'accepted', 'offered')

# --batch 模式下每个请求先过一次「准入」窗口（只生成 1 个 token），随后的批处理窗口
# 统计行才代表真实聚合解码速度：
#   strata batch: 66 windows, avg 3.83 rows, 35.93 ms/window = ... ; 87.2 rows/s over 2901 ms of wall time ...
BATCH_STAT = re.compile(
    r'strata batch: (\d+) windows, avg ([0-9.]+) rows, ([0-9.]+) ms/window.*?'
    r'([0-9.]+) rows/s over ([0-9.]+) ms of wall time')

PROMPTS = [
    "Write a detailed technical explanation of how a GPU executes a compute kernel, "
    "covering warps, the memory hierarchy, occupancy, latency hiding and scheduling. Be thorough and precise.",
    "Explain in depth how a modern HTTP/2 server handles thousands of concurrent connections, "
    "covering multiplexing, flow control, header compression and connection lifecycle. Be thorough and precise.",
    "Describe step by step how quicksort works, its partition schemes, average and worst-case complexity, "
    "cache behaviour and practical optimizations. Be thorough and precise.",
    "Explain how a B+ tree index works in a relational database: node splitting, range scans, "
    "buffer pool interaction and write amplification. Be thorough and precise.",
]


def log_size(path):
    return os.path.getsize(path) if os.path.exists(path) else 0


def read_new(path, offset):
    with open(path, 'rb') as f:
        f.seek(offset)
        return f.read().decode(errors='replace')


def new_log_lines(path, offset):
    return [ln for ln in read_new(path, offset).splitlines()
            if 'prompt ' in ln and 'reused' in ln]


def http_error_body(e):
    try:
        return e.read().decode(errors='replace')[:600]
    except Exception:
        return '<no body>'


def post(url, body, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def post_stream(url, body, timeout=900):
    """返回 (wall_s, ttft_s, completion_tokens)；ttft 为首个含 content/delta 的 chunk 到达时间。"""
    body = dict(body, stream=True)
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    t0 = time.monotonic()
    ttft = None
    n = 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode(errors='replace').strip()
            if not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            for ch in obj.get('choices') or []:
                delta = ch.get('delta') or {}
                if delta.get('content') and ttft is None:
                    ttft = time.monotonic() - t0
                if ch.get('finish_message'):
                    pass
            n += 1
    return time.monotonic() - t0, (ttft if ttft is not None else time.monotonic() - t0), n


def run_one(args, idx, content, max_tokens, stream):
    offset = log_size(args.engine_log)
    body = dict(model=args.model,
                messages=[{'role': 'user', 'content': content}],
                max_tokens=max_tokens,
                temperature=0, top_k=1, top_p=1, min_p=0, seed=1000 + idx)
    t0 = time.monotonic()
    try:
        if stream:
            wall, ttft, chunks = post_stream(args.url.rstrip('/') + '/v1/chat/completions', body)
        else:
            data = post(args.url.rstrip('/') + '/v1/chat/completions', body)
            wall = time.monotonic() - t0
            ttft = None
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'HTTP {e.code}: {http_error_body(e)}') from None
    rec = dict(idx=idx, wall_s=round(wall, 2), ttft_s=(round(ttft, 2) if ttft is not None else None),
               stream=stream)
    usage = (data or {}).get('usage') or {} if not stream else {}
    if usage:
        rec['completion_tokens'] = usage.get('completion_tokens')
        rec['prompt_tokens'] = usage.get('prompt_tokens')
    # 引擎日志对齐：按 prompt_tokens 精确匹配本请求的计速行
    # （并发时多个请求的计速行交错出现，取最后一行会拿错）
    want_prompt = rec.get('prompt_tokens')
    deadline = time.monotonic() + 8
    lines = []
    matched = None
    while time.monotonic() < deadline:
        lines = new_log_lines(args.engine_log, offset)
        ms = PATTERN.findall('\n'.join(lines)) if lines else []
        for m in ms:
            if want_prompt and int(float(m[0])) != int(want_prompt):
                continue
            matched = m
            break
        if matched:
            break
        time.sleep(0.1)
    rec['log_lines'] = lines
    if matched:
        for k, v in zip(FIELDS, matched):
            if v != '':
                rec[k] = float(v)
    elif lines:
        # 退而求其次：取 prompt_tokens 最接近的一行
        ms = PATTERN.findall('\n'.join(lines))
        if ms and want_prompt:
            best = min(ms, key=lambda m: abs(int(float(m[0])) - int(want_prompt)))
            for k, v in zip(FIELDS, best):
                if v != '':
                    rec[k] = float(v)
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--url', default='http://127.0.0.1:8080')
    p.add_argument('--model', default='qwen4-35b-a3b-ud-q4-k-m')
    p.add_argument('--engine-log', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--label', required=True)
    p.add_argument('--clients', type=int, default=2, help='并发路数')
    p.add_argument('--rounds', type=int, default=3, help='fresh 负载的重复轮数')
    p.add_argument('--max-tokens', type=int, default=128)
    p.add_argument('--stream', action='store_true', help='用 stream 测 TTFT（默认非 stream）')
    p.add_argument('--cache-rounds', type=int, default=0,
                   help='>0 时额外跑缓存负载：同样的 messages 发 2 轮（第 2 轮应全命中）')
    p.add_argument('--warmup', action='store_true', help='先发一条短请求预热')
    args = p.parse_args()

    results = dict(label=args.label, url=args.url, engine_log=args.engine_log,
                   when=time.strftime('%Y-%m-%d %H:%M:%S'),
                   clients=args.clients, max_tokens=args.max_tokens)

    if args.warmup:
        w = run_one(args, 99, '[warmup] hello', 16, args.stream)
        results['warmup'] = w

    # fresh 负载：每轮 N 路同时发，prompt 互不相同且每轮唯一（强制全量 prefill）
    fresh_rounds = []
    for rnd in range(1, args.rounds + 1):
        msgs_all = [f'[conc {args.label} r{rnd} c{c}] ' + PROMPTS[c % len(PROMPTS)]
                    for c in range(args.clients)]
        offset0 = log_size(args.engine_log)
        recs = [None] * args.clients
        ths = []

        def worker(c):
            recs[c] = run_one(args, c, msgs_all[c], args.max_tokens, args.stream)

        for c in range(args.clients):
            th = threading.Thread(target=worker, args=(c,))
            ths.append(th)
            th.start()
        for th in ths:
            th.join()
        # --batch 模式：准入窗口每请求只生成 1 个 token，真实解码在批处理窗口里；
        # 等本轮的 batch 统计行落盘，用它的 rows/s 作为聚合解码速度
        deadline = time.monotonic() + 10
        stat = None
        while time.monotonic() < deadline and stat is None:
            txt = read_new(args.engine_log, offset0)
            ms = BATCH_STAT.findall(txt)
            if ms:
                stat = ms[-1]
            else:
                time.sleep(0.2)
        gen = sum(r.get('generated', 0) for r in recs)
        wall = max(r['wall_s'] for r in recs)
        rows_per_s = float(stat[3]) if stat else None
        win_ms = float(stat[2]) if stat else None
        avg_rows = float(stat[1]) if stat else None
        fresh_rounds.append(dict(round=rnd,
                             per=[{k: r.get(k) for k in
                                   ('wall_s', 'ttft_s', 'generated', 'decode_tps', 'reused', 'fresh',
                                    'prompt_tokens', 'decode_ms', 'accepted', 'offered')} for r in recs],
                             gen_total=gen, wall_s=round(wall, 2),
                             agg_tps=round(gen / wall, 1) if wall else None,
                             batch_rows_per_s=rows_per_s, batch_win_ms=win_ms,
                             batch_avg_rows=avg_rows))
        agg = rows_per_s if rows_per_s else (gen / wall if wall else 0)
        print(f"  [{args.label}] fresh r{rnd}: {args.clients} 路, gen 合计 {gen:.0f}, "
              f"wall {wall:.1f}s, 聚合 {agg:.1f} tok/s"
              + (f" (batch {rows_per_s:.1f} rows/s, {win_ms:.1f} ms/win, {avg_rows:.1f} rows)" if stat else ""),
              flush=True)
    results['fresh'] = fresh_rounds

    # 缓存负载：同一组 messages（含完整历史语义上不变）连发 2 轮，第 2 轮应命中
    if args.cache_rounds > 0:
        cache_rounds = []
        msgs_all = [f'[conc-cache {args.label}] ' + PROMPTS[c % len(PROMPTS)]
                    for c in range(args.clients)]
        for rnd in range(1, args.cache_rounds + 1):
            offset0 = log_size(args.engine_log)
            recs = [None] * args.clients
            ths = []

            def worker2(c):
                recs[c] = run_one(args, c, msgs_all[c], args.max_tokens, args.stream)

            for c in range(args.clients):
                th = threading.Thread(target=worker2, args=(c,))
                ths.append(th)
                th.start()
            for th in ths:
                th.join()
            deadline = time.monotonic() + 10
            stat = None
            while time.monotonic() < deadline and stat is None:
                txt = read_new(args.engine_log, offset0)
                ms = BATCH_STAT.findall(txt)
                if ms:
                    stat = ms[-1]
                else:
                    time.sleep(0.2)
            reused = sum(r.get('reused', 0) for r in recs)
            fresh = sum(r.get('fresh', 0) for r in recs)
            prompt = sum(r.get('prompt_tokens', 0) for r in recs)
            gen = sum(r.get('generated', 0) for r in recs)
            wall = max(r['wall_s'] for r in recs)
            rows_per_s = float(stat[3]) if stat else None
            cache_rounds.append(dict(round=rnd, reused_total=reused, fresh_total=fresh,
                                     prompt_total=prompt, gen_total=gen,
                                     wall_s=round(wall, 2),
                                     agg_tps=rows_per_s,
                                     reused_ratio=round(reused / prompt, 3) if prompt else None,
                                     per=[{k: r.get(k) for k in
                                           ('wall_s', 'generated', 'decode_tps', 'reused', 'fresh')}
                                          for r in recs]))
            print(f"  [{args.label}] cache r{rnd}: reused {reused:.0f}/{prompt:.0f} "
                  f"({100 * reused / max(1, prompt):.0f}%), gen 合计 {gen:.0f}, wall {wall:.1f}s"
                  + (f", batch {rows_per_s:.1f} rows/s" if rows_per_s else ""),
                  flush=True)
        results['cache'] = cache_rounds

    # 汇总：聚合速度优先用 batch rows/s（--batch 模式的真实解码速度），否则用 gen/wall
    agg_all = [r.get('batch_rows_per_s') or r['agg_tps'] for r in fresh_rounds
               if r.get('batch_rows_per_s') or r['agg_tps']]
    ttfts = [r['ttft_s'] for r in (fresh_rounds[-1]['per'] if fresh_rounds else []) if r.get('ttft_s')]
    summary = dict(
        fresh_agg_tps_median=round(statistics.median(agg_all), 1) if agg_all else None,
        fresh_agg_tps_min=round(min(agg_all), 1) if agg_all else None,
        ttft_median=round(statistics.median(ttfts), 2) if ttfts else None,
    )
    if args.cache_rounds > 0 and results.get('cache'):
        last = results['cache'][-1]
        summary['cache_last_reused_ratio'] = last['reused_ratio']
        summary['cache_last_agg_tps'] = last.get('batch_rows_per_s') or last['agg_tps']
    results['summary'] = summary
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print(f"\n[{args.label}] 汇总: {json.dumps(summary, ensure_ascii=False)}")
    print(f"结果已写入 {args.output}")


if __name__ == '__main__':
    main()
