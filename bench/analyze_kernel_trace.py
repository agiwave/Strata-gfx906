#!/usr/bin/env python3
"""Aggregate a rocprofv3 kernel trace CSV into a kernel-family time distribution.

The trace is the output of:
    rocprofv3 --kernel-trace -f csv -o /tmp/prof -- <engine> ...
(one row per KERNEL_DISPATCH, timestamps in ns on CLOCK_MONOTONIC).

For a trace (optionally restricted to a monotonic time window), this prints:
  * GPU span, busy (union of kernel intervals), idle gap and gap share;
  * the top kernel families by total GPU time with call count, ms/call, share;
  * with --native: a side-by-side table (native ms, ACE ms, ms/call ratio,
    delta) for matching families, plus unmatched families on both sides.

Kernel names are folded into canonical families so ACE and native kernels that
implement the same operator line up in the comparison table.

Example:
  bench/analyze_kernel_trace.py --trace /tmp/prof_ace_kernel_trace.csv
  bench/analyze_kernel_trace.py --trace /tmp/prof_ace_kernel_trace.csv \
      --native /tmp/prof_nat_kernel_trace.csv --top 30
"""
import argparse
import csv
import os
import re
import statistics
import sys
from collections import defaultdict


# ACE / native name -> canonical operator family.  Each entry is a regex that
# is matched against the raw (demangled) kernel name; first match wins.
_ALIASES = [
    # prefill 专家 GEMM / 辅助算子
    (r'\bace_i8b_t\d+_gu\d+\b', 'prefill_i8b'),
    (r'\bi8b_kernel<', 'prefill_i8b'),
    (r'\bace_i8_t\d+_gu\d+_tm\d+_nr\d+\b', 'prefill_i8'),
    (r'\bi8_kernel<', 'prefill_i8'),
    (r'\bace_block_topk\b', 'block_topk'),
    (r'\bblock_topk_kernel\b', 'block_topk'),
    (r'\bace_conv_residual_batch\b', 'conv_residual_batch'),
    (r'\bconv_residual_batch_kernel\b', 'conv_residual_batch'),
    (r'\bace_copy_i32\b', 'copy_i32'),
    (r'\bcopy_i32_kernel\b', 'copy_i32'),
    (r'\bace_dequant_q8_0_packed_h16\b', 'dequant_q8_0_packed'),
    (r'\bdequant_q8_0_packed_kernel\b', 'dequant_q8_0_packed'),
    (r'\bace_gdn_out_norm_loop\b', 'gdn_out_norm_loop'),
    (r'\bgdn_out_norm_loop_kernel\b', 'gdn_out_norm_loop'),
    (r'\bace_gdn_rec_quad_pp\b', 'gdn_rec_quad_pp'),
    (r'\bgdn_rec_quad_pp_kernel\b', 'gdn_rec_quad_pp'),
    (r'\bace_gr_mix_r\b', 'gr_mix_r'),
    (r'\bgr_mix_r_kernel\b', 'gr_mix_r'),
    (r'\bace_gr_norm_rs_f16\b', 'gr_norm_rs'),
    (r'\bgr_norm_rs_kernel\b', 'gr_norm_rs'),
    (r'\bace_gr_silu4\b', 'gr_silu4'),
    (r'\bgr_silu4_kernel\b', 'gr_silu4'),
    (r'\bace_gr_write_norm_rs\b', 'gr_write_norm_rs'),
    (r'\bgr_write_norm_rs_kernel\b', 'gr_write_norm_rs'),
    (r'\bace_gr_write\b', 'gr_write'),
    (r'\bgr_write_kernel\b', 'gr_write'),
    (r'\bace_i8_put_record\b', 'i8_put_record'),
    (r'\bi8_put_record_kernel\b', 'i8_put_record'),
    (r'\bace_i8_quantize\b', 'i8_quantize'),
    (r'\bi8_quantize_kernel\b', 'i8_quantize'),
    (r'\bace_i8_tiles\b', 'i8_tiles'),
    (r'\bi8_tiles_kernel\b', 'i8_tiles'),
    (r'\bace_moe_combine4\b', 'moe_combine4'),
    (r'\bmoe_combine4_kernel\b', 'moe_combine4'),
    (r'\bace_moe_gate_attn\b', 'gate_attn'),
    (r'\bgate_attn_kernel\b', 'gate_attn'),
    (r'\bace_moe_swiglu_pair4\b', 'swiglu_pair4'),
    (r'\bswiglu_pair4_kernel\b', 'swiglu_pair4'),
    (r'\bace_ple_rms_rep\b', 'rms_rep'),
    (r'\brms_rep_kernel\b', 'rms_rep'),
    (r'\bace_prefill_gdn_conv_l2\b', 'gdn_conv_l2'),
    (r'\bgdn_conv_l2_kernel\b', 'gdn_conv_l2'),
    (r'\bace_prefill_kv_append\b', 'prefill_kv_append'),
    (r'\bkv_append_kernel\b', 'prefill_kv_append'),
    (r'\bace_rdna2_bf16_to_f32\b', 'rdna2_bf16_to_f32'),
    (r'\brdna2_bf16_to_f32_kernel\b', 'rdna2_bf16_to_f32'),
    (r'\bace_rdna2_f16_to_f32\b', 'rdna2_f16_to_f32'),
    (r'\brdna2_f16_to_f32_kernel\b', 'rdna2_f16_to_f32'),
    (r'\bace_rms_rope_rows\b', 'rms_rope_rows'),
    (r'\brms_rope_rows_kernel\b', 'rms_rope_rows'),
    (r'\bace_route_top8\b', 'route_top8'),
    (r'\broute_kernel\b', 'route_top8'),
    # DFlash2 / MTP 草稿与 QSA/GDN/基础算子名称对齐
    (r'\bace_attn_part\b', 'attn_part'),
    (r'\battn_part_kernel\b', 'attn_part'),
    (r'\bace_attn_merge\b', 'attn_merge'),
    (r'\bace_qsa_attn_merge\b', 'attn_merge'),
    (r'\battn_merge_kernel\b', 'attn_merge'),
    (r'\bace_append_layers\b', 'append_layers'),
    (r'\bappend_layers\b', 'append_layers'),
    (r'\bace_block_topk_wide\b', 'block_topk_wide'),
    (r'\bblock_topk_wide_kernel\b', 'block_topk_wide'),
    (r'\bace_broadcast_streams\b', 'broadcast_streams'),
    (r'\bbroadcast_streams_kernel\b', 'broadcast_streams'),
    (r'\bace_conv_quant\b', 'conv_quant'),
    (r'\bconv_quant_kernel\b', 'conv_quant'),
    (r'\bace_conv_rms_quant\b', 'conv_rms_quant'),
    (r'\bconv_rms_quant_kernel\b', 'conv_rms_quant'),
    (r'\bace_copy_indexed\b', 'copy_indexed'),
    (r'\bcopy_indexed_kernel\b', 'copy_indexed'),
    (r'\bace_copy_rows_strided\b', 'copy_rows_strided'),
    (r'\bcopy_rows_strided_kernel\b', 'copy_rows_strided'),
    (r'\bace_df2_gemm_rows_r\d+\b', 'df2_gemm_rows'),
    (r'\bgemm_rows_kernel\b', 'df2_gemm_rows'),
    (r'\bace_df2_quant_rows\b', 'df2_quant_rows'),
    (r'\bquant_rows_kernel\b', 'df2_quant_rows'),
    (r'\bace_df2_rms_quant\b', 'df2_rms_quant'),
    (r'\brms_quant_kernel\b', 'df2_rms_quant'),
    (r'\bace_df2_select_pair_q4\b', 'df2_select_pair'),
    (r'\bselect_pair_kernel\b', 'df2_select_pair'),
    (r'\bace_df2_swiglu_quant\b', 'df2_swiglu_quant'),
    (r'\bswiglu_quant_kernel\b', 'df2_swiglu_quant'),
    (r'\bace_df2_topk_merge\b', 'df2_topk_merge'),
    (r'\btopk_merge_kernel\b', 'df2_topk_merge'),
    (r'\bace_df2_topk_part\b', 'df2_topk_part'),
    (r'\btopk_part_kernel\b', 'df2_topk_part'),
    (r'\bace_kv_ring\b', 'kv_ring'),
    (r'\bkv_ring_kernel\b', 'kv_ring'),
    (r'\bace_mmvq_wave_\w+\b', 'mmvq_wave'),
    (r'\bnative_mmvq_wave_kernel\b', 'mmvq_wave'),
    (r'\bace_norm_rope_qk\b', 'norm_rope_qk'),
    (r'\bnorm_rope_qk_kernel\b', 'norm_rope_qk'),
    (r'\bace_rope_table_inv\b', 'rope_table_inv'),
    (r'\brope_table_inv_kernel\b', 'rope_table_inv'),
    (r'\bace_select_walk\b', 'select_walk'),
    (r'\bselect_walk_kernel\b', 'select_walk'),
    (r'\bace_tap_rows\b', 'tap_rows'),
    (r'\btap_rows_kernel\b', 'tap_rows'),
    (r'\bace_gate\b', 'gdn_gate'),
    (r'\bgate\b', 'gdn_gate'),
    (r'\bace_q8p_smem_nc(\d+)_l(\d+)\b', r'q8p_wave_smem_nc\1_l\2'),
    (r'\bace_q8p_wave_nc(\d+)_l(\d+)\b', r'q8p_wave_nc\1_l\2'),
    (r'packed_wave_smem_kernel<(\d+),\s*\d+,\s*(\d+)', r'q8p_wave_smem_nc\1_l\2'),
    (r'packed_wave_kernel<(\d+),\s*\d+,\s*(\d+)', r'q8p_wave_nc\1_l\2'),
    (r'\bace_gr_norm_split_fast\b', 'gr_norm_split_fast'),
    (r'\bgr_norm_split_fast_kernel\b', 'gr_norm_split_fast'),
    (r'\bace_gr_norm_fast\b', 'gr_norm_fast'),
    (r'\bgr_norm_fast_kernel\b', 'gr_norm_fast'),
    (r'\bace_gr_up_fast\b', 'gr_up_fast'),
    (r'\bgr_up_fast_kernel\b', 'gr_up_fast'),
    (r'\bace_gr_down_split\b', 'gr_down_split'),
    (r'\bgr_down_split_kernel\b', 'gr_down_split'),
    (r'\bace_gr_down_finish\b', 'gr_down_finish'),
    (r'\bgr_down_finish_kernel\b', 'gr_down_finish'),
    (r'\bace_gr_down_multi\b', 'gr_down_multi'),
    (r'\bgr_down_multi_kernel\b', 'gr_down_multi'),
    (r'\bace_gr_down_staged\b', 'gr_down_staged'),
    (r'\bgr_down_staged_kernel\b', 'gr_down_staged'),
    (r'\bace_gr_down_single\b', 'gr_down_single'),
    (r'\bgr_down_kernel<', 'gr_down_single'),
    (r'\bace_gr_up_single\b', 'gr_up_single'),
    (r'\bgr_up_kernel<', 'gr_up_single'),
    (r'\bace_native_gu_q4k\b', 'moe_gu_q4k'),
    (r'native_gu_kernel<(?:12)\b', 'moe_gu_q4k'),
    (r'\bace_native_gu_q5k\b', 'moe_gu_q5k'),
    (r'native_gu_kernel<(?:13)\b', 'moe_gu_q5k'),
    (r'\bace_native_gu_iq4xs\b', 'moe_gu_iq4xs'),
    (r'native_gu_kernel<(?:23)\b', 'moe_gu_iq4xs'),
    (r'native_gu_lds_kernel<(?:23)\b', 'moe_gu_iq4xs'),
    (r'\bace_native_down_lds_q4k\b', 'moe_down_lds_q4k'),
    (r'native_down_lds_kernel<(?:12)\b', 'moe_down_lds_q4k'),
    (r'\bace_native_down_lds_q5k\b', 'moe_down_lds_q5k'),
    (r'native_down_lds_kernel<(?:13)\b', 'moe_down_lds_q5k'),
    (r'\bace_native_down_lds_q6k\b', 'moe_down_lds_q6k'),
    (r'native_down_lds_kernel<(?:14)\b', 'moe_down_lds_q6k'),
    (r'\bace_native_down_multi_kq\b', 'moe_down_multi'),
    (r'native_down_multi_kernel<(?!149)', 'moe_down_multi'),
    (r'\bace_native_down_kq\b', 'moe_down_row'),
    (r'native_down_kernel<', 'moe_down_row'),
    (r'\bace_gdn_step_norm_groups\b', 'gdn_step_norm'),
    (r'\bgdn_step_norm_multi_kernel\b', 'gdn_step_norm'),
    (r'\bace_gdn_ab\b', 'gdn_ab'),
    (r'\bgdn_ab_multi_kernel\b', 'gdn_ab'),
    (r'\bace_gdn_conv_l2\b', 'gdn_conv_l2'),
    (r'\bgdn_conv_l2_(?:multi|groups)_kernel\b', 'gdn_conv_l2'),
    (r'\bace_gdn_step_commit_layers_hi\b', 'gdn_step_commit_layers_hi'),
    (r'\bgdn_step_commit_layers_hi_kernel\b', 'gdn_step_commit_layers_hi'),
    (r'\bace_gdn_conv_commit_layers\b', 'gdn_conv_commit_layers'),
    (r'\bgdn_conv_commit_layers_kernel\b', 'gdn_conv_commit_layers'),
    (r'\bace_bf16_mmvf_multi256_nt(\d+)\b', r'bf16_mmvf_multi_nt\1'),
    (r'\bbf16_f32_mmvf_multi_kernel<256,\s*(\d+)', r'bf16_mmvf_multi_nt\1'),
    (r'\bace_bf16_mmvf256\b', 'bf16_mmvf256'),
    (r'\bbf16_f32_mmvf_kernel<256>', 'bf16_mmvf256'),
    (r'\bace_quantize_q8_1_i32\b', 'quantize_q8_1'),
    (r'\bace_quantize_q8_1\b', 'quantize_q8_1'),
    (r'\bnative_quantize_q8_1_kernel\b', 'quantize_q8_1'),
    (r'\bquantize_q8_1_kernel\b', 'quantize_q8_1'),
    (r'\bace_route_topk_w64\b', 'route_topk_w64'),
    (r'\broute_topk_logits_w64\b', 'route_topk_w64'),
    (r'\bace_resident_plan\b', 'resident_plan'),
    (r'\bresident_plan_kernel\b', 'resident_plan'),
    (r'\bace_qsa_attn_chunk_q8\b', 'qsa_attn_chunk'),
    (r'\battn_chunk_kernel\b', 'qsa_attn_chunk'),
    (r'\bace_block_scores_multi\b', 'block_scores_multi'),
    (r'\bblock_scores_multi_kernel\b', 'block_scores_multi'),
    (r'\bace_block_scores\b', 'block_scores'),
    (r'\bblock_scores_kernel\b', 'block_scores'),
    (r'\bace_append\b', 'qsa_append'),
    (r'\bappend<', 'qsa_append'),
    (r'\bace_kv_resolve\b', 'kv_resolve'),
    (r'\bresolve_kernel\b', 'kv_resolve'),
    (r'\bace_kv_append_q8\b', 'kv_append_q8'),
    (r'\bkv_append_q8_kernel\b', 'kv_append_q8'),
    (r'\bace_apply_rope\b', 'apply_rope'),
    (r'\bapply<', 'apply_rope'),
    (r'\bace_gr_rms_norm_w1024\b', 'gr_rms_norm_w1024'),
    (r'\bweighted_rms_norm<1024>', 'gr_rms_norm_w1024'),
    (r'\bace_qsa_norm256\b', 'qsa_norm256'),
    (r'\bnorm<256>', 'qsa_norm256'),
    (r'\bace_gr_down_silu\b', 'gr_down_silu'),
    (r'\bdown_silu\b', 'gr_down_silu'),
    (r'\bace_swiglu_entries\b', 'swiglu_entries'),
    (r'\bswiglu_entries_kernel\b', 'swiglu_entries'),
    (r'\bace_sigmoid_scale_rows_vec4\b', 'sigmoid_scale_rows'),
    (r'\bsigmoid_scale_rows_vec4_kernel\b', 'sigmoid_scale_rows'),
    (r'\bace_moe_combine_vec4\b', 'moe_combine_vec4'),
    (r'\bcombine_k_vec4<', 'moe_combine_vec4'),
    (r'\bace_native_swiglu_quantize_q8_1\b', 'swiglu_quantize_q8_1'),
    (r'\bnative_swiglu_quantize_q8_1_kernel\b', 'swiglu_quantize_q8_1'),
    (r'\bace_sampler_greedy\b', 'sampler_greedy'),
    (r'\bsampler_greedy_kernel\b', 'sampler_greedy'),
    (r'\bace_q8p_repack\b', 'q8p_repack'),
    (r'\bace_wait_flag_ge\b', 'wait_flag_ge'),
    (r'\bwait_flag_ge_kernel\b', 'wait_flag_ge'),
    (r'\bace_embed_rows\b', 'embed_rows'),
    (r'\bembed_rows_kernel\b', 'embed_rows'),
    (r'\bgate_kernel\b', 'ple_gate'),
    (r'\bace_broadcast\b', 'broadcast'),
    (r'\bbroadcast_kernel\b', 'broadcast'),
    (r'\bace_post\b', 'post'),
    (r'\bpost<', 'post'),
    (r'\bace_moe_hist_advance\b', 'moe_hist_advance'),
    (r'\bhistory_advance_kernel\b', 'moe_hist_advance'),
    (r'\bace_ple_conv_residual\b', 'ple_conv_residual'),
    (r'\bconv_residual_kernel\b', 'ple_conv_residual'),
    (r'\bace_ple_gate\b', 'ple_gate'),
    (r'\bace_kv_copy\b', 'kv_copy'),
    (r'\bcopy_kernel\b', 'kv_copy'),
    (r'\bace_copy_from_mapped\b', 'copy_from_mapped'),
    (r'\bcopy_from_mapped_kernel\b', 'copy_from_mapped'),
    (r'\bace_copy_i32_from_mapped\b', 'copy_i32_from_mapped'),
    (r'\bcopy_i32_from_mapped_kernel\b', 'copy_i32_from_mapped'),
    (r'\bace_logits_nonfinite\b', 'logits_nonfinite'),
    (r'\blogits_nonfinite_kernel\b', 'logits_nonfinite'),
]

_ALIAS_RE = [(re.compile(p), r) for p, r in _ALIASES]
_STRIP_TEMPLATE = re.compile(r'<[^<>]*>')
_STRIP_ARGS = re.compile(r'\(.*\)')
_NS = re.compile(r'strata::(?:kernels|prefill|core|dispatch)::(?:\(anonymous namespace\)::)?')


def canonical(name):
    """Fold a raw kernel name into a canonical operator family."""
    for rx, repl in _ALIAS_RE:
        m = rx.search(name)
        if m:
            return rx.sub(repl, m.group(0)) if '\\' in repl else repl
    if name.startswith('__amd_rocclr'):
        return name.split('(')[0]
    base = name.strip()
    if base.startswith('void '):
        base = base[5:]
    base = _NS.sub('', base)
    base = _STRIP_ARGS.sub('', base)
    while True:
        n = _STRIP_TEMPLATE.sub('', base)
        if n == base:
            break
        base = n
    return base.strip() or name


def load_trace(path, from_ns=None, to_ns=None):
    """Return (list of dispatches, last_kernel_id)."""
    rows = []
    with open(path, newline='') as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            if row.get('Kind') != 'KERNEL_DISPATCH':
                continue
            try:
                start = int(row['Start_Timestamp'])
                end = int(row['End_Timestamp'])
            except (KeyError, ValueError):
                continue
            if from_ns is not None and end < from_ns:
                continue
            if to_ns is not None and start > to_ns:
                continue
            rows.append((start, end, row.get('Kernel_Name') or '',
                         int(row.get('Grid_Size_X') or 0),
                         int(row.get('Workgroup_Size_X') or 0)))
    return rows


def union_ms(intervals):
    if not intervals:
        return 0.0
    intervals = sorted(intervals)
    total = 0
    cs, ce = intervals[0]
    for s, e in intervals[1:]:
        if s <= ce:
            if e > ce:
                ce = e
        else:
            total += ce - cs
            cs, ce = s, e
    total += ce - cs
    return total / 1e6


def summarize(path, from_ns=None, to_ns=None):
    rows = load_trace(path, from_ns, to_ns)
    fam = defaultdict(lambda: {'n': 0, 'ms': 0.0, 'durs': []})
    all_ms = 0.0
    for start, end, name, gx, bx in rows:
        ms = (end - start) / 1e6
        c = canonical(name)
        f = fam[c]
        f['n'] += 1
        f['ms'] += ms
        f['durs'].append(ms)
        all_ms += ms
    intervals = [(s, e) for s, e, _, _, _ in rows]
    span_ms = (max(e for _, e, _, _, _ in rows) - min(s for s, _, _, _, _ in rows)) / 1e6 if rows else 0.0
    busy_ms = union_ms(intervals)
    gaps = []
    if rows:
        iv = sorted(intervals)
        ce = iv[0][1]
        for s, e in iv[1:]:
            if s > ce:
                gaps.append((s - ce) / 1e6)
            if e > ce:
                ce = e
    res = {
        'path': path, 'dispatches': len(rows), 'sum_ms': all_ms,
        'span_ms': span_ms, 'busy_ms': busy_ms, 'idle_ms': max(0.0, span_ms - busy_ms),
        'gaps': gaps, 'families': fam,
    }
    return res


def print_single(res, top):
    print(f"== {os.path.basename(res['path'])} ==")
    print(f"   dispatches={res['dispatches']}  kernel sum={res['sum_ms']:.2f} ms  "
          f"GPU busy(union)={res['busy_ms']:.2f} ms  span={res['span_ms']:.2f} ms  "
          f"idle/gap={res['idle_ms']:.2f} ms ({100.0 * res['idle_ms'] / max(res['span_ms'], 1e-9):.1f}%)")
    if res['gaps']:
        gs = sorted(res['gaps'])
        print(f"   gaps={len(gs)}  median={statistics.median(gs):.3f} ms  "
              f"p95={gs[min(len(gs) - 1, int(0.95 * len(gs)))]:.3f} ms  max={gs[-1]:.3f} ms  "
              f"sum={sum(gs):.2f} ms")
    items = sorted(res['families'].items(), key=lambda kv: -kv[1]['ms'])
    total = max(res['sum_ms'], 1e-9)
    print(f"\n   {'family':38s} {'calls':>7s} {'total ms':>9s} {'ms/call':>9s} {'share':>7s} {'p50 us':>8s}")
    for name, f in items[:top]:
        med = statistics.median(f['durs']) * 1e3
        print(f"   {name[:38]:38s} {f['n']:7d} {f['ms']:9.2f} {f['ms'] / f['n']:9.4f} "
              f"{100.0 * f['ms'] / total:6.1f}% {med:8.2f}")
    rest = items[top:]
    if rest:
        print(f"   ... {len(rest)} more families: {sum(f['ms'] for _, f in rest):.2f} ms")
    return items


def print_compare(ace, nat, top):
    af = ace['families']
    nf = nat['families']
    all_names = sorted(set(af) | set(nf), key=lambda k: -(af.get(k, {}).get('ms', 0) + nf.get(k, {}).get('ms', 0)))
    print("\n== ACE vs native by kernel family (matched names) ==")
    print("   注意：若两侧总调用数/窗口数不同，先看 ms/call 比值；总耗时对比需在相同 workload 下。")
    print(f"   dispatches: ace={ace['dispatches']} native={nat['dispatches']}  "
          f"sum_ms: ace={ace['sum_ms']:.2f} native={nat['sum_ms']:.2f}")
    hdr = (f"   {'family':34s} {'nat n':>6s} {'nat ms':>8s} {'nat us/c':>9s} "
           f"{'ace n':>6s} {'ace ms':>8s} {'ace us/c':>9s} {'ratio':>6s} {'delta ms':>8s}")
    print(hdr)
    print('   ' + '-' * (len(hdr) - 3))
    rows = 0
    for name in all_names:
        if name not in af or name not in nf:
            continue
        a, n = af[name], nf[name]
        au = a['ms'] / a['n'] * 1e3
        nu = n['ms'] / n['n'] * 1e3
        ratio = au / nu if nu > 0 else 0.0
        delta = a['ms'] - n['ms']
        print(f"   {name[:34]:34s} {n['n']:6d} {n['ms']:8.2f} {nu:9.2f} "
              f"{a['n']:6d} {a['ms']:8.2f} {au:9.2f} {ratio:6.2f} {delta:+8.2f}")
        rows += 1
        if rows >= top:
            break
    print("\n   -- unmatched ACE families --")
    for name in sorted(k for k in af if k not in nf):
        f = af[name]
        if f['ms'] >= 0.5:
            print(f"   {name[:44]:44s} n={f['n']:6d} ms={f['ms']:8.2f}")
    print("\n   -- unmatched native families --")
    for name in sorted(k for k in nf if k not in af):
        f = nf[name]
        if f['ms'] >= 0.5:
            print(f"   {name[:44]:44s} n={f['n']:6d} ms={f['ms']:8.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trace', required=True, help='rocprofv3 *_kernel_trace.csv')
    ap.add_argument('--native', help='native rocprofv3 *_kernel_trace.csv for comparison')
    ap.add_argument('--from-ns', type=int, help='keep dispatches ending at/after this monotonic ns')
    ap.add_argument('--to-ns', type=int, help='keep dispatches starting at/before this monotonic ns')
    ap.add_argument('--from-mono', type=float, help='same as --from-ns, in monotonic seconds')
    ap.add_argument('--to-mono', type=float, help='same as --to-ns, in monotonic seconds')
    ap.add_argument('--native-from-ns', type=int, help='window for --native trace (defaults to --from-ns)')
    ap.add_argument('--native-to-ns', type=int, help='window for --native trace (defaults to --to-ns)')
    ap.add_argument('--native-from-mono', type=float, help='native window start in monotonic seconds')
    ap.add_argument('--native-to-mono', type=float, help='native window end in monotonic seconds')
    ap.add_argument('--top', type=int, default=25)
    args = ap.parse_args()
    from_ns = args.from_ns if args.from_ns is not None else (
        int(args.from_mono * 1e9) if args.from_mono is not None else None)
    to_ns = args.to_ns if args.to_ns is not None else (
        int(args.to_mono * 1e9) if args.to_mono is not None else None)
    n_from_ns = args.native_from_ns if args.native_from_ns is not None else (
        int(args.native_from_mono * 1e9) if args.native_from_mono is not None else from_ns)
    n_to_ns = args.native_to_ns if args.native_to_ns is not None else (
        int(args.native_to_mono * 1e9) if args.native_to_mono is not None else to_ns)

    ace = summarize(args.trace, from_ns, to_ns)
    print_single(ace, args.top)
    if args.native:
        nat = summarize(args.native, n_from_ns, n_to_ns)
        print()
        print_single(nat, args.top)
        print_compare(ace, nat, args.top)


if __name__ == '__main__':
    main()
