#!/usr/bin/env python3
"""Build a STRATA_ROCBLAS_TUNING table from rtune logs.
Each log line: BEST T=<t> N=<n> K=<k> ldy=<ldy> sol=<s> <ms> default=<ms> (<x>x)
Writes <outdir>/<arch>-rocblas-<version>.txt (loader's directory layout).
"""
import argparse, re, os, sys
PAT = re.compile(r'BEST T=(\d+) N=(\d+) K=(\d+) ldy=(\d+) sol=(-?\d+)')
ap = argparse.ArgumentParser()
ap.add_argument('logs', nargs='+')
ap.add_argument('--arch', default='gfx906')
ap.add_argument('--version', default='5.10.0.ffa945c6e')
ap.add_argument('--outdir', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tuning', 'rocblas'))
a = ap.parse_args()
rows = {}
for p in a.logs:
    tb = None
    for line in open(p):
        m = PAT.search(line)
        if not m: continue
        t, n, k, ldy, sol = map(int, m.groups())
        rows[(n, k, ldy, t)] = sol
os.makedirs(a.outdir, exist_ok=True)
out = os.path.join(a.outdir, f'{a.arch}-rocblas-{a.version}.txt')
with open(out, 'w') as f:
    f.write(f'STRATA_ROCBLAS_TUNING_V1 {a.arch} {a.version}\n')
    f.write('# f16o N K ldy t_bucket solution  (from rtune: Gemm::f16_inplace FP16-out GEMMs; best of the rocBLAS solutions)\n')
    for (n, k, ldy, t) in sorted(rows):
        f.write(f'f16o {n} {k} {ldy} {t} {rows[(n, k, ldy, t)]}\n')
print(out, len(rows), 'rows')
