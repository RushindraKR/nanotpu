#!/usr/bin/env python3
"""
Performance characterisation on the RTL (cycle counts from the hardware's own
performance counters, every run also functionally checked).

  sweep 1 : utilisation vs. batch rows M  (GEMM  M x 4N x 4N), with and without
            weight double-buffering overlap
  sweep 2 : array-size scaling N = 4, 8, 16 for a fixed 64 x 64 x 64 GEMM
Outputs sim/results/perf_*.json
"""
import os
import sys
import json
import numpy as np
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from nanotpu.config import TPUConfig                       # noqa: E402
from nanotpu.compiler import DenseLayer, compile_mlp, quantize_multiplier  # noqa: E402
import gen_tests                                           # noqa: E402
from run_regression import compile_tb, run_test           # noqa: E402


def gemm_case(cfg, M, K, No, overlap, path, name, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.integers(-128, 128, (M, K)).astype(np.int8)
    W = rng.integers(-128, 128, (K, No)).astype(np.int8)
    mult, shift = quantize_multiplier(40 / (np.sqrt(K) * 75 * 75))
    L = [DenseLayer(W, None, mult, shift, True)]
    c = compile_mlp(cfg, X, L, overlap=overlap)
    gen_tests.finish_compiled(c, X, L, cfg, path, name)
    return M * K * No


def run_cases(cfg, cases):
    vvp = compile_tb(cfg)
    with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        res = list(ex.map(lambda c: run_test(vvp, c["dir"]), cases))
    for c, r in zip(cases, res):
        assert r["status"] == "PASS", (c, r)
        c.update(cycles=r["cycles"], active=r["active"], stalls=r["stalls"], instrs=r["instrs"])
        c["util"] = c["macs"] / (c["cycles"] * cfg.N ** 2)
        del c["dir"]
    return cases


def main():
    out = os.path.join(ROOT, "sim", "results")
    os.makedirs(out, exist_ok=True)
    base = os.path.join(ROOT, "sim", "perf")

    # ---------------- sweep 1
    cfg = TPUConfig(N=8)
    n = cfg.N
    cases = []
    for M in [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128]:
        for ov in (True, False):
            name = f"util_M{M}_{'ov' if ov else 'seq'}"
            macs = gemm_case(cfg, M, 4 * n, 4 * n, ov, base, name)
            cases.append(dict(M=M, K=4 * n, No=4 * n, overlap=ov, macs=macs, dir=os.path.join(base, name)))
    s1 = run_cases(cfg, cases)
    json.dump(s1, open(os.path.join(out, "perf_util_vs_M.json"), "w"), indent=1)
    for c in s1:
        print(f"M={c['M']:4d} overlap={c['overlap']!s:5} cycles={c['cycles']:6d} util={100 * c['util']:5.1f}%")

    # ---------------- sweep 2
    s2 = []
    for N in (4, 8, 16):
        cfgN = TPUConfig(N=N, UB_AW=11, ACC_AW=11, IMEM_AW=10)
        name = f"scale_N{N}"
        macs = gemm_case(cfgN, 64, 64, 64, True, base, name)
        r = run_cases(cfgN, [dict(N=N, M=64, K=64, No=64, macs=macs, dir=os.path.join(base, name))])[0]
        s2.append(r)
        print(f"N={N:2d} cycles={r['cycles']:6d} util={100 * r['util']:5.1f}% MAC/cycle={r['macs'] / r['cycles']:.1f}")
    json.dump(s2, open(os.path.join(out, "perf_scaling_N.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
