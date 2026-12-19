#!/usr/bin/env python3
"""
Generate the NanoTPU regression suite.

Every test directory contains writes.hex / checks.hex / meta.json.  The expected
values come from the golden ISA model (sw/nanotpu/model.py), which for compiler
tests is itself cross-checked against an independent numpy reference.

    python3 sw/gen_tests.py --n 8 --out sim/tests/N8
"""
import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nanotpu import isa                                       # noqa: E402
from nanotpu.config import TPUConfig                          # noqa: E402
from nanotpu.host import HostImage                            # noqa: E402
from nanotpu.compiler import (DenseLayer, compile_mlp, model_from_image,   # noqa: E402
                              reference_mlp, unpack_act, quantize_multiplier, ceil_div)


def rand_i8(rng, shape, lo=-128, hi=128):
    return rng.integers(lo, hi, shape).astype(np.int8)


def finish_compiled(c, X, layers, cfg, path, name, check_all_layers=True, extra=None):
    """Run golden model, cross-check against numpy reference, emit checks."""
    m = model_from_image(c.image)
    m.run()
    ref = reference_mlp(X, layers)
    n, M = cfg.N, X.shape[0]
    survivors = [i for i in range(len(ref)) if i >= len(ref) - 2]   # ping-pong buffers
    for i, r in enumerate(ref):
        if i not in survivors:
            continue
        base = c.act_bases[i + 1]
        KT = ceil_div(r.shape[1], n)
        got = unpack_act(m.ub[base:base + KT * M], M, r.shape[1], n)
        assert np.array_equal(got, r), f"{name}: golden model != numpy reference at layer {i}"
    img = c.image
    layers_to_check = survivors if check_all_layers else [len(ref) - 1]
    for i in layers_to_check:
        base = c.act_bases[i + 1]
        KT = ceil_div(ref[i].shape[1], n)
        img.check_ub(base, m.ub[base:base + KT * M])
    # final accumulators of the last layer
    L = len(layers) - 1
    NT = ceil_div(layers[L].W.shape[1], n)
    img.check_acc(c.acc_bases[L], m.acc[c.acc_bases[L]:c.acc_bases[L] + NT * M])
    meta = dict(name=name, kind="compiled", program=c.asm, macs_useful=int(sum(
        X.shape[0] * L_.W.shape[0] * L_.W.shape[1] for L_ in layers)),
        macs_array=int(m.stats["macs"]), rows=int(m.stats["rows"]), n_instr=len(c.program))
    if extra:
        meta.update(extra)
    img.save(os.path.join(path, name), **meta)
    return m


def finish_raw(img, prog, cfg, path, name, full=True, extra=None):
    """Hand-written / random program: expected = full memory image from the model."""
    img.program(prog)
    m = model_from_image(img)
    m.run()
    if full:
        img.check_ub(0, m.ub)
        img.check_acc(0, m.acc)
    meta = dict(name=name, kind="raw", program=[isa.disasm(p) for p in prog],
                rows=int(m.stats["rows"]), macs_array=int(m.stats["macs"]), n_instr=len(prog))
    if extra:
        meta.update(extra)
    img.save(os.path.join(path, name), **meta)
    return m


def random_layer(rng, K, No, relu, bias=True, target=40):
    W = rand_i8(rng, (K, No))
    b = rng.integers(-20000, 20000, No).astype(np.int64) if bias else None
    # pick a requant scale that maps typical |acc| ~ sqrt(K)*128*75 into int8 range
    est = np.sqrt(K) * 75 * 75
    mult, shift = quantize_multiplier(target / est)
    return DenseLayer(W, b, mult, shift, relu)


def gen_all(cfg: TPUConfig, out, seeds=8):
    n = cfg.N
    rng = np.random.default_rng(1234 + n)
    os.makedirs(out, exist_ok=True)
    names = []

    # 1. one tile, no bias, identity-ish requant
    X = rand_i8(rng, (n, n))
    L = [DenseLayer(rand_i8(rng, (n, n)), None, 1, 8, False)]
    finish_compiled(compile_mlp(cfg, X, L), X, L, cfg, out, "t01_single_tile")
    names.append("t01_single_tile")

    # 2. tiled GEMM with K and N not multiples of the array size, bias + ReLU
    M, K, No = 2 * n, 5 * n - 3, 3 * n - 1
    X = rand_i8(rng, (M, K))
    L = [random_layer(rng, K, No, relu=True)]
    finish_compiled(compile_mlp(cfg, X, L), X, L, cfg, out, "t02_tiled_gemm_bias_relu")
    names.append("t02_tiled_gemm_bias_relu")

    # 3. same GEMM without overlap (SYNC after every tile) -> performance baseline
    finish_compiled(compile_mlp(cfg, X, L, overlap=False), X, L, cfg, out, "t03_tiled_gemm_nooverlap")
    names.append("t03_tiled_gemm_nooverlap")

    # 4. three-layer MLP chained entirely on-chip
    M = 3 * n
    dims = [6 * n + 2, 4 * n, 2 * n + 3, n + 2]
    X = rand_i8(rng, (M, dims[0]))
    L = [random_layer(rng, dims[i], dims[i + 1], relu=(i < 2)) for i in range(3)]
    finish_compiled(compile_mlp(cfg, X, L), X, L, cfg, out, "t04_mlp_3layer")
    names.append("t04_mlp_3layer")

    # 5. accumulator RAW hazard: 1-row MATMULs hammering the same ACC row
    img = HostImage(cfg)
    img.ub(0, rand_i8(rng, (8, n)))
    img.wb(0, rand_i8(rng, (2 * n, n)))
    img.acc(0, rng.integers(-1000, 1000, (4, n)))
    prog = [isa.LOADW(0), isa.MATMUL(0, 0, 1, accumulate=True, switch=True)]
    for r in range(1, 8):
        prog.append(isa.MATMUL(r, 0, 1, accumulate=True))          # same acc row
    prog += [isa.LOADW(n), isa.MATMUL(0, 1, 1, switch=True)]       # weight switch, 1 row
    prog += [isa.MATMUL(1, 1, 1, accumulate=True), isa.MATMUL(2, 1, 2, accumulate=True)]
    prog += [isa.MATMUL(0, 2, 3, accumulate=True), isa.MATMUL(1, 2, 3, accumulate=True)]
    prog += [isa.SETQ(40000), isa.ACT(0, 100, 4, shift=20), isa.HALT()]
    finish_raw(img, prog, cfg, out, "t05_acc_raw_hazard")
    names.append("t05_acc_raw_hazard")

    # 6. weight reuse (MATMUL without SW) + ACT result immediately consumed by MATMUL
    img = HostImage(cfg)
    img.ub(0, rand_i8(rng, (32, n)))
    img.wb(0, rand_i8(rng, (2 * n, n)))
    prog = [isa.LOADW(0), isa.MATMUL(0, 0, 8, switch=True), isa.MATMUL(8, 8, 8),
            isa.LOADW(n),                                          # loads while W0 active
            isa.MATMUL(16, 16, 8),                                 # still W0
            isa.SETQ(1), isa.ACT(0, 200, 24, shift=10, relu=True), # UB write ...
            isa.MATMUL(200, 40, 24, switch=True),                  # ... read back (RAW on UB)
            isa.ACT(40, 300, 24, shift=12), isa.HALT()]
    finish_raw(img, prog, cfg, out, "t06_weight_reuse_ub_raw")
    names.append("t06_weight_reuse_ub_raw")

    # 7. saturation / rounding corner cases
    img = HostImage(cfg)
    img.ub(0, np.full((4, n), -128, np.int8))
    img.ub(4, np.full((4, n), 127, np.int8))
    img.wb(0, np.full((n, n), -128, np.int8))
    img.acc(64, np.array([[2**31 - 1, -2**31, 1, -1, 3, -3, 5, -5][i % 8] for i in range(n)] * 4).reshape(4, n))
    prog = [isa.LOADW(0), isa.MATMUL(0, 0, 8, switch=True),
            isa.MATMUL(0, 16, 8, accumulate=True), isa.MATMUL(0, 16, 8, accumulate=True),
            isa.SETQ(65535), isa.ACT(0, 50, 8, shift=31), isa.ACT(0, 60, 8, shift=0),
            isa.ACT(64, 70, 4, shift=1), isa.ACT(64, 80, 4, shift=1, relu=True),
            isa.SETQ(0), isa.ACT(64, 90, 4, shift=5), isa.SETQ(1), isa.ACT(64, 94, 4, shift=0),
            isa.MATMUL(0, 64, 4, accumulate=True), isa.HALT()]
    finish_raw(img, prog, cfg, out, "t07_saturation_rounding")
    names.append("t07_saturation_rounding")

    # 8. constrained-random programs (full memory compare)
    for s in range(seeds):
        r = np.random.default_rng(1000 * n + s)
        img = HostImage(cfg)
        img.ub(0, rand_i8(r, (cfg.ub_depth, n)))
        img.wb(0, rand_i8(r, (cfg.wb_depth, n)))
        img.acc(0, r.integers(-2**31, 2**31, (cfg.acc_depth, n)))
        prog, shadow = [], False
        for _ in range(60):
            op = r.choice(["LW", "MM", "MM", "MM", "ACT", "Q", "SYNC", "NOP"],
                          p=[.22, .18, .18, .14, .14, .06, .04, .04])
            if op == "LW":
                prog.append(isa.LOADW(int(r.integers(0, cfg.wb_depth - n))))
                shadow = True
            elif op == "MM":
                rows = int(r.choice([1, 1, 2, 3, n, 2 * n, int(r.integers(1, 40))]))
                sw = bool(shadow and r.random() < .7)
                prog.append(isa.MATMUL(int(r.integers(0, cfg.ub_depth - rows)),
                                       int(r.integers(0, cfg.acc_depth - rows)), rows,
                                       accumulate=bool(r.random() < .6), switch=sw))
                if sw:
                    shadow = False
            elif op == "ACT":
                rows = int(r.integers(1, 24))
                prog.append(isa.ACT(int(r.integers(0, cfg.acc_depth - rows)),
                                    int(r.integers(0, cfg.ub_depth - rows)), rows,
                                    shift=int(r.integers(0, 32)), relu=bool(r.random() < .5)))
            elif op == "Q":
                prog.append(isa.SETQ(int(r.integers(0, 65536))))
            elif op == "SYNC":
                prog.append(isa.SYNC())
            else:
                prog.append(isa.NOP())
        prog.append(isa.HALT())
        nm = f"t08_random_{s:02d}"
        finish_raw(img, prog, cfg, out, nm)
        names.append(nm)

    # 9. illegal instruction must raise STATUS.error (checked by meta flag)
    img = HostImage(cfg)
    img.program([isa.NOP(), isa.encode(0x9), isa.HALT()])
    img.save(os.path.join(out, "t09_illegal_opcode"), name="t09_illegal_opcode", kind="error",
             expect_error=True, program=["NOP", "<illegal 0x9>", "HALT"])
    names.append("t09_illegal_opcode")
    return names


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seeds", type=int, default=8)
    a = ap.parse_args()
    cfg = TPUConfig(N=a.n)
    out = a.out or os.path.join(os.path.dirname(__file__), "..", "sim", "tests", f"N{a.n}")
    names = gen_all(cfg, out, a.seeds)
    print(f"generated {len(names)} tests for N={a.n} in {out}")
