"""
NanoTPU tiling compiler.

Lowers a stack of quantised dense layers  y = act(requant(x . W + b))  onto the
N x N systolic array:

  * activations  X (M x K)  live in the Unified Buffer as K/N column tiles,
                 tile kt occupies rows [base + kt*M, base + (kt+1)*M)
                 (this layout is produced by ACT and consumed by MATMUL, so
                 layers chain with no host involvement)
  * weights      W (K x Nout) are cut into N x N tiles in the Weight Buffer,
                 tile (nt, kt) at row (nt*KT + kt)*N
  * bias         is pre-loaded by the host into the accumulator region of the
                 layer, then every MATMUL accumulates on top of it
  * K-reduction  happens in the accumulators (MATMUL.ACC)
  * LOADW of the next tile overlaps the current MATMUL (double buffering);
    `overlap=False` inserts SYNC barriers to measure the benefit.
"""
from dataclasses import dataclass, field
from typing import List, Optional
import math
import numpy as np

from . import isa
from .config import TPUConfig
from .host import HostImage
from .model import TPUModel, requantize, wrap32


def ceil_div(a, b):
    return -(-a // b)


def quantize_multiplier(real_scale, mult_bits=15):
    """real_scale ~= mult / 2**shift with mult < 2**16, shift in 0..31."""
    if real_scale <= 0:
        return 0, 0
    shift = 0
    while real_scale * (1 << (shift + 1)) < (1 << mult_bits) and shift < 31:
        shift += 1
    mult = int(round(real_scale * (1 << shift)))
    while mult >= (1 << 16):
        shift -= 1
        mult = int(round(real_scale * (1 << shift)))
    return mult, shift


@dataclass
class DenseLayer:
    W: np.ndarray                      # int8  K x Nout
    bias: Optional[np.ndarray] = None  # int32 Nout
    mult: int = 1
    shift: int = 0
    relu: bool = False


# ------------------------------------------------------------------ layout helpers
def pack_act(X, n):
    """M x K int8 -> (KT*M) x N rows (zero padded)."""
    M, K = X.shape
    KT = ceil_div(K, n)
    Xp = np.zeros((M, KT * n), dtype=np.int8)
    Xp[:, :K] = X
    return np.concatenate([Xp[:, kt * n:(kt + 1) * n] for kt in range(KT)], axis=0)


def unpack_act(rows, M, K, n):
    KT = ceil_div(K, n)
    rows = np.asarray(rows).reshape(KT * M, n)
    return np.concatenate([rows[kt * M:(kt + 1) * M] for kt in range(KT)], axis=1)[:, :K]


def pack_weights(W, n):
    """K x Nout -> tiles ordered (nt, kt), each N rows."""
    K, No = W.shape
    KT, NT = ceil_div(K, n), ceil_div(No, n)
    Wp = np.zeros((KT * n, NT * n), dtype=np.int8)
    Wp[:K, :No] = W
    tiles = []
    for nt in range(NT):
        for kt in range(KT):
            tiles.append(Wp[kt * n:(kt + 1) * n, nt * n:(nt + 1) * n])
    return np.concatenate(tiles, axis=0)


# ------------------------------------------------------------------ reference
def reference_dense(X, layer: DenseLayer):
    """Pure-numpy quantised dense layer (independent of the ISA model)."""
    acc = X.astype(np.int64) @ layer.W.astype(np.int64)
    if layer.bias is not None:
        acc = acc + layer.bias.astype(np.int64)[None, :]
    acc = wrap32(acc)
    return requantize(acc, layer.mult, layer.shift, layer.relu)


def reference_mlp(X, layers):
    outs = []
    for L in layers:
        X = reference_dense(X, L)
        outs.append(X)
    return outs


# ------------------------------------------------------------------ compiler
@dataclass
class Compiled:
    program: List[int]
    image: HostImage
    act_bases: List[int]            # UB base of input (0) and each layer output
    act_shapes: List[tuple]
    acc_bases: List[int]
    asm: List[str] = field(default_factory=list)


def compile_mlp(cfg: TPUConfig, X, layers: List[DenseLayer], overlap=True) -> Compiled:
    n = cfg.N
    M = X.shape[0]
    shapes = [X.shape] + [(M, L.W.shape[1]) for L in layers]
    for i, L in enumerate(layers):
        assert L.W.shape[0] == shapes[i][1], f"layer {i}: K mismatch"

    # ---- UB: ping-pong between two regions
    sizes = [ceil_div(s[1], n) * M for s in shapes]
    reg0 = max(sizes[0::2])
    reg1 = max(sizes[1::2]) if len(sizes) > 1 else 0
    if reg0 + reg1 > cfg.ub_depth:
        raise ValueError(f"UB too small: need {reg0 + reg1} rows, have {cfg.ub_depth}")
    act_bases = [0 if i % 2 == 0 else reg0 for i in range(len(shapes))]

    # ---- ACC: one region per layer (biases are preloaded once)
    acc_bases, a = [], 0
    for i, L in enumerate(layers):
        acc_bases.append(a)
        a += ceil_div(L.W.shape[1], n) * M
    if a > cfg.acc_depth:
        raise ValueError(f"ACC too small: need {a} rows, have {cfg.acc_depth}")

    # ---- WB: all weight tiles, layer after layer
    wb_bases, w = [], 0
    for L in layers:
        wb_bases.append(w)
        w += ceil_div(L.W.shape[0], n) * ceil_div(L.W.shape[1], n) * n
    if w > cfg.wb_depth:
        raise ValueError(f"WB too small: need {w} rows, have {cfg.wb_depth}")

    img = HostImage(cfg)
    prog = []
    img.ub(act_bases[0], pack_act(X, n))
    for i, L in enumerate(layers):
        K, No = L.W.shape
        KT, NT = ceil_div(K, n), ceil_div(No, n)
        img.wb(wb_bases[i], pack_weights(L.W, n))
        has_bias = L.bias is not None
        if has_bias:
            bp = np.zeros(NT * n, dtype=np.int64)
            bp[:No] = L.bias
            rows = np.concatenate([np.tile(bp[nt * n:(nt + 1) * n], (M, 1)) for nt in range(NT)])
            img.acc(acc_bases[i], rows)

        prog.append(isa.SETQ(L.mult))
        for nt in range(NT):
            for kt in range(KT):
                prog.append(isa.LOADW(wb_bases[i] + (nt * KT + kt) * n))
                prog.append(isa.MATMUL(act_bases[i] + kt * M, acc_bases[i] + nt * M, M,
                                       accumulate=(has_bias or kt > 0), switch=True))
                if not overlap:
                    prog.append(isa.SYNC())
        prog.append(isa.ACT(acc_bases[i], act_bases[i + 1], NT * M, L.shift, L.relu))
    prog.append(isa.HALT())
    if len(prog) > cfg.imem_depth:
        raise ValueError(f"program too long: {len(prog)} > {cfg.imem_depth}")
    img.program(prog)
    return Compiled(prog, img, act_bases, shapes, acc_bases, [isa.disasm(p) for p in prog])


# ------------------------------------------------------------------ model glue
def model_from_image(img: HostImage) -> TPUModel:
    """Build a golden-model instance by replaying the host writes."""
    cfg = img.cfg
    m = TPUModel(cfg)
    n, cpr = cfg.N, cfg.N // 4
    lo = {}
    pcstart = 0
    for addr, data in img.writes:
        rgn, off = addr >> 16, addr & 0xFFFF
        if rgn == isa.RGN_IMEM:
            i = off >> 1
            if off & 1:
                m.imem[i] = (m.imem[i] & 0xFFFFFFFF) | (data << 32)
            else:
                m.imem[i] = (m.imem[i] & ~0xFFFFFFFF) | data
        elif rgn in (isa.RGN_UB, isa.RGN_WB):
            mem = m.ub if rgn == isa.RGN_UB else m.wb
            r, ch = off // cpr, off % cpr
            b = np.array([(data >> (8 * k)) & 0xFF for k in range(4)], dtype=np.uint8).view(np.int8)
            mem[r % len(mem), 4 * ch:4 * ch + 4] = b
        elif rgn == isa.RGN_ACC:
            r, l = off // n, off % n
            m.acc[r % len(m.acc), l] = data - (1 << 32) if data & 0x80000000 else data
        elif rgn == isa.RGN_CSR and off == isa.CSR_PCSTART:
            pcstart = data
    del lo
    m.pcstart = pcstart
    return m
