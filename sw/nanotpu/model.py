"""
Bit-accurate functional (golden) model of NanoTPU.

The model executes the program in strict program order.  The RTL overlaps
LOAD_W / MATMUL / ACTIVATE across engines, so agreement between the two proves
that the hardware's scoreboard, double-buffered weights and accumulator
forwarding preserve sequential semantics.
"""
import numpy as np
from . import isa
from .config import TPUConfig


def wrap32(x):
    x = np.asarray(x, dtype=np.int64)
    return ((x + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


def requantize(acc, mult, shift, relu):
    """y = sat8(relu(round_half_up(acc * mult / 2**shift)))  - identical to RTL."""
    p = np.asarray(acc, dtype=np.int64) * int(mult)
    if shift > 0:
        p = p + (1 << (shift - 1))
    p = p >> shift                    # numpy >> on int64 is arithmetic (floor)
    if relu:
        p = np.maximum(p, 0)
    return np.clip(p, -128, 127).astype(np.int8)


class TPUError(RuntimeError):
    pass


class TPUModel:
    def __init__(self, cfg: TPUConfig = TPUConfig()):
        self.cfg = cfg
        n = cfg.N
        self.ub = np.zeros((cfg.ub_depth, n), dtype=np.int8)
        self.wb = np.zeros((cfg.wb_depth, n), dtype=np.int8)
        self.acc = np.zeros((cfg.acc_depth, n), dtype=np.int64)   # holds int32 values
        self.imem = [0] * cfg.imem_depth
        self.w_shadow = np.zeros((n, n), dtype=np.int8)
        self.w_active = np.zeros((n, n), dtype=np.int8)
        self.shadow_valid = False
        self.q_mult = 1
        self.stats = dict(instrs=0, macs=0, rows=0, wloads=0)
        self.trace = []

    # ------------------------------------------------------------------ execution
    def load_program(self, words, base=0):
        for i, w in enumerate(words):
            self.imem[base + i] = w

    def run(self, pc=0, max_instrs=1_000_000, trace=False):
        c = self.cfg
        n = c.N
        for _ in range(max_instrs):
            word = self.imem[pc % c.imem_depth]
            f = isa.decode(word)
            op, fl = f["op"], f["flags"]
            self.stats["instrs"] += 1
            if trace:
                self.trace.append(f"{pc:4d}: {isa.disasm(word)}")
            if op == isa.OP_NOP or op == isa.OP_SYNC:
                pass
            elif op == isa.OP_SETQ:
                self.q_mult = f["a"]
            elif op == isa.OP_LOADW:
                rows = [(f["a"] + k) % c.wb_depth for k in range(n)]
                self.w_shadow = self.wb[rows].copy()
                self.shadow_valid = True
                self.stats["wloads"] += 1
            elif op == isa.OP_MATMUL:
                rows = f["c"]
                if fl & isa.FLAG_SW:
                    if not self.shadow_valid:
                        raise TPUError(f"pc={pc}: MATMUL.SW without LOADW")
                    if rows:
                        self.w_active = self.w_shadow.copy()
                        self.shadow_valid = False
                w = self.w_active.astype(np.int64)
                for r in range(rows):
                    x = self.ub[(f["a"] + r) % c.ub_depth].astype(np.int64)
                    y = x @ w
                    dst = (f["b"] + r) % c.acc_depth
                    if fl & isa.FLAG_ACC:
                        self.acc[dst] = wrap32(self.acc[dst] + y)
                    else:
                        self.acc[dst] = wrap32(y)
                self.stats["rows"] += rows
                self.stats["macs"] += rows * n * n
            elif op == isa.OP_ACT:
                for r in range(f["c"]):
                    src = (f["a"] + r) % c.acc_depth
                    dst = (f["b"] + r) % c.ub_depth
                    self.ub[dst] = requantize(self.acc[src], self.q_mult, f["d"] & 31,
                                              bool(fl & isa.FLAG_RELU))
            elif op == isa.OP_HALT:
                return pc
            else:
                raise TPUError(f"pc={pc}: illegal opcode {op:#x}")
            pc += 1
        raise TPUError("instruction limit exceeded (missing HALT?)")
