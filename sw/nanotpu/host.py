"""
Host-side image builder.

A `HostImage` records every 32-bit host-bus write needed to initialise the TPU
(program, UB, WB, ACC) and every read-back check.  It is serialised into two
$readmemh files consumed by tb/tb_tpu_top.v:

    writes.hex : one 52-bit word per line  {addr[19:0], data[31:0]}
    checks.hex : one 52-bit word per line  {addr[19:0], expected[31:0]}
    (both terminated by FFFFF_FFFFFFFF)
"""
import os
import json
import numpy as np
from . import isa
from .config import TPUConfig

END = (0xFFFFF << 32) | 0xFFFFFFFF


def _u32(v):
    return int(v) & 0xFFFFFFFF


class HostImage:
    def __init__(self, cfg: TPUConfig):
        self.cfg = cfg
        self.writes = []
        self.checks = []
        self.meta = {}

    # ---------------------------------------------------------------- writes
    def program(self, words, base=0):
        for i, w in enumerate(words):
            a = 2 * (base + i)
            self.writes.append((isa.host_addr(isa.RGN_IMEM, a), w & 0xFFFFFFFF))
            self.writes.append((isa.host_addr(isa.RGN_IMEM, a + 1), (w >> 32) & 0xFFFFFFFF))

    def _rows8(self, region, base, mat):
        n = self.cfg.N
        mat = np.asarray(mat, dtype=np.int8).reshape(-1, n)
        cpr = n // 4
        for r, row in enumerate(mat):
            b = row.view(np.uint8)
            for ch in range(cpr):
                word = int(b[4 * ch]) | int(b[4 * ch + 1]) << 8 | int(b[4 * ch + 2]) << 16 | int(b[4 * ch + 3]) << 24
                self.writes.append((isa.host_addr(region, (base + r) * cpr + ch), word))

    def ub(self, base, mat):
        self._rows8(isa.RGN_UB, base, mat)

    def wb(self, base, mat):
        self._rows8(isa.RGN_WB, base, mat)

    def acc(self, base, mat):
        n = self.cfg.N
        mat = np.asarray(mat, dtype=np.int64).reshape(-1, n)
        for r, row in enumerate(mat):
            for l, v in enumerate(row):
                self.writes.append((isa.host_addr(isa.RGN_ACC, (base + r) * n + l), _u32(v)))

    def pcstart(self, pc):
        self.writes.append((isa.host_addr(isa.RGN_CSR, isa.CSR_PCSTART), pc))

    # ---------------------------------------------------------------- checks
    def check_ub(self, base, mat):
        n, cpr = self.cfg.N, self.cfg.N // 4
        mat = np.asarray(mat, dtype=np.int8).reshape(-1, n)
        for r, row in enumerate(mat):
            b = row.view(np.uint8)
            for ch in range(cpr):
                word = int(b[4 * ch]) | int(b[4 * ch + 1]) << 8 | int(b[4 * ch + 2]) << 16 | int(b[4 * ch + 3]) << 24
                self.checks.append((isa.host_addr(isa.RGN_UB, (base + r) * cpr + ch), word))

    def check_acc(self, base, mat):
        n = self.cfg.N
        mat = np.asarray(mat, dtype=np.int64).reshape(-1, n)
        for r, row in enumerate(mat):
            for l, v in enumerate(row):
                self.checks.append((isa.host_addr(isa.RGN_ACC, (base + r) * n + l), _u32(v)))

    # ---------------------------------------------------------------- output
    def save(self, path, **meta):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "writes.hex"), "w") as f:
            for a, d in self.writes:
                f.write(f"{(a << 32) | d:013x}\n")
            f.write(f"{END:013x}\n")
        with open(os.path.join(path, "checks.hex"), "w") as f:
            for a, d in self.checks:
                f.write(f"{(a << 32) | d:013x}\n")
            f.write(f"{END:013x}\n")
        m = dict(self.meta)
        m.update(meta)
        m.update(n_writes=len(self.writes), n_checks=len(self.checks), cfg=self.cfg.vparams())
        with open(os.path.join(path, "meta.json"), "w") as f:
            json.dump(m, f, indent=2)
