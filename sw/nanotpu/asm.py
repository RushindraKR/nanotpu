"""
Tiny two-pass-free assembler for NanoTPU assembly text.

    ; comment
    LOADW  wb=0
    MATMUL ub=0 acc=0 rows=16 SW ACC
    SETQ   12345
    ACT    acc=0 ub=512 rows=16 shift=17 RELU
    SYNC
    HALT

Usage:  python -m nanotpu.asm prog.s -o prog.hex
"""
import re
import sys
import argparse
from . import isa


def _kv(tokens):
    kv, flags, pos = {}, set(), []
    for t in tokens:
        if "=" in t:
            k, v = t.split("=", 1)
            kv[k.lower()] = int(v, 0)
        elif re.fullmatch(r"[-+]?(0x[0-9a-fA-F]+|\d+)", t):
            pos.append(int(t, 0))
        else:
            flags.add(t.upper())
    return kv, flags, pos


def assemble_line(line):
    line = line.split(";")[0].split("#")[0].strip()
    if not line:
        return None
    tok = line.replace(",", " ").split()
    mn, (kv, flags, pos) = tok[0].upper(), _kv(tok[1:])
    if mn == "NOP":
        return isa.NOP()
    if mn == "HALT":
        return isa.HALT()
    if mn == "SYNC":
        return isa.SYNC()
    if mn == "SETQ":
        return isa.SETQ(kv.get("q", pos[0] if pos else 1))
    if mn == "LOADW":
        return isa.LOADW(kv.get("wb", pos[0] if pos else 0))
    if mn == "MATMUL":
        return isa.MATMUL(kv["ub"], kv["acc"], kv["rows"], "ACC" in flags, "SW" in flags)
    if mn == "ACT":
        return isa.ACT(kv["acc"], kv["ub"], kv["rows"], kv.get("shift", 0), "RELU" in flags)
    raise ValueError(f"unknown mnemonic '{mn}'")


def assemble(text):
    prog = []
    for n, line in enumerate(text.splitlines(), 1):
        try:
            w = assemble_line(line)
        except Exception as e:  # noqa: BLE001
            raise SyntaxError(f"line {n}: {line.strip()} -> {e}") from e
        if w is not None:
            prog.append(w)
    return prog


def main(argv=None):
    ap = argparse.ArgumentParser(description="NanoTPU assembler")
    ap.add_argument("src")
    ap.add_argument("-o", "--out", default=None, help="hex output (one 64-bit word per line)")
    a = ap.parse_args(argv)
    prog = assemble(open(a.src).read())
    out = open(a.out, "w") if a.out else sys.stdout
    for w in prog:
        out.write(f"{w:016x}    // {isa.disasm(w)}\n")
    if a.out:
        out.close()
        print(f"{len(prog)} instructions -> {a.out}")


if __name__ == "__main__":
    main()
