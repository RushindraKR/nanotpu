"""
NanoTPU instruction set (64-bit words)

    63..60 opcode | 59..56 flags | 55..40 A | 39..24 B | 23..8 C | 7..0 D

    NOP                                   no operation
    LOADW    A=wb_addr                    shift an N x N weight tile into the shadow registers
    MATMUL   A=ub B=acc C=rows  [ACC][SW] acc[B+r] (+)= ub[A+r] . W        r = 0..C-1
    ACT      A=acc B=ub C=rows D=shift [RELU]
                                          ub[B+r] = sat8(relu(round(acc[A+r]*Q >> D)))
    SETQ     A=multiplier                 Q = A (unsigned 16 bit)
    SYNC                                  wait until every engine is idle
    HALT                                  stop, raise done / irq
"""

OP_NOP, OP_LOADW, OP_MATMUL, OP_ACT, OP_SETQ, OP_SYNC, OP_HALT = 0x0, 0x1, 0x2, 0x3, 0x4, 0x5, 0xF
OPNAMES = {OP_NOP: "NOP", OP_LOADW: "LOADW", OP_MATMUL: "MATMUL", OP_ACT: "ACT",
           OP_SETQ: "SETQ", OP_SYNC: "SYNC", OP_HALT: "HALT"}

FLAG_ACC = 1 << 0   # MATMUL
FLAG_SW = 1 << 1    # MATMUL
FLAG_RELU = 1 << 0  # ACT

# host address map (32-bit word addresses)
RGN_CSR, RGN_IMEM, RGN_UB, RGN_WB, RGN_ACC = 0x0, 0x1, 0x2, 0x3, 0x4
CSR_CTRL, CSR_STATUS, CSR_PCSTART, CSR_CYCLES, CSR_ACTIVE = 0x00, 0x01, 0x02, 0x03, 0x04
CSR_INSTRS, CSR_STALLS, CSR_PARAMS, CSR_WLOADS, CSR_ID = 0x05, 0x06, 0x07, 0x08, 0x0F


def host_addr(region, offset):
    assert 0 <= offset < (1 << 16)
    return (region << 16) | offset


def encode(op, flags=0, a=0, b=0, c=0, d=0):
    for v, w in ((op, 4), (flags, 4), (a, 16), (b, 16), (c, 16), (d, 8)):
        assert 0 <= v < (1 << w), (op, flags, a, b, c, d)
    return (op << 60) | (flags << 56) | (a << 40) | (b << 24) | (c << 8) | d


def decode(word):
    return dict(op=(word >> 60) & 0xF, flags=(word >> 56) & 0xF, a=(word >> 40) & 0xFFFF,
                b=(word >> 24) & 0xFFFF, c=(word >> 8) & 0xFFFF, d=word & 0xFF)


# convenience constructors -------------------------------------------------------
def NOP():                       return encode(OP_NOP)
def LOADW(wb):                   return encode(OP_LOADW, a=wb)
def SETQ(mult):                  return encode(OP_SETQ, a=mult)
def SYNC():                      return encode(OP_SYNC)
def HALT():                      return encode(OP_HALT)


def MATMUL(ub, acc, rows, accumulate=False, switch=False):
    return encode(OP_MATMUL, (FLAG_ACC if accumulate else 0) | (FLAG_SW if switch else 0),
                  a=ub, b=acc, c=rows)


def ACT(acc, ub, rows, shift=0, relu=False):
    return encode(OP_ACT, FLAG_RELU if relu else 0, a=acc, b=ub, c=rows, d=shift)


def disasm(word):
    f = decode(word)
    op = f["op"]
    if op == OP_LOADW:
        return f"LOADW   wb={f['a']}"
    if op == OP_MATMUL:
        fl = ("ACC " if f["flags"] & FLAG_ACC else "") + ("SW" if f["flags"] & FLAG_SW else "")
        return f"MATMUL  ub={f['a']} acc={f['b']} rows={f['c']} {fl}".rstrip()
    if op == OP_ACT:
        fl = "RELU" if f["flags"] & FLAG_RELU else ""
        return f"ACT     acc={f['a']} ub={f['b']} rows={f['c']} shift={f['d']} {fl}".rstrip()
    if op == OP_SETQ:
        return f"SETQ    {f['a']}"
    return OPNAMES.get(op, f"??? (0x{word:016x})")
