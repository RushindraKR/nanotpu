# NanoTPU instruction set

All instructions are 64 bits:

```
 63    60 59    56 55              40 39              24 23               8 7        0
+--------+--------+------------------+------------------+------------------+----------+
| opcode | flags  |     field A      |     field B      |     field C      | field D  |
+--------+--------+------------------+------------------+------------------+----------+
```

| Op | Mnemonic | Fields | Flags | Semantics |
|---|---|---|---|---|
| 0 | `NOP` | | | — |
| 1 | `LOADW wb=A` | A = WB row | | shadow ← WB[A .. A+N−1] (row k of the tile = input index k) |
| 2 | `MATMUL ub=A acc=B rows=C` | | bit0 `ACC`, bit1 `SW` | if SW: active ← shadow. For r < C: ACC[B+r] = (ACC? ACC[B+r] : 0) + UB[A+r] · W_active |
| 3 | `ACT acc=A ub=B rows=C shift=D` | D[4:0] = S | bit0 `RELU` | For r < C: UB[B+r] = sat8(relu?((ACC[A+r]·Q + 2^(S−1)) >> S)) |
| 4 | `SETQ q` | A = Q (u16) | | requant multiplier Q ← A |
| 5 | `SYNC` | | | wait until every engine is idle (barrier) |
| F | `HALT` | | | wait idle, set STATUS.done, raise irq |

Notes

* Every address wraps modulo the depth of its memory.
* `rows = 0` is a no-op for MATMUL and ACT. A `MATMUL … SW` with zero rows
  does **not** consume the shadow weights.
* The hardware overlaps instructions, but the result is always identical to
  strictly sequential execution in program order. This is the contract the
  golden model checks.
* Peak rate: one MATMUL or ACT row per cycle per engine.

## Assembly syntax

```asm
; comment
SETQ   20000
LOADW  wb=0
MATMUL ub=0 acc=0 rows=16 SW ACC
ACT    acc=0 ub=32 rows=16 shift=22 RELU
SYNC
HALT
```

`python -m nanotpu.asm prog.s -o prog.hex` writes one hex word per line with
a disassembly comment.

## Encoding examples

| Assembly | Hex |
|---|---|
| `SETQ 20000` | `404e200000000000` |
| `LOADW wb=0` | `1000000000000000` |
| `MATMUL ub=0 acc=0 rows=16 SW ACC` | `2300000000001000` |
| `HALT` | `f000000000000000` |
