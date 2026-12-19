# NanoTPU micro-architecture

## 1. Overview

NanoTPU follows the same decomposition as TPU v1. A host writes the program,
weights and input activations into on-chip memories and pulses `start`. From
then on the accelerator runs alone until `HALT`, when it raises `irq`.

![architecture](figures/fig_architecture.png)

| Block | File | Function |
|---|---|---|
| Host interface + CSRs | `tpu_top.v` | 32-bit memory-mapped bus, start/status, performance counters |
| Instruction memory | `tpu_sram` (2 × 32b lanes) | 64-bit instructions |
| Weight Buffer (WB) | `tpu_sram` (N × 8b lanes) | weight tiles, N rows per N × N tile |
| Unified Buffer (UB) | `tpu_sram` (N × 8b lanes) | INT8 activations, one N-vector per row |
| Systolic array | `tpu_systolic_array.v`, `tpu_pe.v` | N × N INT8 MACs, weight-stationary |
| Accumulators (ACC) | `tpu_sram` (N × 32b lanes) + RMW in `tpu_top.v` | INT32 partial sums, bias, K-reduction |
| Activation unit | `tpu_activation.v` | requantise, ReLU, saturate to INT8 |
| Controller | `tpu_controller.v` | fetch, in-order issue, scoreboard, three engines |

All memories are simple 1-read / 1-write synchronous SRAMs with a one-cycle
read latency and per-lane write enables. In silicon they map one-to-one onto
compiled SRAM macros, and on an FPGA onto block RAM.

## 2. Processing element

![PE](figures/fig_pe.png)

Each PE holds **two** 8-bit weight registers:

* `w_shadow` is part of a vertical shift chain (`w_in` → `w_out`) used by LOAD_W;
* `w_active` is the weight currently being multiplied.

The activation register carries a 1-bit **switch tag** (`sw`) next to the
8-bit activation. When a tagged activation reaches a PE, the PE multiplies it
by `w_shadow` (through a 2:1 mux) and copies `w_shadow` into `w_active` in the
same cycle. Because the tag travels with the data, the switch sweeps through
the array as a diagonal wave-front in exactly the same order as the data.
Rows of the old tile and rows of the new tile can therefore be in the array at
the same time without corrupting each other. This is what allows MATMULs with
different weights to run back-to-back with no bubbles.

Datapath per cycle: `psum_out <= psum_in + a_in * w_eff` (8×8 signed multiply,
32-bit add), `a_out <= a_in`.

## 3. Systolic array and dataflow

![dataflow](figures/fig_dataflow.png)

* An input vector `x` (N × INT8) enters array row *i* delayed by *i* cycles
  (a triangle of input skew registers).
* PE(*i*, *j*) processes input row *r* at cycle *t = r + i + j*.
* Column *j*'s result leaves the bottom row at *t + N + j* and is delayed by
  *N − 1 − j* cycles in the output de-skew triangle. All N outputs of a row
  therefore emerge aligned, **2N − 1 cycles** after the row entered.
* A sideband tag of `1 + ACC_AW` bits (accumulate flag and ACC address) goes
  through a matching 2N − 1 delay line. The drain logic never needs to know
  which instruction a result belongs to.

Throughput is one N-element row per clock, which is N² MACs per cycle.

## 4. Accumulator read-modify-write

When `arr_out_valid` is high with the accumulate flag set, the ACC row is read
in the same cycle. One cycle later, `sum = acc_rdata + result` is written back
(or `sum = result` in overwrite mode). If the row being written in a cycle is
the same row being read, the SRAM would return stale data. A one-entry
**bypass** register forwards the in-flight sum instead. This happens when
consecutive single-row MATMULs accumulate into the same ACC row, which test
`t05_acc_raw_hazard` targets.

Bias is supported without extra hardware. The host preloads the bias into the
ACC region, and every MATMUL of that layer then runs in accumulate mode.

## 5. Activation unit

For every lane: `y = sat_int8( relu?( (acc · M + 2^(S−1)) >>> S ) )`, where `M`
is a 16-bit unsigned multiplier set by `SETQ` and `S` (0–31) comes from the
ACT instruction. This is gemmlowp/TFLite-style fixed-point requantisation with
round-half-up, and the Python model reproduces it bit for bit. There are two
pipeline stages: (1) a 32 × 17 multiply, and (2) round, shift, ReLU and clamp.

## 6. Controller

```
          +-------+   imem    +-------+   issue (in order, stalls on hazards)
  start ->| FETCH |---------->| ISSUE |----+------------+-------------+
          +-------+  1 cycle  +-------+    |            |             |
              ^                   |        v            v             v
              +---- next pc ------+   Weight eng.   MatMul eng.   Act. eng.
                                      WB -> shadow  UB -> array   ACC -> act -> UB
                                                    (+1 pending)
```

The front end issues at most one instruction every 2 cycles. It fetches the
next instruction in the same cycle as the issue. Each instruction is handed to
its engine, and the engines run concurrently.

### Shadow-weight state machine

```
 EMPTY/FULL --LOADW--> LOADING --N rows shifted--> FULL --MATMUL.SW issued--> CLAIMED
 CLAIMED --first tagged row enters--> WAVE (2N-2 cycles) --> EMPTY
```

LOADW may refill the shadow registers once the switch wave of the previous
tile has left the array. The weight load for tile *k + 1* therefore runs while
tile *k* is still streaming. The minimum period between weight switches is
roughly **3N + 6 cycles**. Batches with M ≥ 3N rows hide the reload entirely
(see Figure "utilisation vs M").

### Scoreboard rules

| Instruction | Issues when |
|---|---|
| LOADW | shadow EMPTY, FULL (overwrite) or wave finished |
| MATMUL | pending slot free, activation engine drained (UB RAW), and for `SW` shadow FULL |
| ACT | matmul engine idle, array and RMW drained (ACC RAW), activation engine idle |
| SYNC / HALT | every engine idle and drained |
| SETQ / NOP | always (ACT latches its multiplier at issue) |

A MATMUL.SW with no weights loaded, or an unknown opcode, sets `STATUS.error`
and stops the core.

### Matmul engine

The engine has a *current* descriptor and one *pending* descriptor. On the
last row of the current descriptor, the pending one is promoted in the same
cycle, so successive MATMULs stream with zero gap.

## 7. Memory organisation and compiler layout

| Tensor | Where | Layout |
|---|---|---|
| X (M × K) | UB | K/N column tiles, tile *kt* = rows `[base + kt·M, base + (kt+1)·M)` |
| W (K × Nout) | WB | N × N tiles ordered (nt, kt), row *k* of a tile = W[kt·N + k, nt·N : nt·N + N] |
| bias | ACC | replicated over the M rows of each output tile |
| Y (M × Nout) | UB | same layout as X, so the next layer reads it directly |

The compiler ping-pongs activations between two UB regions and gives each
layer its own ACC region, so the host preloads every bias once.

## 8. Host address map

| Region (`addr[19:16]`) | Contents | Word layout |
|---|---|---|
| 0 CSR | `0x00` CTRL (W: bit0 start, bit1 clear) · `0x01` STATUS (busy, done, error) · `0x02` PCSTART · `0x03` CYCLES · `0x04` ACTIVE · `0x05` INSTRS · `0x06` STALLS · `0x07` PARAMS · `0x08` WLOADS · `0x0F` ID = `0x7E5A0001` | |
| 1 IMEM | 64-bit instructions | even word = low half, odd = high half |
| 2 UB | N × INT8 per row | N/4 words per row, byte *l* = lane *l* |
| 3 WB | same as UB | |
| 4 ACC | N × INT32 per row | one lane per word (host can write bias / read results) |

The host may access IMEM, UB, WB and ACC only while `STATUS.busy = 0`. Reads
return one cycle later with `host_rvalid`.

## 9. Physical results (SKY130 HD, TT, 1.8 V)

![area](figures/fig_area_breakdown.png)

The critical path runs through the activation unit's 32 × 17 multiply and the
PE's 8 × 8 multiply-accumulate (about 5.6 ns). The next step to raise the clock
is to pipeline the PE MAC (multiply → register → add), which adds one cycle to
the array latency.
