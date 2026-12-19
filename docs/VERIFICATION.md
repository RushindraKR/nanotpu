# Verification

## Strategy

```
           numpy reference  <==>  golden ISA model  <==>  RTL (Icarus)
           (matrix algebra)       (sequential,           (overlapped engines,
                                   bit-accurate)          real pipelines)
```

1. **Independent reference.** For every compiler-generated test, the golden
   model's output is first compared with a plain numpy implementation of the
   quantised layers (`compiler.reference_mlp`). This guards against a bug that
   affects both the model and the compiler.
2. **Golden model vs RTL.** The Python generator replays the host writes into
   the model, runs the program, and emits the expected memory contents as
   `checks.hex`. The testbench reads every checked word back through the host
   bus and compares it. Random tests compare **the entire UB and ACC**
   (10,240 words for N = 8).
3. **Sequential-semantics contract.** The model executes one instruction at a
   time, while the RTL overlaps weight loads, back-to-back matmuls and drains.
   Bit-exact agreement shows that the scoreboard, shadow-weight state machine
   and ACC bypass preserve program order.
4. **Unit level.** `tb_systolic_array.v` streams T weight tiles back-to-back,
   reloads each next tile while the previous one is still computing, and checks
   every output row against a behavioural dot product.
5. **Static checks.** Verilator `-Wall` lint for N = 4, 8, 16 (clean), and a
   synthesis run with Yosys (no latches inferred).

## Test list (per array size N = 4, 8, 16)

| Test | Purpose |
|---|---|
| t01_single_tile | one N × N tile, overwrite mode, check UB and ACC |
| t02_tiled_gemm_bias_relu | K and Nout not multiples of N (zero padding), bias, ReLU, K-reduction in ACC |
| t03_tiled_gemm_nooverlap | same GEMM with SYNC after each tile (performance baseline, same results) |
| t04_mlp_3layer | three layers chained on-chip, UB ping-pong, per-layer requant |
| t05_acc_raw_hazard | 1-row MATMULs accumulating into the same ACC row (bypass path) and weight switch on a 1-row MATMUL |
| t06_weight_reuse_ub_raw | MATMUL without SW (weight reuse); LOADW while old weights are active; MATMUL reading UB just written by ACT |
| t07_saturation_rounding | −128 × −128 extremes, INT32 wrap, shift 0 and 31, Q = 0 and 65535, ReLU on saturated values |
| t08_random_00..15 | constrained-random programs of 60 instructions over random memories; full UB + ACC compare |
| t09_illegal_opcode | must stop with STATUS.error |

## Results

```
lint N=4 / 8 / 16 : clean
tb_systolic_array N=4  : 64 rows checked, 0 errors -> PASS
tb_systolic_array N=8  : 128 rows checked, 0 errors -> PASS
tb_systolic_array N=16 : 256 rows checked, 0 errors -> PASS
system regression      : 72 / 72 PASS   (sim/results/regression.md)
digits demo            : 10,080 output words, 0 mismatches
```

## A bug found by random testing

The first random-regression run hung in 7 of 8 seeds. The cause: `LOADW`
required the shadow registers to be EMPTY, but a program may legally issue two
LOADWs in a row. The second LOADW overwrites weights that were loaded but
never used. In the RTL, the second LOADW waited forever for an EMPTY state
that only a MATMUL.SW could produce. The fix allows LOADW to overwrite a FULL
(but not yet CLAIMED) shadow. The directed tests never produced this sequence,
which is why constrained-random stimulus against a golden model is worth
having.

## Waveforms

`make wave` dumps `sim/tests/N8/t02_tiled_gemm_bias_relu/wave.vcd`, and
`make figures` renders the annotated timing diagrams:

![zoom](figures/fig_waveform_zoom.png)
![full](figures/fig_waveform_full.png)
