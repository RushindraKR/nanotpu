# User guide

## 1. Install the tools

```bash
sudo apt-get install iverilog verilator yosys graphviz
pip install numpy matplotlib scikit-learn vcdvcd
# report only: sudo apt-get install texlive-latex-recommended texlive-latex-extra
```

## 2. Run everything

```bash
make all       # lint, unit, regression, perf sweep, demo, figures
make synth     # SKY130 area / timing   (lib in synth/lib)
make report    # PDF
```

## 3. Changing the hardware size

Every RTL module is parameterised. `tpu_top #(.N(16), .UB_AW(11))` gives a
16 × 16 array with a 2048-row Unified Buffer. On the software side, use the
same values in `TPUConfig(N=16, UB_AW=11)`. `scripts/compile_sim.sh N UB ACC WB IMEM`
builds a matching testbench. N must be a multiple of 4.

## 4. Writing programs

**By hand.** Write assembly (see `sw/examples/two_layer.s` and
[ISA.md](ISA.md)), assemble it with `python -m nanotpu.asm`, and load it through
`HostImage.program()`.

**With the compiler.** `compile_mlp(cfg, X, [DenseLayer(...), ...])` returns
the program, the host image (data and expected results) and the memory map.
`quantize_multiplier(real_scale)` converts a floating-point rescale factor into
`(Q, S)`.

## 5. Running on the testbench

```python
from nanotpu.compiler import compile_mlp, model_from_image
c = compile_mlp(cfg, X, layers)
m = model_from_image(c.image); m.run()          # golden result
c.image.check_ub(c.act_bases[-1], m.ub[...])    # what the RTL must produce
c.image.save("sim/tests/my_test")
```

```bash
scripts/compile_sim.sh 8
vvp -n sim/build/tb_N8_U10_A10_W10_I9.vvp +TESTDIR=sim/tests/my_test [+VCD] [+MAXCYC=500000]
```

The testbench prints cycles, active rows, instructions, stall cycles and
PASS/FAIL, and writes `rtl_result.txt`.

## 6. Driving the hardware from a real host

1. Write the program to IMEM, weights to WB, inputs to UB, and biases to ACC
   (see the address map in ARCHITECTURE.md §8).
2. Optionally write `PCSTART`.
3. Write `CTRL = 1`.
4. Wait for `irq`, or poll `STATUS.done`.
5. Read the results from UB (INT8) or ACC (INT32), and read the performance counters.
