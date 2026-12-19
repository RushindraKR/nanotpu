# NanoTPU — a TPU-style INT8 inference accelerator in Verilog

NanoTPU is a small tensor processor built the way Google's TPU is: a
**weight-stationary systolic array** fed from on-chip SRAM buffers, 32-bit
**accumulators**, a fixed-function **activation / requantisation unit**, and a
**CISC-style instruction stream** issued by a controller. It's a complete
hardware and software project. It includes synthesizable RTL, a bit-exact
Python golden model, an assembler, a tiling compiler, self-checking testbenches,
SKY130 synthesis results and a technical report. As an end-to-end check, the
RTL runs a handwritten-digit classifier. The RTL gets the same accuracy as the
float network, and every output byte matches the golden model.

| | |
|---|---|
| Array | N × N weight-stationary INT8 MACs (N = 4, 8, 16 verified; default 8) |
| Datatypes | INT8 activations and weights, INT32 accumulation, INT8 outputs |
| Throughput | one N-wide input vector per clock (N² MAC/cycle peak) |
| On-chip memory (N=8) | UB 8 KB · WB 8 KB · ACC 32 KB · IMEM 4 KB |
| Weight double buffering | next tile loads while the current tile computes |
| ISA | 7 instructions, 64-bit: `LOADW MATMUL ACT SETQ SYNC NOP HALT` |
| Synthesis (SKY130 HD, TT) | 0.58 mm² logic for N=8 (SRAM macros excluded); critical path 7.7 ns, so about 120 MHz |
| Verification | 72/72 system tests (directed + constrained-random) for N=4/8/16 + array unit tests, Verilator `-Wall` clean |
| Demo | 64-32-10 MLP on 360 test digits: **97.8 %** on RTL = float accuracy, 51 MAC/cycle sustained |

![architecture](docs/figures/fig_architecture.png)

## Repository layout

```
rtl/                 synthesizable Verilog-2005
  tpu_top.v            top level: host bus, CSRs, SRAMs, datapath glue, ACC RMW
  tpu_controller.v     fetch / in-order issue / scoreboard + 3 execution engines
  tpu_systolic_array.v N x N grid, input skew, output de-skew, tag pipeline
  tpu_pe.v             processing element (INT8 MAC, double-buffered weight)
  tpu_activation.v     requantise (x M >> S, round), ReLU, saturate - 2 stages
  tpu_sram.v           1R1W synchronous SRAM model with lane write-enables
  tpu_delay.v          parameterised delay line
  tpu_defs.vh          opcodes, flags, address map
tb/
  tb_tpu_top.v         system testbench driven by Python-generated hex images
  tb_systolic_array.v  self-checking unit test (back-to-back weight switching)
sw/nanotpu/            software stack
  isa.py               encoder / decoder / disassembler
  asm.py               assembler (python -m nanotpu.asm prog.s -o prog.hex)
  model.py             bit-accurate golden model
  compiler.py          tiling compiler for quantised dense layers / MLPs
  host.py              host-bus image builder (program + data + expected results)
sw/gen_tests.py        regression test generator
sw/examples/           hand-written assembly example
scripts/               lint, compile, regression, perf sweep, demo, figures
synth/                 Yosys + ABC flow on SKY130 HD, logs and results
sim/results/           regression tables, perf data, demo results
docs/                  architecture, ISA, verification and user guides + figures
report/                LaTeX source and the PDF technical report
```

## Quick start

Requirements: Icarus Verilog ≥ 11, Verilator ≥ 5 (lint), Yosys (synthesis),
Python 3.9+ with numpy, matplotlib, scikit-learn (demo only), and vcdvcd
(waveform figure only). The flow was run with Icarus 12, Verilator 5.020 and
Yosys 0.33 on Ubuntu 24.04.

```bash
make lint      # Verilator -Wall, N = 4/8/16
make unit      # systolic-array unit tests
make regress   # 72 system tests (≈3 min on 4 cores)
make perf      # utilisation and scaling sweeps
make demo      # digits classifier on the RTL
make figures   # regenerate every plot
make synth     # SKY130 area / timing
make report    # rebuild the PDF
```

Run a single test with waveform dump:

```bash
scripts/compile_sim.sh 8
cd sim && vvp -n build/tb_N8_U10_A10_W10_I9.vvp +TESTDIR=tests/N8/t02_tiled_gemm_bias_relu +VCD
gtkwave tests/N8/t02_tiled_gemm_bias_relu/wave.vcd
```

Compile your own network:

```python
import numpy as np
from nanotpu.config import TPUConfig
from nanotpu.compiler import DenseLayer, compile_mlp, quantize_multiplier
cfg = TPUConfig(N=8)
X  = np.random.randint(-128, 128, (32, 40), dtype=np.int8)
W  = np.random.randint(-128, 128, (40, 24), dtype=np.int8)
m, s = quantize_multiplier(0.0008)
prog = compile_mlp(cfg, X, [DenseLayer(W, None, m, s, relu=True)])
print("\n".join(prog.asm))
prog.image.save("sim/tests/mine")       # writes.hex / checks.hex for the testbench
```

## Key results

| Metric | Value |
|---|---|
| Regression | 72 / 72 pass (N = 4, 8, 16) |
| GEMM 64×64×64, N=8 | 4,647 cycles, 88 % MAC utilisation |
| Weight double buffering speed-up | up to 1.78× (M = 24) |
| Digits MLP, 360 images | 16,624 cycles, 97.8 % accuracy (RTL = INT8 model = float) |
| PE (SKY130) | 5,266 µm², 5.6 ns MAC path |
| Array 8×8 (SKY130) | 0.338 mm² |
| Top N=8 logic (SKY130) | 0.581 mm², about 120 MHz, 15 GOPS peak |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/ISA.md](docs/ISA.md),
[docs/VERIFICATION.md](docs/VERIFICATION.md), [docs/USER_GUIDE.md](docs/USER_GUIDE.md)
and the full [technical report](report/NanoTPU_Technical_Report.pdf).

## Limitations and next steps

* ACTIVATE is serialised after the MATMULs that feed it, which caps utilisation at
  KT/(KT+1). A second ACC read port, or banking, would let it overlap.
* Reloading weights needs about 3N cycles because the shadow registers are
  reused only after the switch wavefront has left the array. Triple
  buffering would hide this for batches with M < 3N.
* There is no UB→WB path yet. Adding one would allow activation × activation
  products, such as attention's Q·Kᵀ.
* Timing comes from ABC's combinational-delay estimate with no wire load. A full
  OpenROAD place-and-route with OpenRAM macros is the natural next step.
