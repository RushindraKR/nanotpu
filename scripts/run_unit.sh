#!/usr/bin/env bash
# Unit-level self-checking testbench of the systolic array for N = 4, 8, 16
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/sim/build" "$ROOT/sim/results"
: > "$ROOT/sim/results/unit.log"
for n in 4 8 16; do
  iverilog -g2012 -Ptb_systolic_array.N=$n -Ptb_systolic_array.M=$((4*n)) \
    -o "$ROOT/sim/build/tb_sa_$n.vvp" "$ROOT/tb/tb_systolic_array.v" \
    "$ROOT/rtl/tpu_systolic_array.v" "$ROOT/rtl/tpu_pe.v" "$ROOT/rtl/tpu_delay.v"
  timeout 120 vvp -n "$ROOT/sim/build/tb_sa_$n.vvp" | grep -E "tb_sys|row" | tee -a "$ROOT/sim/results/unit.log"
done
