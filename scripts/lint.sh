#!/usr/bin/env bash
# Verilator lint of the full design for several array sizes
set -e
cd "$(dirname "$0")/../rtl"
SRC="tpu_top.v tpu_controller.v tpu_systolic_array.v tpu_pe.v tpu_activation.v tpu_sram.v tpu_delay.v"
for n in 4 8 16; do
  verilator --lint-only -Wall -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -GN=$n $SRC --top-module tpu_top
  echo "lint N=$n : clean"
done
