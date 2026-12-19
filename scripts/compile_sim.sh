#!/usr/bin/env bash
# compile_sim.sh <N> [UB_AW] [ACC_AW] [WB_AW] [IMEM_AW] -> sim/build/tb_N<N>_...vvp
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
N=${1:-8}; UB=${2:-10}; ACC=${3:-10}; WB=${4:-10}; IM=${5:-9}
OUT="$ROOT/sim/build/tb_N${N}_U${UB}_A${ACC}_W${WB}_I${IM}.vvp"
mkdir -p "$ROOT/sim/build"
iverilog -g2012 -Wall -Wno-timescale -Wno-sensitivity-entire-array -I "$ROOT/rtl" -o "$OUT" \
  -Ptb_tpu_top.N=$N -Ptb_tpu_top.UB_AW=$UB -Ptb_tpu_top.ACC_AW=$ACC \
  -Ptb_tpu_top.WB_AW=$WB -Ptb_tpu_top.IMEM_AW=$IM \
  "$ROOT"/tb/tb_tpu_top.v "$ROOT"/rtl/tpu_top.v "$ROOT"/rtl/tpu_controller.v \
  "$ROOT"/rtl/tpu_systolic_array.v "$ROOT"/rtl/tpu_pe.v "$ROOT"/rtl/tpu_activation.v \
  "$ROOT"/rtl/tpu_sram.v "$ROOT"/rtl/tpu_delay.v
echo "$OUT"
