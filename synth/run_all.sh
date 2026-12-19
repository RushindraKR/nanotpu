#!/usr/bin/env bash
# Synthesise every block and collect area / delay into results.txt
cd "$(dirname "$0")"
: > results.txt
for spec in "tpu_pe 8" "tpu_activation 8" "tpu_controller 8" "tpu_systolic_array 4" "tpu_systolic_array 8" "tpu_top 4" "tpu_top 8" "tpu_systolic_array 16"; do
  set -- $spec
  ./synth.sh $1 $2 >/dev/null 2>&1
  area=$(grep -E "Chip area" logs/$1_N$2.stat | tail -1 | awk '{print $NF}')
  cells=$(grep -E "Number of cells" logs/$1_N$2.stat | tail -1 | awk '{print $NF}')
  ffs=$(grep -cE "sky130_fd_sc_hd__df" logs/$1_N$2.stat)
  dly=$(grep -E "Delay =" logs/$1_N$2.log | tail -1 | sed -E 's/.*Delay = *([0-9.]+) ps.*/\1/')
  echo "$1 $2 $area $cells $dly" | tee -a results.txt
done
