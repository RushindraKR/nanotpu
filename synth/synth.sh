#!/usr/bin/env bash
# synth.sh <top> <N> -> logs/<top>_N<N>.log
# Yosys + ABC mapping onto the SkyWater SKY130 HD standard-cell library (TT, 25C, 1.8V).
set -e
cd "$(dirname "$0")"
TOP=$1; N=${2:-8}
LIB=lib/sky130_fd_sc_hd__tt_025C_1v80.lib
RTL=../rtl
mkdir -p logs
SRCS="$RTL/tpu_delay.v $RTL/tpu_pe.v $RTL/tpu_systolic_array.v $RTL/tpu_activation.v $RTL/tpu_controller.v $RTL/tpu_top.v"
case $TOP in
  tpu_pe) SRCS="$RTL/tpu_pe.v";;
  tpu_systolic_array) SRCS="$RTL/tpu_delay.v $RTL/tpu_pe.v $RTL/tpu_systolic_array.v";;
  tpu_activation) SRCS="$RTL/tpu_activation.v";;
  tpu_controller) SRCS="$RTL/tpu_controller.v";;
esac
case $TOP in tpu_pe) HP="";; *) HP="-chparam N $N";; esac
if [ "$TOP" = "tpu_systolic_array" ]; then
  # yosys 0.33 trips over -chparam on this generate-heavy module: use a fixed wrapper
  cat > logs/wrap_array_N$N.v <<EOW
module tpu_systolic_array_N$N (input clk, input rst_n, input in_valid, input in_sw,
  input [$N*8-1:0] in_vec, input in_tag, input w_shift, input [$N*8-1:0] w_row,
  output out_valid, output [$N*32-1:0] out_vec, output out_tag);
  tpu_systolic_array #(.N($N), .TW(1)) u (.clk(clk), .rst_n(rst_n), .in_valid(in_valid),
    .in_sw(in_sw), .in_vec(in_vec), .in_tag(in_tag), .w_shift(w_shift), .w_row(w_row),
    .out_valid(out_valid), .out_vec(out_vec), .out_tag(out_tag));
endmodule
EOW
  SRCS="$SRCS logs/wrap_array_N$N.v"; TOPM=tpu_systolic_array_N$N; HP=""
else
  TOPM=$TOP
fi
yosys -q -l logs/${TOP}_N${N}.log -p "
  read_verilog -DSYNTHESIS -I$RTL sram_blackbox.v $SRCS;
  hierarchy -top $TOPM $HP;
  synth -flatten;
  dfflibmap -liberty $LIB;
  abc -liberty $LIB -D 10000 -script +strash;dch,-f;map,-D,10000;topo;stime,-p;buffer,-p;upsize,-D,10000;dnsize,-D,10000;stime,-p;
  opt_clean;
  tee -o logs/${TOP}_N${N}.stat stat -liberty $LIB;
" >/dev/null 2>&1
grep -E "Chip area" logs/${TOP}_N${N}.stat | tail -1
grep -E "Delay =" logs/${TOP}_N${N}.log | tail -1
