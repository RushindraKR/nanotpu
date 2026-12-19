module tpu_systolic_array_N16 (input clk, input rst_n, input in_valid, input in_sw,
  input [16*8-1:0] in_vec, input in_tag, input w_shift, input [16*8-1:0] w_row,
  output out_valid, output [16*32-1:0] out_vec, output out_tag);
  tpu_systolic_array #(.N(16), .TW(1)) u (.clk(clk), .rst_n(rst_n), .in_valid(in_valid),
    .in_sw(in_sw), .in_vec(in_vec), .in_tag(in_tag), .w_shift(w_shift), .w_row(w_row),
    .out_valid(out_valid), .out_vec(out_vec), .out_tag(out_tag));
endmodule
