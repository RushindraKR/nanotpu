// Black-box stub: on-chip buffers are implemented as SRAM macros (e.g. OpenRAM /
// foundry compiler) and are therefore excluded from standard-cell synthesis.
(* blackbox *)
module tpu_sram #(parameter LANES = 8, parameter LANE_W = 8, parameter AW = 10,
                  parameter W = LANES * LANE_W) (
    input  wire              clk,
    input  wire [LANES-1:0]  we,
    input  wire [AW-1:0]     waddr,
    input  wire [W-1:0]      wdata,
    input  wire              re,
    input  wire [AW-1:0]     raddr,
    output wire [W-1:0]      rdata);
endmodule
