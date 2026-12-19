// -----------------------------------------------------------------------------
// tpu_sram : simple-dual-port (1R1W) synchronous SRAM with per-lane write enable
//   * read latency = 1 cycle (registered output, like a compiled SRAM macro)
//   * read-during-write to the same address returns the OLD data
//   * maps onto FPGA block RAM / ASIC SRAM macros by inference
// -----------------------------------------------------------------------------
module tpu_sram #(
    parameter LANES  = 8,
    parameter LANE_W = 8,
    parameter AW     = 10,
    parameter W      = LANES * LANE_W
) (
    input  wire              clk,
    // write port
    input  wire [LANES-1:0]  we,
    input  wire [AW-1:0]     waddr,
    input  wire [W-1:0]      wdata,
    // read port
    input  wire              re,
    input  wire [AW-1:0]     raddr,
    output reg  [W-1:0]      rdata
);
    reg [W-1:0] mem [0:(1<<AW)-1];

    integer l;
    always @(posedge clk) begin
        for (l = 0; l < LANES; l = l + 1)
            if (we[l]) mem[waddr][l*LANE_W +: LANE_W] <= wdata[l*LANE_W +: LANE_W];
        if (re) rdata <= mem[raddr];
    end

`ifndef SYNTHESIS
    integer i;
    initial begin
        for (i = 0; i < (1<<AW); i = i + 1) mem[i] = {W{1'b0}};
        rdata = {W{1'b0}};
    end
`endif
endmodule
