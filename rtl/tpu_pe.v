// -----------------------------------------------------------------------------
// tpu_pe : weight-stationary processing element (INT8 x INT8 -> INT32 MAC)
//
//   * a_in / a_out     : activation flowing left -> right (1-cycle register)
//   * sw_in / sw_out   : "switch weights" tag that travels with the activation.
//                        When it arrives, this PE starts using the shadow weight
//                        (double buffering: the next tile's weights can be
//                        shifted in while the current tile is still computing)
//   * psum_in/psum_out : partial sum flowing top -> bottom (1-cycle register)
//   * w_in / w_out     : shadow-weight shift chain (top -> bottom)
// -----------------------------------------------------------------------------
module tpu_pe #(
    parameter AW = 8,      // activation / weight width
    parameter PW = 32      // partial-sum width
) (
    input  wire                 clk,
    input  wire                 rst_n,
    // activation path
    input  wire signed [AW-1:0] a_in,
    input  wire                 sw_in,
    output reg  signed [AW-1:0] a_out,
    output reg                  sw_out,
    // partial-sum path
    input  wire signed [PW-1:0] psum_in,
    output reg  signed [PW-1:0] psum_out,
    // weight shadow chain
    input  wire                 w_shift,
    input  wire signed [AW-1:0] w_in,
    output wire signed [AW-1:0] w_out
);
    reg  signed [AW-1:0] w_shadow;
    reg  signed [AW-1:0] w_active;

    // weight used for THIS activation: the shadow one if the switch tag rides on it
    wire signed [AW-1:0]   w_eff = sw_in ? w_shadow : w_active;
    wire signed [2*AW-1:0] prod  = a_in * w_eff;

    assign w_out = w_shadow;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_shadow <= {AW{1'b0}};
            w_active <= {AW{1'b0}};
            a_out    <= {AW{1'b0}};
            sw_out   <= 1'b0;
            psum_out <= {PW{1'b0}};
        end else begin
            if (w_shift) w_shadow <= w_in;
            if (sw_in)   w_active <= w_shadow;
            a_out    <= a_in;
            sw_out   <= sw_in;
            psum_out <= psum_in + {{(PW-2*AW){prod[2*AW-1]}}, prod};
        end
    end
endmodule
