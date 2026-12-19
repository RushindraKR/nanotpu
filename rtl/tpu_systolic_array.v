// -----------------------------------------------------------------------------
// tpu_systolic_array : N x N weight-stationary systolic matrix-multiply unit
//
//   Computes, for every input row vector x (N x INT8):   y = x . W   (N x INT32)
//   where W[i][j] is held stationary in PE(i,j).
//
//   x[i] enters array row i, skewed by i cycles  (input triangle  of registers)
//   y[j] leaves array column j and is de-skewed by N-1-j cycles (output triangle)
//   => every output vector appears aligned, exactly LAT = 2N-1 cycles after
//      its input vector, at a throughput of one vector per clock.
//
//   A TW-bit sideband tag (accumulator address, flags) is delayed by the same
//   LAT so the drain logic always knows where a result row belongs. This allows
//   back-to-back MATMULs (different weights, different destinations) with no
//   pipeline bubbles.
//
//   Weights: w_row (N x INT8, lane j -> column j) is shifted into the top row of
//   the SHADOW registers when w_shift=1. After N shifts the first row pushed is
//   in the bottom row. The shadow becomes active per-PE when a row tagged with
//   in_sw=1 passes through (diagonal wave-front).
// -----------------------------------------------------------------------------
module tpu_systolic_array #(
    parameter N  = 8,
    parameter AW = 8,
    parameter PW = 32,
    parameter TW = 1
) (
    input  wire              clk,
    input  wire              rst_n,
    // input stream
    input  wire              in_valid,
    input  wire              in_sw,
    input  wire [N*AW-1:0]   in_vec,
    input  wire [TW-1:0]     in_tag,
    // weight shadow load
    input  wire              w_shift,
    input  wire [N*AW-1:0]   w_row,
    // output stream
    output wire              out_valid,
    output wire [N*PW-1:0]   out_vec,
    output wire [TW-1:0]     out_tag
);
    localparam LAT = 2*N - 1;

    // horizontal activation wires: a_h[i][j] is the input of PE(i,j); j==N is the right edge
    wire [AW-1:0] a_h  [0:N-1][0:N];
    wire          sw_h [0:N-1][0:N];
    // vertical partial sums: p_v[i][j] is the psum INPUT of PE(i,j); i==N bottom edge
    wire [PW-1:0] p_v  [0:N][0:N-1];
    // vertical shadow-weight chain
    wire [AW-1:0] w_v  [0:N][0:N-1];

    genvar i, j;

    // ---------------- input skew (row i delayed by i cycles) ----------------
    generate
        for (i = 0; i < N; i = i + 1) begin : g_in_skew
            wire [AW:0] skew_d = in_valid ? {in_sw, in_vec[i*AW +: AW]} : {(AW+1){1'b0}};
            wire [AW:0] skew_q;
            tpu_delay #(.W(AW+1), .D(i)) u_skew (
                .clk(clk), .rst_n(rst_n), .d(skew_d), .q(skew_q));
            assign a_h[i][0]  = skew_q[AW-1:0];
            assign sw_h[i][0] = skew_q[AW];
        end

        for (j = 0; j < N; j = j + 1) begin : g_top
            assign p_v[0][j] = {PW{1'b0}};
            assign w_v[0][j] = w_row[j*AW +: AW];
        end
    endgenerate

    // ---------------- PE grid ----------------
    generate
        for (i = 0; i < N; i = i + 1) begin : g_row
            for (j = 0; j < N; j = j + 1) begin : g_col
                tpu_pe #(.AW(AW), .PW(PW)) u_pe (
                    .clk      (clk),
                    .rst_n    (rst_n),
                    .a_in     (a_h[i][j]),
                    .sw_in    (sw_h[i][j]),
                    .a_out    (a_h[i][j+1]),
                    .sw_out   (sw_h[i][j+1]),
                    .psum_in  (p_v[i][j]),
                    .psum_out (p_v[i+1][j]),
                    .w_shift  (w_shift),
                    .w_in     (w_v[i][j]),
                    .w_out    (w_v[i+1][j])
                );
            end
        end
    endgenerate

    // ---------------- output de-skew (column j delayed by N-1-j) ----------------
    generate
        for (j = 0; j < N; j = j + 1) begin : g_out_skew
            tpu_delay #(.W(PW), .D(N-1-j)) u_deskew (
                .clk(clk), .rst_n(rst_n), .d(p_v[N][j]), .q(out_vec[j*PW +: PW]));
        end
    endgenerate

    // ---------------- valid / tag pipeline ----------------
    tpu_delay #(.W(TW+1), .D(LAT)) u_tag (
        .clk(clk), .rst_n(rst_n),
        .d({in_valid, in_tag}),
        .q({out_valid, out_tag}));

`ifndef SYNTHESIS
    // unused right-edge / bottom-edge wires are intentional
`endif
endmodule
