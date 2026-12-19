// -----------------------------------------------------------------------------
// tpu_activation : vector post-processing unit (N lanes, 2-stage pipeline)
//
//   For each lane:   y = sat_int8( ReLU?( round( acc * M / 2^S ) ) )
//     acc : INT32 accumulator value (already includes bias if pre-loaded)
//     M   : UINT16 requantisation multiplier   (from SETQ)
//     S   : 0..31 right shift                   (from ACT instruction)
//   Rounding is round-half-up: add 2^(S-1) before the arithmetic shift.
//   This is the standard fixed-point requantisation used by INT8 inference
//   (TFLite / gemmlowp style), so the hardware result is bit-exact with the
//   Python golden model.
// -----------------------------------------------------------------------------
module tpu_activation #(
    parameter N  = 8,
    parameter PW = 32,
    parameter OW = 8,
    parameter TW = 1
) (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              in_valid,
    input  wire [N*PW-1:0]   in_vec,
    input  wire [TW-1:0]     in_tag,
    input  wire [15:0]       mult,
    input  wire [4:0]        shift,
    input  wire              relu,
    output reg               out_valid,
    output reg  [N*OW-1:0]   out_vec,
    output reg  [TW-1:0]     out_tag
);
    localparam XW = PW + 18;   // product (PW+17) plus rounding headroom

    // ---------------- stage 1: multiply ----------------
    reg  signed [XW-1:0] prod_q [0:N-1];
    reg                  v1;
    reg  [TW-1:0]        t1;
    reg  [4:0]           s1;
    reg                  r1;

    wire signed [16:0]   mult_s = {1'b0, mult};

    integer l;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1 <= 1'b0; t1 <= {TW{1'b0}}; s1 <= 5'd0; r1 <= 1'b0;
            for (l = 0; l < N; l = l + 1) prod_q[l] <= {XW{1'b0}};
        end else begin
            v1 <= in_valid;
            t1 <= in_tag;
            s1 <= shift;
            r1 <= relu;
            for (l = 0; l < N; l = l + 1)
                prod_q[l] <= $signed(in_vec[l*PW +: PW]) * mult_s;
        end
    end

    // ---------------- stage 2: round, shift, relu, saturate ----------------
    wire signed [XW-1:0] rnd = (s1 == 5'd0) ? {XW{1'b0}}
                                            : ({{(XW-1){1'b0}}, 1'b1} << (s1 - 5'd1));
    localparam signed [XW-1:0] QMAX = (1 <<< (OW-1)) - 1;
    localparam signed [XW-1:0] QMIN = -(1 <<< (OW-1));

    reg  signed [XW-1:0] shifted;
    reg  [N*OW-1:0]      sat_vec;
    always @(*) begin
        sat_vec = {(N*OW){1'b0}};
        shifted = {XW{1'b0}};
        for (l = 0; l < N; l = l + 1) begin
            shifted = (prod_q[l] + rnd) >>> s1;
            if (r1 && shifted < 0)       sat_vec[l*OW +: OW] = {OW{1'b0}};
            else if (shifted > QMAX)     sat_vec[l*OW +: OW] = QMAX[OW-1:0];
            else if (shifted < QMIN)     sat_vec[l*OW +: OW] = QMIN[OW-1:0];
            else                         sat_vec[l*OW +: OW] = shifted[OW-1:0];
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            out_tag   <= {TW{1'b0}};
            out_vec   <= {(N*OW){1'b0}};
        end else begin
            out_valid <= v1;
            out_tag   <= t1;
            out_vec   <= sat_vec;
        end
    end
endmodule
