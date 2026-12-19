// -----------------------------------------------------------------------------
// tpu_delay : W-bit wide, D-cycle shift-register delay line (D may be 0)
// -----------------------------------------------------------------------------
module tpu_delay #(
    parameter W = 8,
    parameter D = 1
) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire [W-1:0] d,
    output wire [W-1:0] q
);
    generate
        if (D == 0) begin : g_wire
            assign q = d;
        end else begin : g_regs
            reg [W-1:0] stage [0:D-1];
            integer k;
            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    for (k = 0; k < D; k = k + 1) stage[k] <= {W{1'b0}};
                end else begin
                    stage[0] <= d;
                    for (k = 1; k < D; k = k + 1) stage[k] <= stage[k-1];
                end
            end
            assign q = stage[D-1];
        end
    endgenerate
endmodule
