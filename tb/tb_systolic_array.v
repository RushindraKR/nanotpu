// -----------------------------------------------------------------------------
// tb_systolic_array : self-checking unit test of the N x N systolic array
//
//   * T batches of M random INT8 rows, each batch with its own random weight tile
//   * batches are streamed back-to-back (no bubble); the next tile is shifted
//     into the shadow registers WHILE the previous batch is still computing
//   * every output row is compared against a behavioural x.W reference
// -----------------------------------------------------------------------------
`timescale 1ns/1ps
module tb_systolic_array;
    parameter N = 8;
    parameter M = 4*N;   // rows per batch (reload of the next tile needs ~3N+2 cycles)
    parameter T = 4;     // number of weight tiles / batches

    reg clk = 0, rst_n = 0;
    always #5 clk = ~clk;

    reg              in_valid = 0, in_sw = 0, w_shift = 0;
    reg  [N*8-1:0]   in_vec = 0, w_row = 0;
    reg  [15:0]      in_tag = 0;
    wire             out_valid;
    wire [N*32-1:0]  out_vec;
    wire [15:0]      out_tag;

    tpu_systolic_array #(.N(N), .TW(16)) dut (
        .clk(clk), .rst_n(rst_n),
        .in_valid(in_valid), .in_sw(in_sw), .in_vec(in_vec), .in_tag(in_tag),
        .w_shift(w_shift), .w_row(w_row),
        .out_valid(out_valid), .out_vec(out_vec), .out_tag(out_tag));

    integer W [0:T-1][0:N-1][0:N-1];
    integer X [0:T*M-1][0:N-1];
    integer t, r, i, j, k, acc, errors = 0, outs = 0, seed = 42;
    integer cr, ct, cj, ck, tl;

    // ---------------- driver: weights for tile 0, then stream all batches
    task load_tile(input integer tt);
        integer kk, jj;
        begin
            for (kk = N-1; kk >= 0; kk = kk - 1) begin      // bottom row first
                @(negedge clk);
                w_shift = 1;
                for (jj = 0; jj < N; jj = jj + 1) w_row[jj*8 +: 8] = W[tt][kk][jj];
            end
            @(negedge clk) w_shift = 0;
        end
    endtask

    initial begin
        for (t = 0; t < T; t = t + 1)
            for (i = 0; i < N; i = i + 1)
                for (j = 0; j < N; j = j + 1) W[t][i][j] = $signed($random(seed)) % 128;
        for (r = 0; r < T*M; r = r + 1)
            for (i = 0; i < N; i = i + 1) X[r][i] = $signed($random(seed)) % 128;

        repeat (3) @(posedge clk); rst_n = 1;
        load_tile(0);
        fork
            begin : stream
                for (r = 0; r < T*M; r = r + 1) begin
                    @(negedge clk);
                    in_valid = 1;
                    in_sw    = (r % M == 0);
                    in_tag   = r;
                    for (i = 0; i < N; i = i + 1) in_vec[i*8 +: 8] = X[r][i];
                end
                @(negedge clk) in_valid = 0; in_sw = 0;
            end
            begin : reload       // shift tile t+1 in once tile t's switch wave has passed
                for (tl = 1; tl < T; tl = tl + 1) begin
                    wait (in_sw && in_tag == (tl-1)*M);
                    repeat (2*N) @(negedge clk);
                    load_tile(tl);
                end
            end
        join
        repeat (3*N) @(posedge clk);
        $display("tb_systolic_array N=%0d : %0d rows checked, %0d errors -> %0s",
                 N, outs, errors, (errors == 0 && outs == T*M) ? "PASS" : "FAIL");
        $finish;
    end

    initial begin #2000000; $display("tb_systolic_array N=%0d : TIMEOUT -> FAIL", N); $finish; end

    // ---------------- checker
    always @(posedge clk) if (out_valid) begin
        cr = out_tag;
        ct = cr / M;
        for (cj = 0; cj < N; cj = cj + 1) begin
            acc = 0;
            for (ck = 0; ck < N; ck = ck + 1) acc = acc + X[cr][ck] * W[ct][ck][cj];
            if ($signed(out_vec[cj*32 +: 32]) !== acc) begin
                if (errors < 5) $display("  row %0d col %0d: got %0d exp %0d", cr, cj, $signed(out_vec[cj*32 +: 32]), acc);
                errors = errors + 1;
            end
        end
        outs = outs + 1;
    end
endmodule
