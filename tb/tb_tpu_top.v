// -----------------------------------------------------------------------------
// tb_tpu_top : system-level testbench for NanoTPU
//
//   +TESTDIR=<dir>    directory produced by the Python generator containing
//                      writes.hex / checks.hex  (see sw/nanotpu/host.py)
//   +VCD              dump <dir>/wave.vcd
//   +MAXCYC=<n>       timeout in cycles (default 200,000)
//
//   Flow: reset -> replay host writes -> start -> wait for irq ->
//         read perf counters -> read back & compare every check entry ->
//         write <dir>/rtl_result.txt and print PASS / FAIL
// -----------------------------------------------------------------------------
`timescale 1ns/1ps
`include "tpu_defs.vh"

module tb_tpu_top;
    parameter N       = 8;
    parameter IMEM_AW = 9;
    parameter UB_AW   = 10;
    parameter WB_AW   = 10;
    parameter ACC_AW  = 10;
    localparam MAXW   = 1 << 20;

    reg         clk = 1'b0;
    reg         rst_n = 1'b0;
    reg         host_req = 1'b0, host_we = 1'b0;
    reg  [19:0] host_addr = 20'd0;
    reg  [31:0] host_wdata = 32'd0;
    wire [31:0] host_rdata;
    wire        host_rvalid;
    wire        irq;

    always #5 clk = ~clk;     // 100 MHz

    tpu_top #(.N(N), .IMEM_AW(IMEM_AW), .UB_AW(UB_AW), .WB_AW(WB_AW), .ACC_AW(ACC_AW)) dut (
        .clk(clk), .rst_n(rst_n),
        .host_req(host_req), .host_we(host_we), .host_addr(host_addr),
        .host_wdata(host_wdata), .host_rdata(host_rdata), .host_rvalid(host_rvalid),
        .irq(irq)
    );

    // ------------------------------------------------------------ host tasks
    task host_write(input [19:0] a, input [31:0] d);
        begin
            @(negedge clk);
            host_req = 1'b1; host_we = 1'b1; host_addr = a; host_wdata = d;
        end
    endtask

    task host_idle;
        begin
            @(negedge clk);
            host_req = 1'b0; host_we = 1'b0;
        end
    endtask

    task host_read(input [19:0] a, output [31:0] d);
        begin
            @(negedge clk);
            host_req = 1'b1; host_we = 1'b0; host_addr = a;
            @(negedge clk);
            host_req = 1'b0;
            if (!host_rvalid) begin
                $display("ERROR: host_rvalid not asserted");
                $finish;
            end
            d = host_rdata;
        end
    endtask

    // ------------------------------------------------------------ stimulus
    reg [51:0] wmem [0:MAXW-1];
    reg [51:0] cmem [0:MAXW-1];
    string     dir;
    integer    i, fd, errors, nchecks, maxcyc, cyc;
    reg [31:0] rd, status, p_cycles, p_active, p_instrs, p_stalls, p_wloads, p_id;
    real       util;

    initial begin
        if (!$value$plusargs("TESTDIR=%s", dir)) dir = "sim/tests/smoke";
        if (!$value$plusargs("MAXCYC=%d", maxcyc)) maxcyc = 200000;
        if ($test$plusargs("VCD")) begin
            $dumpfile({dir, "/wave.vcd"});
            $dumpvars(0, tb_tpu_top);
        end
        for (i = 0; i < MAXW; i = i + 1) begin wmem[i] = {52{1'b1}}; cmem[i] = {52{1'b1}}; end
        $readmemh({dir, "/writes.hex"}, wmem);
        $readmemh({dir, "/checks.hex"}, cmem);

        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        host_read({`RGN_CSR, 8'd0, `CSR_ID}, p_id);
        if (p_id !== 32'h7E5A_0001) begin $display("ERROR: bad ID %h", p_id); $finish; end

        // ---- load memories + program
        i = 0;
        while (wmem[i] !== {52{1'b1}}) begin
            host_write(wmem[i][51:32], wmem[i][31:0]);
            i = i + 1;
        end
        host_idle;
        $display("[%0t] %0d host writes done, starting core", $time, i);

        // ---- run
        host_write({`RGN_CSR, 8'd0, `CSR_CTRL}, 32'h1);
        host_idle;
        cyc = 0;
        while (!irq && cyc < maxcyc) begin
            @(posedge clk);
            cyc = cyc + 1;
        end
        if (!irq) begin
            $display("ERROR: TIMEOUT after %0d cycles", cyc);
            fd = $fopen({dir, "/rtl_result.txt"}, "w");
            $fwrite(fd, "status TIMEOUT\n");
            $fclose(fd);
            $finish;
        end

        host_read({`RGN_CSR, 8'd0, `CSR_STATUS}, status);
        host_read({`RGN_CSR, 8'd0, `CSR_CYCLES}, p_cycles);
        host_read({`RGN_CSR, 8'd0, `CSR_ACTIVE}, p_active);
        host_read({`RGN_CSR, 8'd0, `CSR_INSTRS}, p_instrs);
        host_read({`RGN_CSR, 8'd0, `CSR_STALLS}, p_stalls);
        host_read({`RGN_CSR, 8'd0, `CSR_WLOADS}, p_wloads);

        // ---- check results
        errors = 0; nchecks = 0;
        while (cmem[nchecks] !== {52{1'b1}}) begin
            host_read(cmem[nchecks][51:32], rd);
            if (rd !== cmem[nchecks][31:0]) begin
                if (errors < 10)
                    $display("  MISMATCH @%05h : got %08h expected %08h",
                             cmem[nchecks][51:32], rd, cmem[nchecks][31:0]);
                errors = errors + 1;
            end
            nchecks = nchecks + 1;
        end

        util = (p_cycles == 0) ? 0.0 : (100.0 * p_active) / p_cycles;
        $display("------------------------------------------------------------");
        $display(" test      : %0s", dir);
        $display(" N         : %0d   (%0d MACs / cycle peak)", N, N*N);
        $display(" status    : busy=%0d done=%0d error=%0d", status[0], status[1], status[2]);
        $display(" cycles    : %0d", p_cycles);
        $display(" active    : %0d  (array row-slots used: %0.1f %%)", p_active, util);
        $display(" instrs    : %0d   stalls: %0d   weight tiles: %0d", p_instrs, p_stalls, p_wloads);
        $display(" checks    : %0d   mismatches: %0d", nchecks, errors);
        $display(" RESULT    : %0s", (errors == 0 && !status[2]) ? "PASS" : "FAIL");
        $display("------------------------------------------------------------");

        fd = $fopen({dir, "/rtl_result.txt"}, "w");
        $fwrite(fd, "status %0s\ncycles %0d\nactive %0d\ninstrs %0d\nstalls %0d\nwloads %0d\nchecks %0d\nmismatches %0d\nerror %0d\n",
                (errors == 0 && !status[2]) ? "PASS" : "FAIL",
                p_cycles, p_active, p_instrs, p_stalls, p_wloads, nchecks, errors, status[2]);
        $fclose(fd);
        $finish;
    end
endmodule
