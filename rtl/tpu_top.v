// -----------------------------------------------------------------------------
// tpu_top : NanoTPU - a TPU-style INT8 inference accelerator
//
//   +--------+   host bus (32b)   +-----------------------------------------+
//   |  Host  |<------------------>|  CSRs  IMEM  UB  WB  ACC (memory mapped)|
//   +--------+                    +-----------------------------------------+
//
//   IMEM (64b instr) -> controller -> { weight engine, matmul engine, act engine }
//   WB  --(LOAD_W)-->  shadow weights of N x N systolic array
//   UB  --(MATMUL)-->  systolic array --> ACC read-modify-write (INT32)
//   ACC --(ACTIVATE)-> requant / ReLU / saturate --> UB (INT8)
//
//   The host may only access IMEM/UB/WB/ACC while STATUS.busy == 0.
//   Read data returns with host_rvalid one cycle after the request.
// -----------------------------------------------------------------------------
`include "tpu_defs.vh"

module tpu_top #(
    parameter N       = 8,     // systolic array dimension (multiple of 4)
    parameter IMEM_AW = 9,     // 512 instructions
    parameter UB_AW   = 10,    // 1024 x (N x INT8)
    parameter WB_AW   = 10,    // 1024 x (N x INT8)
    parameter ACC_AW  = 10     // 1024 x (N x INT32)
) (
    input  wire        clk,
    input  wire        rst_n,
    // host bus
    input  wire        host_req,
    input  wire        host_we,
    input  wire [19:0] host_addr,
    input  wire [31:0] host_wdata,
    output reg  [31:0] host_rdata,
    output reg         host_rvalid,
    // interrupt (level, = STATUS.done)
    output wire        irq
);
    localparam integer CPR_I = N / 4;  // 32-bit chunks per UB/WB row
    localparam [15:0]  CPR   = CPR_I[15:0];
    localparam integer N_I   = N;
    localparam [15:0]  N16   = N_I[15:0];

    // ================================================================ host decode
    wire [3:0]  h_rgn  = host_addr[19:16];
    wire [15:0] h_off  = host_addr[15:0];
    wire        h_wr   = host_req &  host_we;
    wire        h_rd   = host_req & ~host_we;

    wire        busy, done, error;

    reg  [15:0] csr_pcstart;
    wire        ctl_start = h_wr && h_rgn == `RGN_CSR && h_off[7:0] == `CSR_CTRL && host_wdata[0] && !busy;
    wire        ctl_clear = h_wr && h_rgn == `RGN_CSR && h_off[7:0] == `CSR_CTRL && host_wdata[1];

    always @(posedge clk or negedge rst_n)
        if (!rst_n) csr_pcstart <= 16'd0;
        else if (h_wr && h_rgn == `RGN_CSR && h_off[7:0] == `CSR_PCSTART) csr_pcstart <= host_wdata[15:0];

    // host memory accesses are only honoured while the core is idle
    wire h_mem_ok = !busy;

    // ================================================================ controller
    wire                imem_re;   wire [IMEM_AW-1:0] imem_raddr;  wire [63:0] imem_rdata;
    wire                wb_re_c;   wire [WB_AW-1:0]   wb_raddr_c;
    wire                mm_re;     wire [UB_AW-1:0]   mm_raddr;
    wire                mm_sw, mm_accf;  wire [ACC_AW-1:0] mm_acc_addr;
    wire                act_re;    wire [ACC_AW-1:0]  act_raddr;  wire [UB_AW-1:0] act_ub_addr;
    wire [15:0]         act_mult;  wire [4:0] act_shift;  wire act_relu;
    wire                mm_row_done, act_row_done;
    wire [31:0]         perf_cycles, perf_active, perf_instrs, perf_stalls, perf_wloads;

    tpu_controller #(.N(N), .IMEM_AW(IMEM_AW), .UB_AW(UB_AW), .WB_AW(WB_AW), .ACC_AW(ACC_AW)) u_ctrl (
        .clk(clk), .rst_n(rst_n),
        .start(ctl_start), .pc_start(csr_pcstart), .clear(ctl_clear),
        .busy(busy), .done(done), .error(error),
        .imem_re(imem_re), .imem_raddr(imem_raddr), .imem_rdata(imem_rdata),
        .wb_re(wb_re_c), .wb_raddr(wb_raddr_c),
        .mm_re(mm_re), .mm_raddr(mm_raddr), .mm_sw(mm_sw), .mm_accf(mm_accf),
        .mm_acc_addr(mm_acc_addr), .mm_row_done(mm_row_done),
        .act_re(act_re), .act_raddr(act_raddr), .act_ub_addr(act_ub_addr),
        .act_mult(act_mult), .act_shift(act_shift), .act_relu(act_relu),
        .act_row_done(act_row_done),
        .perf_cycles(perf_cycles), .perf_active(perf_active), .perf_instrs(perf_instrs),
        .perf_stalls(perf_stalls), .perf_wloads(perf_wloads)
    );
    assign irq = done;

    // ================================================================ IMEM (64b, 2 lanes of 32b)
    wire h_imem = h_mem_ok && h_rgn == `RGN_IMEM;
    tpu_sram #(.LANES(2), .LANE_W(32), .AW(IMEM_AW)) u_imem (
        .clk   (clk),
        .we    ({2{h_wr & h_imem}} & (h_off[0] ? 2'b10 : 2'b01)),
        .waddr (h_off[IMEM_AW:1]),
        .wdata ({host_wdata, host_wdata}),
        .re    (busy ? imem_re : (imem_re | (h_rd & h_imem))),
        .raddr (imem_re ? imem_raddr : h_off[IMEM_AW:1]),
        .rdata (imem_rdata)
    );

    // ================================================================ WB (N x INT8)
    wire               h_wb     = h_mem_ok && h_rgn == `RGN_WB;
    wire [15:0]        h_row8   = h_off / CPR;
    wire [15:0]        h_chunk8 = h_off % CPR;
    wire [N-1:0]       h_lane8_we = {{(N-4){1'b0}}, 4'hF} << (h_chunk8 * 4);
    wire [N*8-1:0]     h_wdata8 = {CPR{host_wdata}};
    wire [N*8-1:0]     wb_rdata;

    tpu_sram #(.LANES(N), .LANE_W(8), .AW(WB_AW)) u_wb (
        .clk   (clk),
        .we    ((h_wr & h_wb) ? h_lane8_we : {N{1'b0}}),
        .waddr (h_row8[WB_AW-1:0]),
        .wdata (h_wdata8),
        .re    (wb_re_c | (h_rd & h_wb)),
        .raddr (busy ? wb_raddr_c : h_row8[WB_AW-1:0]),
        .rdata (wb_rdata)
    );

    // ================================================================ UB (N x INT8)
    wire               h_ub = h_mem_ok && h_rgn == `RGN_UB;
    wire [N*8-1:0]     ub_rdata;
    wire               act_out_valid;
    wire [N*8-1:0]     act_out_vec;
    wire [UB_AW-1:0]   act_out_addr;

    tpu_sram #(.LANES(N), .LANE_W(8), .AW(UB_AW)) u_ub (
        .clk   (clk),
        .we    (busy ? {N{act_out_valid}} : ((h_wr & h_ub) ? h_lane8_we : {N{1'b0}})),
        .waddr (busy ? act_out_addr : h_row8[UB_AW-1:0]),
        .wdata (busy ? act_out_vec  : h_wdata8),
        .re    (mm_re | (h_rd & h_ub)),
        .raddr (busy ? mm_raddr : h_row8[UB_AW-1:0]),
        .rdata (ub_rdata)
    );
    assign act_row_done = act_out_valid;

    // ================================================================ weight shift (1 cycle after WB read)
    reg wb_re_d;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) wb_re_d <= 1'b0; else wb_re_d <= wb_re_c;

    // ================================================================ systolic array
    localparam MTW = ACC_AW + 1;   // tag = {accumulate, acc address}
    reg                 arr_in_valid, arr_in_sw;
    reg  [MTW-1:0]      arr_in_tag;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            arr_in_valid <= 1'b0; arr_in_sw <= 1'b0; arr_in_tag <= {MTW{1'b0}};
        end else begin
            arr_in_valid <= mm_re;
            arr_in_sw    <= mm_sw;
            arr_in_tag   <= {mm_accf, mm_acc_addr};
        end
    end

    wire                arr_out_valid;
    wire [N*32-1:0]     arr_out_vec;
    wire [MTW-1:0]      arr_out_tag;

    tpu_systolic_array #(.N(N), .AW(8), .PW(32), .TW(MTW)) u_array (
        .clk(clk), .rst_n(rst_n),
        .in_valid(arr_in_valid), .in_sw(arr_in_sw), .in_vec(ub_rdata), .in_tag(arr_in_tag),
        .w_shift(wb_re_d), .w_row(wb_rdata),
        .out_valid(arr_out_valid), .out_vec(arr_out_vec), .out_tag(arr_out_tag)
    );

    // ================================================================ accumulator RMW
    wire                o_accf = arr_out_tag[ACC_AW];
    wire [ACC_AW-1:0]   o_addr = arr_out_tag[ACC_AW-1:0];

    reg                 s1_valid, s1_accf, s1_byp;
    reg  [ACC_AW-1:0]   s1_addr;
    reg  [N*32-1:0]     s1_vec, s1_bypdata;
    wire [N*32-1:0]     acc_rdata;
    wire [N*32-1:0]     s1_base = s1_byp ? s1_bypdata : acc_rdata;
    reg  [N*32-1:0]     s1_sum;
    integer l;
    always @(*) begin
        for (l = 0; l < N; l = l + 1)
            s1_sum[l*32 +: 32] = s1_accf ? (s1_base[l*32 +: 32] + s1_vec[l*32 +: 32])
                                         :  s1_vec[l*32 +: 32];
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid <= 1'b0; s1_accf <= 1'b0; s1_byp <= 1'b0;
            s1_addr <= {ACC_AW{1'b0}}; s1_vec <= {(N*32){1'b0}}; s1_bypdata <= {(N*32){1'b0}};
        end else begin
            s1_valid   <= arr_out_valid;
            s1_accf    <= o_accf;
            s1_addr    <= o_addr;
            s1_vec     <= arr_out_vec;
            // read-after-write forwarding: the row being written right now is the
            // one we are about to read -> SRAM would return stale data
            s1_byp     <= s1_valid && (s1_addr == o_addr);
            s1_bypdata <= s1_sum;
        end
    end
    assign mm_row_done = s1_valid;

    // ACC host lane decode (one INT32 per host word)
    wire               h_acc     = h_mem_ok && h_rgn == `RGN_ACC;
    wire [15:0]        h_row32   = h_off / N16;
    wire [15:0]        h_lane32  = h_off % N16;
    wire [N-1:0]       h_lane32_we = {{(N-1){1'b0}}, 1'b1} << h_lane32;

    tpu_sram #(.LANES(N), .LANE_W(32), .AW(ACC_AW)) u_acc (
        .clk   (clk),
        .we    (busy ? {N{s1_valid}} : ((h_wr & h_acc) ? h_lane32_we : {N{1'b0}})),
        .waddr (busy ? s1_addr : h_row32[ACC_AW-1:0]),
        .wdata (busy ? s1_sum  : {N{host_wdata}}),
        .re    ((arr_out_valid & o_accf) | act_re | (h_rd & h_acc)),
        .raddr (!busy ? h_row32[ACC_AW-1:0] : (act_re ? act_raddr : o_addr)),
        .rdata (acc_rdata)
    );

    // ================================================================ activation unit
    reg               act_in_valid;
    reg [UB_AW-1:0]   act_in_tag;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) begin act_in_valid <= 1'b0; act_in_tag <= {UB_AW{1'b0}}; end
        else        begin act_in_valid <= act_re; act_in_tag <= act_ub_addr; end

    tpu_activation #(.N(N), .PW(32), .OW(8), .TW(UB_AW)) u_act (
        .clk(clk), .rst_n(rst_n),
        .in_valid(act_in_valid), .in_vec(acc_rdata), .in_tag(act_in_tag),
        .mult(act_mult), .shift(act_shift), .relu(act_relu),
        .out_valid(act_out_valid), .out_vec(act_out_vec), .out_tag(act_out_addr)
    );

    // ================================================================ host read-back
    reg  [3:0]  rd_rgn;
    reg  [15:0] rd_off;
    reg         rd_pend;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin rd_rgn <= 4'd0; rd_off <= 16'd0; rd_pend <= 1'b0; end
        else begin rd_rgn <= h_rgn; rd_off <= h_off; rd_pend <= h_rd; end
    end

    reg [31:0] csr_rdata;
    always @(*) begin
        case (rd_off[7:0])
            `CSR_STATUS  : csr_rdata = {29'd0, error, done, busy};
            `CSR_PCSTART : csr_rdata = {16'd0, csr_pcstart};
            `CSR_CYCLES  : csr_rdata = perf_cycles;
            `CSR_ACTIVE  : csr_rdata = perf_active;
            `CSR_INSTRS  : csr_rdata = perf_instrs;
            `CSR_STALLS  : csr_rdata = perf_stalls;
            `CSR_PARAMS  : csr_rdata = {8'd0, UB_AW[7:0], ACC_AW[7:0], N[7:0]};
            `CSR_WLOADS  : csr_rdata = perf_wloads;
            `CSR_ID      : csr_rdata = 32'h7E5A_0001;
            default      : csr_rdata = 32'd0;
        endcase
    end

    wire [15:0] rd_chunk8 = rd_off % CPR;
    wire [15:0] rd_lane32 = rd_off % N16;

    always @(*) begin
        host_rvalid = rd_pend;
        case (rd_rgn)
            `RGN_CSR  : host_rdata = csr_rdata;
            `RGN_IMEM : host_rdata = rd_off[0] ? imem_rdata[63:32] : imem_rdata[31:0];
            `RGN_UB   : host_rdata = ub_rdata[rd_chunk8*32 +: 32];
            `RGN_WB   : host_rdata = wb_rdata[rd_chunk8*32 +: 32];
            `RGN_ACC  : host_rdata = acc_rdata[rd_lane32*32 +: 32];
            default   : host_rdata = 32'd0;
        endcase
    end
endmodule
