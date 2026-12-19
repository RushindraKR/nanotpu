// -----------------------------------------------------------------------------
// tpu_controller : instruction fetch / issue + three decoupled execution engines
//
//   Front end   : FETCH -> (imem latency) -> ISSUE. Instructions are issued in
//                 order; an instruction stalls in ISSUE until its resources and
//                 data dependencies are free (simple scoreboard).
//
//   Engines (run concurrently once issued):
//     * Weight engine  (LOAD_W)   : WB -> shadow weight registers of the array
//     * Matmul engine  (MATMUL)   : UB -> systolic array -> ACC (RMW in datapath)
//                                   1-entry pending slot => back-to-back MATMULs
//                                   stream with zero bubbles
//     * Activation eng (ACTIVATE) : ACC -> activation unit -> UB
//
//   Shadow-weight state machine (double-buffered weights):
//     EMPTY/FULL --LOAD_W--> LOADING --N rows--> FULL --MATMUL.SW issued--> CLAIMED
//     CLAIMED --first row streamed--> WAVE (2N-1 cycles while the switch tag
//     sweeps diagonally through the array) --> EMPTY
//   Hence LOAD_W of tile k+1 overlaps the MATMUL of tile k.
//
//   Hazards handled:
//     * MATMUL reads UB written by ACTIVATE  -> MATMUL waits for ACT to drain
//     * ACTIVATE reads ACC written by MATMUL -> ACT waits for array + RMW drain
//     * SETQ is latched by ACT at issue time -> no hazard
//     * ACC read-after-write between consecutive rows -> bypass in datapath
// -----------------------------------------------------------------------------
`include "tpu_defs.vh"

module tpu_controller #(
    parameter N       = 8,
    parameter IMEM_AW = 9,
    parameter UB_AW   = 10,
    parameter WB_AW   = 10,
    parameter ACC_AW  = 10
) (
    input  wire                 clk,
    input  wire                 rst_n,
    // host control
    input  wire                 start,
    input  wire [15:0]          pc_start,
    input  wire                 clear,
    output reg                  busy,
    output reg                  done,
    output reg                  error,
    // instruction memory
    output wire                 imem_re,
    output wire [IMEM_AW-1:0]   imem_raddr,
    input  wire [63:0]          imem_rdata,
    // weight buffer read (weight engine)
    output reg                  wb_re,
    output reg  [WB_AW-1:0]     wb_raddr,
    // unified buffer read (matmul engine) + array sideband
    output reg                  mm_re,
    output reg  [UB_AW-1:0]     mm_raddr,
    output reg                  mm_sw,
    output reg                  mm_accf,
    output reg  [ACC_AW-1:0]    mm_acc_addr,
    input  wire                 mm_row_done,      // one ACC row written
    // accumulator read (activation engine)
    output reg                  act_re,
    output reg  [ACC_AW-1:0]    act_raddr,
    output reg  [UB_AW-1:0]     act_ub_addr,
    output reg  [15:0]          act_mult,
    output reg  [4:0]           act_shift,
    output reg                  act_relu,
    input  wire                 act_row_done,     // one UB row written
    // performance counters
    output reg  [31:0]          perf_cycles,
    output reg  [31:0]          perf_active,
    output reg  [31:0]          perf_instrs,
    output reg  [31:0]          perf_stalls,
    output reg  [31:0]          perf_wloads
);
    // ---------------------------------------------------------------- front end
    localparam F_IDLE = 2'd0, F_WAIT = 2'd1, F_ISSUE = 2'd2;
    reg  [1:0]         fstate;
    reg  [15:0]        pc;
    reg  [63:0]        ir;
    reg                ir_valid;    // ir holds a fetched, not yet issued instruction

    wire [3:0]  op    = ir[63:60];
    wire [3:0]  flags = ir[59:56];
    wire [15:0] fA    = ir[55:40];
    wire [15:0] fB    = ir[39:24];
    wire [15:0] fC    = ir[23:8];
    wire [7:0]  fD    = ir[7:0];

    // ---------------------------------------------------------------- shadow weights
    localparam SH_EMPTY = 3'd0, SH_LOADING = 3'd1, SH_FULL = 3'd2,
               SH_CLAIMED = 3'd3, SH_WAVE = 3'd4;
    localparam integer WAVE_I   = 2*N - 2;
    localparam [15:0]  WAVE_CYC = WAVE_I[15:0];
    reg  [2:0]         sh_state;
    reg  [15:0]        sh_cnt;
    reg  [15:0]        wl_k;
    reg  [WB_AW-1:0]   wl_base;
    // LOAD_W may (re)fill the shadow when it is empty, or full but not yet
    // claimed by a MATMUL (overwrite), or once the switch wave has left the array
    wire               sh_free = (sh_state == SH_EMPTY) || (sh_state == SH_FULL) ||
                                 (sh_state == SH_WAVE && sh_cnt == 16'd0);

    // ---------------------------------------------------------------- matmul engine
    reg                mc_valid;  reg [UB_AW-1:0] mc_ub;  reg [ACC_AW-1:0] mc_acc;
    reg  [15:0]        mc_left;   reg             mc_accf; reg            mc_sw;
    reg                mp_valid;  reg [UB_AW-1:0] mp_ub;  reg [ACC_AW-1:0] mp_acc;
    reg  [15:0]        mp_left;   reg             mp_accf; reg            mp_sw;
    reg  [16:0]        mm_inflight;

    // ---------------------------------------------------------------- activation engine
    reg                ac_valid;
    reg  [15:0]        ac_left;
    reg  [16:0]        act_inflight;
    reg  [15:0]        q_mult;

    // ---------------------------------------------------------------- issue logic
    wire mm_idle   = !mc_valid && !mp_valid && (mm_inflight == 17'd0);
    wire act_idle  = !ac_valid && (act_inflight == 17'd0);
    wire all_idle  = mm_idle && act_idle &&
                     (sh_state != SH_LOADING);

    wire is_mm     = (op == `OP_MATMUL);
    wire mm_sw_req = flags[`FLAG_SW];

    reg  can_issue;
    reg  bad_op;
    always @(*) begin
        can_issue = 1'b0;
        bad_op    = 1'b0;
        case (op)
            `OP_NOP    : can_issue = 1'b1;
            `OP_SETQ   : can_issue = 1'b1;
            `OP_LOADW  : can_issue = sh_free;
            `OP_MATMUL : begin
                can_issue = !mp_valid && act_idle &&
                            (!mm_sw_req || sh_state == SH_FULL);
                // a switch request with no weights ever coming is a program bug
                if (mm_sw_req && sh_state == SH_EMPTY) bad_op = 1'b1;
            end
            `OP_ACT    : can_issue = mm_idle && act_idle;
            `OP_SYNC   : can_issue = all_idle;
            `OP_HALT   : can_issue = all_idle;
            default    : bad_op    = 1'b1;
        endcase
    end

    wire do_issue = (fstate == F_ISSUE) && ir_valid && can_issue && !bad_op;
    // fetch the next instruction in the same cycle we issue (2-cycle issue loop)
    wire fetch_next = do_issue && (op != `OP_HALT);
    assign imem_re    = (fstate == F_IDLE && start) || fetch_next;
    assign imem_raddr = (fstate == F_IDLE) ? pc_start[IMEM_AW-1:0]
                                           : pc[IMEM_AW-1:0] + 1'b1;

    // ---------------------------------------------------------------- sequential
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fstate <= F_IDLE; pc <= 16'd0; ir <= 64'd0; ir_valid <= 1'b0;
            busy <= 1'b0; done <= 1'b0; error <= 1'b0;
            sh_state <= SH_EMPTY; sh_cnt <= 16'd0; wl_k <= 16'd0; wl_base <= {WB_AW{1'b0}};
            wb_re <= 1'b0; wb_raddr <= {WB_AW{1'b0}};
            mc_valid <= 1'b0; mc_ub <= {UB_AW{1'b0}}; mc_acc <= {ACC_AW{1'b0}};
            mc_left <= 16'd0; mc_accf <= 1'b0; mc_sw <= 1'b0;
            mp_valid <= 1'b0; mp_ub <= {UB_AW{1'b0}}; mp_acc <= {ACC_AW{1'b0}};
            mp_left <= 16'd0; mp_accf <= 1'b0; mp_sw <= 1'b0;
            mm_re <= 1'b0; mm_raddr <= {UB_AW{1'b0}}; mm_sw <= 1'b0; mm_accf <= 1'b0;
            mm_acc_addr <= {ACC_AW{1'b0}}; mm_inflight <= 17'd0;
            ac_valid <= 1'b0; ac_left <= 16'd0; act_inflight <= 17'd0;
            act_re <= 1'b0; act_raddr <= {ACC_AW{1'b0}}; act_ub_addr <= {UB_AW{1'b0}};
            act_mult <= 16'd0; act_shift <= 5'd0; act_relu <= 1'b0; q_mult <= 16'd1;
            perf_cycles <= 32'd0; perf_active <= 32'd0; perf_instrs <= 32'd0;
            perf_stalls <= 32'd0; perf_wloads <= 32'd0;
        end else begin
            // ---------------- defaults (single-cycle strobes)
            wb_re  <= 1'b0;
            mm_re  <= 1'b0;
            mm_sw  <= 1'b0;
            act_re <= 1'b0;

            if (clear) begin done <= 1'b0; error <= 1'b0; end

            // ---------------- front end
            case (fstate)
                F_IDLE: if (start) begin
                    fstate <= F_WAIT; pc <= pc_start; busy <= 1'b1;
                    done <= 1'b0; error <= 1'b0;
                    perf_cycles <= 32'd0; perf_active <= 32'd0; perf_instrs <= 32'd0;
                    perf_stalls <= 32'd0; perf_wloads <= 32'd0;
                end
                F_WAIT: begin               // imem read data returns this cycle
                    ir <= imem_rdata; ir_valid <= 1'b1; fstate <= F_ISSUE;
                end
                F_ISSUE: begin
                    if (bad_op) begin
                        error <= 1'b1; done <= 1'b1; busy <= 1'b0;
                        fstate <= F_IDLE; ir_valid <= 1'b0;
                    end else if (do_issue) begin
                        perf_instrs <= perf_instrs + 1'b1;
                        if (op == `OP_HALT) begin
                            done <= 1'b1; busy <= 1'b0; fstate <= F_IDLE; ir_valid <= 1'b0;
                        end else begin
                            pc <= pc + 1'b1; fstate <= F_WAIT; ir_valid <= 1'b0;
                        end
                    end else begin
                        perf_stalls <= perf_stalls + 1'b1;
                    end
                end
                default: fstate <= F_IDLE;
            endcase
            if (busy) perf_cycles <= perf_cycles + 1'b1;

            // ---------------- SETQ
            if (do_issue && op == `OP_SETQ) q_mult <= fA;

            // ---------------- weight engine / shadow state
            case (sh_state)
                SH_LOADING: begin
                    if (wl_k != N[15:0]) begin
                        wb_re    <= 1'b1;
                        wb_raddr <= wl_base + (N[WB_AW-1:0] - 1'b1) - wl_k[WB_AW-1:0];
                        wl_k     <= wl_k + 1'b1;
                    end else begin
                        // last row's data is shifted in during this cycle
                        sh_state <= SH_FULL;
                    end
                end
                SH_WAVE: if (sh_cnt != 16'd0) sh_cnt <= sh_cnt - 1'b1;
                default: ;
            endcase
            if (do_issue && op == `OP_LOADW) begin
                sh_state <= SH_LOADING; wl_k <= 16'd0; wl_base <= fA[WB_AW-1:0];
                perf_wloads <= perf_wloads + 1'b1;
            end

            // ---------------- matmul engine (current + 1 pending)
            if (mc_valid) begin
                mm_re       <= 1'b1;
                mm_raddr    <= mc_ub;
                mm_sw       <= mc_sw;
                mm_accf     <= mc_accf;
                mm_acc_addr <= mc_acc;
                perf_active <= perf_active + 1'b1;
                if (mc_sw) begin
                    sh_state <= SH_WAVE;
                    sh_cnt   <= WAVE_CYC;
                end
                mc_sw  <= 1'b0;
                mc_ub  <= mc_ub + 1'b1;
                mc_acc <= mc_acc + 1'b1;
                mc_left <= mc_left - 1'b1;
                if (mc_left == 16'd1) begin
                    if (mp_valid) begin
                        mc_valid <= 1'b1;
                        mc_ub <= mp_ub; mc_acc <= mp_acc; mc_left <= mp_left;
                        mc_accf <= mp_accf; mc_sw <= mp_sw;
                        mp_valid <= 1'b0;
                    end else begin
                        mc_valid <= 1'b0;
                    end
                end
            end else if (mp_valid) begin
                mc_valid <= 1'b1;
                mc_ub <= mp_ub; mc_acc <= mp_acc; mc_left <= mp_left;
                mc_accf <= mp_accf; mc_sw <= mp_sw;
                mp_valid <= 1'b0;
            end
            if (do_issue && is_mm && fC != 16'd0) begin
                mp_valid <= 1'b1;
                mp_ub    <= fA[UB_AW-1:0];
                mp_acc   <= fB[ACC_AW-1:0];
                mp_left  <= fC;
                mp_accf  <= flags[`FLAG_ACC];
                mp_sw    <= mm_sw_req;
                if (mm_sw_req) sh_state <= SH_CLAIMED;
            end

            case ({mc_valid, mm_row_done})
                2'b10:   mm_inflight <= mm_inflight + 1'b1;
                2'b01:   mm_inflight <= mm_inflight - 1'b1;
                default: ;
            endcase

            // ---------------- activation engine
            if (ac_valid) begin
                act_re      <= 1'b1;
                act_raddr   <= act_raddr + {{(ACC_AW-1){1'b0}}, act_re};
                act_ub_addr <= act_ub_addr + {{(UB_AW-1){1'b0}}, act_re};
                ac_left     <= ac_left - 1'b1;
                if (ac_left == 16'd1) ac_valid <= 1'b0;
            end
            if (do_issue && op == `OP_ACT && fC != 16'd0) begin
                ac_valid    <= 1'b1;
                ac_left     <= fC;
                act_raddr   <= fA[ACC_AW-1:0];
                act_ub_addr <= fB[UB_AW-1:0];
                act_shift   <= fD[4:0];
                act_relu    <= flags[`FLAG_RELU];
                act_mult    <= q_mult;
            end
            case ({ac_valid, act_row_done})
                2'b10:   act_inflight <= act_inflight + 1'b1;
                2'b01:   act_inflight <= act_inflight - 1'b1;
                default: ;
            endcase
        end
    end
endmodule
