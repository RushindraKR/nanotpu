// -----------------------------------------------------------------------------
// tpu_defs.vh : shared ISA / address-map constants for the NanoTPU
// -----------------------------------------------------------------------------
`ifndef TPU_DEFS_VH
`define TPU_DEFS_VH

// ---- Instruction word (64 bit) ---------------------------------------------
//  63..60  opcode
//  59..56  flags
//  55..40  field A (16b)
//  39..24  field B (16b)
//  23..8   field C (16b)
//   7..0   field D (8b)
`define OP_NOP      4'h0
`define OP_LOADW    4'h1   // A=wb_addr                       : fill shadow weights
`define OP_MATMUL   4'h2   // A=ub_addr B=acc_addr C=rows     : flags {SW,ACC}
`define OP_ACT      4'h3   // A=acc_addr B=ub_addr C=rows D=shift : flags {RELU}
`define OP_SETQ     4'h4   // A=requant multiplier (u16)
`define OP_SYNC     4'h5   // barrier: wait until every engine is idle
`define OP_HALT     4'hF

`define FLAG_ACC    0      // MATMUL : accumulate into ACC instead of overwrite
`define FLAG_SW     1      // MATMUL : switch to freshly loaded (shadow) weights
`define FLAG_RELU   0      // ACT    : apply ReLU

// ---- Host address map (32-bit word addresses, region = addr[19:16]) ---------
`define RGN_CSR     4'h0
`define RGN_IMEM    4'h1
`define RGN_UB      4'h2
`define RGN_WB      4'h3
`define RGN_ACC     4'h4

`define CSR_CTRL     8'h00  // W: bit0 start, bit1 clear done/error
`define CSR_STATUS   8'h01  // R: bit0 busy, bit1 done, bit2 error
`define CSR_PCSTART  8'h02  // RW: program start address
`define CSR_CYCLES   8'h03  // R : busy cycles
`define CSR_ACTIVE   8'h04  // R : cycles a valid row entered the array
`define CSR_INSTRS   8'h05  // R : instructions retired (dispatched)
`define CSR_STALLS   8'h06  // R : cycles the issue stage was stalled
`define CSR_PARAMS   8'h07  // R : {8'd0, ub_aw, acc_aw, N}
`define CSR_WLOADS   8'h08  // R : weight tiles loaded
`define CSR_ID       8'h0F  // R : 0x7E5A_0001

`endif
