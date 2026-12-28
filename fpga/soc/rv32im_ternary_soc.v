// Phase 6D: Matched Minimal In-Order RV32IM Softcore + Custom Ternary SIMD SoC
// For cross-ISA SoC area/DSP comparison against risc5_ternary_soc.v (0 DSP in ternary path).
`timescale 1ns / 1ps

module rv32im_ternary_soc #(
    parameter LANES = 4,
    parameter BUS_W = 32
)(
    input  wire              clk,
    input  wire              rst,
    input  wire [31:0]       instr,
    input  wire [BUS_W-1:0]  dma_rdata,
    input  wire              dma_valid,
    input  wire              dma_start,
    input  wire [15:0]       dma_len,
    output reg  [31:0]       pc_out,
    output wire [31:0]       mem_addr,
    output wire              mem_we,
    output wire              mem_re,
    output wire [31:0]       acc_out,
    output wire              tzskip_zero,
    output wire              dma_done
);
    // 32-entry RV32I register file (x0 hardwired to 0)
    reg [31:0] rf [0:31];
    wire [6:0] opcode = instr[6:0];
    wire [4:0] rd     = instr[11:7];
    wire [2:0] funct3 = instr[14:12];
    wire [4:0] rs1    = instr[19:15];
    wire [4:0] rs2    = instr[24:20];
    wire [6:0] funct7 = instr[31:25];

    wire [31:0] v1 = (rs1 == 5'd0) ? 32'd0 : rf[rs1];
    wire [31:0] v2 = (rs2 == 5'd0) ? 32'd0 : rf[rs2];
    wire [31:0] imm_i = {{20{instr[31]}}, instr[31:20]};
    wire [31:0] imm_s = {{20{instr[31]}}, instr[31:25], instr[11:7]};
    wire [31:0] imm_b = {{19{instr[31]}}, instr[31], instr[7], instr[30:25], instr[11:8], 1'b0};

    wire is_load   = (opcode == 7'b0000011);
    wire is_store  = (opcode == 7'b0100011);
    wire is_branch = (opcode == 7'b1100011);
    wire is_op     = (opcode == 7'b0110011);
    wire is_opimm  = (opcode == 7'b0010011);
    wire is_custom = (opcode == 7'b0001011); // custom-0 RISC-V opcode for TMAC/TPACK/TZSKIP

    wire [31:0] op_b = is_opimm ? imm_i : v2;
    reg [31:0] alu_y;
    always @(*) begin
        case (funct3)
            3'b000: alu_y = (is_op && funct7[5]) ? (v1 - op_b) : (v1 + op_b);
            3'b001: alu_y = v1 << op_b[4:0];
            3'b100: alu_y = v1 ^ op_b;
            3'b101: alu_y = funct7[5] ? ($signed(v1) >>> op_b[4:0]) : (v1 >> op_b[4:0]);
            3'b110: alu_y = v1 | op_b;
            3'b111: alu_y = v1 & op_b;
            default: alu_y = v1 + op_b;
        endcase
    end

    wire br_eq = (v1 == v2);
    wire br_lt = ($signed(v1) < $signed(v2));
    wire br_taken = is_branch && (
        (funct3 == 3'b000 && br_eq) ||
        (funct3 == 3'b001 && !br_eq) ||
        (funct3 == 3'b100 && br_lt) ||
        (funct3 == 3'b101 && !br_lt)
    );

    assign mem_addr = v1 + (is_store ? imm_s : imm_i);
    assign mem_we   = is_store;
    assign mem_re   = is_load;

    wire [31:0] kv_rdata_a, kv_rdata_b;
    kv_cache_bram #(.DATA_W(32), .ADDR_W(10)) u_kv (
        .clk     (clk),
        .we_a    (mem_we),
        .addr_a  (mem_addr[11:2]),
        .wdata_a (v2),
        .rdata_a (kv_rdata_a),
        .addr_b  (mem_addr[11:2] ^ 10'h001),
        .rdata_b (kv_rdata_b)
    );

    wire [BUS_W-1:0] dma_wout;
    wire dma_wvalid, dma_busy;
    wire [15:0] dma_cnt;
    dma_weight_loader #(.BUS_W(BUS_W)) u_dma (
        .clk          (clk),
        .rst          (rst),
        .start        (dma_start),
        .burst_len    (dma_len),
        .mem_rdata    (dma_rdata),
        .mem_valid    (dma_valid),
        .busy         (dma_busy),
        .done         (dma_done),
        .words_loaded (dma_cnt),
        .weight_out   (dma_wout),
        .weight_valid (dma_wvalid)
    );

    wire [LANES*16-1:0] act_vec = {(LANES/2){kv_rdata_b[15:0], v1[15:0]}};
    wire [LANES*2-1:0]  w_vec   = dma_wvalid ? dma_wout[LANES*2-1:0] : v2[LANES*2-1:0];
    wire [LANES-1:0]    nz_mask;

    ternary_simd_coproc #(.LANES(LANES), .ACT_W(16), .ACC_W(32)) u_tmac (
        .clk      (clk),
        .rst      (rst),
        .en       (is_custom | dma_wvalid),
        .clr      (is_custom & funct7[0]),
        .cmd      (funct3[1:0]),
        .act_vec  (act_vec),
        .w_packed (w_vec),
        .acc_out  (acc_out),
        .all_zero (tzskip_zero),
        .nz_mask  (nz_mask)
    );

    integer i;
    always @(posedge clk) begin
        if (rst) begin
            pc_out <= 32'd0;
            for (i = 0; i < 32; i = i + 1) rf[i] <= 32'd0;
        end else begin
            pc_out <= br_taken ? (pc_out + imm_b) : (pc_out + 32'd4);
            if ((is_op || is_opimm) && rd != 5'd0) rf[rd] <= alu_y;
            else if (is_load && rd != 5'd0)        rf[rd] <= kv_rdata_a;
        end
    end
endmodule
