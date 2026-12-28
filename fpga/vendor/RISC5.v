// Minimal faithful 32-bit Project Oberon RISC5 decode/execute subset
// Clean-room Verilog model matching the RISC5 instruction encoding in
// emulator/oberon-risc-emu/src/risc.c (commit 26c8ac5737c71811803c87ad51f1f0d6e62e71fe).
// Attribution: Architecture specification per Niklaus Wirth, Project Oberon (2013).
// License: MIT (for this clean-room minimal synthesis subset).

`timescale 1ns / 1ps

module RISC5 (
    input  wire        clk,
    input  wire        rst,
    input  wire [31:0] instr,
    input  wire [31:0] mem_rdata,
    output wire [31:0] pc_out,
    output wire [31:0] mem_addr,
    output wire [31:0] mem_wdata,
    output wire        mem_we,
    output wire        mem_re,
    // Projection datapath handshake interface
    output wire        proj_en,
    output wire [31:0] proj_act,
    output wire [31:0] proj_wdata,
    output wire        proj_clr
);
    reg [31:0] pc;
    reg [31:0] regs [0:15];
    reg        flag_n, flag_z, flag_c, flag_v;

    // Decode RISC5 instruction fields
    wire pbit = instr[31];
    wire qbit = instr[30];
    wire ubit = instr[29];
    wire vbit = instr[28];

    wire [3:0] ra = instr[27:24];
    wire [3:0] rb = instr[23:20];
    wire [3:0] op = instr[19:16];
    wire [3:0] rc = instr[3:0];
    wire [15:0] imm16 = instr[15:0];
    wire [19:0] off20 = instr[19:0];
    wire [23:0] off24 = instr[23:0];

    wire [31:0] b_val = regs[rb];
    wire [31:0] c_val = (!qbit) ? regs[rc] :
                        (!vbit) ? {16'h0000, imm16} : {16'hFFFF, imm16};

    // Core ALU operations (no multiplier inside minimal core; projections use external unit)
    reg [31:0] alu_res;
    reg        alu_c, alu_v;
    always @(*) begin
        alu_res = 32'd0;
        alu_c   = flag_c;
        alu_v   = flag_v;
        case (op)
            4'd0: alu_res = ubit ? (qbit ? {c_val[15:0], 16'h0000} : c_val) : c_val; // MOV
            4'd1: alu_res = b_val << c_val[4:0];                                      // LSL
            4'd2: alu_res = $signed(b_val) >>> c_val[4:0];                            // ASR
            4'd3: alu_res = (b_val >> c_val[4:0]) | (b_val << (-c_val[4:0]));        // ROR
            4'd4: alu_res = b_val & c_val;                                            // AND
            4'd5: alu_res = b_val & ~c_val;                                           // ANN
            4'd6: alu_res = b_val | c_val;                                            // IOR
            4'd7: alu_res = b_val ^ c_val;                                            // XOR
            4'd8: begin                                                               // ADD
                {alu_c, alu_res} = {1'b0, b_val} + {1'b0, c_val} + (ubit ? {32'd0, flag_c} : 33'd0);
                alu_v = (~(b_val[31] ^ c_val[31])) & (alu_res[31] ^ b_val[31]);
            end
            4'd9: begin                                                               // SUB
                {alu_c, alu_res} = {1'b0, b_val} - {1'b0, c_val} - (ubit ? {32'd0, flag_c} : 33'd0);
                alu_v = (b_val[31] ^ c_val[31]) & (alu_res[31] ^ b_val[31]);
            end
            default: alu_res = b_val + c_val;
        endcase
    end

    // Memory signals (p=1, q=0)
    wire is_reg = ~pbit;
    wire is_mem = pbit & ~qbit;
    wire is_br  = pbit & qbit;

    wire [31:0] mem_off = {{12{off20[19]}}, off20};
    assign mem_addr  = b_val + mem_off;
    assign mem_wdata = regs[ra];
    assign mem_we    = is_mem & ubit;
    assign mem_re    = is_mem & ~ubit;

    // Branch condition evaluation (p=1, q=1)
    reg br_cond;
    always @(*) begin
        case (instr[26:24])
            3'd0: br_cond = flag_n;
            3'd1: br_cond = flag_z;
            3'd2: br_cond = flag_c;
            3'd3: br_cond = flag_v;
            3'd4: br_cond = flag_c | flag_z;
            3'd5: br_cond = flag_n ^ flag_v;
            3'd6: br_cond = (flag_n ^ flag_v) | flag_z;
            3'd7: br_cond = 1'b1;
        endcase
    end
    wire br_taken = is_br & (instr[27] ^ br_cond);

    // Projection unit control mapped to reserved MUL opcode (op==4'd10) for apples-to-apples hook
    assign proj_en    = is_reg & (op == 4'd10);
    assign proj_clr   = is_reg & (op == 4'd10) & ubit;
    assign proj_act   = b_val;
    assign proj_wdata = c_val;

    assign pc_out = pc;

    integer i;
    always @(posedge clk) begin
        if (rst) begin
            pc     <= 32'h0000_0000;
            flag_n <= 1'b0;
            flag_z <= 1'b1;
            flag_c <= 1'b0;
            flag_v <= 1'b0;
            for (i = 0; i < 16; i = i + 1) begin
                regs[i] <= 32'd0;
            end
        end else begin
            if (br_taken) begin
                if (vbit) regs[15] <= (pc + 32'd1) << 2;
                pc <= ubit ? (pc + 32'd1 + {{8{off24[23]}}, off24}) : (regs[rc] >> 2);
            end else begin
                pc <= pc + 32'd1;
            end

            if (is_reg && op != 4'd10) begin
                regs[ra] <= alu_res;
                flag_n   <= alu_res[31];
                flag_z   <= (alu_res == 32'd0);
                if (op == 4'd8 || op == 4'd9) begin
                    flag_c <= alu_c;
                    flag_v <= alu_v;
                end
            end else if (mem_re) begin
                regs[ra] <= mem_rdata;
                flag_n   <= mem_rdata[31];
                flag_z   <= (mem_rdata == 32'd0);
            end
        end
    end
endmodule
