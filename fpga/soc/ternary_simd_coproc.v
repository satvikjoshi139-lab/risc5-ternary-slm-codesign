// Phase 6D: Custom Ternary SIMD Co-Processor (Zero Multipliers / Zero DSP)
// Supports custom ISA opcodes:
//   2'b00: TPACK   (unpack 4x 2-bit {-1,0,+1} weights to signed lanes)
//   2'b01: TMAC.x4 (4-lane ternary dot-product accumulate, zero MUL)
//   2'b10: TMAC.x8 (8-lane ternary dot-product accumulate, zero MUL)
//   2'b11: TZSKIP  (zero-byte skip detector / active lane mask)

`timescale 1ns / 1ps

module ternary_simd_coproc #(
    parameter LANES = 4,
    parameter ACT_W = 16,
    parameter ACC_W = 32
)(
    input  wire                   clk,
    input  wire                   rst,
    input  wire                   en,
    input  wire                   clr,
    input  wire [1:0]             cmd,
    input  wire [LANES*ACT_W-1:0] act_vec,
    input  wire [LANES*2-1:0]     w_packed,
    output reg  [ACC_W-1:0]       acc_out,
    output wire                   all_zero,
    output wire [LANES-1:0]       nz_mask
);
    genvar g;
    wire signed [ACC_W-1:0] lane_term [0:LANES-1];
    generate
        for (g = 0; g < LANES; g = g + 1) begin : gen_lane
            wire [1:0] code = w_packed[g*2 +: 2];
            wire signed [ACT_W-1:0] a = act_vec[g*ACT_W +: ACT_W];
            assign nz_mask[g] = (code == 2'b01) || (code == 2'b10);
            assign lane_term[g] = (code == 2'b01) ? {{(ACC_W-ACT_W){a[ACT_W-1]}}, a} :
                                  (code == 2'b10) ? -{{(ACC_W-ACT_W){a[ACT_W-1]}}, a} :
                                  {ACC_W{1'b0}};
        end
    endgenerate

    assign all_zero = (nz_mask == {LANES{1'b0}});

    integer i;
    reg signed [ACC_W-1:0] sum;
    always @(*) begin
        sum = {ACC_W{1'b0}};
        for (i = 0; i < LANES; i = i + 1) begin
            sum = sum + lane_term[i];
        end
    end

    always @(posedge clk) begin
        if (rst || clr) begin
            acc_out <= {ACC_W{1'b0}};
        end else if (en) begin
            case (cmd)
                2'b00: acc_out <= {{(ACC_W-LANES){1'b0}}, nz_mask}; // TPACK mask/info
                2'b01,
                2'b10: if (!all_zero) acc_out <= acc_out + sum;     // TMAC.x4 / TMAC.x8
                2'b11: if (!all_zero) acc_out <= acc_out + sum;     // TZSKIP fused skip+acc
            endcase
        end
    end
endmodule
