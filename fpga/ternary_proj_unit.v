// Ternary MatMul-free projection unit for Lattice ECP5 synthesis
// Unpacks 2-bit {-1, 0, +1} weights (00->0, 01->+1, 10->-1) and performs
// conditional ADD / SUB / skip accumulation with ZERO multipliers and ZERO DSPs.

`timescale 1ns / 1ps

module ternary_proj_unit (
    input  wire        clk,
    input  wire        rst,
    input  wire        en,
    input  wire        clr,
    input  wire [31:0] act_in,
    input  wire [31:0] w_in,     // low 2 bits hold packed ternary weight: 00=0, 01=+1, 10=-1
    output reg  [31:0] acc_out
);
    wire [1:0] code = w_in[1:0];
    wire signed [31:0] act_s = act_in;
    wire is_pos = (code == 2'b01);
    wire is_neg = (code == 2'b10);

    // Pure conditional add/subtract/skip (no '*' operator anywhere)
    wire signed [31:0] next_acc =
        is_pos ? ($signed(acc_out) + act_s) :
        is_neg ? ($signed(acc_out) - act_s) :
                 $signed(acc_out);

    always @(posedge clk) begin
        if (rst || clr) begin
            acc_out <= 32'sd0;
        end else if (en) begin
            acc_out <= next_acc;
        end
    end
endmodule
