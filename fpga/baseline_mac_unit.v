// Baseline MAC projection unit for Lattice ECP5 synthesis
// Standard signed 32-bit MAC path (infers MULT18X18D DSP blocks in Yosys synth_ecp5).

`timescale 1ns / 1ps

module baseline_mac_unit (
    input  wire        clk,
    input  wire        rst,
    input  wire        en,
    input  wire        clr,
    input  wire [31:0] act_in,
    input  wire [31:0] w_in,
    output reg  [31:0] acc_out
);
    wire signed [31:0] act_s = act_in;
    wire signed [31:0] w_s   = w_in;
    // Signed 32x32 -> low 32 bits (maps to MULT18X18D DSP slices on ECP5)
    wire signed [31:0] prod  = act_s * w_s;

    always @(posedge clk) begin
        if (rst || clr) begin
            acc_out <= 32'sd0;
        end else if (en) begin
            acc_out <= acc_out + prod;
        end
    end
endmodule
