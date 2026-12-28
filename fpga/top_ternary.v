// Matched top-level wrapper: RISC5 core + ternary MatMul-free projection unit

`timescale 1ns / 1ps

module top_ternary (
    input  wire        clk,
    input  wire        rst,
    input  wire [31:0] instr,
    input  wire [31:0] mem_rdata,
    output wire [31:0] pc_out,
    output wire [31:0] mem_addr,
    output wire [31:0] mem_wdata,
    output wire        mem_we,
    output wire        mem_re,
    output wire [31:0] acc_out
);
    wire        proj_en;
    wire        proj_clr;
    wire [31:0] proj_act;
    wire [31:0] proj_wdata;

    RISC5 u_core (
        .clk        (clk),
        .rst        (rst),
        .instr      (instr),
        .mem_rdata  (mem_rdata),
        .pc_out     (pc_out),
        .mem_addr   (mem_addr),
        .mem_wdata  (mem_wdata),
        .mem_we     (mem_we),
        .mem_re     (mem_re),
        .proj_en    (proj_en),
        .proj_act   (proj_act),
        .proj_wdata (proj_wdata),
        .proj_clr   (proj_clr)
    );

    ternary_proj_unit u_tern (
        .clk     (clk),
        .rst     (rst),
        .en      (proj_en),
        .clr     (proj_clr),
        .act_in  (proj_act),
        .w_in    (proj_wdata),
        .acc_out (acc_out)
    );
endmodule
