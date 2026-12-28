// Phase 6D: Full RISC5 + Custom Ternary SIMD + KV-Cache BRAM + DMA SoC
`timescale 1ns / 1ps

module risc5_ternary_soc #(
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
    output wire [31:0]       pc_out,
    output wire [31:0]       mem_addr,
    output wire              mem_we,
    output wire              mem_re,
    output wire [31:0]       acc_out,
    output wire              tzskip_zero,
    output wire              dma_done
);
    wire [31:0] mem_wdata;
    wire [31:0] kv_rdata_a, kv_rdata_b;
    wire        proj_en, proj_clr;
    wire [31:0] proj_act, proj_wdata;
    wire [BUS_W-1:0] dma_wout;
    wire dma_wvalid, dma_busy;
    wire [15:0] dma_cnt;

    RISC5 u_core (
        .clk        (clk),
        .rst        (rst),
        .instr      (instr),
        .mem_rdata  (kv_rdata_a),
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

    kv_cache_bram #(.DATA_W(32), .ADDR_W(10)) u_kv (
        .clk     (clk),
        .we_a    (mem_we),
        .addr_a  (mem_addr[11:2]),
        .wdata_a (mem_wdata),
        .rdata_a (kv_rdata_a),
        .addr_b  (mem_addr[11:2] ^ 10'h001),
        .rdata_b (kv_rdata_b)
    );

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

    wire [LANES*16-1:0] act_vec = {(LANES/2){kv_rdata_b[15:0], proj_act[15:0]}};
    wire [LANES*2-1:0]  w_vec   = dma_wvalid ? dma_wout[LANES*2-1:0] : proj_wdata[LANES*2-1:0];
    wire [LANES-1:0]    nz_mask;

    ternary_simd_coproc #(.LANES(LANES), .ACT_W(16), .ACC_W(32)) u_tmac (
        .clk      (clk),
        .rst      (rst),
        .en       (proj_en | dma_wvalid),
        .clr      (proj_clr),
        .cmd      (instr[21:20]), // custom sub-opcode: TPACK/TMAC.x4/TMAC.x8/TZSKIP
        .act_vec  (act_vec),
        .w_packed (w_vec),
        .acc_out  (acc_out),
        .all_zero (tzskip_zero),
        .nz_mask  (nz_mask)
    );
endmodule
