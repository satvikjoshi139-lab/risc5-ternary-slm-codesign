// Phase 6D: Dual-Port KV-Cache & Scratchpad BRAM (infers DP16KD on Lattice ECP5)
`timescale 1ns / 1ps

module kv_cache_bram #(
    parameter DATA_W = 32,
    parameter ADDR_W = 10   // 1024 words = 4 KB bank (fits cleanly on ECP5-25K)
)(
    input  wire              clk,
    input  wire              we_a,
    input  wire [ADDR_W-1:0] addr_a,
    input  wire [DATA_W-1:0] wdata_a,
    output reg  [DATA_W-1:0] rdata_a,
    input  wire [ADDR_W-1:0] addr_b,
    output reg  [DATA_W-1:0] rdata_b
);
    reg [DATA_W-1:0] mem [0:(1<<ADDR_W)-1];

    always @(posedge clk) begin
        if (we_a) begin
            mem[addr_a] <= wdata_a;
        end
        rdata_a <= mem[addr_a];
    end

    always @(posedge clk) begin
        rdata_b <= mem[addr_b];
    end
endmodule
