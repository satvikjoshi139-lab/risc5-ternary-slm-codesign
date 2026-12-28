// Phase 6D: Streaming DMA Loader for 2-bit Packed Ternary Weights
`timescale 1ns / 1ps

module dma_weight_loader #(
    parameter BUS_W = 32
)(
    input  wire             clk,
    input  wire             rst,
    input  wire             start,
    input  wire [15:0]      burst_len,
    input  wire [BUS_W-1:0] mem_rdata,
    input  wire             mem_valid,
    output reg              busy,
    output reg              done,
    output reg  [15:0]      words_loaded,
    output reg  [BUS_W-1:0] weight_out,
    output reg              weight_valid
);
    always @(posedge clk) begin
        if (rst) begin
            busy         <= 1'b0;
            done         <= 1'b0;
            words_loaded <= 16'd0;
            weight_out   <= {BUS_W{1'b0}};
            weight_valid <= 1'b0;
        end else begin
            done         <= 1'b0;
            weight_valid <= 1'b0;
            if (start && !busy) begin
                busy         <= 1'b1;
                words_loaded <= 16'd0;
            end else if (busy && mem_valid) begin
                weight_out   <= mem_rdata;
                weight_valid <= 1'b1;
                words_loaded <= words_loaded + 16'd1;
                if (words_loaded + 16'd1 >= burst_len) begin
                    busy <= 1'b0;
                    done <= 1'b1;
                end
            end
        end
    end
endmodule
