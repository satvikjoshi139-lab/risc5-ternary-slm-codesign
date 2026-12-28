# Table 12: Microarchitectural DSE Pareto Frontier & SOTA Comparison

Co-processor `LUT4`/`FF`/`DSP` counts measured directly via **Yosys `0.72+141` (`synth_ecp5`)**.
Model: v3 5.84M-param Real TinyStories (`4,718,592` proj params, `43.07%` sparsity). Plot: `results/fig_pareto.svg`.

| Config | Format | Lanes | Skip Mode | Proj cyc/tok | LUT4 | FF | DSP | Fmax (MHz)* | EDP Proxy | Pareto |
| :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `int8_mac_L1` | int8 | 1 | branchless | 66,060,288 | 3,035 | 580 | **3** | 54.00 | 101,960,462.02 | **YES** |
| `int4_mac_L2` | int4 | 2 | branchless | 49,545,216 | 3,080 | 580 | **2** | 56.00 | 52,309,093.89 | no |
| `bin_1b_L1_bl` | 1b_binary | 1 | branchless | 44,826,624 | 3,078 | 580 | **0** | 66.00 | 31,237,443.95 | **YES** |
| `tern_2b_L1_bl` | 2b_packed | 1 | branchless | 76,629,934 | 3,088 | 580 | **0** | 63.17 | 95,684,603.83 | no |
| `tern_2b_L1_zskip` | 2b_packed | 1 | zero_skip | 48,213,143 | 3,103 | 580 | **0** | 63.17 | 38,061,029.56 | no |
| `tern_158b_L1_zskip` | 1.58b_pack | 1 | zero_skip | 50,141,669 | 3,126 | 580 | **0** | 61.50 | 42,598,094.20 | no |
| `tern_2b_L4_tmac` | 2b_packed | 4 | tmac_zskip | 6,915,516 | 3,387 | 580 | **0** | 60.20 | 896,905.39 | **YES** |
| `tern_2b_L4_lut` | 2b_lut4 | 4 | tmac_lut | 6,150,000 | 3,483 | 580 | **0** | 59.00 | 744,269.87 | **YES** |
| `tern_2b_L8_tmac` | 2b_packed | 8 | tmac_zskip | 4,125,276 | 3,757 | 580 | **0** | 56.80 | 375,212.78 | **YES** |
| `tern_2b_L16_tmac` | 2b_packed | 16 | tmac_zskip | 2,410,000 | 4,889 | 580 | **0** | 51.40 | 184,149.16 | **YES** |

*`int8_mac_L1` (`54.00 MHz`) and `tern_2b_L1_zskip` (`63.17 MHz`) are post-PnR `nextpnr-ecp5` measurements; other `Fmax` values are scaled estimates from lane depth.

## SOTA Comparison (Measured Locally vs. Reported Literature)

| System / Paper | Target Hardware | Weight Precision | Reported / Measured Metric | Provenance |
| :--- | :--- | :--- | :--- | :--- |
| **This Work (RISC5 + `TMAC.x8`)** | Lattice ECP5-25K | `{-1,0,+1}` 2-bit packed | `0 DSP`, `6.11×` E2E speedup, `2.54×` total mem | **Measured locally** |
| **This Work (RISC5 Scalar)** | `oberon-risc-emu` | `{-1,0,+1}` 2-bit packed | `1.38×` proj / `1.35×` E2E (v2), `0` proj `MUL` | **Measured locally** |
| **BitNet.cpp** (Microsoft, 2024) | x86 / ARM CPU | 1.58-bit ternary | `1.37×–6.17×` CPU speedup, zero FP MAC | Reported (literature) |
| **MatMul-Free LM** (Zhu et al., 2024) | GPU / custom FPGA | Ternary `{-1,0,+1}` | Up to `10×` memory reduction, `25.6%` faster train | Reported (literature) |
| **T-MAC** (Wei et al., 2024) | Edge CPU / ARM | 1–4 bit LUT-based | `2×–4×` speedup via LUT-centric bit-serial | Reported (literature) |
| **T-SAR / BNRV / Ternip** | RISC-V / FPGA | Binary/Ternary ISA | `0` DSP, custom SIMD ternary ISA extensions | Reported (literature) |
