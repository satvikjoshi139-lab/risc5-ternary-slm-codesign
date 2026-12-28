# Table 11: Cross-ISA SoC Scaling — RISC5 vs. RV32IM (Custom Ternary Extensions)

## Decode E2E Latency & Speedup

| Config | RISC5 E2E (cyc/tok) | RISC5 Speedup | RV32IM E2E (cyc/tok) | RV32IM Speedup |
| :--- | ---: | ---: | ---: | ---: |
| `baseline_int8_mac` | 75,107,584 | 1.0000× | 75,107,584 | 1.0000× |
| `ternary_scalar_packed` | 85,677,230 | 0.8766× | 81,005,824 | 0.9272× |
| `ternary_scalar_zeroskip` | 57,260,439 | 1.3117× | 50,385,516 | 1.4907× |
| `ternary_soc_tmac_x4` | 15,078,076 | 4.9812× | 13,939,021 | 5.3883× |
| `ternary_soc_tmac_x8` | 12,287,836 | 6.1124× | 11,698,710 | 6.4202× |

## ECP5-25K SoC Synthesis (`Yosys synth_ecp5`, includes `kv_cache_bram` + `dma_weight_loader` + `ternary_simd_coproc`)

| SoC Top | LUT4 | FF | BRAM (`DP16KD`) | DSP (`MULT18X18D`) | Total Cells |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `risc5_ternary_soc` | 3607 | 607 | 2 | **0** | 5780 |
| `rv32im_ternary_soc` | 3397 | 1082 | 2 | **0** | 5645 |
