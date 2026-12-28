# Table 9: Full SoC Multi-Token Autoregressive Inference & KV-Cache (5.84M-Param v3)

Model: `6L, d=256, H=8, d_ff=1024, vocab=2048` (`5,839,360` params, `43.07%` sparsity seed 42).
Prefill: `64` tokens | Decode: `128` generated tokens (avg KV context `128`).

| Arch | Config | Prefill (cyc/tok) | Decode E2E (cyc/tok) | Proj (cyc/tok) | KV Attn (cyc/tok) | LM Head (cyc/tok) | Proj `MUL` | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RISC5 | `baseline_int8_mac` | 73,927,936 | **75,107,584** | 66,060,288 | 1,572,864 | 7,360,512 | `4718592` | **1.0000×** |
| RISC5 | `ternary_scalar_packed` | 84,497,582 | **85,677,230** | 76,629,934 | 1,572,864 | 7,360,512 | `0` | **0.8766×** |
| RISC5 | `ternary_scalar_zeroskip` | 56,080,791 | **57,260,439** | 48,213,143 | 1,572,864 | 7,360,512 | `0` | **1.3117×** |
| RISC5 | `ternary_soc_tmac_x4` | 14,561,980 | **15,078,076** | 6,915,516 | 688,128 | 7,360,512 | `0` | **4.9812×** |
| RISC5 | `ternary_soc_tmac_x8` | 11,771,740 | **12,287,836** | 4,125,276 | 688,128 | 7,360,512 | `0` | **6.1124×** |
