# Table 5: Full End-to-End RISC5 Cycle Breakdown (Per Generated Token)

All components execute as hand-encoded RISC5 machine-code streams inside patched `oberon-risc-emu/src/risc.c`
(`ALU=1`, `LD/ST=2`, `MUL=4`, `Branch=1/2`). Uses matched v2 seed-42 weights (`weights_baseline.h` vs. `weights_ternary_distilled.h`).

| Engine | Weights Header | Projections (`Q/K/V/O/FC1/FC2`) | Embed | Norm | Attn Proxy | ReLU+Res | LM Head+Argmax | **Total E2E cyc/tok** | Proj Speedup | **E2E Speedup** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_mac` | `weights_baseline.h` | 11,005,440.00 | 1,663.00 | 10,232.00 | 6,128.00 | 31,752.56 | 612,684.16 | **11,667,899.72** | 1.0000× | 1.0000× |
| `ternary_matmul_free` | `weights_ternary_distilled.h` | 7,981,051.00 | 1,663.00 | 10,232.00 | 6,128.00 | 31,710.96 | 612,684.62 | **8,643,469.58** | **1.3789×** | **1.3499×** |

## Attribution & MUL Audit
- **Projection share of E2E cycles:** baseline `94.32%`, ternary `92.34%`.
- **Ternary projection `MUL` ops (50 tokens):** **`0`** (strictly zero).
- **LM Head `MUL` ops (50 tokens, identical int8 head in both models):** `2,176,000` (baseline) / `2,176,000` (ternary).
- **Amdahl effect:** Non-projection layers (embed/norm/attn/act/int8 LM head) are identical across both engines, modestly tempering projection speedup `1.3789×` → E2E speedup **`1.3499×`**.
