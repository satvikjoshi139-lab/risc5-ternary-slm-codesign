# Table 3: Executed RISC5 Ablation Ladder (Per Generated Token)

All 4 variants execute hand-encoded RISC5 machine code inside patched `oberon-risc-emu/src/risc.c`
(`ALU=1`, `LD/ST=2`, `MUL=4`, `Branch=1/2`). Cycle counts are deterministic across inference seeds (42, 43, 44).

| Step | Variant | Cycles / Token | Δ vs. Prev (cyc/tok) | Speedup vs. Baseline | ALU ops/tok | LD/ST ops/tok | MUL ops/tok | Branch ops/tok | Model Bytes |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `baseline_int8_mac` | 11,005,440.00 | — | 1.0000× | 3,145,728.00 | 1,572,864.00 | 786,432.00 | 786,432.00 | 883,968 |
| 2 | `ternary_unpacked_branchless` | 13,364,736.00 | +2,359,296.00 | 0.8235× | 8,650,752.00 | 1,572,864.00 | 0.00 | 786,432.00 | 883,968 |
| 3 | `ternary_packed_branchless` | 12,774,912.00 | -589,824.00 | 0.8615× | 10,420,224.00 | 983,040.00 | 0.00 | 196,608.00 | 294,144 |
| 4 | `ternary_packed_zeroskip` | 7,958,739.00 | -4,816,173.00 | 1.3828× | 3,547,288.00 | 638,501.00 | 0.00 | 1,995,013.00 | 294,144 |

## Incremental Attribution
- **1 → 2 (MUL elimination, unpacked branchless):** `+2,359,296.00` cycles/token
- **2 → 3 (2-bit weight packing + branchless unpack):** `-589,824.00` cycles/token
- **3 → 4 (43.81% sparsity + zero-byte/zero-weight skipping):** `-4,816,173.00` cycles/token
