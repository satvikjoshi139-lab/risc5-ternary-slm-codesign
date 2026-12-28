# Table 6: Cross-Architecture Comparison — Project Oberon RISC5 vs. RISC-V RV32IM

Same matched v2 seed-42 weights (`weights_baseline.h` vs. `weights_ternary_distilled.h`, `43.55%` sparsity).
RISC5 counts come from patched `oberon-risc-emu/src/risc.c`; RV32IM counts come from deterministic
semantic runner `runtime/rv32im_cycle_runner.c` (no native RV32IM cross-compiler/Spike on host).

| Architecture (Model) | Baseline Proj (cyc/tok) | Ternary Proj (cyc/tok) | Proj Speedup | Baseline E2E (cyc/tok) | Ternary E2E (cyc/tok) | E2E Speedup | Ternary Proj `MUL` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RISC5** (`MUL=4c`, emulated) | 11,005,440.00 | 7,981,051.00 | **1.3789×** | 11,667,899.72 | 8,643,469.58 | **1.3499×** | `0` |
| **RV32IM** (`MUL=4c`, matched model) | 11,005,440.00 | 7,784,443.00 | **1.4138×** | 11,667,197.00 | 8,446,200.00 | **1.3814×** | `0` |
| **RV32IM** (`MUL=3c`, pipelined sens.) | 10,219,008.00 | 7,784,443.00 | **1.3127×** | 10,837,245.00 | 8,402,680.00 | **1.2897×** | `0` |

## Cross-ISA Takeaway
- **Does the advantage generalize beyond RISC5?** **Yes.** Under matched `MUL=4c` latency, RV32IM achieves **1.4138×** projection speedup (**1.3814×** E2E) vs. RISC5's **1.3789×** (**1.3499×** E2E).
- **Why RV32IM edges out RISC5 on the ternary path:** RV32IM's direct register-compare branches (`beqz`/`beq`) remove the separate `SUB` flag-set instructions required by RISC5's condition-code ISA.
- **Sensitivity to faster hardware multiply (`MUL=3c`):** Speedup moderates to **1.3127×** proj (**1.2897×** E2E), confirming that as hardware `MUL` gets cheaper, 2-bit weight packing + sparsity skipping remain the dominant levers.
