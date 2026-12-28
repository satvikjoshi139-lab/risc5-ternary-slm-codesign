# Table 1: MatMul-Free Ternary SLM vs. Baseline MAC on RISC5

Measured across **50 generated tokens × 3 seeds (42, 43, 44)** executing real RISC5 machine code
inside instrumented `pdewacht/oberon-risc-emu` (`26c8ac5737c71811803c87ad51f1f0d6e62e71fe`).

## End-to-End Summary (Mean ± Std across 3 seeds)

| Engine | Cycles / Token | ALU ops (50 tok) | MUL ops (50 tok) | LD/ST ops (50 tok) | Branch ops (50 tok) | Model Bytes | Val Loss (PPL) | Speedup vs. Baseline |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_mac` | 11,005,440.00 ± 0.00 | 157,286,400 ± 0 | 39,321,600 ± 0 | 78,643,200 ± 0 | 39,321,600 ± 0 | 883,968 | 0.3419 (1.41) | 1.0000× |
| `ternary_matmul_free` | 7,958,739.00 ± 0.00 | 177,364,400 ± 0 | 0 ± 0 | 31,925,050 ± 0 | 99,750,650 ± 0 | 294,144 | 1.6594 (5.26) | **1.3828×** |

**Model Compression:** 3.005× total (883,968 B → 294,144 B; 4.000× on 2-bit packed projection weights).

## Cycle Breakdown per Generated Token

| Engine | ALU cycles/tok (1c) | LD/ST cycles/tok (2c) | MUL cycles/tok (4c) | Branch cycles/tok (1c/2c) | Total cycles/tok |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline_mac` | 3,145,728.00 | 3,145,728.00 | 3,145,728.00 | 1,568,256.00 | 11,005,440.00 |
| `ternary_matmul_free` | 3,547,288.00 | 1,277,002.00 | 0.00 | 3,134,449.00 | 7,958,739.00 |
