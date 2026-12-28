# Table 1: MatMul-Free Ternary SLM vs. Baseline MAC on RISC5 (Projection Kernels)

Measured over **50 generated tokens × 3 inference seeds (42, 43, 44)** executing hand-encoded
RISC5 machine-code projection kernels inside instrumented `pdewacht/oberon-risc-emu` (`26c8ac5737c71811803c87ad51f1f0d6e62e71fe`).

> **Determinism note:** Cycle counts are deterministic across inference seeds (42, 43, 44) under the
> fixed cycle model and fixed trained weights; variance across training seeds was not evaluated.

## Per-Token Summary (Linear & Attention Projections)

| Engine | Cycles / Token | ALU ops / tok | MUL ops / tok | LD/ST ops / tok | Branch ops / tok | Model Bytes | Val Loss (PPL) | Speedup vs. Baseline |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_mac` | 11,005,440.00 | 3,145,728.00 | 786,432.00 | 1,572,864.00 | 786,432.00 | 883,968 | 0.3419 (1.41) | 1.0000× |
| `ternary_matmul_free` | 7,958,739.00 | 3,547,288.00 | 0.00 | 638,501.00 | 1,995,013.00 | 294,144 | 1.6594 (5.26) | **1.3828×** |

**Model Compression:** 3.005× total (883,968 B → 294,144 B; 4.000× on 2-bit packed projection weights).

## Cycle Breakdown per Generated Token

| Engine | ALU cycles/tok (1c) | LD/ST cycles/tok (2c) | MUL cycles/tok (4c) | Branch cycles/tok (1c/2c) | Total cycles/tok |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline_mac` | 3,145,728.00 | 3,145,728.00 | 3,145,728.00 | 1,568,256.00 | 11,005,440.00 |
| `ternary_matmul_free` | 3,547,288.00 | 1,277,002.00 | 0.00 | 3,134,449.00 | 7,958,739.00 |

## Confounding Factors (System-Level Comparison)

The **1.3828×** speedup combines three effects simultaneously:
1. **MUL elimination** (`786,432 → 0` `MUL` ops/token)
2. **2-bit weight packing** (4 ternary weights/byte vs. 32-bit word-aligned `int8` loads in `baseline_mac`)
3. **43.81% natural sparsity + zero-byte/zero-weight skipping** (skips activation `LDW` on zero weights)

Planned follow-up ablation: `int8 MAC` → `ternary unpacked (no skip)` → `ternary 2-bit packed (branchless)` → `ternary 2-bit packed + zero-skip`.
