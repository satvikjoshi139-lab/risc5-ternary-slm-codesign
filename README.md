# risc5-ternary-slm-codesign

Hardware–software co-design research project profiling **MatMul-Free Ternary (`{-1, 0, +1}`) Small Language Model (SLM)** inference on the **RISC5 (Project Oberon)** architecture using an instrumented `pdewacht/oberon-risc-emu` interpreter (pinned commit `26c8ac5737c71811803c87ad51f1f0d6e62e71fe`).

Runs end-to-end on Windows PowerShell 5.1, CPU-only, 16 GB RAM, with MinGW GCC (C99) and Python 3.12.

## Key Results (Per Generated Token, 4-Layer SLM Projections)

| Engine | Cycles / Token | ALU ops / tok | MUL ops / tok | LD/ST ops / tok | Branch ops / tok | Model Bytes | Val Loss (PPL) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_mac` | 11,005,440.00 | 3,145,728.00 | 786,432.00 | 1,572,864.00 | 786,432.00 | 883,968 B | 0.3419 (1.41) | 1.0000× |
| `ternary_matmul_free` | **7,958,739.00** | 3,547,288.00 | **0.00** | **638,501.00** | 1,995,013.00 | **294,144 B** | 1.6594 (5.26) | **1.3828×** |

- **Zero `MUL` instructions** in the ternary forward pass (verified statically and dynamically by `validate.ps1`).
- **3.005× total model compression** (`4.000×` on 2-bit packed `{-1, 0, +1}` linear/attention projection weights; 43.81% natural sparsity).
- **59.4% fewer LD/ST operations/token** (`1,572,864 → 638,501`).
- **Determinism:** Cycle counts are deterministic across inference seeds (`42, 43, 44`) under the fixed cycle model and fixed trained weights; variance across training seeds was not evaluated.

## Methodology & Execution Audit (What Runs on RISC5)

To keep profiling auditable without requiring a full Oberon OS `.rsc` cross-compiler toolchain:
- **`runtime/baseline_mac.c` and `runtime/ternary_matmul_free.c` are NOT compiled from C to RISC5 binaries.** Instead, each kernel hand-encodes genuine **RISC5 machine-code instruction streams** (`enc_reg`, `enc_imm`, `enc_ldw`, `enc_ldb`, `enc_br`) directly into `struct RISC` RAM and executes them via `risc_run_until_pc()` → `risc_single_step()` inside the patched `emulator/oberon-risc-emu/src/risc.c`.
- **Cycle counters come strictly from `risc_single_step()`** (ALU = 1 cyc, LD/ST = 2 cyc, MUL = 4 cyc, Branch = 1 cyc not-taken / 2 cyc taken). No host-side mock counters are used.
- **Scope boundary:** All 4-layer linear and attention projections (`Q`, `K`, `V`, `O`, `FC1`, `FC2` = 786,432 weights/token) execute on the emulated RISC5 CPU. Non-projection glue ops (embedding lookup, residual adds, ReLU, next-token selection) execute in the host C harness (`runtime/main_bench.c`) and are not included in the projection cycle counts.
- **`validate.ps1`** performs both a static check (`OP_MUL` absent from `ternary_matmul_free.c`) and dynamic checks across all 6 JSON outputs (`mul_ops == 0` for ternary, `mul_ops > 0` for baseline).

## System-Level Comparison Note (Confounded Effects)

The reported **1.3828×** speedup is a **system-level** comparison combining three effects simultaneously:
1. **MUL elimination** (`786,432 → 0` `MUL` ops/token)
2. **2-bit weight packing** (4 ternary weights/byte in `ternary_matmul_free` vs. word-aligned `int8` loads in `baseline_mac`)
3. **43.81% natural sparsity + zero-byte/zero-weight skipping** (skipping activation `LDW` when a weight is `0`)

It should **not** be interpreted as the isolated effect of MatMul-free arithmetic alone. Planned ablation ladder:
`int8 MAC` → `ternary unpacked (no skip)` → `ternary 2-bit packed (branchless)` → `ternary 2-bit packed + zero-skip`.

## Limitations

- **Synthetic dataset (`fallback_used: true`):** Because the `datasets` package was unavailable in the host environment, training used a deterministic synthetic TinyStories-like corpus (`synthetic_tinystories`, `n=2000`, seed `42`) with a learned BPE vocabulary of **340 tokens**. Results characterize a controlled toy-language benchmark, not full real TinyStories.
- **Short CPU training budget & perplexity gap:** Both models trained for **600 steps** on CPU (`baseline` val loss `0.3419`, PPL `1.41`; `ternary` val loss `1.6594`, PPL `5.26`). Closing the ternary quality gap via longer training, knowledge distillation from the baseline model, or learning-rate tuning is left for future work.
- **Single training seed:** Variance across training seeds was not evaluated; inference seeds (`42, 43, 44`) vary only the starting token / prompt path.

## Reproduce End-to-End

```powershell
# Full pipeline: train -> build & benchmark -> validate -> collect summary/table1
powershell -ExecutionPolicy Bypass -File .\reproduce.ps1

# Re-run benchmark, validation, and results collection using existing checkpoints
powershell -ExecutionPolicy Bypass -File .\reproduce.ps1 -SkipTrain
```

## Contract & Artifacts
- Experimental contract & adaptations: `SPEC.md`
- Emulator instrumentation patch: `emulator/profiling.patch` (against `pdewacht/oberon-risc-emu` @ `26c8ac5737c71811803c87ad51f1f0d6e62e71fe`)
- Per-token & 50-token totals CSV: `results/summary.csv`
- Paper summary table: `results/table1_paper.md`
- Execution logs: `logs/training.log`, `logs/test.log`
