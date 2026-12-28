# risc5-ternary-slm-codesign

Hardware–software co-design research project profiling **MatMul-Free Ternary (`{-1, 0, +1}`) Small Language Model (SLM)** inference on the **RISC5 (Project Oberon)** architecture using an instrumented `pdewacht/oberon-risc-emu` interpreter (pinned commit `26c8ac5737c71811803c87ad51f1f0d6e62e71fe`).

Runs end-to-end on Windows PowerShell 5.1, CPU-only, 16 GB RAM, with MinGW GCC (C99) and Python 3.12.

## Key Results (50 generated tokens × 3 seeds: 42, 43, 44)

| Engine | Cycles / Token | ALU ops (50 tok) | MUL ops (50 tok) | LD/ST ops (50 tok) | Branch ops (50 tok) | Model Bytes | Val Loss (PPL) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_mac` | 11,005,440.00 | 157,286,400 | 39,321,600 | 78,643,200 | 39,321,600 | 883,968 B | 0.3419 (1.41) | 1.0000× |
| `ternary_matmul_free` | **7,958,739.00** | 177,364,400 | **0** | **31,925,050** | 99,750,650 | **294,144 B** | 1.6594 (5.26) | **1.3828×** |

- **Zero `MUL` instructions** in the ternary forward pass (verified statically and dynamically by `validate.ps1`).
- **3.005× total model compression** (`4.000×` on 2-bit packed `{-1, 0, +1}` linear/attention projection weights; 43.81% natural sparsity).
- **59.4% fewer LD/ST operations** via 2-bit weight packing and zero-weight activation-load skipping.

## Reproduce End-to-End

```powershell
# Full pipeline: train -> build & benchmark -> validate -> collect summary/table1
powershell -ExecutionPolicy Bypass -File .\reproduce.ps1

# Re-run benchmark, validation, and results collection using existing checkpoints
powershell -ExecutionPolicy Bypass -File .\reproduce.ps1 -SkipTrain
```

## Contract & Artifacts
- Experimental contract & adaptations: `SPEC.md`
- Emulator instrumentation patch: `emulator/oberon-risc-emu/profiling.patch`
- Per-seed metrics & Table 1: `results/summary.csv`, `results/table1_paper.md`
- Execution logs: `logs/training.log`, `logs/test.log`
