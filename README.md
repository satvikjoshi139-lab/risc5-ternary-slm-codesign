# risc5-ternary-slm-codesign

Hardware–software co-design research project evaluating **MatMul-Free Ternary (`{-1, 0, +1}`) Small Language Model (SLM)** inference on **Project Oberon RISC5** (instrumented `pdewacht/oberon-risc-emu` @ `26c8ac5737c71811803c87ad51f1f0d6e62e71fe`), cross-checked against **RISC-V RV32IM** and synthesized for **Lattice ECP5-25K** via **Yosys + `nextpnr-ecp5`**.

Runs end-to-end on Windows PowerShell 5.1, CPU-only, 16 GB RAM, MinGW GCC (C99), and Python 3.12.

## Headline Results

| Metric | Baseline (`int8` MAC) | Ternary (`{-1,0,+1}` 2-bit) | Delta / Speedup | Source |
| :--- | ---: | ---: | ---: | :--- |
| **Projection Cycles/tok** (v1, `43.81%` sparsity) | 11,005,440 | 7,958,739 | **1.3828×** (`0` `MUL`) | `results/table1_paper.md` |
| **Projection Cycles/tok** (v2 distilled, `43.55%` sparsity) | 11,005,440 | 7,981,051 | **1.3789×** (`0` `MUL`) | `results/table5_e2e.md` |
| **End-to-End Cycles/tok** (RISC5, v2 seed 42) | 11,667,900 | 8,643,470 | **1.3499×** | `results/table5_e2e.md` |
| **RV32IM E2E Cycles/tok** (`MUL=4c` / `MUL=3c`) | 11,667,197 / 10,837,245 | 8,446,200 / 8,402,680 | **1.3814× / 1.2897×** | `results/table6_riscv_vs_risc5.md` |
| **Model Footprint** | 883,968 B | **294,144 B** | **3.005×** (`4.000×` proj) | `results/model_meta.json` |
| **Quality (Val PPL, 3 training seeds)** | 1.4007 ± 0.0052 | **1.8759 ± 0.1036** (v1: 5.26) | **-3.38 PPL** vs v1 | `results/table4_quality.md` |
| **ECP5-25K DSP (`MULT18X18D`)** | 3 | **0** | **-100% DSP** | `results/table2_fpga_area.md` |
| **ECP5-25K `LUT4` / `FF` / `Fmax`** | 3,035 / 580 / 54.00 MHz | 3,050 / 580 / **63.17 MHz** | **+15 LUT4, +17.0% Fmax** | `results/table2_fpga_area.md` |

## Claim Boundaries & Limitations
- **Ablation insight (`results/table3_ablation.md`):** On scalar RISC5, eliminating `MUL` alone (`ternary_unpacked_branchless`) is **slower (`0.8235×`)**; net speedup comes from **2-bit packing (`0.8615×`) + sparsity zero-skipping (`1.3828×`)**.
- **Execution boundary:** Cycle counts come from hand-encoded **RISC5 machine-code streams** stepped through patched `oberon-risc-emu/src/risc.c` (fixed latency model). Area/`Fmax` numbers come from **Yosys `0.72+141` + `nextpnr-ecp5`** on Lattice ECP5-25K (clean-room `RISC5.v` subset, `--lpf-allow-unconstrained`). RV32IM counts come from a deterministic semantic runner (`runtime/rv32im_cycle_runner.c`).
- **Dataset & scale:** `synthetic_tinystories(n=2000)` (`fallback_used: true`), BPE `vocab_size=340`, `883,968` params.
- **Determinism:** Cycle counts are deterministic across inference seeds (`42, 43, 44`) under fixed weights; training-seed variance (`42, 43, 44`) is reported for quality/PPL.

## Reproduce End-to-End

```powershell
# Full pipeline
powershell -ExecutionPolicy Bypass -File .\reproduce.ps1

# Fast re-validation skipping heavy training/distillation/synthesis steps
powershell -ExecutionPolicy Bypass -File .\reproduce.ps1 -SkipTrain -SkipDistill -SkipFpga
```

Available switches on `reproduce.ps1`: `-SkipTrain`, `-SkipDistill`, `-SkipE2E`, `-SkipRiscv`, `-SkipFpga`.

## Key Artifacts
- Manuscript draft: [`PAPER_DRAFT.md`](PAPER_DRAFT.md)
- Frozen experimental contract & adaptations (#1–#12): [`SPEC.md`](SPEC.md)
- Emulator patch: [`emulator/profiling.patch`](emulator/profiling.patch)
- Tables: `results/table1_paper.md` through `results/table6_riscv_vs_risc5.md`
- CSVs: `results/summary.csv`, `results/summary_ablation.csv`, `results/summary_e2e.csv`, `results/summary_rv32im.csv`, `results/area_report.csv`
