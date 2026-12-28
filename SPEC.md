# Experimental Contract: MatMul-Free Ternary SLM Inference on RISC5 (`SPEC.md`)

**Status:** FROZEN (Phase 1 baseline contract)  
**Date:** 2026-12-28  
**Project Root:** `d:\risc5-ternary-slm`

---

## 1. Emulator Baseline

- **Repository:** `https://github.com/pdewacht/oberon-risc-emu`
- **Pinned Commit Hash:** `26c8ac5737c71811803c87ad51f1f0d6e62e71fe`
- **Instrumentation Patch:** `emulator/oberon-risc-emu/profiling.patch`
- **Profile Output:** `results/emu_profile.json` (dumped on normal exit or termination signal)

---

## 2. RISC5 ISA & Fixed Cycle Model

All cycle counts are measured directly inside `risc_single_step()` of the patched `oberon-risc-emu/src/risc.c`.

| Instruction Class | RISC5 Opcodes / Forms | Latency (cycles) | Counter(s) Incremented |
| :--- | :--- | :---: | :--- |
| **ALU** | `MOV`, `LSL`, `ASR`, `ROR`, `AND`, `ANN`, `IOR`, `XOR`, `ADD`, `SUB` (register & immediate) | **1** | `cyc_alu += 1`, `alu_ops += 1` |
| **LD/ST** | Memory format (`p=1, q=0`): `LD` word/byte, `ST` word/byte | **2** | `cyc_ldst += 2`, `ldst_ops += 1` |
| **MUL** | `MUL` (signed/unsigned integer multiply; multi-cycle stall) | **4** | `cyc_mul += 4`, `mul_ops += 1` |
| **Branch (not-taken)** | Branch format (`p=1, q=1`), condition evaluates `false` | **1** | `cyc_branch += 1`, `branch_ops += 1` |
| **Branch (taken)** | Branch format (`p=1, q=1`), condition evaluates `true` | **2** | `cyc_branch += 2`, `branch_ops += 1` |
| **Other (not in core model)** | `DIV`, `FAD`, `FSB`, `FML`, `FDV` (recorded separately if ever executed) | 4 (DIV) / 4 (FP) | `cyc_other`, `other_ops` |

Total cycles satisfy:
```text
cyc_total = cyc_alu + cyc_ldst + cyc_mul + cyc_branch + cyc_other
inst_count = alu_ops + ldst_ops + mul_ops + branch_ops + other_ops
```

---

## 3. Inference Engines Compared

1. **`baseline_mac`** (`runtime/baseline_mac.c`)
   - Standard integer/fixed-point MAC linear and attention projections.
   - Explicitly uses RISC5 `MUL` instructions inside matrix-vector and dot-product compute loops.
   - Expected dynamic counter invariant: `mul_ops > 0`.

2. **`ternary_matmul_free`** (`runtime/ternary_matmul_free.c`)
   - Weights quantized to `{-1, 0, +1}`.
   - Forward pass uses **only** conditional `ADD` / `SUB` / skip and memory lookup with integer accumulation.
   - **Zero `MUL` instructions** (`mul_ops == 0`) in the profiled linear/attention forward pass.

---

## 4. SLM Model Configuration

- **Architecture:** Tiny decoder-only Transformer
  - Layers: `4`
  - Model dimension (`d_model`): `128`
  - Attention heads (`n_heads`): `4` (head dim `32`)
  - Vocab size: `<= 4096`
  - Context length: `128`
  - Parameter count: `2M–8M` parameters
- **Training Method:** Straight-Through Estimator (STE) ternary quantization constraining linear/attention weights to `{-1, 0, +1}`.
- **Dataset:** TinyStories subset (with deterministic synthetic corpus fallback if offline/download fails, logged explicitly).
- **Training Budget:** CPU-friendly run (`2000–5000` iterations, or `10–15` minutes max).

---

## 5. Required Metrics & Evaluation Protocol

Per generated token, averaged over **`50` generated tokens × `3` seeds (`42, 43, 44`)**:

- `cycles_per_token` (from `cyc_total / 50`)
- Instruction mix: `alu_ops`, `mul_ops`, `ldst_ops`, `branch_ops`
- `model_bytes` (model memory footprint in bytes)
- `val_loss` (validation loss / perplexity on held-out slice)
- `speedup_vs_baseline` (`baseline_cycles_per_token / engine_cycles_per_token`)

### Summary CSV Schema (`results/summary.csv`)
```text
engine,seed,cycles_per_token,alu_ops,mul_ops,ldst_ops,branch_ops,model_bytes,val_loss,speedup_vs_baseline
```

---

## 6. Reproducibility Rules

- Primary fixed seed: `42` (evaluation seeds: `42, 43, 44`).
- All PowerShell orchestration scripts set `$ErrorActionPreference = "Stop"`, are idempotent, and log exact commands executed to `logs/`.
- No synthetic/faked metrics. Any fallback or host adaptation must be logged in `logs/` and recorded in the **Adaptations** section below.

---

## 7. Adaptations (Host Environment & Implementation Notes)

1. **Upstream Repository URL Correction:** The prompt referenced `pdewachter/oberon-risc-emu`; GitHub returned `Repository not found`. The canonical upstream repository by Peter de Wachter is `https://github.com/pdewacht/oberon-risc-emu` (pinned at commit `26c8ac5737c71811803c87ad51f1f0d6e62e71fe`).
2. **Windows Toolchain & Headless Execution:** The host provides Windows PowerShell 5.1, MinGW GCC 6.3.0 (`C:\MinGW\bin\gcc.exe`), and Python 3.12 (`C:\Program Files\Python312\python.exe`), without native `make` or SDL2.
3. **Direct Emulator Coupling (`runtime/risc5_cycle_runner.c`):** Because cross-compiling C kernels to Oberon OS `.rsc` disk-image binaries requires an Oberon toolchain and SDL2 GUI loop, `runtime/risc5_cycle_runner.c` compiles and links **directly** against the patched `emulator/oberon-risc-emu/src/risc.c` and `risc-fp.c`. It loads encoded RISC5 machine-code programs directly into `struct RISC` RAM, steps them through the real instrumented `risc_single_step()` interpreter, and exports `results/emu_profile.json` using the exact same `struct RISC_Profile` counters and JSON writer compiled into `oberon-risc-emu`.
4. **Disk Image Note:** Upstream Oberon disk images (`DiskImage/Oberon-2020-08-18.dsk`, etc.) remain present in `emulator/oberon-risc-emu/DiskImage/` for full SDL2-based interactive builds on systems with SDL2 and `make`.
5. **Phase 2 Corpus Fallback:** The `datasets` package is not installed in the host Python 3.12 environment (`ModuleNotFoundError: No module named 'datasets'`). Per `SPEC.md`, training deterministically fell back to `synthetic_tinystories(n=2000)` with seed `42` (logged in `logs/training.log` and `results/model_meta.json`). The trained BPE tokenizer yielded `vocab_size=340`, giving `883,968` total parameters (`786,432` projection weights, `97,536` embeddings/LM-head/norms) and compact C99 headers (`294,144 B` ternary vs `883,968 B` baseline).
6. **Phase 3 Single-TU Weight Compilation:** All large exported headers (`weights_baseline.h`, `weights_ternary.h`, `vocab.h`) are included in exactly one translation unit (`runtime/weights_data.c`) compiled with `-O0` under MinGW GCC 6.3.0 to avoid compiler memory spikes; all kernel and emulator objects compile with `-std=c99 -O2 -Wall -Wextra`.
7. **Phase 3 Determinism Note:** Because both engines execute data-independent weight-loop structures across all 4 layers (baseline MAC touches every weight unconditionally; ternary zero-skipping depends strictly on the trained ternary weight sparsity pattern), cycle counts per token are identical across seeds `42, 43, 44` (`std = 0.00`).
8. **Phase 4 FPGA Area Co-Design (Lattice ECP5):** Targets Lattice ECP5 (`--25k --package CABGA381`, 25 MHz target, `--lpf-allow-unconstrained`) using portable OSS CAD Suite release **`2026-12-28`** (`Yosys 0.72+141`, git sha1 `af1f8ac0d`; `nextpnr-ecp5 0.11.1-247-g1d2a4934`). `fpga/vendor/RISC5.v` is a clean-room minimal faithful 32-bit Project Oberon RISC5 decode/execute subset matching the ISA encoding in `emulator/oberon-risc-emu/src/risc.c` (commit `26c8ac5737c71811803c87ad51f1f0d6e62e71fe`, MIT license for this subset). Synthesis note: Yosys 0.72 `stat` prints `<count> <cell>` format, parsed cleanly in `fpga/synth.ps1` via `tee -o ... stat -top ...`. Verified results: `top_baseline` (`3035 LUT4`, `580 FF`, `3 MULT18X18D`, `54.00 MHz`) vs `top_ternary` (`3050 LUT4`, `580 FF`, `0 MULT18X18D`, `63.17 MHz`).
