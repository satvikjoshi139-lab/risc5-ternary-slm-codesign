# Hardware–Software Co-Design of MatMul-Free Ternary Small Language Model Inference on Project Oberon RISC5

**Artifact Repository:** `risc5-ternary-slm-codesign`  
**Emulator Baseline:** `pdewacht/oberon-risc-emu` @ `26c8ac5737c71811803c87ad51f1f0d6e62e71fe`  
**FPGA Target:** Lattice ECP5-25K (`CABGA381`) via Yosys `0.72+141` + `nextpnr-ecp5` `0.11.1-247-g1d2a4934` (OSS CAD Suite `2026-12-28`)

---

## Abstract

Deploying autoregressive language models on minimal scalar processors requires co-designing arithmetic, weight representation, and hardware datapaths. We present a reproducible, laptop-only hardware–software co-design study of **MatMul-Free ternary (`{-1, 0, +1}`) Small Language Model (SLM)** inference on Niklaus Wirth's **Project Oberon RISC5** architecture. Instrumenting `oberon-risc-emu` with a fixed cycle model (`ALU=1`, `LD/ST=2`, `MUL=4`, `Branch=1/2`), we execute hand-encoded RISC5 machine-code streams for both a 4-layer, 883,968-parameter `int8` MAC baseline and a 2-bit packed ternary model with zero `MUL` instructions in all linear and attention projections. On v1 scratch-trained weights (`43.81%` sparsity), ternary projections achieve **`1.3828×`** speedup (`11,005,440 → 7,958,739` cycles/token) and **`3.005×`** total model compression (`883,968 → 294,144` bytes; `4.000×` on projections). A four-variant executed ablation ladder reveals that **eliminating `MUL` alone slows scalar RISC5 down (`0.8235×`)**; the net speedup derives from **2-bit packing (`0.8615×`) and sparsity-driven zero-skipping (`1.3828×`)**. Knowledge distillation (`α=0.5, T=2.0`, 900 steps, cosine LR, 3 training seeds) reduces ternary perplexity from **`5.26` to `1.8759 ± 0.1036`** (vs. baseline **`1.4007 ± 0.0052`**). Full end-to-end RISC5 accounting confirms **`1.3499×` E2E speedup** (`1.3789×` projection speedup on distilled seed-42 weights, `43.55%` sparsity). Cross-architecture evaluation on a deterministic **RISC-V RV32IM** runner shows the advantage generalizes (`1.4138×` proj / `1.3814×` E2E at `MUL=4c`; `1.3127×` / `1.2897×` at `MUL=3c`). Finally, Lattice ECP5 synthesis demonstrates that the ternary datapath **eliminates all 3 `MULT18X18D` DSP multipliers** at a cost of only **`+15 LUT4`s (+0.49%)** and **`0` extra flip-flops**, increasing post-place-and-route **`Fmax` by `+17.0%` (`54.00 → 63.17 MHz`)**.

---

## 1. Introduction

Small Language Models (SLMs) are increasingly targeted at resource-constrained embedded and soft-core FPGA processors where hardware multipliers (`DSP` slices) and off-chip memory bandwidth are scarce. Recent ternary (`{-1, 0, +1}`) and MatMul-free architectures replace floating-point or integer multiply-accumulate (MAC) operations with addition, subtraction, and skipping. However, on **scalar in-order RISC cores without SIMD**, the true performance of ternary inference depends on the interplay between (i) eliminated multiply latency, (ii) bit-unpacking overhead, (iii) control-flow/branch penalties from zero-skipping, and (iv) Amdahl bottlenecks from non-projection layers.

This paper makes five reproducible contributions on a single CPU-only laptop:
1. **Instrumented RISC5 Cycle Profiling:** Direct patching of `pdewacht/oberon-risc-emu` (`src/risc.c`) to measure real RISC5 instruction streams with zero mock counters.
2. **Executed Ablation Ladder:** Disentangling `MUL` elimination, 2-bit weight packing, and natural sparsity zero-skipping across four matched RISC5 kernels.
3. **Distilled Ternary Quality Recovery:** Closing the ternary perplexity gap across 3 training seeds (`42, 43, 44`) using teacher warm-start and KL distillation.
4. **Full End-to-End & Cross-ISA Accounting:** Extending RISC5 profiling to embeddings, norm, attention proxy, ReLU/residuals, and LM head + argmax, and comparing against RISC-V RV32IM.
5. **Open-Source FPGA Area/Timing Synthesis:** Synthesizing matched RISC5+MAC and RISC5+ternary wrappers on Lattice ECP5-25K with Yosys and `nextpnr-ecp5`.

---

## 2. Background

- **Project Oberon RISC5:** A minimalist 32-bit, 16-register, condition-code (`N, Z, C, V`) RISC ISA designed by Niklaus Wirth (2013) for compact FPGA implementation. Unlike RV32IM, conditional branches consume condition flags set by preceding ALU/memory instructions.
- **Ternary / MatMul-Free SLMs:** Constraining projection weights to `{-1, 0, +1}` via Straight-Through Estimator (STE) training eliminates multiplications in linear layers (`y = Wx`) and packs 4 weights per byte (2 bits/weight, `4×` compression vs. `int8`).
- **Lattice ECP5:** Open-source friendly FPGA family supported by Yosys (`synth_ecp5`) and `nextpnr-ecp5`, exposing `LUT4`, `TRELLIS_FF`, `DP16KD` BRAM, and `MULT18X18D` DSP primitives.

---

## 3. Methodology

### 3.1 Frozen Cycle Model & Emulator Instrumentation (`SPEC.md`)
We patch `pdewacht/oberon-risc-emu` (`26c8ac5737c71811803c87ad51f1f0d6e62e71fe`) via `emulator/profiling.patch` to count every instruction executed in `risc_single_step()`:
- **ALU** (`MOV`, shifts, logical, `ADD`, `SUB`): **1 cycle**
- **LD/ST** (word/byte load & store): **2 cycles**
- **MUL** (integer multiply): **4 cycles**
- **Branch**: **1 cycle** not-taken, **2 cycles** taken

All projection and end-to-end RISC5 kernels are **hand-encoded directly as RISC5 machine-code words** into `struct RISC` RAM and stepped through `risc_run_until_pc()` → `risc_single_step()` (non-overlapping code/data map: `0x0200..0x0FFF` code, `0x1000..0x4FFF` data).

### 3.2 Model Architecture & Distillation
- **Architecture:** 4-layer decoder-only Transformer (`d_model=128`, `n_heads=4`, `head_dim=32`, `d_ff=512`, `block_size=64`, BPE `vocab_size=340`, `883,968` total parameters: `786,432` projection weights + `97,536` embeddings/LM-head/norms).
- **Corpus:** `synthetic_tinystories(n=2000)` (`fallback_used: true`; `datasets` unavailable in host Python 3.12 during Phase 2), saved validation split `slm/artifacts/val_tokens.npy`.
- **v1 Training (`train_ternary.py`):** 600 steps, AdamW, seed 42, STE threshold factor `0.7`.
- **v2 Distillation (`train_distill.py`):** Warm-started from matched baseline teachers, Hinton KL loss (`α=0.5, T=2.0`) + cross-entropy, cosine LR (`base_lr=0.005`), **900 steps**, 3 training seeds (`42, 43, 44`), `torch.set_num_threads(2)`. Every exported ternary projection weight is strictly verified in `{-1, 0, +1}` (`invalid = 0`).

### 3.3 Cross-ISA & FPGA Setup
- **RV32IM Runner (`runtime/rv32im_cycle_runner.c`):** Because no RISC-V cross-compiler/Spike/QEMU exists on host, we evaluate matched RV32IM instruction semantics using the same seed-42 weights under both `MUL=4c` (matched to RISC5) and `MUL=3c` (pipelined sensitivity).
- **ECP5 Synthesis (`fpga/synth.ps1`):** Clean-room minimal faithful `RISC5.v` subset (MIT) wrapped with `baseline_mac_unit.v` (`signed 32×32` MAC) and `ternary_proj_unit.v` (2-bit `{-1,0,+1}` conditional add/sub/skip, zero `*` operators). Synthesized with Yosys `0.72+141` and placed/routed with `nextpnr-ecp5` (`--25k --package CABGA381 --freq 25 --lpf-allow-unconstrained`).

---

## 4. Results

### Table 1: v1 Projection-Only Comparison on RISC5 (50 tokens, seed 42)

| Engine | Cycles / Token | ALU ops / tok | MUL ops / tok | LD/ST ops / tok | Branch ops / tok | Model Bytes | Val Loss (PPL) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_mac` | 11,005,440.00 | 3,145,728.00 | 786,432.00 | 1,572,864.00 | 786,432.00 | 883,968 | 0.3419 (1.41) | 1.0000× |
| `ternary_matmul_free` | **7,958,739.00** | 3,547,288.00 | **0.00** | **638,501.00** | 1,995,013.00 | **294,144** | 1.6594 (5.26) | **1.3828×** |

### Table 2: Lattice ECP5-25K Area & Post-PnR Timing (`Yosys 0.72+141` + `nextpnr-ecp5`)

| Core | LUT4 | FF | BRAM (`DP16KD`) | DSP (`MULT18X18D`) | Total Cells | `Fmax` (MHz) | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `top_baseline` | 3,035 | 580 | 0 | **3** | 4,703 | 54.00 | RISC5 subset + 32-bit signed MAC |
| `top_ternary` | 3,050 | 580 | 0 | **0** | 4,720 | **63.17** | RISC5 subset + 2-bit ADD/SUB/skip |

Ternary eliminates **100% of DSP multipliers (`3 → 0`)** for **+15 LUT4s (+0.49%)**, **0 extra FFs**, and **+9.17 MHz (+17.0%) `Fmax`**.

### Table 3: Executed RISC5 Ablation Ladder (Per Generated Token, v1 Seed 42)

| Step | Variant | Cycles / Token | Δ vs. Prev | Speedup | ALU ops/tok | LD/ST ops/tok | MUL ops/tok | Branch ops/tok |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `baseline_int8_mac` | 11,005,440.00 | — | 1.0000× | 3,145,728.00 | 1,572,864.00 | 786,432.00 | 786,432.00 |
| 2 | `ternary_unpacked_branchless` | 13,364,736.00 | +2,359,296.00 | 0.8235× | 8,650,752.00 | 1,572,864.00 | **0.00** | 786,432.00 |
| 3 | `ternary_packed_branchless` | 12,774,912.00 | -589,824.00 | 0.8615× | 10,420,224.00 | 983,040.00 | **0.00** | 196,608.00 |
| 4 | `ternary_packed_zeroskip` | **7,958,739.00** | **-4,816,173.00** | **1.3828×** | 3,547,288.00 | 638,501.00 | **0.00** | 1,995,013.00 |

### Table 4: Model Quality — v1 Scratch vs. v2 Knowledge-Distilled Ternary (3 Training Seeds)

| Model | Recipe | Seeds | Val Loss | Perplexity (PPL) |
| :--- | :--- | :--- | ---: | ---: |
| `baseline` (v1) | 600 steps, CE | 42 | 0.3419 | 1.41 |
| `ternary` (v1) | 600 steps, CE, STE | 42 | 1.6594 | 5.26 |
| `baseline` (v2) | Cosine LR, CE | 42, 43, 44 | 0.3370 ± 0.0037 | 1.4007 ± 0.0052 |
| **`ternary_distilled` (v2)** | **900 steps, KD (α=0.5, T=2.0) + warm-start + cosine LR** | **42, 43, 44** | **0.6281 ± 0.0560** | **1.8759 ± 0.1036** |

### Table 5: Full End-to-End RISC5 Cycle Breakdown (Matched v2 Seed 42, `43.55%` Sparsity)

| Engine | Projections | Embed | Norm | Attn Proxy | ReLU+Res | LM Head+Argmax | **Total E2E cyc/tok** | Proj Speedup | **E2E Speedup** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_mac` | 11,005,440.00 | 1,663.00 | 10,232.00 | 6,128.00 | 31,752.56 | 612,684.16 | **11,667,899.72** | 1.0000× | 1.0000× |
| `ternary_matmul_free` | 7,981,051.00 | 1,663.00 | 10,232.00 | 6,128.00 | 31,710.96 | 612,684.62 | **8,643,469.58** | **1.3789×** | **1.3499×** |

Ternary projection `MUL` ops = **`0`**; both engines execute an identical `340×128` `int8` LM head (`2,176,000` `MUL` ops over 50 tokens).

### Table 6: Cross-Architecture Comparison — RISC5 vs. RV32IM (v2 Seed 42)

| Architecture (Model) | Baseline Proj | Ternary Proj | Proj Speedup | Baseline E2E | Ternary E2E | E2E Speedup | Ternary Proj `MUL` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RISC5** (`MUL=4c`, emulated) | 11,005,440.00 | 7,981,051.00 | **1.3789×** | 11,667,899.72 | 8,643,469.58 | **1.3499×** | `0` |
| **RV32IM** (`MUL=4c`, matched) | 11,005,440.00 | 7,784,443.00 | **1.4138×** | 11,667,197.00 | 8,446,200.00 | **1.3814×** | `0` |
| **RV32IM** (`MUL=3c`, pipelined) | 10,219,008.00 | 7,784,443.00 | **1.3127×** | 10,837,245.00 | 8,402,680.00 | **1.2897×** | `0` |

---

## 5. Discussion

- **Why the ablation ladder matters:** Naive `MUL` elimination on scalar RISC5 (`ternary_unpacked_branchless`) incurs `7` ALU ops per element to replace a `4`-cycle `MUL`, causing a **`0.8235×` slowdown**. Only by combining **2-bit packing** (`-589,824` cyc/tok) and **zero-byte/zero-weight skipping** (`-4,816,173` cyc/tok) does ternary inference outperform baseline MAC.
- **Amdahl ceiling & LM head:** Non-projection ops account for `5.68%` (baseline) and `7.66%` (ternary) of E2E cycles, dominated by the shared `int8` LM head (`612,684` cyc/tok). Quantizing the LM head to ternary is a direct future improvement to reach full zero-`MUL` E2E execution.
- **Sparsity–cycle coupling:** Distilled seed-42 weights (`43.55%` sparsity) take `+22,312` more projection cyc/tok than v1 seed-42 (`43.81%` sparsity), quantifying real sensitivity to weight sparsity.
- **Cross-ISA generality:** RV32IM's direct compare-and-branch instructions (`beqz`/`beq`) eliminate RISC5's flag-restoring `SUB` instructions, yielding a slightly higher speedup (`1.4138×` proj / `1.3814×` E2E at `MUL=4c`). Even with faster `MUL=3c` hardware, packing and sparsity preserve a **`1.29×` E2E speedup**.

---

## 6. Threats to Validity & Limitations

1. **Synthetic dataset (`fallback_used: true`):** Training used `synthetic_tinystories(n=2000)` (`vocab_size=340`). Results characterize a controlled toy-language SLM, not full real TinyStories.
2. **Toy scale & CPU budget:** `883,968` parameters and `900` distillation steps fit laptop CPU limits; larger models and vocabularies may shift LM-head and KV-cache fractions.
3. **Deterministic cycle model:** Under fixed weights and fixed latencies, cycle counts are deterministic across inference seeds (`42, 43, 44`). Training-seed variance is evaluated for quality (`PPL 1.8759 ± 0.1036`), not for full cache/DRAM-stall latency variance.
4. **RV32IM runner & minimal FPGA core:** RV32IM numbers come from a clean-room deterministic semantic runner (no native RV32IM ELF/Spike toolchain on host). `RISC5.v` is a minimal faithful clean-room subset (MIT), and `nextpnr-ecp5` Fmax uses `--lpf-allow-unconstrained`.

---

## 7. Reproducibility & Artifact Appendix

```powershell
# Full pipeline (supports -SkipTrain, -SkipDistill, -SkipE2E, -SkipRiscv, -SkipFpga)
powershell -ExecutionPolicy Bypass -File .\reproduce.ps1
```

- **Host:** Windows PowerShell 5.1, CPU-only, 16 GB RAM, MinGW GCC 6.3.0 (C99), Python 3.12.3.
- **FPGA tools:** OSS CAD Suite `2026-12-28` (`Yosys 0.72+141`, `nextpnr-ecp5 0.11.1-247-g1d2a4934`).
- **Validation:** `validate.ps1` (v1 + E2E hard assertions) and `fpga/validate_fpga.ps1` (DSP/LUT/FF assertions).
