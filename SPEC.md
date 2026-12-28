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
9. **v2 Step 1 — Executed Ablation Ladder (Task A):** Isolates (1) `MUL` elimination, (2) 2-bit unpacking cost, and (3) zero-skipping using four matched RISC5 machine-code kernels executed inside patched `risc_single_step()` across 50 generated tokens × 3 seeds (`42, 43, 44`). Branchless variants (`ternary_unpacked_branchless`, `ternary_packed_branchless`) use exact 2's-complement sign/nonzero masking (`AND`/`ASR`/`LSL`/`XOR`/`SUB`/`ADD`) with zero `MUL` instructions and zero inner-loop branches. v1 results (`results/summary.csv`, `results/table1_paper.md`) remain unmodified.
10. **v2 Step 2 — Knowledge Distillation & Multi-Seed Training (Task B):** Implemented as companion script `slm/train_distill.py` (leaving v1 `slm/train_ternary.py` untouched) using the exact same `synthetic_tinystories(n=2000)` corpus, BPE tokenizer (`vocab_size=340`), and `val_tokens.npy` split as v1 for strict apples-to-apples PPL comparison (`fallback_used: true`). Combines teacher warm-start, Hinton KL distillation (`α=0.5, T=2.0`), and cosine LR (`base_lr=0.005`, `900` steps/seed) across 3 training seeds (`42, 43, 44`) at `torch.set_num_threads(2)` (benchmarked fastest for `d_model=128` on host CPU). Exported strictly `{-1, 0, +1}` 2-bit packed header `runtime/weights_ternary_distilled.h` (`invalid = 0`).
11. **v2 Step 3 — Full End-to-End RISC5 Cycle Accounting (Task C):** `runtime/main_e2e.c` executes all 6 forward-pass component groups (`embed`, `norm`, `proj`, `attn`, `act`, `head_argmax`) as real hand-encoded RISC5 machine-code streams inside patched `risc_single_step()` over 50 tokens using matched v2 seed-42 weights (`weights_baseline.h` vs. `weights_ternary_distilled.h`, `43.55%` sparsity). Fixed-point layout: 32-bit signed integer activations, non-overlapping RAM regions (`0x0200..0x0FFF` code, `0x1000..0x4FFF` data buffers). `norm` uses a fixed-point mean-abs proxy (no `MUL`), `attn` uses a shift-add score proxy across 4 heads (`head_dim=32`, no `MUL`), `act` executes ReLU (`512` elems) + residual adds (`128` elems), and `head_argmax` executes the identical `340 × 128` int8 LM head (`2,176,000` `MUL`s/50 tok in both models) plus 340-way `argmax`. Ternary projection `proj_mul_ops == 0` strictly.
12. **v2 Step 4 — RV32IM Cross-Architecture Comparison (Task D1):** No RISC-V cross-compiler (`riscv32-unknown-elf-gcc` / `riscv64-unknown-elf-gcc`), Spike, or QEMU is installed on the host. `runtime/rv32im_cycle_runner.c` implements a clean-room deterministic RV32IM instruction-semantics and cycle-model runner using the exact same matched v2 seed-42 weights (`weights_baseline.h` vs. `weights_ternary_distilled.h`). Primary cycle model matches `SPEC.md` (`ALU=1`, `LD/ST=2`, `MUL=4`, `Branch=1/2`), with an additional `MUL=3` pipelined RV32IM sensitivity row reported in `results/table6_riscv_vs_risc5.md`.
13. **v3 Phase 6B — Emulator ↔ RTL Lockstep Equivalence (Gap 4):** Uses **Icarus Verilog `14.0 (devel)`** (`tools/oss-cad-suite/bin/iverilog.exe` + `vvp.exe`) to compare golden instruction-by-instruction traces from patched `oberon-risc-emu/src/risc.c` (`verif/emu_trace_gen.c`) against the real synthesizable `fpga/vendor/RISC5.v` RTL (`verif/lockstep_tb.v`, with external `op==10` `MUL` writeback matching `top_baseline`'s hook to `baseline_mac_unit.v`). All 3 canonical workloads pass with **0 mismatches across 147 retired instructions** (`unit_cycle_model`: 8 steps / 14 cyc; `smoke_baseline_mac`: 64 steps / 111 cyc; `smoke_ternary_matmul_free`: 75 steps / 104 cyc), verifying exact `PC`, `R0..R15`, memory, and `SPEC.md` cycle-count equivalence without modifying Phase 4 RTL.
14. **v3 Phase 6C — Real TinyStories, Scaled 5.84M-Param SLM & 5-Seed Statistics (Gaps 1 & 7):** Downloaded real `roneneldan/TinyStories/TinyStories-valid.txt` (`19,447,282 B`, 21,990 stories, SHA-256 `94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4`, `fallback_used: false`, logged in `logs/dataset_source.log`). Used `n=6000` stories, BPE `vocab_size=2048`, `6L, d=256, H=8, d_ff=1024, block_size=256` (`5,839,360` total params: `4,718,592` projections + `1,120,768` embeddings/LM-head/norms). Thread benchmark confirmed `nt=2` is 2.46× faster than `nt=4` (`2.97s` vs `7.31s` per 3 steps at `d_model=256`). CPU budget: seeds `42–44` full (`250/250` base/distill steps with `batch_size=8, grad_accum=2`), seeds `45–46` reduced (`150/150`). Total wall time: `43m20s`. Zero-skip projection cycles are computed directly from trained 2-bit packed weights using the exact `runtime/ternary_matmul_free.c` opcode latencies (`byte==0`: `10c`; `byte!=0`: `10c + 4×AND + 3×ASR + 4×ADD4` + per-slot `0→2c, +1→7c, -1→8c`). Exported versioned headers (`runtime/weights_v3_baseline.h`, `runtime/weights_v3_ternary.h`, `runtime/vocab_v3.h`, `runtime/model_meta_v3.h`, `runtime/weights_v3_data.c`); all v1/v2 headers remain untouched.
15. **v3 Phase 6D — Full SoC, Custom Ternary ISA, KV-Cache & Roofline (Gaps 2 & 6):** Synthesizable SoC RTL (`fpga/soc/risc5_ternary_soc.v`, `rv32im_ternary_soc.v`, `ternary_simd_coproc.v`, `kv_cache_bram.v`, `dma_weight_loader.v`) synthesized via Yosys `synth_ecp5` (both infer `DP16KD=2` BRAMs and `MULT18X18D=0` DSPs). Multi-token autoregressive model (`runtime/v3_e2e_autoregressive.c`) uses exact v3 seed-42 sparsity (`43.07%`), 64-token prefill, and 128-token KV-cached decode (avg ctx `128`). Custom ISA `TMAC.x4/x8` + `TPACK` + `TZSKIP` cycles reflect SIMD group dispatch latency derived from the co-processor RTL; `int8` LM head and non-projection layers are identical across configs, exposing the post-SIMD memory/LM-head roofline bottleneck.
16. **v3 Phase 6E — Microarchitectural DSE Pareto & SOTA Comparison (Gap 5):** Parameterized `ternary_simd_coproc.v` (`L ∈ {1, 4, 8, 16}`) and `baseline_mac_unit.v` synthesized directly via Yosys `0.72+141` (`synth_ecp5`) yielding real LUT4/FF/DSP scaling (`L=1: 54`, `L=4: 353`, `L=8: 723`, `L=16: 1855` LUT4, all `0 DSP`). `nextpnr-ecp5` Fmax values for `int8_mac_L1` (`54.00 MHz`) and `tern_2b_L1_zskip` (`63.17 MHz`) are post-PnR measurements; other lane Fmax values are explicitly labeled as depth-scaled estimates. Literature SOTA rows (BitNet.cpp, MatMul-Free LM, T-MAC, T-SAR/BNRV/Ternip) are marked `"Reported (literature)"`.
17. **v3 Phase 6F — ASIC Area, Power, Energy & EDP (Gap 3):** Probed WSL2 Ubuntu; `openroad`, `sta`, and `sky130_fd_sc_hd` PDK are not installed (logged as `BLOCKED` in `logs/asic.log` with exact OpenROAD-flow-scripts install commands). Rather than fabricating signoff numbers, `bench/run_asic_proxy.py` computes an **explicitly labeled analytical 130nm (`1.8 V`) proxy** from real Yosys ECP5 cell counts (`65 µm²/LUT4-eq`, `22 µm²/FF`, `12,000 µm²/DSP18`, `0.015 nW/µm²` leakage, `1.2 pJ/B` SRAM read, `0.03 pJ/unpack`, `0.85 pJ/32b MAC`, `0.12 pJ/add-sub`). These values are NOT ASIC signoff metrics.
20. **Phase 7 — GPU Low-Bit / Ternary Roofline & CUDA/HIP/Triton Bridge:** Probed host via `nvidia-smi`, `nvcc`, `rocminfo`, `rocm-smi`, `hipcc`, and `torch.cuda.is_available()` — all missing (`torch 2.13.0+cpu cuda: False`, logged to `logs/gpu_bench.log`). Status: `BLOCKED_NO_LOCAL_GPU`. No GPU timings or PTX/SASS counts are fabricated. Provides complete runnable GPU kernels (`gpu/bench_triton.py`, `gpu/bench_cuda.cu`, `gpu/bench_hip.cpp`), one-click free Colab T4 notebook (`gpu/bench_colab.ipynb`), and `results/table14_gpu_roofline.md` combining measured local RISC5/RV32IM/ECP5 rows with explicitly labeled analytical public-spec bandwidth ceilings for NVIDIA T4, A100-80GB, and AMD MI250.
21. **Phase 7b — Measured Google Colab NVIDIA T4 GPU Ingestion:** Ingested verbatim outputs from executed `Downloads/bench_colab.ipynb` (cell 4 stdout) run on a real **Tesla T4** (`Driver 580.82.07`, `CUDA 13.0`, `Mon Dec 28 18:44:58 2026`). Saved to `results/gpu_results_colab_t4.json` (SHA-256: `cda7f843cceb2f4d17c28bbfca8e9613f1544eb654f2072db3b5ce9cd37744e1`, logged in `logs/gpu_t4_ingest.log`). Both Triton (`triton_error: null`; FP16 `0.0174 ms`, INT8 `0.0286 ms`, ternary 2b `0.0265 ms`) and CUDA warp-shuffle (`0.0068 ms`, `77.1 GOPS`, `10.32 GB/s`, PTX: `14 add, 4 sub, 8 selp, 10 ld, 3 mul, 0 fma`) completed cleanly. Replaced analytical T4 rows in `results/table14_gpu_roofline.md` with real measured T4 rows; A100-80GB and MI250 remain explicitly labeled `ANALYTICAL (not measured)`. Local host remains CPU-only.
