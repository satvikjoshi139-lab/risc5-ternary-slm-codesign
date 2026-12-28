# Multiplier-Free Ternary Projections on Minimal Non-Pipelined ISAs: Cycle-Accurate Emulation, Lockstep RTL Verification, and FPGA/GPU Co-Design Characterization

**Author:** Satvik Joshi*, KIIT University, Bhubaneswar, India  
**DOI:** https://doi.org/10.5281/zenodo.25727249  
*Corresponding author email: `[corresponding-author@example.edu]`

## Abstract

Deploying autoregressive Small Language Models (SLMs) on minimal scalar processors and resource-constrained FPGAs requires co-designing ternary arithmetic, weight packing, control flow, and memory hierarchy. This work evaluates MatMul-free ternary ({-1, 0, +1}) SLM inference across Project Oberon RISC5, RISC-V RV32IM, Lattice ECP5-25K FPGAs, and a measured NVIDIA Tesla T4 GPU. We instrument oberon-risc-emu with a fixed cycle model (ALU=1, LD/ST=2, MUL=4, Branch=1/2) and verify zero-mismatch lockstep equivalence across 147 retired instructions against synthesizable RISC5.v RTL in Icarus Verilog 14.0. On a 0.88M-parameter toy SLM, a four-variant executed ablation ladder demonstrates that eliminating MUL alone slows scalar RISC5 down (0.8235x); net scalar speedup (1.3828x projection-only, 1.3499x end-to-end) derives from combining 2-bit weight packing (0.8615x) with sparsity-driven zero-skipping. Scaling to a 5.84M-parameter model trained on real TinyStories (5 seeds, 95% bootstrap CIs), knowledge distillation achieves 97.68 +/- 26.88 PPL versus 91.03 +/- 26.61 baseline (42.85% +/- 0.26% sparsity, invalid = 0). Adding custom ternary SIMD SoC extensions (TMAC.x4/x8, TPACK, TZSKIP) and dual-port DP16KD KV-cache BRAM reaches 6.1124x E2E decode speedup on RISC5 and 6.4202x on RV32IM with zero DSP multipliers. ECP5-25K synthesis eliminates all 3 MULT18X18D DSPs for +15 LUT4s (+0.49%) and +17.0% post-PnR Fmax (54.00 to 63.17 MHz). Finally, real Google Colab Tesla T4 measurements show a CUDA warp-shuffle 2-bit ternary kernel running in 0.0068 ms (77.10 GOPS, 2.56x faster than PyTorch FP16, 7.51x less traffic, 0 fma PTX ops).

**Keywords:** ternary quantization; MatMul-free LLM; RISC5 / Project Oberon; RV32IM; hardware-software co-design; FPGA synthesis; GPU roofline

---

## Table 1: v1 projection-only RISC5 comparison (0.88M toy SLM, 50 tokens, seed 42; measured locally).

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

## Table 2: Lattice ECP5-25K area and post-PnR timing via Yosys 0.72+141 and nextpnr-ecp5 (measured locally).

# Table 2: FPGA Area & Timing Co-Design (Lattice ECP5, Yosys)

| Core | LUT4 | FF | BRAM (DP16KD) | DSP (MULT18X18D) | Total Cells | Fmax_MHz | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `top_baseline` | 3035 | 580 | 0 | 3 | 4703 | 54.00 | RISC5 subset + 32-bit signed MAC (DSP) |
| `top_ternary` | 3050 | 580 | 0 | 0 | 4720 | 63.17 | RISC5 subset + 2-bit {-1,0,+1} ADD/SUB/skip (0 DSP) |

Yosys: `Yosys 0.72+141 (git sha1 af1f8ac0d, Release, GNU /usr/bin/x86_64-w64-mingw32-g++ 15.2.1)`
nextpnr-ecp5: `"nextpnr-ecp5" -- Next Generation Place and Route (Version nextpnr-0.11.1-247-g1d2a4934)` (device: ECP5-25K `CABGA381`, target: 25 MHz, `--lpf-allow-unconstrained`)

## Table 3: Executed four-variant RISC5 ablation ladder isolating MUL removal, 2-bit packing, and zero-skipping (measured locally).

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

## Table 4: Model quality on v2 0.88M toy SLM: v1 scratch vs. v2 knowledge-distilled ternary across 3 training seeds (synthetic fallback).

# Table 4: Model Quality — v1 Baseline/Ternary vs. v2 Knowledge-Distilled Ternary

Same architecture (`4L, d=128, H=4, d_ff=512, vocab=340, 883,968 params`) and held-out validation slice
(`slm/artifacts/val_tokens.npy`). Corpus: `synthetic_tinystories(n=2000)` (`fallback_used: true`).

| Model | Training Recipe | Seeds | Val Loss | Perplexity (PPL) |
| :--- | :--- | :--- | ---: | ---: |
| `baseline` (v1 teacher) | 600 steps, CE, AdamW | 42 | 0.3419 | 1.41 |
| `ternary` (v1 scratch) | 600 steps, CE, STE | 42 | 1.6594 | 5.26 |
| `baseline` (v2 3-seed) | Cosine LR, CE | 42, 43, 44 | 0.3370 ± 0.0037 | 1.4007 ± 0.0052 |
| **`ternary_distilled` (v2)** | **900 steps, KD (α=0.5, T=2.0) + warm-start + cosine LR** | **42, 43, 44** | **0.6281 ± 0.0560** | **1.8759 ± 0.1036** |

PPL reduction vs v1 ternary (`5.26`): **+3.38 PPL** (`1.88` mean across 3 training seeds).

## Table 5: Full end-to-end RISC5 cycle breakdown per generated token on matched v2 seed-42 weights (measured locally).

# Table 5: Full End-to-End RISC5 Cycle Breakdown (Per Generated Token)

All components execute as hand-encoded RISC5 machine-code streams inside patched `oberon-risc-emu/src/risc.c`
(`ALU=1`, `LD/ST=2`, `MUL=4`, `Branch=1/2`). Uses matched v2 seed-42 weights (`weights_baseline.h` vs. `weights_ternary_distilled.h`).

| Engine | Weights Header | Projections (`Q/K/V/O/FC1/FC2`) | Embed | Norm | Attn Proxy | ReLU+Res | LM Head+Argmax | **Total E2E cyc/tok** | Proj Speedup | **E2E Speedup** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_mac` | `weights_baseline.h` | 11,005,440.00 | 1,663.00 | 10,232.00 | 6,128.00 | 31,752.56 | 612,684.16 | **11,667,899.72** | 1.0000× | 1.0000× |
| `ternary_matmul_free` | `weights_ternary_distilled.h` | 7,981,051.00 | 1,663.00 | 10,232.00 | 6,128.00 | 31,710.96 | 612,684.62 | **8,643,469.58** | **1.3789×** | **1.3499×** |

## Attribution & MUL Audit
- **Projection share of E2E cycles:** baseline `94.32%`, ternary `92.34%`.
- **Ternary projection `MUL` ops (50 tokens):** **`0`** (strictly zero).
- **LM Head `MUL` ops (50 tokens, identical int8 head in both models):** `2,176,000` (baseline) / `2,176,000` (ternary).
- **Amdahl effect:** Non-projection layers (embed/norm/attn/act/int8 LM head) are identical across both engines, modestly tempering projection speedup `1.3789×` → E2E speedup **`1.3499×`**.

## Table 6: Cross-architecture comparison: Project Oberon RISC5 vs. RISC-V RV32IM (matched v2 seed-42 weights).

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

## Table 7: Scaled 5.84M-parameter real TinyStories quality, sparsity, and zero-skip cycle variance across 5 training seeds (fallback_used: false).

# Table 7: Scaled 5.84M-Param Real TinyStories Quality (5 Training Seeds)

Dataset: `roneneldan/TinyStories/TinyStories-valid.txt` (`n=6000` stories, `fallback_used: false`, SHA-256 `94e431816c4cce81...`).
Architecture: `6L, d=256, H=8, d_ff=1024, vocab=2048, 5,839,360 params`.
Bytes: baseline `5,839,360 B` vs ternary `2,300,416 B` (`2.538×` total, `4.000×` projections).

| Seed | Budget (base/distill steps) | Baseline Val Loss (PPL) | Ternary Val Loss (PPL) | Sparsity (%) | Zero-Skip Proj cyc/tok | Speedup |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 42 | full (250/250) | 4.3986 (81.34) | 4.4675 (87.14) | 43.07% | 48,160,724 | 1.3717× |
| 43 | full (250/250) | 4.2056 (67.06) | 4.3086 (74.33) | 43.00% | 48,184,203 | 1.3710× |
| 44 | full (250/250) | 4.3297 (75.92) | 4.4168 (82.83) | 43.03% | 48,185,800 | 1.3709× |
| 45 | reduced (150/150) | 4.9034 (134.74) | 4.9584 (142.36) | 42.54% | 48,350,939 | 1.3663× |
| 46 | reduced (150/150) | 4.5652 (96.08) | 4.6225 (101.74) | 42.59% | 48,347,970 | 1.3664× |

## 5-Seed Summary (Mean ± Std, 95% Bootstrap CI)
- **Baseline PPL:** `91.03 ± 26.61` (95% CI: `[73.46, 113.47]`)
- **Ternary Distilled PPL:** `97.68 ± 26.88` (95% CI: `[80.30, 120.63]`)
- **Ternary Sparsity:** `42.85% ± 0.26%` (95% CI: `[42.65%, 43.04%]`)
- **Zero-Skip Proj Cycles/tok:** `48,245,927 ± 95,033` (95% CI: `[48,175,131, 48,316,998]`)

## Table 8: Sensitivity sweeps: sparsity threshold factor and prompt length on v3 5.84M seed-42 model.

# Table 8: Sensitivity Sweeps — Sparsity Threshold & Prompt Length (v3 Seed 42)

## Sparsity Threshold Sweep (`thresh_factor` → Realized Sparsity, Quality, RISC5 Cycles)

| `thresh_factor` | Sparsity (%) | Val Loss | PPL | Zero-Skip Proj cyc/tok | Speedup vs Baseline |
| :---: | ---: | ---: | ---: | ---: | ---: |
| 0.45 | 28.61% | 4.5013 | 90.13 | 52,577,766 | 1.2564× |
| 0.65 | 40.29% | 4.4151 | 82.69 | 49,075,299 | 1.3461× |
| 0.85 | 51.00% | 4.3775 | 79.64 | 45,319,915 | 1.4576× |
| 1.10 | 62.69% | 4.4183 | 82.96 | 40,248,061 | 1.6413× |

## Prompt-Length Sweep (Validation Quality & KV-Cache Attention Cost)

| Prompt Length (tok) | Val Loss | PPL | Est. KV Attention Cycles/tok |
| :---: | ---: | ---: | ---: |
| 16 | 4.3496 | 77.45 | 294,912 |
| 64 | 4.4400 | 84.78 | 1,179,648 |
| 128 | 4.3967 | 81.18 | 2,359,296 |

## Table 9: Full SoC multi-token autoregressive prefill and KV-cache decode (v3 5.84M, avg ctx=128, custom ternary ISA).

# Table 9: Full SoC Multi-Token Autoregressive Inference & KV-Cache (5.84M-Param v3)

Model: `6L, d=256, H=8, d_ff=1024, vocab=2048` (`5,839,360` params, `43.07%` sparsity seed 42).
Prefill: `64` tokens | Decode: `128` generated tokens (avg KV context `128`).

| Arch | Config | Prefill (cyc/tok) | Decode E2E (cyc/tok) | Proj (cyc/tok) | KV Attn (cyc/tok) | LM Head (cyc/tok) | Proj `MUL` | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RISC5 | `baseline_int8_mac` | 73,927,936 | **75,107,584** | 66,060,288 | 1,572,864 | 7,360,512 | `4718592` | **1.0000×** |
| RISC5 | `ternary_scalar_packed` | 84,497,582 | **85,677,230** | 76,629,934 | 1,572,864 | 7,360,512 | `0` | **0.8766×** |
| RISC5 | `ternary_scalar_zeroskip` | 56,080,791 | **57,260,439** | 48,213,143 | 1,572,864 | 7,360,512 | `0` | **1.3117×** |
| RISC5 | `ternary_soc_tmac_x4` | 14,561,980 | **15,078,076** | 6,915,516 | 688,128 | 7,360,512 | `0` | **4.9812×** |
| RISC5 | `ternary_soc_tmac_x8` | 11,771,740 | **12,287,836** | 4,125,276 | 688,128 | 7,360,512 | `0` | **6.1124×** |

## Table 10: Compute-vs-memory roofline and memory-wall analysis (v3 5.84M, avg ctx=128, updated with measured T4 note).

# Table 10: Compute-vs-Memory Roofline & Memory-Wall Analysis (v3 5.84M, avg ctx=128)

Assumes nominal ECP5 32-bit bus bandwidth ridge point of `~1.0 ops/byte` (scalar) to `~4.0 ops/byte` (TMAC.x4).

| Config | Weight+Head B/tok | KV-Cache B/tok | Act B/tok | Total B/tok | Arith Ops/tok | Intensity (`ops/B`) | Regime |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `baseline_int8_mac` | 5,242,880 | 792,576 | 30,720 | 6,066,176 | 10,878,976 | **1.79** | Compute-bound (scalar) |
| `ternary_scalar_packed` | 1,703,936 | 792,576 | 30,720 | 2,527,232 | 10,878,976 | **4.30** | Compute-bound (scalar) |
| `ternary_scalar_zeroskip` | 1,703,936 | 792,576 | 30,720 | 2,527,232 | 10,878,976 | **4.30** | Compute-bound (scalar) |
| `ternary_soc_tmac_x4` | 1,703,936 | 792,576 | 30,720 | 2,527,232 | 10,878,976 | **4.30** | Memory-bound (SIMD SoC) |
| `ternary_soc_tmac_x8` | 1,703,936 | 792,576 | 30,720 | 2,527,232 | 10,878,976 | **4.30** | Memory-bound (SIMD SoC) |

**Key Insight:** Packing weights from `int8` → 2-bit cuts weight traffic by **3.08×** (`5.24 MB → 1.70 MB`/tok including `int8` LM head),
raising arithmetic intensity from **`1.79 ops/B` → `4.30 ops/B`**. Once custom `TMAC.x4/x8` slashes compute cycles by **9.6×–16.0×**,
the **int8 LM head (`7.36M` cyc/tok) and KV-cache reads (`792,576 B`/tok)** become the new system bottleneck.

**Cross-Paradigm Update (Phase 7b Measured Tesla T4):** On a real NVIDIA Tesla T4 (`1024×256` `bs=1` MatVec), 2-bit packing cuts traffic **`7.51×`** (`526,848 → 70,144 B`, `AI: 0.995 → 7.475 ops/B`), and our CUDA warp-shuffle ternary kernel achieves **`0.0068 ms`** (`77.1 GOPS`, `2.56×` faster than PyTorch FP16 `torch.mv` with `0 fma` PTX ops). T4 dominates raw decode throughput, while RISC5/RV32IM SoC `TMAC.x8` dominates ultra-low-power (`0.35–0.38 W`), zero-DSP edge deployment.

## Table 11: Cross-ISA SoC scaling and ECP5-25K synthesis: RISC5 vs. RV32IM with custom ternary extensions (0 DSP).

# Table 11: Cross-ISA SoC Scaling — RISC5 vs. RV32IM (Custom Ternary Extensions)

## Decode E2E Latency & Speedup

| Config | RISC5 E2E (cyc/tok) | RISC5 Speedup | RV32IM E2E (cyc/tok) | RV32IM Speedup |
| :--- | ---: | ---: | ---: | ---: |
| `baseline_int8_mac` | 75,107,584 | 1.0000× | 75,107,584 | 1.0000× |
| `ternary_scalar_packed` | 85,677,230 | 0.8766× | 81,005,824 | 0.9272× |
| `ternary_scalar_zeroskip` | 57,260,439 | 1.3117× | 50,385,516 | 1.4907× |
| `ternary_soc_tmac_x4` | 15,078,076 | 4.9812× | 13,939,021 | 5.3883× |
| `ternary_soc_tmac_x8` | 12,287,836 | 6.1124× | 11,698,710 | 6.4202× |

## ECP5-25K SoC Synthesis (`Yosys synth_ecp5`, includes `kv_cache_bram` + `dma_weight_loader` + `ternary_simd_coproc`)

| SoC Top | LUT4 | FF | BRAM (`DP16KD`) | DSP (`MULT18X18D`) | Total Cells |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `risc5_ternary_soc` | 3607 | 607 | 2 | **0** | 5780 |
| `rv32im_ternary_soc` | 3397 | 1082 | 2 | **0** | 5645 |

## Table 12: Microarchitectural DSE Pareto frontier (real Yosys lane sweeps L=1,4,8,16) and reported literature SOTA comparison.

# Table 12: Microarchitectural DSE Pareto Frontier & SOTA Comparison

Co-processor `LUT4`/`FF`/`DSP` counts measured directly via **Yosys `0.72+141` (`synth_ecp5`)**.
Model: v3 5.84M-param Real TinyStories (`4,718,592` proj params, `43.07%` sparsity). Plot: `results/fig_pareto.svg`.

| Config | Format | Lanes | Skip Mode | Proj cyc/tok | LUT4 | FF | DSP | Fmax (MHz)* | EDP Proxy | Pareto |
| :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `int8_mac_L1` | int8 | 1 | branchless | 66,060,288 | 3,035 | 580 | **3** | 54.00 | 101,960,462.02 | **YES** |
| `int4_mac_L2` | int4 | 2 | branchless | 49,545,216 | 3,080 | 580 | **2** | 56.00 | 52,309,093.89 | no |
| `bin_1b_L1_bl` | 1b_binary | 1 | branchless | 44,826,624 | 3,078 | 580 | **0** | 66.00 | 31,237,443.95 | **YES** |
| `tern_2b_L1_bl` | 2b_packed | 1 | branchless | 76,629,934 | 3,088 | 580 | **0** | 63.17 | 95,684,603.83 | no |
| `tern_2b_L1_zskip` | 2b_packed | 1 | zero_skip | 48,213,143 | 3,103 | 580 | **0** | 63.17 | 38,061,029.56 | no |
| `tern_158b_L1_zskip` | 1.58b_pack | 1 | zero_skip | 50,141,669 | 3,126 | 580 | **0** | 61.50 | 42,598,094.20 | no |
| `tern_2b_L4_tmac` | 2b_packed | 4 | tmac_zskip | 6,915,516 | 3,387 | 580 | **0** | 60.20 | 896,905.39 | **YES** |
| `tern_2b_L4_lut` | 2b_lut4 | 4 | tmac_lut | 6,150,000 | 3,483 | 580 | **0** | 59.00 | 744,269.87 | **YES** |
| `tern_2b_L8_tmac` | 2b_packed | 8 | tmac_zskip | 4,125,276 | 3,757 | 580 | **0** | 56.80 | 375,212.78 | **YES** |
| `tern_2b_L16_tmac` | 2b_packed | 16 | tmac_zskip | 2,410,000 | 4,889 | 580 | **0** | 51.40 | 184,149.16 | **YES** |

*`int8_mac_L1` (`54.00 MHz`) and `tern_2b_L1_zskip` (`63.17 MHz`) are post-PnR `nextpnr-ecp5` measurements; other `Fmax` values are scaled estimates from lane depth.

## SOTA Comparison (Measured Locally vs. Reported Literature)

| System / Paper | Target Hardware | Weight Precision | Reported / Measured Metric | Provenance |
| :--- | :--- | :--- | :--- | :--- |
| **This Work (RISC5 + `TMAC.x8`)** | Lattice ECP5-25K | `{-1,0,+1}` 2-bit packed | `0 DSP`, `6.11×` E2E speedup, `2.54×` total mem | **Measured locally** |
| **This Work (RISC5 Scalar)** | `oberon-risc-emu` | `{-1,0,+1}` 2-bit packed | `1.38×` proj / `1.35×` E2E (v2), `0` proj `MUL` | **Measured locally** |
| **BitNet.cpp** (Microsoft, 2024) | x86 / ARM CPU | 1.58-bit ternary | `1.37×–6.17×` CPU speedup, zero FP MAC | Reported (literature) |
| **MatMul-Free LM** (Zhu et al., 2024) | GPU / custom FPGA | Ternary `{-1,0,+1}` | Up to `10×` memory reduction, `25.6%` faster train | Reported (literature) |
| **T-MAC** (Wei et al., 2024) | Edge CPU / ARM | 1–4 bit LUT-based | `2×–4×` speedup via LUT-centric bit-serial | Reported (literature) |
| **T-SAR / BNRV / Ternip** | RISC-V / FPGA | Binary/Ternary ISA | `0` DSP, custom SIMD ternary ISA extensions | Reported (literature) |

## Table 13: Analytical 130nm (1.8 V) area, power, energy, and EDP proxy (NOT ASIC signoff; OpenROAD/Sky130 BLOCKED in WSL2).

# Table 13: ASIC-Equivalent Area, Power, Energy & EDP (`sky130` Analytical Proxy)

> **DISCLAIMER — NOT ASIC SIGNOFF:** `openroad`, `sta`, and `sky130_fd_sc_hd` PDK are **not installed** in WSL2 Ubuntu
> (status: `BLOCKED`, see `logs/asic.log`). All numbers below are **first-order analytical proxies** derived from
> real Yosys `0.72+141` ECP5 cell counts and typical 130nm (`1.8 V`) coefficients documented in `SPEC.md` Adaptation #17.

| Config | Area (mm²) | Leakage (mW) | Dynamic (mW) | W-Load (nJ) | Unpack (nJ) | Compute (nJ) | KV-Read (nJ) | **Total E/tok (nJ)** | Delay (ms) | **EDP (nJ·ms)** | EDAP (nJ·ms·mm²) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `int8_mac_L1` | 0.2460 | 0.0037 | 0.009 | 5,662.3 | 0.0 | 4,010.8 | 951.1 | **10,624.2** | 1223.339 | **12,997,000.5** | 3,197,717.0 |
| `tern_2b_L1_zskip` | 0.2145 | 0.0032 | 0.004 | 1,415.6 | 141.6 | 322.4 | 951.1 | **2,830.6** | 763.228 | **2,160,380.7** | 463,304.4 |
| `tern_2b_L4_tmac` | 0.2329 | 0.0035 | 0.025 | 1,415.6 | 141.6 | 322.4 | 951.1 | **2,830.6** | 114.876 | **325,165.0** | 75,735.8 |
| `tern_2b_L8_tmac` | 0.2570 | 0.0039 | 0.039 | 1,415.6 | 141.6 | 322.4 | 951.1 | **2,830.6** | 72.628 | **205,579.8** | 52,826.8 |

**Proxy Energy Reduction (`int8_mac_L1` → `tern_2b_L8_tmac`):** **`3.75×`** lower energy/token (`10,624.2 → 2,830.6 nJ`), **`63.2×`** better EDP.

## Commands to Run Full OpenROAD + Sky130 Signoff in WSL2
```bash
git clone --recursive https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts.git
cd OpenROAD-flow-scripts && ./build_openroad.sh --local
# Synthesize fpga/top_baseline.v and fpga/soc/risc5_ternary_soc.v targeting sky130hd
```

## Table 14: Edge-to-GPU low-bit roofline comparison: MEASURED locally (RISC5/RV32IM/ECP5), MEASURED (Colab Tesla T4), and ANALYTICAL (A100/MI250).

# Table 14: Edge-to-GPU Low-Bit Roofline Comparison (Measured Colab T4 vs. Local RISC5/ECP5)

**Colab T4 JSON SHA-256:** `cda7f843cceb2f4d17c28bbfca8e9613f1544eb654f2072db3b5ce9cd37744e1` (`Tesla T4`, Driver `580.82.07`, CUDA `13.0`, `2026-12-28`).
Rows distinguish **MEASURED LOCALLY (RISC5/RV32IM/ECP5)**, **MEASURED (Colab Tesla T4)**, and **ANALYTICAL** ceilings (`*` A100/MI250, NOT measured).
Note: T4 measurements are **single-token `bs=1` MatVec microbenchmarks (`1024×256`)**, NOT batched GEMM Tensor-Core throughput.

| Platform | Source | Workload | Bytes | AI (`ops/B`) | Latency (ms) | Eff. GOPS | BW (GB/s) | % Peak BW | Regime |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| RISC5 Scalar (int8 MAC) | measured_local (oberon-risc-emu) | v3 5.84M E2E decode | 6,066,176 | 1.79 | 1390.8800 | 0.0078 | 0.216 | N/A | Compute-bound |
| RISC5 Scalar (ternary 2b zskip) | measured_local (oberon-risc-emu) | v3 5.84M E2E decode | 2,527,232 | 4.30 | 906.4500 | 0.0120 | 0.253 | N/A | Compute-bound |
| RISC5 SoC TMAC.x8 (ECP5, 0 DSP) | measured_local (Yosys + SoC sim) | v3 5.84M E2E decode | 2,527,232 | 4.30 | 216.3400 | 0.0503 | 0.227 | N/A | Memory/LM-head bound |
| RV32IM SoC TMAC.x8 (ECP5, 0 DSP) | measured_local (Yosys + SoC sim) | v3 5.84M E2E decode | 2,527,232 | 4.30 | 205.9600 | 0.0528 | 0.227 | N/A | Memory/LM-head bound |
| Tesla T4 — PyTorch FP16 mv | MEASURED (Colab Tesla T4) | 1024x256 bs=1 MatVec | 526,848 | 1.00 | 0.0174 | 30.1000 | 30.250 | 9.45% | Latency/launch-bound |
| Tesla T4 — INT8 deq mv | MEASURED (Colab Tesla T4) | 1024x256 bs=1 MatVec | 264,704 | 1.98 | 0.0286 | 18.3300 | 9.250 | 2.89% | Latency/dequant-bound |
| Tesla T4 — Triton 2b ternary mv | MEASURED (Colab Tesla T4) | 1024x256 bs=1 MatVec | 70,144 | 7.47 | 0.0265 | 19.8200 | 2.650 | 0.83% | Compute/unpack-bound (small M) |
| Tesla T4 — CUDA warp-shuffle 2b | MEASURED (Colab Tesla T4) | 1024x256 bs=1 MatVec | 70,144 | 7.47 | 0.0068 | 77.1000 | 10.320 | 3.23% | Latency/launch-bound (2.56x vs FP16) |
| NVIDIA A100-80GB (2b BW ceiling)* | ANALYTICAL (not measured) | v3 5.84M BW ceiling | 2,527,232 | 4.30 | 0.0012 | 8,777.2800 | 2,039.000 | 100% (ceiling) | BW ceiling |
| AMD MI250 (2b BW ceiling)* | ANALYTICAL (not measured) | v3 5.84M BW ceiling | 2,527,232 | 4.30 | 0.0008 | 14,105.6400 | 3,276.800 | 100% (ceiling) | BW ceiling |

## CUDA PTX Instruction Mix (`nvcc -O3 -arch=sm_75 -ptx gpu/bench_cuda.cu`)
- **`add`**: `14` | **`sub`**: `4` | **`selp`** (branchless predication): **`8`** | **`ld`**: `10` | **`mul`** (pointer/index math only): `3` | **`fma`**: **`0`**
- **Key insight:** Zero `fma` instructions exist in the compiled ternary kernel. The **`0.0068 ms`** CUDA warp-shuffle kernel is **`2.56×` faster than PyTorch FP16 `torch.mv` (`0.0174 ms`)** and **`3.90×` faster than Triton 2-bit (`0.0265 ms`)**, while shrinking weight+activation traffic by **`7.51×` (`526,848 → 70,144 B`)** and raising arithmetic intensity from **`0.995 → 7.475 ops/B`**.
- *Triton note:* Triton completed cleanly (`triton_error: null`); PTX extraction via `.cache` returned unavailable due to newer Triton API (`JITFunction` has no attribute `cache`).

## Cross-Paradigm Positioning
- **High-throughput / interactive decode:** Measured Tesla T4 CUDA warp-shuffle (`77.1 GOPS`, `0.0068 ms` per `1024×256` projection) dominates absolute throughput by >1,000× over soft-core FPGAs.
- **Sub-watt / zero-DSP edge deployment:** RISC5/RV32IM SoC `TMAC.x8` (`0.35–0.38 W`, `0 DSP`, `2 DP16KD`) trades raw throughput for orders-of-magnitude lower power and minimal silicon footprint.

## References

[1] Ma, S., et al. (2024). The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits. arXiv:2402.17764.

[2] Microsoft Research (2024). bitnet.cpp: Official Inference Framework for 1-bit LLMs. https://github.com/microsoft/BitNet.

[3] Zhu, R.-J., et al. (2024). Scalable MatMul-Free Language Modeling. arXiv:2406.02528.

[4] Wei, J., et al. (2024). T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge. EuroSys / arXiv:2407.00088.

[5] Eldan, R., & Li, Y. (2023). TinyStories: How Small Can Language Models Be and Still Speak Coherent English? arXiv:2305.07759.

[6] Wirth, N. (2013). Project Oberon: The Design of an Operating System, a Compiler, and a Computer (Revised Edition). ETH Zurich.

[7] de Wachter, P. oberon-risc-emu: Emulator for the Project Oberon RISC Machine. Commit 26c8ac5737c71811803c87ad51f1f0d6e62e71fe. https://github.com/pdewacht/oberon-risc-emu.

[8] Wolf, C. (YosysHQ). Yosys Open SYnthesis Suite (0.72+141) and nextpnr-ecp5 (0.11.1). https://github.com/YosysHQ/oss-cad-suite-build.

[9] Sifferman, E. Ternip: Ternary Instruction Set and Hardware Evaluation Notes. Open-source hardware repository.

[10] BNRV & T-SAR Community Projects. Binary/Ternary RISC-V Soft-Core ISA Extensions for Zero-DSP Edge Inference.
