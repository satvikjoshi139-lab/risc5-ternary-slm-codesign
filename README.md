# risc5-ternary-slm-codesign

![Validation](https://img.shields.io/badge/validate.ps1-PASS-1a7f37) ![Lockstep](https://img.shields.io/badge/RTL%20Lockstep-0%20mismatches%20%2F%20147%20steps-1a7f37) ![FPGA](https://img.shields.io/badge/ECP5--25K-0%20DSP%20%7C%2063.17%20MHz-1f6feb) ![Dataset](https://img.shields.io/badge/TinyStories-Real%205.84M%20(5%20seeds)-6f42c1) ![ASIC](https://img.shields.io/badge/Sky130%20ASIC-Analytical%20Proxy-d29922)

End-to-end, reproducible, CPU-only hardware–software co-design study of **MatMul-Free Ternary (`{-1, 0, +1}`) Small Language Models (SLMs)** on **Project Oberon RISC5**, **RISC-V RV32IM**, and **Lattice ECP5-25K FPGAs**.

Full manuscript: **[`PAPER_V3_TOP_TIER.md`](PAPER_V3_TOP_TIER.md)** | Contract & Adaptations (#1–#17): **[`SPEC.md`](SPEC.md)**

## Headline Results (Tables 1–13)

| Metric | Baseline (`int8` MAC) | Ternary (`{-1,0,+1}` 2-bit) | Delta / Speedup | Source |
| :--- | ---: | ---: | ---: | :--- |
| **Scalar Proj Cycles/tok** (v1 0.88M) | 11,005,440 | 7,958,739 | **1.3828×** (`0 MUL`) | `results/table1_paper.md` |
| **Scalar E2E Cycles/tok** (v2 0.88M) | 11,667,900 | 8,643,470 | **1.3499×** | `results/table5_e2e.md` |
| **Ablation Ladder** (v1 RISC5) | 1.0000× | `0.8235×` → `0.8615×` → `1.3828×` | Sparsity drives speedup | `results/table3_ablation.md` |
| **Scaled 5.84M Real TinyStories PPL** (5 seeds) | 91.03 ± 26.61 | **97.68 ± 26.88** (`42.85%` sp.) | `invalid = 0`, `2.54×` mem | `results/table7_scaled_quality.md` |
| **SoC `TMAC.x8` Decode E2E** (v3 5.84M) | 75,107,584 | **12,287,836** (`0` proj `MUL`) | **6.1124×** (RV32IM: **6.4202×**) | `results/table9_soc_e2e_kv.md` |
| **Roofline Intensity** (avg ctx=128) | 1.79 ops/B | **4.30 ops/B** | `3.08×` less weight traffic | `results/table10_roofline_memory_wall.md` |
| **ECP5-25K Core DSP / LUT4 / Fmax** | 3 / 3,035 / 54.00 MHz | **0 / 3,050 / 63.17 MHz** | **-100% DSP, +17.0% Fmax** | `results/table2_fpga_area.md` |
| **ECP5-25K Full SoC (`DP16KD=2`)** | — | `3,607 LUT4, 607 FF, 0 DSP` | RV32IM: `3,397 LUT4, 1,082 FF` | `results/table11_riscv_vs_risc5_soc.md` |
| **RTL Lockstep Equivalence** (Icarus 14.0) | — | 147 retired instructions | **0 mismatches** | `results/lockstep_report.json` |
| **130nm Energy / EDP** (*Analytical Proxy*) | 10,624.2 nJ | **2,830.6 nJ** (`tern_2b_L8_tmac`) | **3.75× E / 63.2× EDP** | `results/table13_asic_energy.md` |

## Quickstart (Windows PowerShell / Linux / Docker)

```powershell
# Windows PowerShell (full or selective)
powershell -ExecutionPolicy Bypass -File .\reproduce.ps1 -SkipTrain -SkipDistill -SkipV3Train -SkipFpga -SkipAsic
powershell -ExecutionPolicy Bypass -File .\validate.ps1
powershell -ExecutionPolicy Bypass -File .\verif\validate_lockstep.ps1
powershell -ExecutionPolicy Bypass -File .\fpga\validate_fpga.ps1
```

```bash
# Linux / WSL2 / Docker
docker build -t risc5-ternary-slm . && docker run --rm risc5-ternary-slm
./reproduce.sh --skip-train --skip-distill --skip-v3-train --skip-fpga --skip-asic
```

## From Minimal-ISA Edge Co-Design to GPU Low-Bit Inference (Phase 7)

The same `{-1, 0, +1}` 2-bit packing, branchless predication, and Amdahl/LM-head bottleneck insights transfer directly from RISC5/ECP5 to NVIDIA/AMD GPUs during memory-bandwidth-bound `bs=1` decode (`AI = 0.90–4.30 ops/B`):
- **Runnable GPU suite:** `gpu/bench_triton.py` (Triton), `gpu/bench_cuda.cu` (CUDA C++ warp shuffle), `gpu/bench_hip.cpp` (AMD HIP), and one-click free Colab T4 notebook [`gpu/bench_colab.ipynb`](gpu/bench_colab.ipynb).
- **Status on current host:** `BLOCKED` (no local NVIDIA/AMD GPU, `torch 2.13.0+cpu`). Table 14 ([`results/table14_gpu_roofline.md`](results/table14_gpu_roofline.md)) cleanly separates **measured local** RISC5/RV32IM/ECP5 rows from **analytical public-spec bandwidth ceilings** (T4, A100-80GB, MI250).

## Claim Boundaries
- **Dataset:** v1/v2 (`0.88M`) use synthetic fallback (`fallback_used: true`); v3 (`5.84M`) uses real `TinyStories-valid.txt` (`fallback_used: false`).
- **FPGA vs. ASIC:** Table 2, 11, 12 area/DSP counts are **real Yosys `synth_ecp5` measurements**; Table 13 ASIC values are **explicitly labeled analytical 130nm proxies** (OpenROAD/Sky130 `BLOCKED` in WSL2).
- **Upstream PR Packs:** Standalone, weight-free bundles ready under `upstream_prs/` (`pdewacht_oberon_risc_emu`, `sifferman_ternip`, `matmulfreelm_bitnet`, `awesome_lists`).
