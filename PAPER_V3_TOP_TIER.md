# Hardware–Software Co-Design of MatMul-Free Ternary Small Language Models on Project Oberon RISC5 and RISC-V RV32IM

**Artifact Repository:** `https://github.com/satvikjoshi139-lab/risc5-ternary-slm-codesign`  
**Zenodo DOI:** `https://doi.org/10.5281/zenodo.25727249`  
**Emulator Baseline:** `pdewacht/oberon-risc-emu` @ `26c8ac5737c71811803c87ad51f1f0d6e62e71fe`  
**Real Dataset:** `roneneldan/TinyStories/TinyStories-valid.txt` (SHA-256 `94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4`, `fallback_used: false` for v3 5.84M)  
**FPGA Toolchain:** OSS CAD Suite `2026-12-28` (`Yosys 0.72+141`, `nextpnr-ecp5 0.11.1-247-g1d2a4934`, `Icarus Verilog 14.0`)

---

## Abstract

Minimalist scalar RISC processors are attractive targets for ultra-low-cost FPGA and embedded deployment of Small Language Models (SLMs), yet standard integer multiply-accumulate (MAC) layers strain both DSP slices and memory bandwidth. We present **v3 of `risc5-ternary-slm-codesign`**, an end-to-end, fully reproducible, CPU-only hardware–software co-design study of **MatMul-Free ternary (`{-1, 0, +1}`)** SLM inference across **Project Oberon RISC5**, **RISC-V RV32IM**, and **Lattice ECP5-25K FPGAs**. We instrument `oberon-risc-emu` (`ALU=1`, `LD/ST=2`, `MUL=4`, `Branch=1/2`), verify **0-mismatch lockstep equivalence across 147 retired instructions** against synthesizable `RISC5.v` RTL via Icarus Verilog 14.0, and evaluate both a `0.88M`-parameter synthetic-corpus toy model (v1/v2) and a **`5.84M`-parameter real TinyStories model** (v3, 5 training seeds with 95% bootstrap CIs). A four-variant executed ablation ladder proves that **eliminating `MUL` alone slows scalar RISC5 down (`0.8235×`)**; the net scalar speedup derives from **2-bit weight packing (`0.8615×`) and natural sparsity zero-skipping (`1.3828×` v1 / `1.3117×` v3)**. Knowledge distillation closes toy perplexity from **`5.26 → 1.8759 ± 0.1036`** (vs. `1.4007 ± 0.0052` baseline) and yields **`97.68 ± 26.88`** vs. **`91.03 ± 26.61`** baseline on 5-seed real TinyStories (`42.85% ± 0.26%` sparsity, `invalid = 0`). Adding custom ternary SIMD ISA extensions (`TMAC.x4/x8`, `TPACK`, `TZSKIP`), BRAM KV-cache (`2 DP16KD`), and DMA weight streaming achieves **`4.98×–6.11×` E2E decode speedup on RISC5 SoC** and **`5.39×–6.42×` on RV32IM SoC** with **`0 DSP` multipliers**, shifting the roofline from compute-bound (`1.79 ops/B`) to memory/LM-head-bound (`4.30 ops/B`). On Lattice ECP5-25K, the ternary datapath eliminates **all 3 `MULT18X18D` DSP blocks** for **`+15 LUT4`s (+0.49%)**, **`0` extra FFs**, and **`+17.0%` post-PnR `Fmax` (`54.00 → 63.17 MHz`)**. An explicitly labeled first-order 130nm analytical energy proxy estimates **`3.75×` lower energy/token** (`10,624.2 → 2,830.6 nJ`) and **`63.2×` lower EDP** for `tern_2b_L8_tmac` vs. `int8_mac_L1` (full OpenROAD/Sky130 signoff is `BLOCKED` on host).

---

## 1. Introduction & Contributions

Deploying autoregressive Transformers on minimal soft-core CPUs forces careful co-design between quantization algorithms, memory packing, ISA control flow, and FPGA primitives. Naive claims that "removing multiplications makes inference free" ignore scalar unpacking shifts, zero-skip branch overhead, and Amdahl ceilings from non-projection layers (KV-cache attention and the `int8` LM head).

Our v3 artifact makes seven reproducible contributions:
1. **Instrumented RISC5 Emulator & Lockstep Verification (`Phase 1–3, 6B`):** Real instruction-level counters in `oberon-risc-emu/src/risc.c` verified with **0 mismatches across 147 retired instructions** against `fpga/vendor/RISC5.v` in Icarus Verilog 14.0.
2. **Executed 4-Variant Ablation Ladder (`Table 3`):** Disentangles `MUL` removal, 2-bit packing, and zero-skipping on real RISC5 machine-code streams.
3. **Scaled 5.84M Real TinyStories & 5-Seed Statistics (`Tables 4, 7, 8`):** Multi-seed distillation (`invalid = 0`), 95% bootstrap CIs, sparsity-threshold sweep (`28.61%–62.69%`), and prompt-length sweep.
4. **Full End-to-End & KV-Cache Autoregressive SoC (`Tables 5, 9, 10`):** Custom ternary SIMD co-processor (`TMAC.x4/x8`, `TPACK`, `TZSKIP`), dual-port `DP16KD` KV-cache, streaming DMA, and compute-vs-memory roofline.
5. **Cross-Architecture Comparison (`Tables 6, 11`):** Matched RISC5 vs. RV32IM evaluation at both scalar and custom-SoC levels (`0 DSP` on both).
6. **Open-Source ECP5 Synthesis & Pareto DSE (`Tables 2, 12`, `fig_pareto.svg`):** Real Yosys `0.72+141` cell sweeps across `L ∈ {1, 4, 8, 16}` lanes and literature SOTA positioning.
7. **Cross-Platform CI, Paper & Upstream PR Packs (`Phase 6A, 6G`):** `Dockerfile`, `reproduce.sh`, `.github/workflows/ci.yml`, `results/repro_manifest.json`, and 4 standalone PR bundles in `upstream_prs/`.

---

## 2. Related Work

- **BitNet / BitNet.cpp** (Microsoft, 2024): 1.58-bit ternary LLM training and CPU kernels (*reported: 1.37×–6.17× CPU speedup*).
- **MatMul-Free LM** (Zhu et al., 2024): Ternary language modeling eliminating matmuls in recurrent/linear blocks (*reported: up to 10× memory reduction*).
- **T-MAC** (Wei et al., 2024): Lookup-table bit-serial kernels for 1–4 bit edge inference (*reported: 2×–4× speedup*).
- **T-SAR / BNRV / Ternip**: Custom RISC-V and FPGA binary/ternary ISA extensions (*reported: 0 DSP ternary SIMD*).
- **Project Oberon RISC5** (Wirth, 2013): Minimal 32-bit, 16-register, condition-code RISC ISA designed for compact FPGA synthesis.

---

## 3. Methodology

- **Fixed Cycle Model (`SPEC.md`):** `ALU=1`, `LD/ST=2`, `MUL=4`, `Branch=1` (not-taken) / `2` (taken). All v1/v2 RISC5 counts come from hand-encoded machine-code streams stepped inside patched `risc_single_step()`.
- **Lockstep Verification (`Phase 6B`):** `verif/emu_trace_gen.c` dumps golden per-instruction state (`PC`, `R0..R15`, `cyc_total`); `verif/lockstep_tb.v` steps unmodified `fpga/vendor/RISC5.v` in Icarus Verilog 14.0 (`0 mismatches` on `unit_cycle_model` [8], `smoke_baseline_mac` [64], and `smoke_ternary_matmul_free` [75]).
- **Models & Distillation:**
  - *v1/v2 Toy (synthetic `n=2000`, `vocab=340`):* `4L, d=128, H=4, d_ff=512` (`883,968` params, `294,144 B` ternary vs `883,968 B` baseline).
  - *v3 Scaled (real `TinyStories-valid.txt`, `n=6000`, `vocab=2048`):* `6L, d=256, H=8, d_ff=1024, block_size=256` (`5,839,360` params, `2,300,416 B` ternary vs `5,839,360 B` baseline, `2.538×` total / `4.000×` projections). Trained with `torch.set_num_threads(2)`, teacher warm-start, KL distillation (`α=0.5, T=2.0`), cosine LR, seeds `42–44` full (`250/250` steps) and `45–46` reduced (`150/150` steps).
- **SoC & FPGA (`Phase 4, 6D, 6E`):** Synthesized on Lattice ECP5-25K (`Yosys 0.72+141`, `nextpnr-ecp5` `CABGA381`, `--lpf-allow-unconstrained`).
- **ASIC Proxy (`Phase 6F`):** WSL2 OpenROAD/Sky130 is `BLOCKED` (`logs/asic.log`); `results/table13_asic_energy.csv/.md` provides a transparently labeled first-order 130nm (`1.8 V`) analytical proxy from real Yosys cell counts (`SPEC.md` Adaptation #17).

---

## 4. Complete Results Index (Tables 1–13)

All full tables live in `results/`:

- **Table 1 (`results/table1_paper.md`):** v1 projection-only RISC5 comparison (`11,005,440 → 7,958,739` cyc/tok, **`1.3828×`**, `0` `MUL`, `3.005×` compression).
- **Table 2 (`results/table2_fpga_area.md`):** ECP5-25K area/timing (`top_baseline`: `3,035 LUT4, 580 FF, 3 DSP, 54.00 MHz` vs `top_ternary`: `3,050 LUT4, 580 FF, 0 DSP, 63.17 MHz`, **`+15 LUT4`, `+17.0% Fmax`**).
- **Table 3 (`results/table3_ablation.md`):** Executed RISC5 ablation ladder (`baseline_int8_mac` `1.0000×` → `ternary_unpacked_branchless` **`0.8235×`** → `ternary_packed_branchless` **`0.8615×`** → `ternary_packed_zeroskip` **`1.3828×`**).
- **Table 4 (`results/table4_quality.md`):** v2 toy distillation across 3 seeds (`v1 ternary PPL 5.26` → **`1.8759 ± 0.1036`** vs baseline `1.4007 ± 0.0052`).
- **Table 5 (`results/table5_e2e.md`):** v2 full end-to-end RISC5 cycles (`1.3789×` proj / **`1.3499×` E2E**; `proj_mul_ops = 0`; shared `int8` LM head `612,684` cyc/tok).
- **Table 6 (`results/table6_riscv_vs_risc5.md`):** v2 RV32IM vs RISC5 (`MUL=4c`: `1.4138×` proj / `1.3814×` E2E vs `1.3789×` / `1.3499×`; `MUL=3c`: `1.3127×` / `1.2897×`).
- **Table 7 (`results/table7_scaled_quality.md`):** v3 5.84M Real TinyStories 5-seed summary (`Baseline PPL 91.03 ± 26.61` [CI `73.46, 113.47`] vs `Ternary PPL 97.68 ± 26.88` [CI `80.30, 120.63`]; sparsity `42.85% ± 0.26%`; zero-skip proj `48,245,927 ± 95,033` cyc/tok).
- **Table 8 (`results/table8_stats_sensitivity.md`):** Sparsity sweep (`tf=0.85` → `51.00%` sparsity, **best PPL `79.64`**, **`1.4576×`** speedup; `tf=1.10` → `62.69%`, **`1.6413×`**) & prompt-length sweep (`16/64/128` tok).
- **Table 9 (`results/table9_soc_e2e_kv.md`):** v3 SoC autoregressive KV-cache decode (`baseline` `75.11M` → `scalar_zeroskip` `57.26M` [`1.3117×`] → `TMAC.x4` `15.08M` [`4.9812×`] → **`TMAC.x8` `12.29M` [`6.1124×`]**).
- **Table 10 (`results/table10_roofline_memory_wall.md`):** Memory-wall roofline (`5.24 MB → 1.70 MB`/tok weights+head; arithmetic intensity `1.79 → 4.30 ops/B`; SIMD SoC becomes memory/LM-head bound).
- **Table 11 (`results/table11_riscv_vs_risc5_soc.md`):** Cross-ISA SoC scaling (`TMAC.x8`: RISC5 `6.1124×` [`3,607 LUT4, 607 FF, 2 DP16KD, 0 DSP`] vs RV32IM `6.4202×` [`3,397 LUT4, 1,082 FF, 2 DP16KD, 0 DSP`]).
- **Table 12 (`results/table12_pareto_dse.md`, `results/fig_pareto.svg`):** Real Yosys lane sweep (`L=1: 54`, `L=4: 353`, `L=8: 723`, `L=16: 1855` LUT4, all `0 DSP`), Pareto frontier, and literature SOTA table.
- **Table 13 (`results/table13_asic_energy.md`):** **Analytical 130nm Proxy (NOT ASIC signoff)** (`10,624.2 → 2,830.6 nJ/tok` = **`3.75×`** energy reduction, **`63.2×`** EDP improvement for `tern_2b_L8_tmac` vs `int8_mac_L1`).
- **Table 14 (`results/table14_gpu_roofline.md`):** **Measured Colab NVIDIA Tesla T4 vs. Local RISC5/RV32IM/ECP5 (Phase 7b)** — real `Tesla T4` CUDA warp-shuffle 2-bit ternary (`0.0068 ms`, `77.1 GOPS`, `10.32 GB/s`, `2.56×` vs PyTorch FP16 `0.0174 ms`, `7.51×` less traffic, PTX: `14 add, 4 sub, 8 selp, 10 ld, 3 mul, 0 fma`) and Triton 2-bit (`0.0265 ms`, `triton_error: null`), alongside `ANALYTICAL` A100-80GB/MI250 ceilings.

---

## 5. Threats to Validity & Explicit Claim Boundaries

1. **Measured Locally vs. Reported SOTA:** All Table 1–12 hardware/cycle numbers are measured locally via patched `oberon-risc-emu`, Icarus Verilog 14.0, Yosys `0.72+141`, and `nextpnr-ecp5`. Literature SOTA rows in Table 12 are explicitly tagged `"Reported (literature)"`.
2. **Real vs. Synthetic Dataset:** v1/v2 (0.88M) used `synthetic_tinystories(n=2000)` (`fallback_used: true`); v3 (5.84M) uses **real `TinyStories-valid.txt`** (`fallback_used: false`, SHA-256 logged).
3. **FPGA Synthesis vs. ASIC Proxy:** Table 2, 11, and 12 area/DSP counts are **real Yosys `synth_ecp5` measurements** (with `--lpf-allow-unconstrained` Fmax on `nextpnr-ecp5`). Table 13 ASIC energy/EDP numbers are **explicitly labeled analytical 130nm proxies**, NOT OpenROAD/OpenSTA signoff (`BLOCKED` in WSL2).
4. **CPU Training Budget & Determinism:** v3 seeds `45–46` used a reduced `150/150`-step budget (`42–44` used `250/250`). Cycle counts under fixed weights/latencies are deterministic across inference seeds; training-seed variance is captured across 5 seeds in Table 7.

---

## 6. Artifact Appendix & Reproducibility

```powershell
# Full Windows pipeline (switches: -SkipTrain -SkipDistill -SkipV3Train -SkipE2E -SkipRiscv -SkipFpga -SkipLockstep -SkipSoc -SkipDse -SkipAsic)
powershell -ExecutionPolicy Bypass -File .\reproduce.ps1

# Fast cross-platform validation
powershell -ExecutionPolicy Bypass -File .\validate.ps1
powershell -ExecutionPolicy Bypass -File .\verif\validate_lockstep.ps1
powershell -ExecutionPolicy Bypass -File .\fpga\validate_fpga.ps1
```
Linux/Docker equivalents: `Dockerfile`, `reproduce.sh`, `validate.sh`, `.github/workflows/ci.yml`, `results/repro_manifest.json`.
