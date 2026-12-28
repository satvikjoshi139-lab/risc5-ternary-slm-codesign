Dear Editor,

Please find enclosed our manuscript entitled:

**"Multiplier-Free Ternary Projections on Minimal Non-Pipelined ISAs: Cycle-Accurate Emulation, Lockstep RTL Verification, and FPGA/GPU Co-Design Characterization"**

for consideration as a full research article.

This work investigates hardware–software co-design of ternary (`{-1, 0, +1}`) MatMul-free Small Language Model (SLM) inference across minimal scalar processors (**Project Oberon RISC5** and **RISC-V RV32IM**), open-source FPGA synthesis (**Lattice ECP5-25K**), and a measured **NVIDIA Tesla T4** GPU microbenchmark bridge. In contrast to prior claims that removing multiplications yields automatic speedups, our executed four-variant RISC5 ablation ladder demonstrates that eliminating `MUL` alone produces a net slowdown (`0.8235×`); the realized scalar gain (`1.3828×` v1 / `1.3117×` v3) requires combining **2-bit packing** with **sparsity-driven zero-skipping**.

Our key verified contributions include:
- Instrumented `oberon-risc-emu` profiling verified via **0-mismatch lockstep equivalence across 147 retired instructions** against synthesizable `RISC5.v` RTL in Icarus Verilog 14.0.
- A **5.84M-parameter real TinyStories** 5-seed distillation study with 95% bootstrap confidence intervals, strict `{-1, 0, +1}` weight export (`invalid = 0`), and sparsity/prompt-length sweeps.
- Custom ternary SIMD SoC extensions (`TMAC.x4/x8`, `TPACK`, `TZSKIP`), dual-port `DP16KD` KV-cache BRAM, and roofline analysis reaching **`6.1124×` E2E decode speedup on RISC5** and **`6.4202×` on RV32IM** with **`0 DSP` multipliers**.
- Lattice ECP5-25K synthesis eliminating all **3 `MULT18X18D` DSP blocks** for only **`+15 LUT4`s (+0.49%)** and **`+17.0%` post-PnR `Fmax` (`54.00 → 63.17 MHz`)**.
- Real **Google Colab NVIDIA Tesla T4** measurements (`CUDA warp-shuffle 0.0068 ms`, `77.10 GOPS`, **`2.56×` faster than PyTorch FP16 `torch.mv`**, `7.51×` less traffic, PTX: `14 add, 4 sub, 8 selp, 10 ld, 3 addr mul, 0 fma`).

All code, scripts, patches, datasets provenance hashes, and validation suites are publicly available and reproducible at:
`https://github.com/satvikjoshi139-lab/risc5-ternary-slm-codesign` (commit `6342670`).

This manuscript is original, has not been published elsewhere, and is not under consideration by any other journal. All authors declare no competing financial interests.

Sincerely,

Satvik Joshi  
KIIT University, Bhubaneswar, India  
Email: `[corresponding-author@example.edu]`
