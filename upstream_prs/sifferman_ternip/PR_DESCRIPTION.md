# PR: Community Benchmark Note — RISC5 vs. RV32IM Ternary SLM Co-Design

## Summary
Adds a lightweight benchmark note comparing Project Oberon **RISC5** and **RISC-V RV32IM** on matched 5.84M-param Real TinyStories ternary (`{-1, 0, +1}`) projection and end-to-end SoC workloads (`TMAC.x4`, `TMAC.x8`, `TPACK`, `TZSKIP`).

- No large weights included; links to full reproducible repo: https://github.com/satvikjoshi139-lab/risc5-ternary-slm-codesign
- Headline findings:
  - Scalar `MUL` elimination alone slows RISC5 down (`0.8235×`); 2-bit packing + 43% sparsity zero-skip recovers **`1.3828×`** (v1) / **`1.3117×`** (v3 5.84M).
  - Custom SIMD `TMAC.x8` reaches **`6.1124×`** E2E on RISC5 SoC vs **`6.4202×`** on RV32IM SoC (`0 DSP` on Lattice ECP5-25K).
