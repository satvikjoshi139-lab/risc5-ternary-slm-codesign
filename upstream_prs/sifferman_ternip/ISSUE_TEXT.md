**Title:** Share cross-ISA benchmark data: RISC5 vs. RV32IM ternary SLM projections (`0 DSP` on ECP5)

Sharing an open-source, reproducible benchmark comparing custom ternary SIMD extensions (`TMAC.x4/x8`, `TPACK`, `TZSKIP`) across **Project Oberon RISC5** and **RISC-V RV32IM** on a 5.84M-param distilled TinyStories SLM (`fallback_used: false`).

- Repo: https://github.com/satvikjoshi139-lab/risc5-ternary-slm-codesign
- Yosys `0.72+141` ECP5-25K: `risc5_ternary_soc` (`3,607 LUT4, 607 FF, 2 DP16KD, 0 DSP`) vs `rv32im_ternary_soc` (`3,397 LUT4, 1,082 FF, 2 DP16KD, 0 DSP`).

Would a short community benchmark pointer or adapter script fit in Ternip's docs/benchmarks?
