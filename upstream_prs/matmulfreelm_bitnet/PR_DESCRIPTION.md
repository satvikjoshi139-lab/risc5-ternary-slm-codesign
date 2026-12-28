# PR: Add Community Benchmark — `risc5_ternary_slm` (Scalar RISC5 & Lattice ECP5)

## Summary
Adds `benchmarks/community/risc5_ternary_slm/README.md` summarizing reproducible MatMul-free ternary (`{-1, 0, +1}`) SLM inference results on:
- **Project Oberon RISC5** (`pdewacht/oberon-risc-emu`, lockstep verified with Icarus Verilog 14.0 — 0 mismatches / 147 steps)
- **RISC-V RV32IM** cross-ISA runner (`MUL=4c` and `MUL=3c` sensitivity)
- **Lattice ECP5-25K FPGA** (`Yosys 0.72+141` + `nextpnr-ecp5`): `3 → 0 MULT18X18D` DSPs, `+15 LUT4`, `+17.0% Fmax` (`54.00 → 63.17 MHz`)

No weights or large binaries included.
