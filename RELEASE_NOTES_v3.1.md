# Release Notes — `v3.1`

**Date:** 2026-12-29  
**Base Verified Commit:** `6342670` (`https://github.com/satvikjoshi139-lab/risc5-ternary-slm-codesign`)  
**Zenodo DOI:** [`10.5281/zenodo.25727249`](https://doi.org/10.5281/zenodo.25727249)

## Summary of Phases (1 → 7c)
- **Phase 1–3 (`eb7a3a3`, `19df075`):** Frozen `SPEC.md`, patched `pdewacht/oberon-risc-emu` (`26c8ac5737c71811803c87ad51f1f0d6e62e71fe`), `0.88M`-param toy SLM (`synthetic_tinystories`), 2-bit packed ternary export (`invalid = 0`), projection-only RISC5 comparison (`1.3828×`, `0 MUL`, `3.005×` compression).
- **Phase 4 (`a1ef52b`):** Lattice ECP5-25K synthesis (`Yosys 0.72+141` + `nextpnr-ecp5`): `3 → 0 MULT18X18D` DSPs, `+15 LUT4` (+0.49%), `0` extra FFs, **`54.00 → 63.17 MHz` (+17.0% `Fmax`)**.
- **Phase 5 (`2812941`):** 4-variant executed RISC5 ablation ladder (`0.8235×` → `0.8615×` → `1.3828×`), 3-seed distillation (`PPL 5.26 → 1.8759 ± 0.1036`), full E2E RISC5 cycles (`1.3789×` proj / `1.3499×` E2E), RV32IM cross-ISA runner (`1.4138×` / `1.3814×` at `MUL=4c`).
- **Phase 6A (`9437a9d`):** `Dockerfile`, `reproduce.sh`, `validate.sh`, `.github/workflows/ci.yml`, `results/repro_manifest.json`.
- **Phase 6B (`a10b0d0`):** Icarus Verilog `14.0` emulator ↔ RTL lockstep equivalence (**`0` mismatches across `147` retired instructions**).
- **Phase 6C (`578340f`):** Real `TinyStories-valid.txt` (`SHA-256: 94e43181...`, `fallback_used: false`), scaled **`5.84M`-param** 5-seed distillation (`PPL 97.68 ± 26.88` vs `91.03 ± 26.61` baseline, `42.85% ± 0.26%` sparsity, `invalid = 0`), sparsity & prompt-length sweeps.
- **Phase 6D (`0ffb8c6`):** Custom ternary SIMD SoC RTL (`TMAC.x4/x8`, `TPACK`, `TZSKIP`, `DP16KD=2` KV-cache, DMA), roofline (`1.79 → 4.30 ops/B`), **`6.1124×` RISC5 / `6.4202×` RV32IM** decode speedup (`0 DSP`).
- **Phase 6E (`aab72ca`):** Real Yosys ECP5 Pareto DSE (`L=1, 4, 8, 16`), `results/fig_pareto.svg`, and literature SOTA table.
- **Phase 6F (`e0712e3`):** Explicitly labeled analytical 130nm energy/EDP proxy (**NOT ASIC signoff**; OpenROAD/Sky130 `BLOCKED` in WSL2).
- **Phase 6G (`7982357`):** `PAPER_V3_TOP_TIER.md` + 4 standalone weight-free bundles in `upstream_prs/`.
- **Phase 7 / 7b (`b6ee6ba`, `f166464`, `6342670`):** GPU low-bit Triton/CUDA/HIP suite + **real Google Colab NVIDIA Tesla T4** ingestion (`CUDA warp-shuffle 0.0068 ms`, **`77.10 GOPS`**, **`2.56×` vs PyTorch FP16 `0.0174 ms`**, **`7.51×` less traffic**, PTX: `14 add, 4 sub, 8 selp, 10 ld, 3 addr mul, 0 fma`).
- **Phase 7c:** Elsevier/ScienceDirect-formatted DOCX manuscript (`paper/SCIENCEDIRECT_MANUSCRIPT_v3_1.docx`), plaintext mirror (`paper/SCIENCEDIRECT_MANUSCRIPT_v3_1.md`), `paper/cover_letter_draft.md`, `paper/highlights.txt`, `CITATION.cff`, and `RELEASE_NOTES_v3.1.md`.

## Verification Status
- `validate.ps1`: **PASS** (36/36)
- `verif/validate_lockstep.ps1`: **PASS** (0 mismatches / 147 steps)
- `fpga/validate_fpga.ps1`: **PASS** (`0` DSP ternary, `3` DSP baseline)
- `gpu/validate_gpu.ps1`: **PASS** (measured Colab Tesla T4 verified)
