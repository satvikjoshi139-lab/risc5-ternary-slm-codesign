**Title:** Community Benchmark: MatMul-Free Ternary SLM on Project Oberon RISC5 & Lattice ECP5 (0 DSP)

Sharing a fully reproducible, CPU-only laptop artifact evaluating ternary `{-1, 0, +1}` MatMul-free SLMs (0.88M toy & 5.84M Real TinyStories) on minimal scalar ISAs (RISC5 & RV32IM) and open-source Lattice ECP5 synthesis:

- Repo: https://github.com/satvikjoshi139-lab/risc5-ternary-slm-codesign
- Executed ablation isolates `MUL` elimination (`0.8235×` slowdown alone) vs. 2-bit packing (`0.8615×`) vs. sparsity zero-skip (`1.3828×`).
- Knowledge distillation closes toy PPL from `5.26 → 1.88 ± 0.10` and achieves `97.68 ± 26.88` vs `91.03 ± 26.61` baseline on 5-seed Real TinyStories (`5.84M` params).
