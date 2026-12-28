**Title:** Feature request: opt-in instruction-mix & cycle-model JSON profiling (`--profile-json`)

Would the maintainers be open to an opt-in, zero-impact profiling patch (`struct RISC_Profile` + headless step/JSON dump helpers) for `oberon-risc-emu`?

We use it in our reproducible hardware–software co-design study ([risc5-ternary-slm-codesign](https://github.com/satvikjoshi139-lab/risc5-ternary-slm-codesign)) to profile MatMul-free ternary SLM inference against a baseline MAC kernel and verify 0-mismatch lockstep equivalence against a minimal `RISC5.v` RTL core. Happy to adjust naming/flags (`--profile-json`, `--headless`) to match upstream style!
