# PR: Optional Cycle-Model Profiling & Headless Lockstep Helpers

## Summary
Adds an **opt-in** cycle-counter and instruction-mix profiler (`struct RISC_Profile`) plus headless RAM/register step helpers to `src/risc.h`, `src/risc.c`, and `src/sdl-main.c` (`atexit`/`SIGINT` JSON dump to `results/emu_profile.json`).

- Zero overhead to existing GUI behavior; default disk-image boot is unchanged.
- Verified with **0 mismatches across 147 retired instructions** in lockstep against a clean-room `RISC5.v` RTL model using Icarus Verilog 14.0.
- Full patch available at `profiling.patch` (against pinned commit `26c8ac5737c71811803c87ad51f1f0d6e62e71fe`).

## Motivation
Researchers evaluating neural / DSP / compiler workloads on Project Oberon RISC5 need deterministic per-opcode instruction-mix counts (`alu_ops`, `mul_ops`, `ldst_ops`, `branch_ops`, `cyc_total`) without maintaining out-of-tree forks.

## Testing
- Compile `src/risc.c` and `src/risc-fp.c` with `-std=c99 -O2 -Wall -Wextra`.
- Run `runtime/risc5_cycle_runner.c` or `verif/run_lockstep.ps1` (`LOCKSTEP VALIDATION: PASS`).
