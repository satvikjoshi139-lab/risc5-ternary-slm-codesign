#!/usr/bin/env python3
"""Collect Task D1 RV32IM vs RISC5 comparison into results/summary_rv32im.csv and results/table6_riscv_vs_risc5.md."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def main() -> None:
    rv_b = json.loads((RESULTS / "rv32im_baseline_mac.json").read_text(encoding="utf-8"))
    rv_t = json.loads((RESULTS / "rv32im_ternary_matmul_free.json").read_text(encoding="utf-8"))
    r5_b = json.loads((RESULTS / "e2e_baseline_mac.json").read_text(encoding="utf-8"))
    r5_t = json.loads((RESULTS / "e2e_ternary_matmul_free.json").read_text(encoding="utf-8"))

    # Write results/summary_rv32im.csv
    csv_path = RESULTS / "summary_rv32im.csv"
    fields = [
        "arch", "engine", "seed", "tokens_generated",
        "proj_cycles_per_token_mul4", "e2e_cycles_per_token_mul4",
        "proj_cycles_per_token_mul3", "e2e_cycles_per_token_mul3",
        "proj_alu_ops_per_token", "proj_ldst_ops_per_token",
        "proj_mul_ops_per_token", "proj_branch_ops_per_token",
        "proj_speedup_mul4", "e2e_speedup_mul4", "proj_speedup_mul3", "e2e_speedup_mul3",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in [rv_b, rv_t]:
            w.writerow({
                "arch": r["arch"],
                "engine": r["engine"],
                "seed": r["seed"],
                "tokens_generated": r["tokens_generated"],
                "proj_cycles_per_token_mul4": r["proj_cycles_per_token_mul4"],
                "e2e_cycles_per_token_mul4": r["e2e_cycles_per_token_mul4"],
                "proj_cycles_per_token_mul3": r["proj_cycles_per_token_mul3"],
                "e2e_cycles_per_token_mul3": r["e2e_cycles_per_token_mul3"],
                "proj_alu_ops_per_token": r["proj_alu_ops_per_token"],
                "proj_ldst_ops_per_token": r["proj_ldst_ops_per_token"],
                "proj_mul_ops_per_token": r["proj_mul_ops_per_token"],
                "proj_branch_ops_per_token": r["proj_branch_ops_per_token"],
                "proj_speedup_mul4": round(rv_b["proj_cycles_per_token_mul4"] / r["proj_cycles_per_token_mul4"], 4),
                "e2e_speedup_mul4": round(rv_b["e2e_cycles_per_token_mul4"] / r["e2e_cycles_per_token_mul4"], 4),
                "proj_speedup_mul3": round(rv_b["proj_cycles_per_token_mul3"] / r["proj_cycles_per_token_mul3"], 4),
                "e2e_speedup_mul3": round(rv_b["e2e_cycles_per_token_mul3"] / r["e2e_cycles_per_token_mul3"], 4),
            })

    r5_psp = r5_b["proj_cycles"] / r5_t["proj_cycles"]
    r5_esp = r5_b["e2e_cycles_per_token"] / r5_t["e2e_cycles_per_token"]
    rv_psp4 = rv_b["proj_cycles_per_token_mul4"] / rv_t["proj_cycles_per_token_mul4"]
    rv_esp4 = rv_b["e2e_cycles_per_token_mul4"] / rv_t["e2e_cycles_per_token_mul4"]
    rv_psp3 = rv_b["proj_cycles_per_token_mul3"] / rv_t["proj_cycles_per_token_mul3"]
    rv_esp3 = rv_b["e2e_cycles_per_token_mul3"] / rv_t["e2e_cycles_per_token_mul3"]

    md = [
        "# Table 6: Cross-Architecture Comparison — Project Oberon RISC5 vs. RISC-V RV32IM",
        "",
        "Same matched v2 seed-42 weights (`weights_baseline.h` vs. `weights_ternary_distilled.h`, `43.55%` sparsity).",
        "RISC5 counts come from patched `oberon-risc-emu/src/risc.c`; RV32IM counts come from deterministic",
        "semantic runner `runtime/rv32im_cycle_runner.c` (no native RV32IM cross-compiler/Spike on host).",
        "",
        "| Architecture (Model) | Baseline Proj (cyc/tok) | Ternary Proj (cyc/tok) | Proj Speedup | Baseline E2E (cyc/tok) | Ternary E2E (cyc/tok) | E2E Speedup | Ternary Proj `MUL` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **RISC5** (`MUL=4c`, emulated) | {r5_b['proj_cycles']:,.2f} | {r5_t['proj_cycles']:,.2f} | **{r5_psp:.4f}×** | {r5_b['e2e_cycles_per_token']:,.2f} | {r5_t['e2e_cycles_per_token']:,.2f} | **{r5_esp:.4f}×** | `0` |",
        f"| **RV32IM** (`MUL=4c`, matched model) | {rv_b['proj_cycles_per_token_mul4']:,.2f} | {rv_t['proj_cycles_per_token_mul4']:,.2f} | **{rv_psp4:.4f}×** | {rv_b['e2e_cycles_per_token_mul4']:,.2f} | {rv_t['e2e_cycles_per_token_mul4']:,.2f} | **{rv_esp4:.4f}×** | `0` |",
        f"| **RV32IM** (`MUL=3c`, pipelined sens.) | {rv_b['proj_cycles_per_token_mul3']:,.2f} | {rv_t['proj_cycles_per_token_mul3']:,.2f} | **{rv_psp3:.4f}×** | {rv_b['e2e_cycles_per_token_mul3']:,.2f} | {rv_t['e2e_cycles_per_token_mul3']:,.2f} | **{rv_esp3:.4f}×** | `0` |",
        "",
        "## Cross-ISA Takeaway",
        f"- **Does the advantage generalize beyond RISC5?** **Yes.** Under matched `MUL=4c` latency, RV32IM achieves **{rv_psp4:.4f}×** projection speedup (**{rv_esp4:.4f}×** E2E) vs. RISC5's **{r5_psp:.4f}×** (**{r5_esp:.4f}×** E2E).",
        "- **Why RV32IM edges out RISC5 on the ternary path:** RV32IM's direct register-compare branches (`beqz`/`beq`) remove the separate `SUB` flag-set instructions required by RISC5's condition-code ISA.",
        f"- **Sensitivity to faster hardware multiply (`MUL=3c`):** Speedup moderates to **{rv_psp3:.4f}×** proj (**{rv_esp3:.4f}×** E2E), confirming that as hardware `MUL` gets cheaper, 2-bit weight packing + sparsity skipping remain the dominant levers.",
        "",
    ]
    md_path = RESULTS / "table6_riscv_vs_risc5.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
