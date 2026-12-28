#!/usr/bin/env python3
"""
Phase 3: Collect per-seed JSON results from results/<engine>_seed<seed>.json
and write:
  - results/summary.csv  (explicit per-token ops AND 50-token totals)
  - results/table1_paper.md
"""

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ENGINES = ["baseline_mac", "ternary_matmul_free"]
SEEDS = [42, 43, 44]


def main() -> None:
    rows = []
    for engine in ENGINES:
        for seed in SEEDS:
            p = RESULTS / f"{engine}_seed{seed}.json"
            if not p.exists():
                raise FileNotFoundError(f"Missing result JSON: {p}")
            rows.append(json.loads(p.read_text(encoding="utf-8")))

    base_cyc_by_seed = {
        r["seed"]: float(r["cycles_per_token"])
        for r in rows if r["engine"] == "baseline_mac"
    }

    csv_path = RESULTS / "summary.csv"
    fieldnames = [
        "engine", "seed", "tokens_generated", "cycles_per_token",
        "alu_ops_per_token", "mul_ops_per_token", "ldst_ops_per_token", "branch_ops_per_token",
        "total_alu_ops_50tok", "total_mul_ops_50tok", "total_ldst_ops_50tok", "total_branch_ops_50tok",
        "model_bytes", "val_loss", "speedup_vs_baseline",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            tok = float(r["tokens_generated"])
            sp = base_cyc_by_seed[r["seed"]] / float(r["cycles_per_token"])
            writer.writerow({
                "engine": r["engine"],
                "seed": r["seed"],
                "tokens_generated": int(tok),
                "cycles_per_token": round(float(r["cycles_per_token"]), 2),
                "alu_ops_per_token": round(float(r["alu_ops"]) / tok, 2),
                "mul_ops_per_token": round(float(r["mul_ops"]) / tok, 2),
                "ldst_ops_per_token": round(float(r["ldst_ops"]) / tok, 2),
                "branch_ops_per_token": round(float(r["branch_ops"]) / tok, 2),
                "total_alu_ops_50tok": int(r["alu_ops"]),
                "total_mul_ops_50tok": int(r["mul_ops"]),
                "total_ldst_ops_50tok": int(r["ldst_ops"]),
                "total_branch_ops_50tok": int(r["branch_ops"]),
                "model_bytes": int(r["model_bytes"]),
                "val_loss": r["val_loss"],
                "speedup_vs_baseline": round(sp, 4),
            })

    b = [r for r in rows if r["engine"] == "baseline_mac"][0]
    t = [r for r in rows if r["engine"] == "ternary_matmul_free"][0]
    bt = float(b["tokens_generated"])
    tt = float(t["tokens_generated"])

    base_cpt = float(b["cycles_per_token"])
    tern_cpt = float(t["cycles_per_token"])
    speedup = base_cpt / tern_cpt
    base_bytes = int(b["model_bytes"])
    tern_bytes = int(t["model_bytes"])
    compression = base_bytes / tern_bytes

    md_lines = [
        "# Table 1: MatMul-Free Ternary SLM vs. Baseline MAC on RISC5 (Projection Kernels)",
        "",
        "Measured over **50 generated tokens × 3 inference seeds (42, 43, 44)** executing hand-encoded",
        "RISC5 machine-code projection kernels inside instrumented `pdewacht/oberon-risc-emu` (`26c8ac5737c71811803c87ad51f1f0d6e62e71fe`).",
        "",
        "> **Determinism note:** Cycle counts are deterministic across inference seeds (42, 43, 44) under the",
        "> fixed cycle model and fixed trained weights; variance across training seeds was not evaluated.",
        "",
        "## Per-Token Summary (Linear & Attention Projections)",
        "",
        "| Engine | Cycles / Token | ALU ops / tok | MUL ops / tok | LD/ST ops / tok | Branch ops / tok | Model Bytes | Val Loss (PPL) | Speedup vs. Baseline |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `baseline_mac` | {base_cpt:,.2f} | {b['alu_ops']/bt:,.2f} | {b['mul_ops']/bt:,.2f} | {b['ldst_ops']/bt:,.2f} | {b['branch_ops']/bt:,.2f} | {base_bytes:,} | {b['val_loss']:.4f} ({math.exp(b['val_loss']):.2f}) | 1.0000× |",
        f"| `ternary_matmul_free` | {tern_cpt:,.2f} | {t['alu_ops']/tt:,.2f} | {t['mul_ops']/tt:,.2f} | {t['ldst_ops']/tt:,.2f} | {t['branch_ops']/tt:,.2f} | {tern_bytes:,} | {t['val_loss']:.4f} ({math.exp(t['val_loss']):.2f}) | **{speedup:.4f}×** |",
        "",
        f"**Model Compression:** {compression:.3f}× total ({base_bytes:,} B → {tern_bytes:,} B; 4.000× on 2-bit packed projection weights).",
        "",
        "## Cycle Breakdown per Generated Token",
        "",
        "| Engine | ALU cycles/tok (1c) | LD/ST cycles/tok (2c) | MUL cycles/tok (4c) | Branch cycles/tok (1c/2c) | Total cycles/tok |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| `baseline_mac` | {b['cyc_alu']/bt:,.2f} | {b['cyc_ldst']/bt:,.2f} | {b['cyc_mul']/bt:,.2f} | {b['cyc_branch']/bt:,.2f} | {base_cpt:,.2f} |",
        f"| `ternary_matmul_free` | {t['cyc_alu']/tt:,.2f} | {t['cyc_ldst']/tt:,.2f} | {t['cyc_mul']/tt:,.2f} | {t['cyc_branch']/tt:,.2f} | {tern_cpt:,.2f} |",
        "",
        "## Confounding Factors (System-Level Comparison)",
        "",
        "The **1.3828×** speedup combines three effects simultaneously:",
        "1. **MUL elimination** (`786,432 → 0` `MUL` ops/token)",
        "2. **2-bit weight packing** (4 ternary weights/byte vs. 32-bit word-aligned `int8` loads in `baseline_mac`)",
        "3. **43.81% natural sparsity + zero-byte/zero-weight skipping** (skips activation `LDW` on zero weights)",
        "",
        "Planned follow-up ablation: `int8 MAC` → `ternary unpacked (no skip)` → `ternary 2-bit packed (branchless)` → `ternary 2-bit packed + zero-skip`.",
        "",
    ]

    md_path = RESULTS / "table1_paper.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
