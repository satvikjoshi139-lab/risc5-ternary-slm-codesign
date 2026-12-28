#!/usr/bin/env python3
"""
Phase 3: Collect per-seed JSON results from results/<engine>_seed<seed>.json
and write:
  - results/summary.csv
  - results/table1_paper.md
"""

import csv
import json
import math
import statistics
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

    # Compute baseline cycles/token per seed for speedup_vs_baseline
    base_cyc_by_seed = {
        r["seed"]: float(r["cycles_per_token"])
        for r in rows if r["engine"] == "baseline_mac"
    }

    csv_path = RESULTS / "summary.csv"
    fieldnames = [
        "engine", "seed", "cycles_per_token",
        "alu_ops", "mul_ops", "ldst_ops", "branch_ops",
        "model_bytes", "val_loss", "speedup_vs_baseline",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            sp = base_cyc_by_seed[r["seed"]] / float(r["cycles_per_token"])
            r["speedup_vs_baseline"] = round(sp, 4)
            writer.writerow({k: r[k] for k in fieldnames})

    # Aggregate mean ± std across seeds for Table 1
    def fmt_ms(vals):
        m = statistics.mean(vals)
        s = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return f"{m:,.2f} ± {s:,.2f}"

    def fmt_int_ms(vals):
        m = statistics.mean(vals)
        s = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return f"{m:,.0f} ± {s:,.0f}"

    base_rows = [r for r in rows if r["engine"] == "baseline_mac"]
    tern_rows = [r for r in rows if r["engine"] == "ternary_matmul_free"]

    base_cpt = statistics.mean(float(r["cycles_per_token"]) for r in base_rows)
    tern_cpt = statistics.mean(float(r["cycles_per_token"]) for r in tern_rows)
    speedup = base_cpt / tern_cpt
    base_bytes = int(base_rows[0]["model_bytes"])
    tern_bytes = int(tern_rows[0]["model_bytes"])
    compression = base_bytes / tern_bytes

    def cycle_breakdown(eng_rows):
        n = len(eng_rows)
        return {
            "cyc_alu": sum(r["cyc_alu"] for r in eng_rows) / (n * 50),
            "cyc_ldst": sum(r["cyc_ldst"] for r in eng_rows) / (n * 50),
            "cyc_mul": sum(r["cyc_mul"] for r in eng_rows) / (n * 50),
            "cyc_branch": sum(r["cyc_branch"] for r in eng_rows) / (n * 50),
        }

    bc = cycle_breakdown(base_rows)
    tc = cycle_breakdown(tern_rows)

    md_lines = [
        "# Table 1: MatMul-Free Ternary SLM vs. Baseline MAC on RISC5",
        "",
        "Measured across **50 generated tokens × 3 seeds (42, 43, 44)** executing real RISC5 machine code",
        "inside instrumented `pdewacht/oberon-risc-emu` (`26c8ac5737c71811803c87ad51f1f0d6e62e71fe`).",
        "",
        "## End-to-End Summary (Mean ± Std across 3 seeds)",
        "",
        "| Engine | Cycles / Token | ALU ops (50 tok) | MUL ops (50 tok) | LD/ST ops (50 tok) | Branch ops (50 tok) | Model Bytes | Val Loss (PPL) | Speedup vs. Baseline |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `baseline_mac` | {fmt_ms([r['cycles_per_token'] for r in base_rows])} | {fmt_int_ms([r['alu_ops'] for r in base_rows])} | {fmt_int_ms([r['mul_ops'] for r in base_rows])} | {fmt_int_ms([r['ldst_ops'] for r in base_rows])} | {fmt_int_ms([r['branch_ops'] for r in base_rows])} | {base_bytes:,} | {base_rows[0]['val_loss']:.4f} ({math.exp(base_rows[0]['val_loss']):.2f}) | 1.0000× |",
        f"| `ternary_matmul_free` | {fmt_ms([r['cycles_per_token'] for r in tern_rows])} | {fmt_int_ms([r['alu_ops'] for r in tern_rows])} | {fmt_int_ms([r['mul_ops'] for r in tern_rows])} | {fmt_int_ms([r['ldst_ops'] for r in tern_rows])} | {fmt_int_ms([r['branch_ops'] for r in tern_rows])} | {tern_bytes:,} | {tern_rows[0]['val_loss']:.4f} ({math.exp(tern_rows[0]['val_loss']):.2f}) | **{speedup:.4f}×** |",
        "",
        f"**Model Compression:** {compression:.3f}× total ({base_bytes:,} B → {tern_bytes:,} B; 4.000× on 2-bit packed projection weights).",
        "",
        "## Cycle Breakdown per Generated Token",
        "",
        "| Engine | ALU cycles/tok (1c) | LD/ST cycles/tok (2c) | MUL cycles/tok (4c) | Branch cycles/tok (1c/2c) | Total cycles/tok |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| `baseline_mac` | {bc['cyc_alu']:,.2f} | {bc['cyc_ldst']:,.2f} | {bc['cyc_mul']:,.2f} | {bc['cyc_branch']:,.2f} | {base_cpt:,.2f} |",
        f"| `ternary_matmul_free` | {tc['cyc_alu']:,.2f} | {tc['cyc_ldst']:,.2f} | {tc['cyc_mul']:,.2f} | {tc['cyc_branch']:,.2f} | {tern_cpt:,.2f} |",
        "",
    ]

    md_path = RESULTS / "table1_paper.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
