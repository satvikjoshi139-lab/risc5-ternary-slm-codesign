#!/usr/bin/env python3
"""Collect Task A ablation ladder JSONs into results/summary_ablation.csv and results/table3_ablation.md."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SEEDS = [42, 43, 44]


def main() -> None:
    all_rows = []
    for s in SEEDS:
        data = json.loads((RESULTS / f"ablation_seed{s}.json").read_text(encoding="utf-8"))
        base_cyc = next(v["cycles_per_token"] for v in data["variants"] if v["variant"] == "baseline_int8_mac")
        prev_cyc = None
        for v in data["variants"]:
            cyc = float(v["cycles_per_token"])
            delta_prev = 0.0 if prev_cyc is None else round(cyc - prev_cyc, 2)
            row = {
                "variant": v["variant"],
                "seed": s,
                "cycles_per_token": cyc,
                "delta_vs_prev_cycles": delta_prev,
                "speedup_vs_baseline": round(base_cyc / cyc, 4),
                "alu_ops_per_token": v["alu_ops_per_token"],
                "ldst_ops_per_token": v["ldst_ops_per_token"],
                "mul_ops_per_token": v["mul_ops_per_token"],
                "branch_ops_per_token": v["branch_ops_per_token"],
                "model_bytes": v["model_bytes"],
            }
            all_rows.append(row)
            prev_cyc = cyc

    csv_path = RESULTS / "summary_ablation.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    # Seed 42 representative table (deterministic across inference seeds)
    s42 = [r for r in all_rows if r["seed"] == 42]
    md = [
        "# Table 3: Executed RISC5 Ablation Ladder (Per Generated Token)",
        "",
        "All 4 variants execute hand-encoded RISC5 machine code inside patched `oberon-risc-emu/src/risc.c`",
        "(`ALU=1`, `LD/ST=2`, `MUL=4`, `Branch=1/2`). Cycle counts are deterministic across inference seeds (42, 43, 44).",
        "",
        "| Step | Variant | Cycles / Token | Δ vs. Prev (cyc/tok) | Speedup vs. Baseline | ALU ops/tok | LD/ST ops/tok | MUL ops/tok | Branch ops/tok | Model Bytes |",
        "| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, r in enumerate(s42, 1):
        dstr = "—" if i == 1 else f"{r['delta_vs_prev_cycles']:+,.2f}"
        md.append(
            f"| {i} | `{r['variant']}` | {r['cycles_per_token']:,.2f} | {dstr} | "
            f"{r['speedup_vs_baseline']:.4f}× | {r['alu_ops_per_token']:,.2f} | "
            f"{r['ldst_ops_per_token']:,.2f} | {r['mul_ops_per_token']:,.2f} | "
            f"{r['branch_ops_per_token']:,.2f} | {r['model_bytes']:,} |"
        )

    d12 = s42[1]["cycles_per_token"] - s42[0]["cycles_per_token"]
    d23 = s42[2]["cycles_per_token"] - s42[1]["cycles_per_token"]
    d34 = s42[3]["cycles_per_token"] - s42[2]["cycles_per_token"]
    md += [
        "",
        "## Incremental Attribution",
        f"- **1 → 2 (MUL elimination, unpacked branchless):** `{d12:+,.2f}` cycles/token",
        f"- **2 → 3 (2-bit weight packing + branchless unpack):** `{d23:+,.2f}` cycles/token",
        f"- **3 → 4 (43.81% sparsity + zero-byte/zero-weight skipping):** `{d34:+,.2f}` cycles/token",
        "",
    ]

    md_path = RESULTS / "table3_ablation.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
