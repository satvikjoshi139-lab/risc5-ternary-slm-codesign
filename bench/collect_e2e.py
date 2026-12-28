#!/usr/bin/env python3
"""Collect Task C end-to-end RISC5 JSONs into results/summary_e2e.csv and results/table5_e2e.md."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def main() -> None:
    b = json.loads((RESULTS / "e2e_baseline_mac.json").read_text(encoding="utf-8"))
    t = json.loads((RESULTS / "e2e_ternary_matmul_free.json").read_text(encoding="utf-8"))
    rows = [b, t]

    base_e2e = float(b["e2e_cycles_per_token"])
    base_proj = float(b["proj_cycles"])

    fieldnames = [
        "engine", "seed", "tokens_generated", "weights_header",
        "e2e_cycles_per_token", "proj_cycles", "embed_cycles", "norm_cycles",
        "attn_cycles", "act_cycles", "head_argmax_cycles",
        "proj_mul_ops", "head_mul_ops", "total_mul_ops_50tok",
        "alu_ops_50tok", "ldst_ops_50tok", "branch_ops_50tok",
        "model_bytes", "val_loss", "proj_speedup", "e2e_speedup",
    ]
    csv_path = RESULTS / "summary_e2e.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({
                "engine": r["engine"],
                "seed": r["seed"],
                "tokens_generated": r["tokens_generated"],
                "weights_header": r["weights_header"],
                "e2e_cycles_per_token": r["e2e_cycles_per_token"],
                "proj_cycles": r["proj_cycles"],
                "embed_cycles": r["embed_cycles"],
                "norm_cycles": r["norm_cycles"],
                "attn_cycles": r["attn_cycles"],
                "act_cycles": r["act_cycles"],
                "head_argmax_cycles": r["head_argmax_cycles"],
                "proj_mul_ops": r["proj_mul_ops"],
                "head_mul_ops": r["head_mul_ops"],
                "total_mul_ops_50tok": r["mul_ops"],
                "alu_ops_50tok": r["alu_ops"],
                "ldst_ops_50tok": r["ldst_ops"],
                "branch_ops_50tok": r["branch_ops"],
                "model_bytes": r["model_bytes"],
                "val_loss": r["val_loss"],
                "proj_speedup": round(base_proj / float(r["proj_cycles"]), 4),
                "e2e_speedup": round(base_e2e / float(r["e2e_cycles_per_token"]), 4),
            })

    proj_sp = base_proj / float(t["proj_cycles"])
    e2e_sp = base_e2e / float(t["e2e_cycles_per_token"])
    b_proj_pct = 100.0 * base_proj / base_e2e
    t_proj_pct = 100.0 * float(t["proj_cycles"]) / float(t["e2e_cycles_per_token"])

    md = [
        "# Table 5: Full End-to-End RISC5 Cycle Breakdown (Per Generated Token)",
        "",
        "All components execute as hand-encoded RISC5 machine-code streams inside patched `oberon-risc-emu/src/risc.c`",
        "(`ALU=1`, `LD/ST=2`, `MUL=4`, `Branch=1/2`). Uses matched v2 seed-42 weights (`weights_baseline.h` vs. `weights_ternary_distilled.h`).",
        "",
        "| Engine | Weights Header | Projections (`Q/K/V/O/FC1/FC2`) | Embed | Norm | Attn Proxy | ReLU+Res | LM Head+Argmax | **Total E2E cyc/tok** | Proj Speedup | **E2E Speedup** |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `baseline_mac` | `{b['weights_header']}` | {b['proj_cycles']:,.2f} | {b['embed_cycles']:,.2f} | {b['norm_cycles']:,.2f} | {b['attn_cycles']:,.2f} | {b['act_cycles']:,.2f} | {b['head_argmax_cycles']:,.2f} | **{b['e2e_cycles_per_token']:,.2f}** | 1.0000× | 1.0000× |",
        f"| `ternary_matmul_free` | `{t['weights_header']}` | {t['proj_cycles']:,.2f} | {t['embed_cycles']:,.2f} | {t['norm_cycles']:,.2f} | {t['attn_cycles']:,.2f} | {t['act_cycles']:,.2f} | {t['head_argmax_cycles']:,.2f} | **{t['e2e_cycles_per_token']:,.2f}** | **{proj_sp:.4f}×** | **{e2e_sp:.4f}×** |",
        "",
        "## Attribution & MUL Audit",
        f"- **Projection share of E2E cycles:** baseline `{b_proj_pct:.2f}%`, ternary `{t_proj_pct:.2f}%`.",
        f"- **Ternary projection `MUL` ops (50 tokens):** **`{t['proj_mul_ops']}`** (strictly zero).",
        f"- **LM Head `MUL` ops (50 tokens, identical int8 head in both models):** `{b['head_mul_ops']:,}` (baseline) / `{t['head_mul_ops']:,}` (ternary).",
        f"- **Amdahl effect:** Non-projection layers (embed/norm/attn/act/int8 LM head) are identical across both engines, modestly tempering projection speedup `{proj_sp:.4f}×` → E2E speedup **`{e2e_sp:.4f}×`**.",
        "",
    ]
    md_path = RESULTS / "table5_e2e.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
