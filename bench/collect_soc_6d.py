#!/usr/bin/env python3
"""Generate Phase 6D markdown tables: table9_soc_e2e_kv.md, table10_roofline_memory_wall.md, table11_riscv_vs_risc5_soc.md."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def main() -> None:
    rows = list(csv.DictReader((RESULTS / "table9_soc_e2e_kv.csv").open("r", encoding="utf-8")))
    soc_area = list(csv.DictReader((RESULTS / "soc_area_report.csv").open("r", encoding="utf-8-sig")))

    r5 = [r for r in rows if r["arch"] == "RISC5"]
    rv = [r for r in rows if r["arch"] == "RV32IM"]

    # Table 9
    t9 = [
        "# Table 9: Full SoC Multi-Token Autoregressive Inference & KV-Cache (5.84M-Param v3)",
        "",
        "Model: `6L, d=256, H=8, d_ff=1024, vocab=2048` (`5,839,360` params, `43.07%` sparsity seed 42).",
        "Prefill: `64` tokens | Decode: `128` generated tokens (avg KV context `128`).",
        "",
        "| Arch | Config | Prefill (cyc/tok) | Decode E2E (cyc/tok) | Proj (cyc/tok) | KV Attn (cyc/tok) | LM Head (cyc/tok) | Proj `MUL` | Speedup |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in r5:
        t9.append(
            f"| {r['arch']} | `{r['config']}` | {float(r['prefill_cyc_per_tok']):,.0f} | "
            f"**{float(r['decode_e2e_cyc_per_tok']):,.0f}** | {float(r['proj_cyc']):,.0f} | "
            f"{float(r['kv_attn_cyc']):,.0f} | {float(r['head_cyc']):,.0f} | `{r['proj_mul_ops']}` | "
            f"**{float(r['speedup_vs_arch_base']):.4f}×** |"
        )
    t9.append("")
    (RESULTS / "table9_soc_e2e_kv.md").write_text("\n".join(t9), encoding="utf-8")

    # Table 10: Roofline & Memory Wall
    t10 = [
        "# Table 10: Compute-vs-Memory Roofline & Memory-Wall Analysis (v3 5.84M, avg ctx=128)",
        "",
        "Assumes nominal ECP5 32-bit bus bandwidth ridge point of `~1.0 ops/byte` (scalar) to `~4.0 ops/byte` (TMAC.x4).",
        "",
        "| Config | Weight+Head B/tok | KV-Cache B/tok | Act B/tok | Total B/tok | Arith Ops/tok | Intensity (`ops/B`) | Regime |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in r5:
        ai = float(r["arith_intensity_ops_per_byte"])
        regime = "Compute-bound (scalar)" if r["config"] in ("baseline_int8_mac", "ternary_scalar_packed", "ternary_scalar_zeroskip") else "Memory-bound (SIMD SoC)"
        t10.append(
            f"| `{r['config']}` | {float(r['weight_bytes_per_tok']):,.0f} | {float(r['kv_bytes_per_tok']):,.0f} | "
            f"{float(r['act_bytes_per_tok']):,.0f} | {float(r['total_bytes_per_tok']):,.0f} | "
            f"{float(r['arith_ops_per_tok']):,.0f} | **{ai:.2f}** | {regime} |"
        )
    t10 += [
        "",
        "**Key Insight:** Packing weights from `int8` → 2-bit cuts weight traffic by **3.08×** (`5.24 MB → 1.70 MB`/tok including `int8` LM head),",
        "raising arithmetic intensity from **`1.79 ops/B` → `4.30 ops/B`**. Once custom `TMAC.x4/x8` slashes compute cycles by **9.6×–16.0×**,",
        "the **int8 LM head (`7.36M` cyc/tok) and KV-cache reads (`792,576 B`/tok)** become the new system bottleneck.",
        "",
    ]
    (RESULTS / "table10_roofline_memory_wall.md").write_text("\n".join(t10), encoding="utf-8")

    # Table 11: RISC5 vs RV32IM SoC Scaling + Area
    t11 = [
        "# Table 11: Cross-ISA SoC Scaling — RISC5 vs. RV32IM (Custom Ternary Extensions)",
        "",
        "## Decode E2E Latency & Speedup",
        "",
        "| Config | RISC5 E2E (cyc/tok) | RISC5 Speedup | RV32IM E2E (cyc/tok) | RV32IM Speedup |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for a, b in zip(r5, rv):
        t11.append(
            f"| `{a['config']}` | {float(a['decode_e2e_cyc_per_tok']):,.0f} | {float(a['speedup_vs_arch_base']):.4f}× | "
            f"{float(b['decode_e2e_cyc_per_tok']):,.0f} | {float(b['speedup_vs_arch_base']):.4f}× |"
        )
    t11 += [
        "",
        "## ECP5-25K SoC Synthesis (`Yosys synth_ecp5`, includes `kv_cache_bram` + `dma_weight_loader` + `ternary_simd_coproc`)",
        "",
        "| SoC Top | LUT4 | FF | BRAM (`DP16KD`) | DSP (`MULT18X18D`) | Total Cells |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in soc_area:
        t11.append(f"| `{s['SoC']}` | {s['LUT4']} | {s['FF']} | {s['BRAM_DP16KD']} | **{s['DSP_MULT18X18D']}** | {s['Total_Cells']} |")
    t11.append("")
    (RESULTS / "table11_riscv_vs_risc5_soc.md").write_text("\n".join(t11), encoding="utf-8")
    print("Wrote table9_soc_e2e_kv.md, table10_roofline_memory_wall.md, table11_riscv_vs_risc5_soc.md")


if __name__ == "__main__":
    main()
