#!/usr/bin/env python3
"""
Phase 6F: Analytical Sky130-scaled Area, Power, Energy & EDP Proxy.
Status: OpenROAD / OpenSTA / sky130_fd_sc_hd PDK are NOT installed in WSL2 Ubuntu
(see logs/asic.log for BLOCKED status & install commands).

IMPORTANT: Every value produced here is an EXPLICITLY LABELED analytical proxy
derived from REAL Yosys 0.72+141 ECP5 cell counts (Table 2 / Table 12) and
published typical 130nm (1.8 V, 50 MHz) first-order energy coefficients.
These are NOT real OpenROAD/OpenSTA ASIC signoff numbers.
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"

# First-order 130nm (1.8 V, 50 MHz) proxy coefficients (documented in SPEC.md #17)
UM2_PER_LUT4_EQ = 65.0
UM2_PER_FF = 22.0
UM2_PER_DSP18 = 12000.0
LEAK_NW_PER_UM2 = 0.015       # typical sky130_fd_sc_hd tt corner proxy
PJ_PER_WEIGHT_BYTE = 1.2      # on-chip SRAM read energy proxy (pJ/byte)
PJ_PER_UNPACK_WEIGHT = 0.03   # 2-bit shift/mask unpack logic proxy
PJ_PER_MAC_32 = 0.85          # 32-bit int MAC energy proxy
PJ_PER_ADD_SUB = 0.12         # conditional add/sub energy proxy
PJ_PER_KV_BYTE = 1.2          # on-chip KV-cache SRAM read energy proxy


def main() -> None:
    dse_rows = list(csv.DictReader((RESULTS / "pareto_dse.csv").open("r", encoding="utf-8")))
    keep = {"int8_mac_L1", "tern_2b_L1_zskip", "tern_2b_L4_tmac", "tern_2b_L8_tmac"}
    selected = [r for r in dse_rows if r["config"] in keep]

    proj_params = 4_718_592
    sp = 0.4307
    nz_params = proj_params * (1.0 - sp)
    kv_bytes = 792_576  # from Phase 6D Table 10 (avg ctx=128)

    out_rows = []
    for r in selected:
        cfg = r["config"]
        lut = int(r["lut4"])
        ff = int(r["ff"])
        dsp = int(r["dsp"])
        cyc = float(r["proj_cyc_per_tok"])
        fmax = float(r["fmax_mhz_est"])

        area_um2 = lut * UM2_PER_LUT4_EQ + ff * UM2_PER_FF + dsp * UM2_PER_DSP18
        area_mm2 = area_um2 / 1e6
        leak_mw = (area_um2 * LEAK_NW_PER_UM2) / 1e6

        is_base = (cfg == "int8_mac_L1")
        w_bytes = proj_params * (1.0 if is_base else 0.25)
        e_wload_nj = (w_bytes * PJ_PER_WEIGHT_BYTE) / 1e3
        e_unpack_nj = (0.0 if is_base else (proj_params * PJ_PER_UNPACK_WEIGHT)) / 1e3
        e_compute_nj = ((proj_params * PJ_PER_MAC_32) if is_base else (nz_params * PJ_PER_ADD_SUB)) / 1e3
        e_kv_nj = (kv_bytes * PJ_PER_KV_BYTE) / 1e3

        e_total_nj = e_wload_nj + e_unpack_nj + e_compute_nj + e_kv_nj
        delay_ms = (cyc / (fmax * 1e6)) * 1e3
        dyn_mw = (e_total_nj * 1e-9) / (delay_ms * 1e-3) * 1e3
        edp_nj_ms = e_total_nj * delay_ms
        edap = edp_nj_ms * area_mm2

        out_rows.append({
            "config": cfg,
            "flow_status": "ANALYTICAL_PROXY (OpenROAD/Sky130 BLOCKED)",
            "area_um2": round(area_um2, 0),
            "area_mm2": round(area_mm2, 4),
            "leakage_mw_est": round(leak_mw, 4),
            "dynamic_mw_est": round(dyn_mw, 3),
            "e_wload_nj": round(e_wload_nj, 1),
            "e_unpack_nj": round(e_unpack_nj, 1),
            "e_compute_nj": round(e_compute_nj, 1),
            "e_kv_nj": round(e_kv_nj, 1),
            "energy_per_tok_nj": round(e_total_nj, 1),
            "delay_ms_per_tok": round(delay_ms, 3),
            "edp_nj_ms": round(edp_nj_ms, 1),
            "edap_nj_ms_mm2": round(edap, 1),
        })

    csv_path = RESULTS / "table13_asic_energy.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    md = [
        "# Table 13: ASIC-Equivalent Area, Power, Energy & EDP (`sky130` Analytical Proxy)",
        "",
        "> **DISCLAIMER — NOT ASIC SIGNOFF:** `openroad`, `sta`, and `sky130_fd_sc_hd` PDK are **not installed** in WSL2 Ubuntu",
        "> (status: `BLOCKED`, see `logs/asic.log`). All numbers below are **first-order analytical proxies** derived from",
        "> real Yosys `0.72+141` ECP5 cell counts and typical 130nm (`1.8 V`) coefficients documented in `SPEC.md` Adaptation #17.",
        "",
        "| Config | Area (mm²) | Leakage (mW) | Dynamic (mW) | W-Load (nJ) | Unpack (nJ) | Compute (nJ) | KV-Read (nJ) | **Total E/tok (nJ)** | Delay (ms) | **EDP (nJ·ms)** | EDAP (nJ·ms·mm²) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in out_rows:
        md.append(
            f"| `{r['config']}` | {r['area_mm2']:.4f} | {r['leakage_mw_est']:.4f} | {r['dynamic_mw_est']:.3f} | "
            f"{r['e_wload_nj']:,.1f} | {r['e_unpack_nj']:,.1f} | {r['e_compute_nj']:,.1f} | {r['e_kv_nj']:,.1f} | "
            f"**{r['energy_per_tok_nj']:,.1f}** | {r['delay_ms_per_tok']:.3f} | **{r['edp_nj_ms']:,.1f}** | {r['edap_nj_ms_mm2']:,.1f} |"
        )
    base_e = out_rows[0]["energy_per_tok_nj"]
    t8_e = out_rows[-1]["energy_per_tok_nj"]
    base_edp = out_rows[0]["edp_nj_ms"]
    t8_edp = out_rows[-1]["edp_nj_ms"]
    md += [
        "",
        f"**Proxy Energy Reduction (`int8_mac_L1` → `tern_2b_L8_tmac`):** **`{base_e/t8_e:.2f}×`** lower energy/token (`{base_e:,.1f} → {t8_e:,.1f} nJ`), **`{base_edp/t8_edp:.1f}×`** better EDP.",
        "",
        "## Commands to Run Full OpenROAD + Sky130 Signoff in WSL2",
        "```bash",
        "git clone --recursive https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts.git",
        "cd OpenROAD-flow-scripts && ./build_openroad.sh --local",
        "# Synthesize fpga/top_baseline.v and fpga/soc/risc5_ternary_soc.v targeting sky130hd",
        "```",
        "",
    ]
    (RESULTS / "table13_asic_energy.md").write_text("\n".join(md), encoding="utf-8")

    with (LOGS / "asic.log").open("a", encoding="utf-8") as lf:
        lf.write("\nSTATUS: BLOCKED (openroad, sta, sky130_fd_sc_hd not installed in WSL2 Ubuntu)\n")
        lf.write("FALLBACK: Generated explicitly labeled analytical 130nm proxy (results/table13_asic_energy.csv/.md)\n")
    print("Wrote results/table13_asic_energy.csv and results/table13_asic_energy.md (ANALYTICAL PROXY)")


if __name__ == "__main__":
    main()
