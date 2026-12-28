#!/usr/bin/env python3
"""
Phase 7: Cross-paradigm roofline comparison bridging:
  - Measured local RISC5 scalar & custom SoC (Tables 5, 9, 10)
  - Measured local RV32IM scalar & custom SoC (Tables 6, 11)
  - Measured local ECP5-25K FPGA synthesis (Tables 2, 12)
  - Analytical public-spec GPU peak ceilings (T4, A100-80GB, AMD MI250)
    EXPLICITLY LABELED as 'analytical_peak_estimate (NOT measured GPU)'.
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def main() -> None:
    # Exact v3 5.84M-param decode constants from Phase 6D Table 10
    ops_per_tok = 10_878_976.0
    bytes_int8 = 6_066_176.0
    bytes_tern_2b = 2_527_232.0
    ai_int8 = ops_per_tok / bytes_int8        # 1.79 ops/B
    ai_tern = ops_per_tok / bytes_tern_2b     # 4.30 ops/B

    rows = [
        # Measured locally (Phase 3 / 4 / 6D)
        {
            "platform": "RISC5 Scalar (int8 MAC)",
            "source": "measured_local (oberon-risc-emu)",
            "bytes_per_tok": int(bytes_int8),
            "ops_per_tok": int(ops_per_tok),
            "ai_ops_per_byte": round(ai_int8, 2),
            "cycles_per_tok": 75_107_584,
            "freq_mhz": 54.00,
            "eff_gops": round((ops_per_tok / (75_107_584 / 54e6)) / 1e9, 6),
            "peak_bw_gbs": 0.216,
            "tdp_w_est": 0.25,
            "regime": "Compute-bound",
        },
        {
            "platform": "RISC5 Scalar (ternary 2b zskip)",
            "source": "measured_local (oberon-risc-emu)",
            "bytes_per_tok": int(bytes_tern_2b),
            "ops_per_tok": int(ops_per_tok),
            "ai_ops_per_byte": round(ai_tern, 2),
            "cycles_per_tok": 57_260_439,
            "freq_mhz": 63.17,
            "eff_gops": round((ops_per_tok / (57_260_439 / 63.17e6)) / 1e9, 6),
            "peak_bw_gbs": 0.253,
            "tdp_w_est": 0.22,
            "regime": "Compute-bound",
        },
        {
            "platform": "RISC5 SoC TMAC.x8 (ECP5, 0 DSP)",
            "source": "measured_local (Yosys + SoC sim)",
            "bytes_per_tok": int(bytes_tern_2b),
            "ops_per_tok": int(ops_per_tok),
            "ai_ops_per_byte": round(ai_tern, 2),
            "cycles_per_tok": 12_287_836,
            "freq_mhz": 56.80,
            "eff_gops": round((ops_per_tok / (12_287_836 / 56.8e6)) / 1e9, 6),
            "peak_bw_gbs": 0.227,
            "tdp_w_est": 0.35,
            "regime": "Memory/LM-head bound",
        },
        {
            "platform": "RV32IM SoC TMAC.x8 (ECP5, 0 DSP)",
            "source": "measured_local (Yosys + SoC sim)",
            "bytes_per_tok": int(bytes_tern_2b),
            "ops_per_tok": int(ops_per_tok),
            "ai_ops_per_byte": round(ai_tern, 2),
            "cycles_per_tok": 11_698_710,
            "freq_mhz": 56.80,
            "eff_gops": round((ops_per_tok / (11_698_710 / 56.8e6)) / 1e9, 6),
            "peak_bw_gbs": 0.227,
            "tdp_w_est": 0.38,
            "regime": "Memory/LM-head bound",
        },
        # Analytical GPU peak estimates (public specs, NOT measured GPU)
        {
            "platform": "NVIDIA T4 (FP16 Tensor peak)*",
            "source": "analytical_peak_estimate (not measured)",
            "bytes_per_tok": int(bytes_int8 * 2),
            "ops_per_tok": int(ops_per_tok),
            "ai_ops_per_byte": round(ops_per_tok / (bytes_int8 * 2), 2),
            "cycles_per_tok": int(round(((bytes_int8 * 2) / 320e9) * 1.59e9)),
            "freq_mhz": 1590.0,
            "eff_gops": round((ops_per_tok / ((bytes_int8 * 2) / 320e9)) / 1e9, 2),
            "peak_bw_gbs": 320.0,
            "tdp_w_est": 70.0,
            "regime": "BW-bound (bs=1 decode)",
        },
        {
            "platform": "NVIDIA T4 (2b ternary BW ceiling)*",
            "source": "analytical_peak_estimate (not measured)",
            "bytes_per_tok": int(bytes_tern_2b),
            "ops_per_tok": int(ops_per_tok),
            "ai_ops_per_byte": round(ai_tern, 2),
            "cycles_per_tok": int(round((bytes_tern_2b / 320e9) * 1.59e9)),
            "freq_mhz": 1590.0,
            "eff_gops": round((ops_per_tok / (bytes_tern_2b / 320e9)) / 1e9, 2),
            "peak_bw_gbs": 320.0,
            "tdp_w_est": 70.0,
            "regime": "BW-bound (bs=1 decode)",
        },
        {
            "platform": "NVIDIA A100-80GB (2b ternary BW ceiling)*",
            "source": "analytical_peak_estimate (not measured)",
            "bytes_per_tok": int(bytes_tern_2b),
            "ops_per_tok": int(ops_per_tok),
            "ai_ops_per_byte": round(ai_tern, 2),
            "cycles_per_tok": int(round((bytes_tern_2b / 2039e9) * 1.41e9)),
            "freq_mhz": 1410.0,
            "eff_gops": round((ops_per_tok / (bytes_tern_2b / 2039e9)) / 1e9, 2),
            "peak_bw_gbs": 2039.0,
            "tdp_w_est": 400.0,
            "regime": "BW-bound (bs=1 decode)",
        },
        {
            "platform": "AMD MI250 (2b ternary BW ceiling)*",
            "source": "analytical_peak_estimate (not measured)",
            "bytes_per_tok": int(bytes_tern_2b),
            "ops_per_tok": int(ops_per_tok),
            "ai_ops_per_byte": round(ai_tern, 2),
            "cycles_per_tok": int(round((bytes_tern_2b / 3276.8e9) * 1.70e9)),
            "freq_mhz": 1700.0,
            "eff_gops": round((ops_per_tok / (bytes_tern_2b / 3276.8e9)) / 1e9, 2),
            "peak_bw_gbs": 3276.8,
            "tdp_w_est": 560.0,
            "regime": "BW-bound (bs=1 decode)",
        },
    ]

    csv_path = RESULTS / "table14_gpu_roofline.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    json_payload = {
        "schema_version": "1.0",
        "phase": "7",
        "local_gpu_detected": False,
        "status": "BLOCKED_NO_LOCAL_GPU (analytical public-spec ceilings + Colab-ready suite)",
        "colab_notebook": "gpu/bench_colab.ipynb",
        "cuda_kernel": "gpu/bench_cuda.cu",
        "hip_kernel": "gpu/bench_hip.cpp",
        "triton_script": "gpu/bench_triton.py",
        "rows": rows,
    }
    (RESULTS / "gpu_results.json").write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    md = [
        "# Table 14: Edge-to-GPU Low-Bit Roofline Comparison (v3 5.84M-Param Decode, `bs=1`)",
        "",
        "> **Honesty Note:** No local NVIDIA/AMD GPU exists on this host (`torch 2.13.0+cpu`, `nvidia-smi`/`rocminfo` missing).",
        "> Rows marked `*` are **analytical public-spec memory-bandwidth ceilings (`NOT measured GPU`)**.",
        "> Run `gpu/bench_colab.ipynb` on a free Colab T4 for live Triton/CUDA measurements and PTX instruction counts.",
        "",
        "| Platform | Source | Bytes/tok | AI (`ops/B`) | Cycles/tok | Eff. GOPS | Peak BW (GB/s) | TDP Est. (W) | Regime |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        md.append(
            f"| {r['platform']} | {r['source']} | {r['bytes_per_tok']:,} | {r['ai_ops_per_byte']:.2f} | "
            f"{r['cycles_per_tok']:,} | {r['eff_gops']:,.4f} | {r['peak_bw_gbs']:,.3f} | {r['tdp_w_est']:.2f} | {r['regime']} |"
        )
    md += [
        "",
        "## Cross-Paradigm Takeaway",
        "- At **high batch / prefill**, GPUs (Tensor/Matrix Cores) dominate by orders of magnitude due to high HBM bandwidth and thousands of FP/INT lanes.",
        "- At **single-token decode (`bs=1`)**, even T4/A100/MI250 are **severely memory-bandwidth bound** (`AI = 0.90–4.30 ops/B`), meaning 2-bit ternary packing gives up to **`4.8×`–`8×` theoretical BW reduction** vs. FP16 weights on GPUs too.",
        "- At **sub-watt, zero-DSP edge deployments**, RISC5/RV32IM SoCs (`0.22–0.38 W`, `0 DSP`) trade raw throughput for orders-of-magnitude lower board power and silicon footprint.",
        "",
    ]
    (RESULTS / "table14_gpu_roofline.md").write_text("\n".join(md), encoding="utf-8")
    print("Wrote results/gpu_results.json, results/table14_gpu_roofline.csv, results/table14_gpu_roofline.md")


if __name__ == "__main__":
    main()
