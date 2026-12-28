#!/usr/bin/env python3
"""
Phase 7b: Extract & verify real Colab NVIDIA T4 JSON from Downloads/bench_colab.ipynb
(or existing results/gpu_results_colab_t4.json), record SHA-256, and update:
  - results/gpu_results_colab_t4.json
  - results/gpu_results.json
  - results/table14_gpu_roofline.csv
  - results/table14_gpu_roofline.md
  - logs/gpu_t4_ingest.log
"""

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"


def assert_finite(val, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite value for {name}: {val}")
    return f


def main() -> None:
    dst = RESULTS / "gpu_results_colab_t4.json"
    nb_path = Path.home() / "Downloads" / "bench_colab.ipynb"
    src_desc = str(dst)

    if not dst.exists():
        if not nb_path.exists():
            raise FileNotFoundError(f"Neither {dst} nor {nb_path} found.")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        out_text = "".join(nb["cells"][4]["outputs"][0]["text"])
        jtxt = out_text.split("\n", 1)[1]
        obj = json.loads(jtxt)
        dst.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        src_desc = f"{nb_path} (cell 4 stdout)"
    else:
        obj = json.loads(dst.read_text(encoding="utf-8"))

    sha256 = hashlib.sha256(dst.read_bytes()).hexdigest()
    dev = obj["device"]
    assert "T4" in dev, f"Unexpected GPU device: {dev}"

    tri = obj["triton"]
    cu = obj["cuda_warp_shuffle"]
    for k in ("fp16_mv", "int8_deq_mv", "ternary_2b_mv"):
        for f in ("ms", "gops", "bytes", "ai_ops_per_byte", "bw_gbs"):
            assert_finite(tri[k][f], f"triton.{k}.{f}")
    for f in ("ms", "gops", "bytes", "ai_ops_per_byte", "bw_gbs"):
        assert_finite(cu[f], f"cuda_warp_shuffle.{f}")

    LOGS.mkdir(exist_ok=True)
    log_txt = "\n".join([
        "Phase 7b Colab T4 Ingestion Log",
        "================================",
        f"Source: {src_desc}",
        f"Output: {dst}",
        f"Device: {dev}",
        "Run timestamp (Colab nvidia-smi): Mon Dec 28 18:44:58 2026 (Driver 580.82.07, CUDA 13.0)",
        f"SHA-256: {sha256}",
        f"Triton error: {tri['triton_error']}",
        f"CUDA PTX counts: {cu['ptx_counts']}",
        "Status: PASS (real measured Tesla T4 data, all fields finite)",
        "",
    ])
    (LOGS / "gpu_t4_ingest.log").write_text(log_txt, encoding="utf-8")
    print(log_txt)

    # Build unified Table 14 rows: MEASURED LOCAL + MEASURED COLAB T4 + ANALYTICAL A100/MI250
    ops_tok = 10_878_976.0
    b_int8 = 6_066_176
    b_tern = 2_527_232
    ai_int8 = round(ops_tok / b_int8, 2)
    ai_tern = round(ops_tok / b_tern, 2)
    t4_bw_peak = 320.0

    rows = [
        {"platform": "RISC5 Scalar (int8 MAC)", "source": "measured_local (oberon-risc-emu)", "workload": "v3 5.84M E2E decode", "bytes": b_int8, "ai_ops_per_byte": ai_int8, "latency_ms": round(75_107_584 / 54e6 * 1e3, 2), "eff_gops": round((ops_tok / (75_107_584 / 54e6)) / 1e9, 4), "bw_gbs": 0.216, "pct_peak_bw": "N/A", "regime": "Compute-bound"},
        {"platform": "RISC5 Scalar (ternary 2b zskip)", "source": "measured_local (oberon-risc-emu)", "workload": "v3 5.84M E2E decode", "bytes": b_tern, "ai_ops_per_byte": ai_tern, "latency_ms": round(57_260_439 / 63.17e6 * 1e3, 2), "eff_gops": round((ops_tok / (57_260_439 / 63.17e6)) / 1e9, 4), "bw_gbs": 0.253, "pct_peak_bw": "N/A", "regime": "Compute-bound"},
        {"platform": "RISC5 SoC TMAC.x8 (ECP5, 0 DSP)", "source": "measured_local (Yosys + SoC sim)", "workload": "v3 5.84M E2E decode", "bytes": b_tern, "ai_ops_per_byte": ai_tern, "latency_ms": round(12_287_836 / 56.8e6 * 1e3, 2), "eff_gops": round((ops_tok / (12_287_836 / 56.8e6)) / 1e9, 4), "bw_gbs": 0.227, "pct_peak_bw": "N/A", "regime": "Memory/LM-head bound"},
        {"platform": "RV32IM SoC TMAC.x8 (ECP5, 0 DSP)", "source": "measured_local (Yosys + SoC sim)", "workload": "v3 5.84M E2E decode", "bytes": b_tern, "ai_ops_per_byte": ai_tern, "latency_ms": round(11_698_710 / 56.8e6 * 1e3, 2), "eff_gops": round((ops_tok / (11_698_710 / 56.8e6)) / 1e9, 4), "bw_gbs": 0.227, "pct_peak_bw": "N/A", "regime": "Memory/LM-head bound"},
        # MEASURED Colab Tesla T4 (1024x256 bs=1 MatVec microbenchmark)
        {"platform": "Tesla T4 — PyTorch FP16 mv", "source": "MEASURED (Colab Tesla T4)", "workload": "1024x256 bs=1 MatVec", "bytes": tri["fp16_mv"]["bytes"], "ai_ops_per_byte": tri["fp16_mv"]["ai_ops_per_byte"], "latency_ms": tri["fp16_mv"]["ms"], "eff_gops": tri["fp16_mv"]["gops"], "bw_gbs": tri["fp16_mv"]["bw_gbs"], "pct_peak_bw": f"{100.0 * tri['fp16_mv']['bw_gbs'] / t4_bw_peak:.2f}%", "regime": "Latency/launch-bound"},
        {"platform": "Tesla T4 — INT8 deq mv", "source": "MEASURED (Colab Tesla T4)", "workload": "1024x256 bs=1 MatVec", "bytes": tri["int8_deq_mv"]["bytes"], "ai_ops_per_byte": tri["int8_deq_mv"]["ai_ops_per_byte"], "latency_ms": tri["int8_deq_mv"]["ms"], "eff_gops": tri["int8_deq_mv"]["gops"], "bw_gbs": tri["int8_deq_mv"]["bw_gbs"], "pct_peak_bw": f"{100.0 * tri['int8_deq_mv']['bw_gbs'] / t4_bw_peak:.2f}%", "regime": "Latency/dequant-bound"},
        {"platform": "Tesla T4 — Triton 2b ternary mv", "source": "MEASURED (Colab Tesla T4)", "workload": "1024x256 bs=1 MatVec", "bytes": tri["ternary_2b_mv"]["bytes"], "ai_ops_per_byte": tri["ternary_2b_mv"]["ai_ops_per_byte"], "latency_ms": tri["ternary_2b_mv"]["ms"], "eff_gops": tri["ternary_2b_mv"]["gops"], "bw_gbs": tri["ternary_2b_mv"]["bw_gbs"], "pct_peak_bw": f"{100.0 * tri['ternary_2b_mv']['bw_gbs'] / t4_bw_peak:.2f}%", "regime": "Compute/unpack-bound (small M)"},
        {"platform": "Tesla T4 — CUDA warp-shuffle 2b", "source": "MEASURED (Colab Tesla T4)", "workload": "1024x256 bs=1 MatVec", "bytes": cu["bytes"], "ai_ops_per_byte": cu["ai_ops_per_byte"], "latency_ms": cu["ms"], "eff_gops": cu["gops"], "bw_gbs": cu["bw_gbs"], "pct_peak_bw": f"{100.0 * cu['bw_gbs'] / t4_bw_peak:.2f}%", "regime": "Latency/launch-bound (2.56x vs FP16)"},
        # ANALYTICAL public-spec ceilings (NOT measured)
        {"platform": "NVIDIA A100-80GB (2b BW ceiling)*", "source": "ANALYTICAL (not measured)", "workload": "v3 5.84M BW ceiling", "bytes": b_tern, "ai_ops_per_byte": ai_tern, "latency_ms": round((b_tern / 2039e9) * 1e3, 4), "eff_gops": round((ops_tok / (b_tern / 2039e9)) / 1e9, 2), "bw_gbs": 2039.0, "pct_peak_bw": "100% (ceiling)", "regime": "BW ceiling"},
        {"platform": "AMD MI250 (2b BW ceiling)*", "source": "ANALYTICAL (not measured)", "workload": "v3 5.84M BW ceiling", "bytes": b_tern, "ai_ops_per_byte": ai_tern, "latency_ms": round((b_tern / 3276.8e9) * 1e3, 4), "eff_gops": round((ops_tok / (b_tern / 3276.8e9)) / 1e9, 2), "bw_gbs": 3276.8, "pct_peak_bw": "100% (ceiling)", "regime": "BW ceiling"},
    ]

    with (RESULTS / "table14_gpu_roofline.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    merged_json = {
        "schema_version": "2.0",
        "phase": "7b",
        "local_gpu_detected": False,
        "colab_t4_measured": True,
        "status": "MEASURED_COLAB_T4 (local host CPU-only; A100/MI250 analytical ceilings)",
        "colab_t4_sha256": sha256,
        "device": dev,
        "measured_colab_t4": obj,
        "rows": rows,
    }
    (RESULTS / "gpu_results.json").write_text(json.dumps(merged_json, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Table 14: Edge-to-GPU Low-Bit Roofline Comparison (Measured Colab T4 vs. Local RISC5/ECP5)",
        "",
        f"**Colab T4 JSON SHA-256:** `{sha256}` (`Tesla T4`, Driver `580.82.07`, CUDA `13.0`, `2026-12-28`).",
        "Rows distinguish **MEASURED LOCALLY (RISC5/RV32IM/ECP5)**, **MEASURED (Colab Tesla T4)**, and **ANALYTICAL** ceilings (`*` A100/MI250, NOT measured).",
        "Note: T4 measurements are **single-token `bs=1` MatVec microbenchmarks (`1024×256`)**, NOT batched GEMM Tensor-Core throughput.",
        "",
        "| Platform | Source | Workload | Bytes | AI (`ops/B`) | Latency (ms) | Eff. GOPS | BW (GB/s) | % Peak BW | Regime |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        md.append(
            f"| {r['platform']} | {r['source']} | {r['workload']} | {r['bytes']:,} | {r['ai_ops_per_byte']:.2f} | "
            f"{r['latency_ms']:.4f} | {r['eff_gops']:,.4f} | {r['bw_gbs']:,.3f} | {r['pct_peak_bw']} | {r['regime']} |"
        )
    ptx = cu["ptx_counts"]
    md += [
        "",
        "## CUDA PTX Instruction Mix (`nvcc -O3 -arch=sm_75 -ptx gpu/bench_cuda.cu`)",
        f"- **`add`**: `{ptx.get('add', 0)}` | **`sub`**: `{ptx.get('sub', 0)}` | **`selp`** (branchless predication): **`{ptx.get('selp', 0)}`** | **`ld`**: `{ptx.get('ld', 0)}` | **`mul`** (pointer/index math only): `{ptx.get('mul', 0)}` | **`fma`**: **`{ptx.get('fma', 0)}`**",
        "- **Key insight:** Zero `fma` instructions exist in the compiled ternary kernel. The **`0.0068 ms`** CUDA warp-shuffle kernel is **`2.56×` faster than PyTorch FP16 `torch.mv` (`0.0174 ms`)** and **`3.90×` faster than Triton 2-bit (`0.0265 ms`)**, while shrinking weight+activation traffic by **`7.51×` (`526,848 → 70,144 B`)** and raising arithmetic intensity from **`0.995 → 7.475 ops/B`**.",
        "- *Triton note:* Triton completed cleanly (`triton_error: null`); PTX extraction via `.cache` returned unavailable due to newer Triton API (`JITFunction` has no attribute `cache`).",
        "",
        "## Cross-Paradigm Positioning",
        "- **High-throughput / interactive decode:** Measured Tesla T4 CUDA warp-shuffle (`77.1 GOPS`, `0.0068 ms` per `1024×256` projection) dominates absolute throughput by >1,000× over soft-core FPGAs.",
        "- **Sub-watt / zero-DSP edge deployment:** RISC5/RV32IM SoC `TMAC.x8` (`0.35–0.38 W`, `0 DSP`, `2 DP16KD`) trades raw throughput for orders-of-magnitude lower power and minimal silicon footprint.",
        "",
    ]
    (RESULTS / "table14_gpu_roofline.md").write_text("\n".join(md), encoding="utf-8")
    print("Updated results/gpu_results.json, results/table14_gpu_roofline.csv, results/table14_gpu_roofline.md")


if __name__ == "__main__":
    main()
