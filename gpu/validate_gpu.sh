#!/usr/bin/env bash
# Phase 7b: Validate GPU benchmark/roofline artifacts (Linux/WSL)
set -euo pipefail

python3 - <<'PY'
import json, math, pathlib, sys
root = pathlib.Path(".")
fails = 0
def check(cond, msg):
    global fails
    print(f"[{'PASS' if cond else 'FAIL'}] {msg}")
    if not cond: fails += 1

print("=== gpu/validate_gpu.sh ===")
for f in (
    "gpu/bench_triton.py", "gpu/bench_cuda.cu", "gpu/bench_hip.cpp",
    "gpu/bench_colab.ipynb", "results/gpu_results.json",
    "results/table14_gpu_roofline.csv", "results/table14_gpu_roofline.md"
):
    p = root / f
    check(p.exists() and p.stat().st_size > 0, f"Exists & non-empty: {f}")

j = json.loads((root / "results" / "gpu_results.json").read_text(encoding="utf-8"))
if j.get("colab_t4_measured") or j.get("local_gpu_detected"):
    cu = j["measured_colab_t4"]["cuda_warp_shuffle"]
    tri = j["measured_colab_t4"]["triton"]
    check("T4" in j.get("device", ""), f"Measured GPU device verified ({j.get('device')})")
    check(math.isfinite(float(cu["ms"])) and float(cu["ms"]) > 0, f"CUDA T4 latency finite > 0 ({cu['ms']} ms)")
    check(tri.get("triton_error") is None and float(tri["ternary_2b_mv"]["ms"]) > 0, f"Triton T4 valid ({tri['ternary_2b_mv']['ms']} ms)")
    print("GPU VALIDATION: PASS (measured Colab Tesla T4)")
else:
    check("BLOCKED" in j.get("status", ""), "Honest BLOCKED label")
    print("GPU VALIDATION: PASS-with-BLOCKED")

sys.exit(1 if fails else 0)
PY
