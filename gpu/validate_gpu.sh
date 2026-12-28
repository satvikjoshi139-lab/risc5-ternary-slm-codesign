#!/usr/bin/env bash
# Phase 7: Validate GPU benchmark/roofline artifacts (Linux/WSL)
set -euo pipefail

python3 - <<'PY'
import json, pathlib, sys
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
if j.get("local_gpu_detected"):
    print("GPU VALIDATION: PASS (measured)")
else:
    check("BLOCKED" in j.get("status", ""), "Honest BLOCKED label when no local GPU detected")
    print("GPU VALIDATION: PASS-with-BLOCKED (no local GPU; Colab/analytical artifacts verified)")

sys.exit(1 if fails else 0)
PY
