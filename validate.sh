#!/usr/bin/env bash
# Cross-platform validation script mirroring validate.ps1 (Phase 6A)
set -euo pipefail

python3 - <<'PY'
import json
import math
import pathlib
import sys

root = pathlib.Path(".")
failures = 0

def check(cond: bool, msg: str) -> None:
    global failures
    if cond:
        print(f"[PASS] {msg}")
    else:
        print(f"[FAIL] {msg}")
        failures += 1

print("=== validate.sh ===")

tern_src = (root / "runtime" / "ternary_matmul_free.c").read_text(encoding="utf-8")
check("OP_MUL" not in tern_src, "Static: ternary_matmul_free.c contains zero OP_MUL opcodes")

for eng in ("baseline_mac", "ternary_matmul_free"):
    for seed in (42, 43, 44):
        p = root / "results" / f"{eng}_seed{seed}.json"
        exists = p.exists() and p.stat().st_size > 0
        check(exists, f"Exists & non-empty: {p}")
        if not exists:
            continue
        j = json.loads(p.read_text(encoding="utf-8"))
        check(j.get("tokens_generated") == 50, f"{eng} seed={seed}: tokens_generated == 50 (got {j.get('tokens_generated')})")
        fields = ("cycles_per_token", "alu_ops", "mul_ops", "ldst_ops", "branch_ops", "model_bytes", "val_loss")
        check(all(math.isfinite(float(j[f])) for f in fields), f"{eng} seed={seed}: all required metrics finite")
        if eng == "ternary_matmul_free":
            check(int(j["mul_ops"]) == 0, f"{eng} seed={seed}: mul_ops == 0 (got {j['mul_ops']})")
        else:
            check(int(j["mul_ops"]) > 0, f"{eng} seed={seed}: mul_ops > 0 (got {j['mul_ops']})")

for name, fname in (("baseline_mac", "e2e_baseline_mac.json"), ("ternary_matmul_free", "e2e_ternary_matmul_free.json")):
    p = root / "results" / fname
    if p.exists():
        ej = json.loads(p.read_text(encoding="utf-8"))
        check(ej.get("tokens_generated") == 50, f"E2E {name}: tokens_generated == 50")
        comp = sum(float(ej[k]) for k in ("embed_cycles", "norm_cycles", "proj_cycles", "attn_cycles", "act_cycles", "head_argmax_cycles"))
        diff = abs(comp - float(ej["e2e_cycles_per_token"]))
        check(diff < 0.05, f"E2E {name}: component sum matches e2e_cycles_per_token (diff={diff:.4f})")
        if name == "ternary_matmul_free":
            check(int(ej["proj_mul_ops"]) == 0, f"E2E {name}: proj_mul_ops == 0")
        else:
            check(int(ej["proj_mul_ops"]) > 0, f"E2E {name}: proj_mul_ops > 0")

v3_sum = root / "results" / "v3_scaled_summary.json"
if v3_sum.exists():
    v3 = json.loads(v3_sum.read_text(encoding="utf-8"))
    check(len(v3.get("seeds", [])) == 5, f"v3 Phase 6C: 5 training seeds present (got {len(v3.get('seeds', []))})")
    inv = int(v3["export"]["histogram"]["invalid"])
    check(inv == 0, f"v3 Phase 6C: ternary invalid weight count == 0 (got {inv})")
    s5 = v3["stats_5seed"]
    check(all(math.isfinite(float(s5[k])) for k in ("baseline_ppl_mean", "ternary_ppl_mean", "ternary_proj_cyc_mean")), "v3 Phase 6C: 5-seed stats finite")
    for tf in ("results/table7_scaled_quality.md", "results/table8_stats_sensitivity.md"):
        tp = root / tf
        check(tp.exists() and tp.stat().st_size > 0, f"Exists & non-empty: {tf}")

if failures == 0:
    print("VALIDATION RESULT: PASS")
    sys.exit(0)
print(f"VALIDATION RESULT: FAIL ({failures} failures)")
sys.exit(1)
PY
