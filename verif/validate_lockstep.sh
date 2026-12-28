#!/usr/bin/env bash
# Phase 6B: Validate emulator <-> RTL lockstep equivalence report (Linux/WSL)
set -euo pipefail

python3 - <<'PY'
import json, pathlib, sys
p = pathlib.Path("results/lockstep_report.json")
fails = 0
def check(cond, msg):
    global fails
    print(f"[{'PASS' if cond else 'FAIL'}] {msg}")
    if not cond:
        fails += 1

print("=== verif/validate_lockstep.sh ===")
check(p.exists() and p.stat().st_size > 0, "Exists & non-empty: results/lockstep_report.json")
if p.exists() and p.stat().st_size > 0:
    r = json.loads(p.read_text(encoding="utf-8"))
    check(r.get("status") == "PASS", f"status == PASS (got {r.get('status')})")
    wls = r.get("workloads", [])
    check(len(wls) >= 3, f"At least 3 workloads compared (got {len(wls)})")
    for w in wls:
        check(int(w["steps_compared"]) > 0, f"{w['name']}: steps_compared > 0 ({w['steps_compared']})")
        check(int(w["mismatches"]) == 0, f"{w['name']}: mismatches == 0 ({w['mismatches']})")

if fails == 0:
    print("LOCKSTEP VALIDATION: PASS")
    sys.exit(0)
print(f"LOCKSTEP VALIDATION: FAIL ({fails} failures)")
sys.exit(1)
PY
