# Phase 6B: Validate emulator <-> RTL lockstep equivalence report
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$ReportPath = "$Root\results\lockstep_report.json"
$Failures = 0

function Check($cond, $msg) {
    if ($cond) { Write-Host "[PASS] $msg" }
    else { Write-Host "[FAIL] $msg"; $script:Failures++ }
}

Write-Host "=== verif/validate_lockstep.ps1 ==="
$exists = (Test-Path $ReportPath) -and ((Get-Item $ReportPath).Length -gt 0)
Check $exists "Exists & non-empty: results\lockstep_report.json"
if (-not $exists) { exit 1 }

$r = Get-Content -Raw $ReportPath | ConvertFrom-Json
Check ($r.status -eq "PASS") "lockstep_report.json status == PASS (got $($r.status))"
Check ($r.workloads.Count -ge 3) "At least 3 workloads compared (got $($r.workloads.Count))"

foreach ($w in $r.workloads) {
    Check ($w.steps_compared -gt 0) "$($w.name): steps_compared > 0 (got $($w.steps_compared))"
    Check ($w.mismatches -eq 0) "$($w.name): mismatches == 0 (got $($w.mismatches))"
}

if ($Failures -eq 0) {
    Write-Host "LOCKSTEP VALIDATION: PASS"
    exit 0
} else {
    Write-Host "LOCKSTEP VALIDATION: FAIL ($Failures failures)"
    exit 1
}
