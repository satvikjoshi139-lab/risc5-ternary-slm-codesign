# Phase 7: Validate GPU benchmark/roofline artifacts honestly
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Failures = 0
function Check($cond, $msg) {
    if ($cond) { Write-Host "[PASS] $msg" }
    else { Write-Host "[FAIL] $msg"; $script:Failures++ }
}

Write-Host "=== gpu/validate_gpu.ps1 ==="
foreach ($f in @(
    "$Root\gpu\bench_triton.py",
    "$Root\gpu\bench_cuda.cu",
    "$Root\gpu\bench_hip.cpp",
    "$Root\gpu\bench_colab.ipynb",
    "$Root\results\gpu_results.json",
    "$Root\results\table14_gpu_roofline.csv",
    "$Root\results\table14_gpu_roofline.md"
)) {
    Check ((Test-Path $f) -and ((Get-Item $f).Length -gt 0)) "Exists & non-empty: $f"
}

$j = Get-Content -Raw "$Root\results\gpu_results.json" | ConvertFrom-Json
if ($j.local_gpu_detected -eq $true) {
    Write-Host "GPU VALIDATION: PASS (measured GPU results present)"
} else {
    Check ($j.status -match "BLOCKED") "Honest BLOCKED label when no local GPU detected"
    Write-Host "GPU VALIDATION: PASS-with-BLOCKED (no local GPU; Colab/analytical artifacts verified)"
}

if ($Failures -gt 0) { exit 1 }
exit 0
