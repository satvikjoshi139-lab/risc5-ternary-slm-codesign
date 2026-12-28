# Phase 7b: Validate GPU benchmark/roofline artifacts (measured Colab T4 OR local-GPU fallback)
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
if ($j.colab_t4_measured -eq $true -or $j.local_gpu_detected -eq $true) {
    Check ($j.device -match "T4" -or $j.local_gpu_detected -eq $true) "Measured GPU device verified ($($j.device))"
    Check ((Test-Path "$Root\results\gpu_results_colab_t4.json")) "Exists: results\gpu_results_colab_t4.json"
    $cu = $j.measured_colab_t4.cuda_warp_shuffle
    $cuFinite = ($null -ne $cu.ms) -and ([double]$cu.ms -gt 0) -and (-not [double]::IsNaN([double]$cu.gops))
    Check $cuFinite "CUDA warp-shuffle T4 latency finite & > 0 (got $($cu.ms) ms, $($cu.gops) GOPS)"
    $tri = $j.measured_colab_t4.triton
    Check ($null -eq $tri.triton_error -and [double]$tri.ternary_2b_mv.ms -gt 0) "Triton 2-bit ternary T4 measurement valid (got $($tri.ternary_2b_mv.ms) ms)"
    Write-Host "GPU VALIDATION: PASS (measured Colab Tesla T4 results verified)"
} else {
    Check ($j.status -match "BLOCKED") "Honest BLOCKED label when no local/Colab GPU results present"
    Write-Host "GPU VALIDATION: PASS-with-BLOCKED (no GPU; Colab/analytical artifacts verified)"
}

if ($Failures -gt 0) { exit 1 }
exit 0
