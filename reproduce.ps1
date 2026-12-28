# Full end-to-end reproducibility pipeline (v1 + v2)
param(
    [switch]$SkipTrain,
    [switch]$SkipDistill,
    [switch]$SkipE2E,
    [switch]$SkipRiscv,
    [switch]$SkipFpga
)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "=== reproduce.ps1 started (SkipTrain=$SkipTrain SkipDistill=$SkipDistill SkipE2E=$SkipE2E SkipRiscv=$SkipRiscv SkipFpga=$SkipFpga) ==="

if (-not $SkipTrain) {
    & "$Root\train.ps1"
    if ($LASTEXITCODE -ne 0) { throw "train.ps1 failed" }
} else {
    Write-Host "[reproduce] Skipping train.ps1 (-SkipTrain)"
}

if (-not $SkipDistill) {
    & "$Root\bench\run_distill.ps1"
    if ($LASTEXITCODE -ne 0) { throw "run_distill.ps1 failed" }
} else {
    Write-Host "[reproduce] Skipping run_distill.ps1 (-SkipDistill)"
}

& "$Root\test.ps1"
if ($LASTEXITCODE -ne 0) { throw "test.ps1 failed" }

& "$Root\bench\run_ablation.ps1"
if ($LASTEXITCODE -ne 0) { throw "run_ablation.ps1 failed" }

if (-not $SkipE2E) {
    & "$Root\bench\run_e2e.ps1"
    if ($LASTEXITCODE -ne 0) { throw "run_e2e.ps1 failed" }
} else {
    Write-Host "[reproduce] Skipping run_e2e.ps1 (-SkipE2E)"
}

if (-not $SkipRiscv) {
    & "$Root\bench\run_rv32im.ps1"
    if ($LASTEXITCODE -ne 0) { throw "run_rv32im.ps1 failed" }
} else {
    Write-Host "[reproduce] Skipping run_rv32im.ps1 (-SkipRiscv)"
}

if (-not $SkipFpga) {
    $LocalYosys = "$Root\tools\oss-cad-suite\bin\yosys.exe"
    $HasYosys = ($null -ne (Get-Command yosys -ErrorAction SilentlyContinue)) -or (Test-Path $LocalYosys)
    if ($HasYosys) {
        & "$Root\fpga\synth.ps1"
        if ($LASTEXITCODE -ne 0) { throw "fpga/synth.ps1 failed" }
        & "$Root\fpga\validate_fpga.ps1"
        if ($LASTEXITCODE -ne 0) { throw "fpga/validate_fpga.ps1 failed" }
    } else {
        Write-Host "[reproduce] Skipping Phase 4 FPGA synthesis gracefully (yosys not installed; see fpga\setup_tools.ps1)."
    }
} else {
    Write-Host "[reproduce] Skipping fpga/synth.ps1 (-SkipFpga)"
}

& "$Root\validate.ps1"
if ($LASTEXITCODE -ne 0) { throw "validate.ps1 failed" }

& "$Root\collect_results.ps1"
if ($LASTEXITCODE -ne 0) { throw "collect_results.ps1 failed" }

Write-Host "=== reproduce.ps1 completed successfully ==="
