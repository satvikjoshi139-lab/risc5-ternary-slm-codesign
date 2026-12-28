# Full end-to-end reproducibility pipeline (v1 + v2)
param(
    [switch]$SkipTrain,
    [switch]$SkipDistill,
    [switch]$SkipV3Train,
    [switch]$SkipE2E,
    [switch]$SkipRiscv,
    [switch]$SkipFpga,
    [switch]$SkipLockstep,
    [switch]$SkipSoc,
    [switch]$SkipDse,
    [switch]$SkipAsic,
    [switch]$SkipGpu
)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "=== reproduce.ps1 started (SkipTrain=$SkipTrain SkipDistill=$SkipDistill SkipV3Train=$SkipV3Train SkipE2E=$SkipE2E SkipRiscv=$SkipRiscv SkipFpga=$SkipFpga SkipLockstep=$SkipLockstep) ==="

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

if (-not $SkipLockstep) {
    $LocalIver = "$Root\tools\oss-cad-suite\bin\iverilog.exe"
    if ((Get-Command iverilog -ErrorAction SilentlyContinue) -or (Test-Path $LocalIver)) {
        & "$Root\verif\run_lockstep.ps1"
        if ($LASTEXITCODE -ne 0) { throw "verif/run_lockstep.ps1 failed" }
        & "$Root\verif\validate_lockstep.ps1"
        if ($LASTEXITCODE -ne 0) { throw "verif/validate_lockstep.ps1 failed" }
    } else {
        Write-Host "[reproduce] Skipping Phase 6B lockstep verification (iverilog not installed)."
    }
} else {
    Write-Host "[reproduce] Skipping verif/run_lockstep.ps1 (-SkipLockstep)"
}

& "$Root\validate.ps1"
if ($LASTEXITCODE -ne 0) { throw "validate.ps1 failed" }

& "$Root\collect_results.ps1"
if ($LASTEXITCODE -ne 0) { throw "collect_results.ps1 failed" }

Write-Host "=== reproduce.ps1 completed successfully ==="
