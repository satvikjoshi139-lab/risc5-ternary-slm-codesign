# Full end-to-end reproducibility pipeline
param(
    [switch]$SkipTrain,
    [switch]$SkipFpga
)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "=== reproduce.ps1 started (SkipTrain=$SkipTrain, SkipFpga=$SkipFpga) ==="
if (-not $SkipTrain) {
    & "$Root\train.ps1"
    if ($LASTEXITCODE -ne 0) { throw "train.ps1 failed" }
} else {
    Write-Host "[reproduce] Skipping train.ps1 (-SkipTrain)"
}

& "$Root\test.ps1"
if ($LASTEXITCODE -ne 0) { throw "test.ps1 failed" }

& "$Root\validate.ps1"
if ($LASTEXITCODE -ne 0) { throw "validate.ps1 failed" }

& "$Root\collect_results.ps1"
if ($LASTEXITCODE -ne 0) { throw "collect_results.ps1 failed" }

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

Write-Host "=== reproduce.ps1 completed successfully ==="
