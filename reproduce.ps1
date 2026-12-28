# Full end-to-end reproducibility pipeline
param(
    [switch]$SkipTrain
)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "=== reproduce.ps1 started (SkipTrain=$SkipTrain) ==="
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

Write-Host "=== reproduce.ps1 completed successfully ==="
