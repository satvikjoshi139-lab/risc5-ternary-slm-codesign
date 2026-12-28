# Phase 3 hard validation checks
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Failures = 0
function Check($cond, $msg) {
    if ($cond) {
        Write-Host "[PASS] $msg"
    } else {
        Write-Host "[FAIL] $msg"
        $script:Failures++
    }
}

Write-Host "=== validate.ps1 ==="

# 1. Static check: ensure ternary kernel contains zero OP_MUL references
$TernSrc = Get-Content -Raw "$Root\runtime\ternary_matmul_free.c"
Check ($TernSrc -notmatch "OP_MUL") "Static: ternary_matmul_free.c contains zero OP_MUL opcodes"

# 2. Dynamic checks across all 6 result JSONs
$Seeds = @(42, 43, 44)
$Engines = @("baseline_mac", "ternary_matmul_free")
$NumericFields = @("cycles_per_token","alu_ops","mul_ops","ldst_ops","branch_ops","model_bytes","val_loss")

foreach ($eng in $Engines) {
    foreach ($s in $Seeds) {
        $p = "$Root\results\${eng}_seed${s}.json"
        $exists = (Test-Path $p) -and ((Get-Item $p).Length -gt 0)
        Check $exists "Exists & non-empty: results\${eng}_seed${s}.json"
        if (-not $exists) { continue }

        $j = Get-Content -Raw $p | ConvertFrom-Json
        Check ($j.tokens_generated -eq 50) "${eng} seed=${s}: tokens_generated == 50 (got $($j.tokens_generated))"

        $allFinite = $true
        foreach ($f in $NumericFields) {
            $v = [double]$j.$f
            if ([double]::IsNaN($v) -or [double]::IsInfinity($v)) { $allFinite = $false }
        }
        Check $allFinite "${eng} seed=${s}: all required metrics finite"

        if ($eng -eq "ternary_matmul_free") {
            Check ($j.mul_ops -eq 0) "${eng} seed=${s}: mul_ops == 0 (got $($j.mul_ops))"
        } else {
            Check ($j.mul_ops -gt 0) "${eng} seed=${s}: mul_ops > 0 (got $($j.mul_ops))"
        }
    }
}

if ($Failures -eq 0) {
    Write-Host "VALIDATION RESULT: PASS"
    exit 0
} else {
    Write-Host "VALIDATION RESULT: FAIL ($Failures failures)"
    exit 1
}
