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

# 3. End-to-End (v2 Task C) assertions if E2E result JSONs exist
$E2eBase = "$Root\results\e2e_baseline_mac.json"
$E2eTern = "$Root\results\e2e_ternary_matmul_free.json"
if ((Test-Path $E2eBase) -and (Test-Path $E2eTern)) {
    foreach ($pair in @(@{N="baseline_mac";P=$E2eBase}, @{N="ternary_matmul_free";P=$E2eTern})) {
        $ej = Get-Content -Raw $pair.P | ConvertFrom-Json
        Check ($ej.tokens_generated -eq 50) "E2E $($pair.N): tokens_generated == 50 (got $($ej.tokens_generated))"
        $sum = [double]$ej.embed_cycles + [double]$ej.norm_cycles + [double]$ej.proj_cycles + [double]$ej.attn_cycles + [double]$ej.act_cycles + [double]$ej.head_argmax_cycles
        $diff = [math]::Abs($sum - [double]$ej.e2e_cycles_per_token)
        Check ($diff -lt 0.05) "E2E $($pair.N): component sum equals e2e_cycles_per_token (diff=$([math]::Round($diff,4)))"
        if ($pair.N -eq "ternary_matmul_free") {
            Check ([int64]$ej.proj_mul_ops -eq 0) "E2E $($pair.N): proj_mul_ops == 0 (got $($ej.proj_mul_ops))"
        } else {
            Check ([int64]$ej.proj_mul_ops -gt 0) "E2E $($pair.N): proj_mul_ops > 0 (got $($ej.proj_mul_ops))"
        }
    }
}

# 4. v3 Phase 6C assertions (scaled 5-seed quality, sweeps, invalid == 0)
$V3Sum = "$Root\results\v3_scaled_summary.json"
if (Test-Path $V3Sum) {
    $v3 = Get-Content -Raw $V3Sum | ConvertFrom-Json
    Check ($v3.seeds.Count -eq 5) "v3 Phase 6C: 5 training seeds present (got $($v3.seeds.Count))"
    Check ([int]$v3.export.histogram.invalid -eq 0) "v3 Phase 6C: ternary invalid weight count == 0 (got $($v3.export.histogram.invalid))"
    $v3Finite = (-not [double]::IsNaN([double]$v3.stats_5seed.baseline_ppl_mean)) -and (-not [double]::IsNaN([double]$v3.stats_5seed.ternary_ppl_mean)) -and (-not [double]::IsInfinity([double]$v3.stats_5seed.ternary_proj_cyc_mean))
    Check $v3Finite "v3 Phase 6C: 5-seed PPL and cycle stats finite"
    foreach ($tf in @("$Root\results\table7_scaled_quality.md", "$Root\results\table8_stats_sensitivity.md")) {
        Check ((Test-Path $tf) -and ((Get-Item $tf).Length -gt 0)) "Exists & non-empty: $tf"
    }
}

if ($Failures -eq 0) {
    Write-Host "VALIDATION RESULT: PASS"
    exit 0
} else {
    Write-Host "VALIDATION RESULT: FAIL ($Failures failures)"
    exit 1
}
