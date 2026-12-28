# Phase 4: Hard assertions for FPGA area synthesis results
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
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

Write-Host "=== fpga/validate_fpga.ps1 ==="

# Check Yosys availability
$LocalYosys = "$Root\tools\oss-cad-suite\bin\yosys.exe"
$HasYosys = ($null -ne (Get-Command yosys -ErrorAction SilentlyContinue)) -or (Test-Path $LocalYosys)
Check $HasYosys "Toolchain: yosys is installed"
if (-not $HasYosys) {
    Write-Host "VALIDATION RESULT: FAIL (yosys missing; run .\fpga\setup_tools.ps1)"
    exit 1
}

$CsvPath = "$Root\results\area_report.csv"
$HasCsv = (Test-Path $CsvPath) -and ((Get-Item $CsvPath).Length -gt 0)
Check $HasCsv "Exists & non-empty: results\area_report.csv"
if (-not $HasCsv) {
    Write-Host "VALIDATION RESULT: FAIL (missing area_report.csv)"
    exit 1
}

$Rows = Import-Csv $CsvPath
$Base = $Rows | Where-Object { $_.Core -eq "top_baseline" } | Select-Object -First 1
$Tern = $Rows | Where-Object { $_.Core -eq "top_ternary" } | Select-Object -First 1

Check ($null -ne $Base) "top_baseline row present in area_report.csv"
Check ($null -ne $Tern) "top_ternary row present in area_report.csv"

if ($Base -and $Tern) {
    Check ([int]$Tern.DSP_MULT18X18D -eq 0) "top_ternary: MULT18X18D == 0 (got $($Tern.DSP_MULT18X18D))"
    Check ([int]$Base.DSP_MULT18X18D -gt 0) "top_baseline: MULT18X18D > 0 (got $($Base.DSP_MULT18X18D))"
    Check ([int]$Tern.LUT4 -gt 0 -and [int]$Tern.FF -gt 0) "top_ternary: non-zero LUT4 ($($Tern.LUT4)) and FF ($($Tern.FF))"
    Check ([int]$Base.LUT4 -gt 0 -and [int]$Base.FF -gt 0) "top_baseline: non-zero LUT4 ($($Base.LUT4)) and FF ($($Base.FF))"
}

if ($Failures -eq 0) {
    Write-Host "VALIDATION RESULT: PASS"
    exit 0
} else {
    Write-Host "VALIDATION RESULT: FAIL ($Failures failures)"
    exit 1
}
