# Phase 3 test runner: builds both engines and runs seeds 42, 43, 44
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

New-Item -ItemType Directory -Force -Path "$Root\logs", "$Root\results" | Out-Null
$LogFile = "$Root\logs\test.log"

function Log-Msg($msg) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg"
    Write-Host $line
    Add-Content -Path $LogFile -Value $line
}

Log-Msg "=== test.ps1 started ==="
$Seeds = @(42, 43, 44)

# Force clean rebuild of main_bench.exe so code edits are always picked up
$BenchExe = "$Root\runtime\build\main_bench.exe"
if (Test-Path $BenchExe) { Remove-Item -Force $BenchExe }

Log-Msg "Running baseline_mac for seeds $($Seeds -join ',')"
& "$Root\bench\run_emulator.ps1" -Engine baseline_mac -Seeds $Seeds 2>&1 | Tee-Object -FilePath $LogFile -Append
if ($LASTEXITCODE -ne 0) { throw "baseline_mac benchmark failed" }

Log-Msg "Running ternary_matmul_free for seeds $($Seeds -join ',')"
& "$Root\bench\run_emulator.ps1" -Engine ternary_matmul_free -Seeds $Seeds 2>&1 | Tee-Object -FilePath $LogFile -Append
if ($LASTEXITCODE -ne 0) { throw "ternary_matmul_free benchmark failed" }

Log-Msg "=== test.ps1 completed successfully ==="
