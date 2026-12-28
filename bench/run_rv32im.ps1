# Task D1 (v2): Build and run RV32IM deterministic cross-architecture comparison
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

New-Item -ItemType Directory -Force -Path "$Root\runtime\build", "$Root\results", "$Root\logs" | Out-Null
$LogFile = "$Root\logs\rv32im.log"
$BuildDir = "$Root\runtime\build"
$EmuSrc = "$Root\emulator\oberon-risc-emu\src"
$Exe = "$BuildDir\rv32im_cycle_runner.exe"

function Log-Msg($msg) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg"
    Write-Host $line
    Add-Content -Path $LogFile -Value $line
}

Log-Msg "=== bench/run_rv32im.ps1 started ==="
if (-not (Test-Path "$BuildDir\weights_data.o")) {
    & gcc -std=c99 -O0 -I"$Root\runtime" -I"$EmuSrc" -c "$Root\runtime\weights_data.c" -o "$BuildDir\weights_data.o"
    if ($LASTEXITCODE -ne 0) { throw "Failed compiling weights_data.c" }
}
if (-not (Test-Path "$BuildDir\weights_distilled_data.o")) {
    & gcc -std=c99 -O0 -I"$Root\runtime" -I"$EmuSrc" -c "$Root\runtime\weights_distilled_data.c" -o "$BuildDir\weights_distilled_data.o"
    if ($LASTEXITCODE -ne 0) { throw "Failed compiling weights_distilled_data.c" }
}

& gcc -std=c99 -O2 -Wall -Wextra -I"$Root\runtime" -I"$EmuSrc" -c "$Root\runtime\rv32im_cycle_runner.c" -o "$BuildDir\rv32im_cycle_runner.o"
if ($LASTEXITCODE -ne 0) { throw "Failed compiling rv32im_cycle_runner.c" }

& gcc -O2 "$BuildDir\rv32im_cycle_runner.o" "$BuildDir\weights_data.o" "$BuildDir\weights_distilled_data.o" -o $Exe
if ($LASTEXITCODE -ne 0) { throw "Failed linking rv32im_cycle_runner.exe" }

& $Exe 2>&1 | Tee-Object -FilePath $LogFile -Append
if ($LASTEXITCODE -ne 0) { throw "rv32im_cycle_runner.exe failed" }

$Py = if (Test-Path "$Root\.venv\Scripts\python.exe") { "$Root\.venv\Scripts\python.exe" } else { "python" }
& $Py "$Root\bench\collect_rv32im.py" 2>&1 | Tee-Object -FilePath $LogFile -Append
if ($LASTEXITCODE -ne 0) { throw "collect_rv32im.py failed" }

Log-Msg "=== bench/run_rv32im.ps1 completed successfully ==="
