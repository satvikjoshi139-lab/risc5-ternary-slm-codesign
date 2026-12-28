# Task C (v2): Build and run full end-to-end RISC5 cycle accounting
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

New-Item -ItemType Directory -Force -Path "$Root\runtime\build", "$Root\results", "$Root\logs" | Out-Null
$LogFile = "$Root\logs\e2e.log"
$BuildDir = "$Root\runtime\build"
$EmuSrc = "$Root\emulator\oberon-risc-emu\src"
$Exe = "$BuildDir\main_e2e.exe"

function Log-Msg($msg) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg"
    Write-Host $line
    Add-Content -Path $LogFile -Value $line
}

Log-Msg "=== bench/run_e2e.ps1 started ==="

if (-not (Test-Path "$BuildDir\weights_data.o")) {
    & gcc -std=c99 -O0 -I"$Root\runtime" -I"$EmuSrc" -c "$Root\runtime\weights_data.c" -o "$BuildDir\weights_data.o"
    if ($LASTEXITCODE -ne 0) { throw "Failed compiling weights_data.c" }
}
Log-Msg "Compiling weights_distilled_data.c (-O0 single TU)..."
& gcc -std=c99 -O0 -I"$Root\runtime" -I"$EmuSrc" -c "$Root\runtime\weights_distilled_data.c" -o "$BuildDir\weights_distilled_data.o"
if ($LASTEXITCODE -ne 0) { throw "Failed compiling weights_distilled_data.c" }

if (-not (Test-Path "$BuildDir\risc.o")) {
    & gcc -std=c99 -O2 -I"$EmuSrc" -c "$EmuSrc\risc.c" -o "$BuildDir\risc.o"
    if ($LASTEXITCODE -ne 0) { throw "Failed compiling risc.c" }
}
if (-not (Test-Path "$BuildDir\risc-fp.o")) {
    & gcc -std=c99 -O2 -I"$EmuSrc" -c "$EmuSrc\risc-fp.c" -o "$BuildDir\risc-fp.o"
    if ($LASTEXITCODE -ne 0) { throw "Failed compiling risc-fp.c" }
}

Log-Msg "Compiling main_e2e.c (-O2)..."
& gcc -std=c99 -O2 -Wall -Wextra -I"$Root\runtime" -I"$EmuSrc" -c "$Root\runtime\main_e2e.c" -o "$BuildDir\main_e2e.o"
if ($LASTEXITCODE -ne 0) { throw "Failed compiling main_e2e.c" }

& gcc -O2 "$BuildDir\main_e2e.o" "$BuildDir\weights_data.o" "$BuildDir\weights_distilled_data.o" "$BuildDir\risc.o" "$BuildDir\risc-fp.o" -o $Exe
if ($LASTEXITCODE -ne 0) { throw "Failed linking main_e2e.exe" }

Log-Msg "Running main_e2e.exe (50 tokens each, real RISC5 streams)..."
& $Exe 2>&1 | Tee-Object -FilePath $LogFile -Append
if ($LASTEXITCODE -ne 0) { throw "main_e2e.exe failed with exit code $LASTEXITCODE" }

$Py = if (Test-Path "$Root\.venv\Scripts\python.exe") { "$Root\.venv\Scripts\python.exe" } else { "python" }
& $Py "$Root\bench\collect_e2e.py" 2>&1 | Tee-Object -FilePath $LogFile -Append
if ($LASTEXITCODE -ne 0) { throw "collect_e2e.py failed" }

Log-Msg "=== bench/run_e2e.ps1 completed successfully ==="
