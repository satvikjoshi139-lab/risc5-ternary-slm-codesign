# Task A: 4-variant executed RISC5 ablation ladder
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

New-Item -ItemType Directory -Force -Path "$Root\runtime\build", "$Root\results", "$Root\logs" | Out-Null
$LogFile = "$Root\logs\ablation.log"

function Log-Msg($msg) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg"
    Write-Host $line
    Add-Content -Path $LogFile -Value $line
}

$BuildDir = "$Root\runtime\build"
$EmuSrc = "$Root\emulator\oberon-risc-emu\src"
$Exe = "$BuildDir\main_ablation.exe"

Log-Msg "=== bench/run_ablation.ps1 started ==="

# Reuse cached weights_data.o / risc.o / risc-fp.o if present, else compile
if (-not (Test-Path "$BuildDir\weights_data.o")) {
    & gcc -std=c99 -O0 -I"$Root\runtime" -I"$EmuSrc" -c "$Root\runtime\weights_data.c" -o "$BuildDir\weights_data.o"
    if ($LASTEXITCODE -ne 0) { throw "Failed compiling weights_data.c" }
}
if (-not (Test-Path "$BuildDir\risc.o")) {
    & gcc -std=c99 -O2 -I"$EmuSrc" -c "$EmuSrc\risc.c" -o "$BuildDir\risc.o"
    if ($LASTEXITCODE -ne 0) { throw "Failed compiling risc.c" }
}
if (-not (Test-Path "$BuildDir\risc-fp.o")) {
    & gcc -std=c99 -O2 -I"$EmuSrc" -c "$EmuSrc\risc-fp.c" -o "$BuildDir\risc-fp.o"
    if ($LASTEXITCODE -ne 0) { throw "Failed compiling risc-fp.c" }
}

Log-Msg "Compiling ablation kernels..."
& gcc -std=c99 -O2 -Wall -Wextra -I"$Root\runtime" -I"$EmuSrc" -c "$Root\runtime\baseline_mac.c" -o "$BuildDir\baseline_mac.o"
if ($LASTEXITCODE -ne 0) { throw "Failed baseline_mac.c" }
& gcc -std=c99 -O2 -Wall -Wextra -I"$Root\runtime" -I"$EmuSrc" -c "$Root\runtime\ternary_unpacked.c" -o "$BuildDir\ternary_unpacked.o"
if ($LASTEXITCODE -ne 0) { throw "Failed ternary_unpacked.c" }
& gcc -std=c99 -O2 -Wall -Wextra -I"$Root\runtime" -I"$EmuSrc" -c "$Root\runtime\ternary_packed_branchless.c" -o "$BuildDir\ternary_packed_branchless.o"
if ($LASTEXITCODE -ne 0) { throw "Failed ternary_packed_branchless.c" }
& gcc -std=c99 -O2 -Wall -Wextra -I"$Root\runtime" -I"$EmuSrc" -c "$Root\runtime\ternary_matmul_free.c" -o "$BuildDir\ternary_matmul_free.o"
if ($LASTEXITCODE -ne 0) { throw "Failed ternary_matmul_free.c" }
& gcc -std=c99 -O2 -Wall -Wextra -I"$Root\runtime" -I"$EmuSrc" -c "$Root\runtime\main_ablation.c" -o "$BuildDir\main_ablation.o"
if ($LASTEXITCODE -ne 0) { throw "Failed main_ablation.c" }

& gcc -O2 "$BuildDir\main_ablation.o" "$BuildDir\baseline_mac.o" "$BuildDir\ternary_unpacked.o" "$BuildDir\ternary_packed_branchless.o" "$BuildDir\ternary_matmul_free.o" "$BuildDir\weights_data.o" "$BuildDir\risc.o" "$BuildDir\risc-fp.o" -o $Exe
if ($LASTEXITCODE -ne 0) { throw "Failed linking main_ablation.exe" }

foreach ($s in @(42, 43, 44)) {
    $outJson = "$Root\results\ablation_seed${s}.json"
    Log-Msg "Running ablation seed=$s -> $outJson"
    $res = & $Exe $s $outJson
    if ($LASTEXITCODE -ne 0) { throw "Ablation failed for seed=$s" }
    Log-Msg $res
}

$Py = if (Test-Path "$Root\.venv\Scripts\python.exe") { "$Root\.venv\Scripts\python.exe" } else { "python" }
Log-Msg "Collecting results/summary_ablation.csv and results/table3_ablation.md"
& $Py "$Root\bench\collect_ablation.py"
if ($LASTEXITCODE -ne 0) { throw "collect_ablation.py failed" }

Log-Msg "=== bench/run_ablation.ps1 completed successfully ==="
