param(
    [Parameter(Mandatory=$true)][ValidateSet("baseline_mac","ternary_matmul_free")][string]$Engine,
    [Parameter(Mandatory=$true)][int[]]$Seeds,
    [switch]$BuildOnly
)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

$BuildDir = "$Root\runtime\build"
New-Item -ItemType Directory -Force -Path $BuildDir, "$Root\results", "$Root\logs" | Out-Null

$EmuSrc = "$Root\emulator\oberon-risc-emu\src"
$BenchExe = "$BuildDir\main_bench.exe"

# Compile single heavy weight TU with -O0 to avoid MinGW GCC 6.3 memory spikes
$WeightsObj = "$BuildDir\weights_data.o"
$BaseObj    = "$BuildDir\baseline_mac.o"
$TernObj    = "$BuildDir\ternary_matmul_free.o"
$MainObj    = "$BuildDir\main_bench.o"
$RiscObj    = "$BuildDir\risc.o"
$RiscFpObj  = "$BuildDir\risc-fp.o"

if (-not (Test-Path $BenchExe)) {
    Write-Host "[run_emulator] Building main_bench.exe (MinGW GCC C99)..."
    & gcc -std=c99 -O0 -I"$Root\runtime" -I"$EmuSrc" -c "$Root\runtime\weights_data.c" -o $WeightsObj
    if ($LASTEXITCODE -ne 0) { throw "Failed compiling weights_data.c" }

    & gcc -std=c99 -O2 -Wall -Wextra -I"$Root\runtime" -I"$EmuSrc" -c "$Root\runtime\baseline_mac.c" -o $BaseObj
    if ($LASTEXITCODE -ne 0) { throw "Failed compiling baseline_mac.c" }

    & gcc -std=c99 -O2 -Wall -Wextra -I"$Root\runtime" -I"$EmuSrc" -c "$Root\runtime\ternary_matmul_free.c" -o $TernObj
    if ($LASTEXITCODE -ne 0) { throw "Failed compiling ternary_matmul_free.c" }

    & gcc -std=c99 -O2 -Wall -Wextra -I"$Root\runtime" -I"$EmuSrc" -c "$Root\runtime\main_bench.c" -o $MainObj
    if ($LASTEXITCODE -ne 0) { throw "Failed compiling main_bench.c" }

    & gcc -std=c99 -O2 -I"$EmuSrc" -c "$EmuSrc\risc.c" -o $RiscObj
    if ($LASTEXITCODE -ne 0) { throw "Failed compiling risc.c" }

    & gcc -std=c99 -O2 -I"$EmuSrc" -c "$EmuSrc\risc-fp.c" -o $RiscFpObj
    if ($LASTEXITCODE -ne 0) { throw "Failed compiling risc-fp.c" }

    & gcc -O2 $MainObj $BaseObj $TernObj $WeightsObj $RiscObj $RiscFpObj -o $BenchExe
    if ($LASTEXITCODE -ne 0) { throw "Failed linking main_bench.exe" }
    Write-Host "[run_emulator] Built $BenchExe successfully."
}

if ($BuildOnly) { exit 0 }

# Read exact validation loss from results/model_meta.json
$MetaPath = "$Root\results\model_meta.json"
if (-not (Test-Path $MetaPath)) { throw "Missing $MetaPath (run train.ps1 first)" }
$Meta = Get-Content -Raw $MetaPath | ConvertFrom-Json
$ValLoss = if ($Engine -eq "baseline_mac") { $Meta.baseline.val_loss } else { $Meta.ternary.val_loss }

foreach ($s in $Seeds) {
    $OutJson = "$Root\results\${Engine}_seed${s}.json"
    Write-Host "[run_emulator] Running $Engine seed=$s val_loss=$ValLoss -> $OutJson"
    & $BenchExe $Engine $s $ValLoss $OutJson
    if ($LASTEXITCODE -ne 0) { throw "Benchmark failed for $Engine seed=$s" }
}
