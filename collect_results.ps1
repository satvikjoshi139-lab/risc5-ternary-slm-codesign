# Phase 3: Collect instruction mix and generate summary.csv + table1_paper.md
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Py = if (Test-Path "$Root\.venv\Scripts\python.exe") { "$Root\.venv\Scripts\python.exe" } else { "python" }
Write-Host "[collect_results] Running: $Py bench\collect_instruction_mix.py"
& $Py "$Root\bench\collect_instruction_mix.py"
if ($LASTEXITCODE -ne 0) { throw "collect_instruction_mix.py failed" }
