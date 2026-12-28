# Task B (v2): Multi-seed knowledge distillation + cosine LR training
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

New-Item -ItemType Directory -Force -Path "$Root\logs", "$Root\results", "$Root\slm\artifacts" | Out-Null
$LogFile = "$Root\logs\distill.log"
$Py = "$Root\.venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { throw "Missing .venv python at $Py (run train.ps1 first)" }

$line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] === run_distill.ps1 started ==="
Write-Host $line; Add-Content -Path $LogFile -Value $line

& $Py "$Root\slm\train_distill.py" --steps 900 --teacher-steps 400 --lr 0.005 --alpha 0.5 --temp 2.0 --seeds 42 43 44 2>&1 | Tee-Object -FilePath $LogFile -Append
if ($LASTEXITCODE -ne 0) { throw "train_distill.py failed with exit code $LASTEXITCODE" }

$line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] === run_distill.ps1 completed ==="
Write-Host $line; Add-Content -Path $LogFile -Value $line
