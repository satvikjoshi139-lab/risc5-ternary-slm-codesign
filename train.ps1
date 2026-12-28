# Idempotent Phase 2 training & export script (Windows PowerShell 5.1, CPU-only)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

New-Item -ItemType Directory -Force -Path "$Root\logs","$Root\results","$Root\slm\artifacts" | Out-Null
$LogFile = "$Root\logs\training.log"

function Log-Cmd($msg) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg"
    Write-Host $line
    Add-Content -Path $LogFile -Value $line
}

Log-Cmd "=== train.ps1 started (root=$Root) ==="

$VenvPy = "$Root\.venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Log-Cmd "Creating virtual environment .venv (with --system-site-packages for preinstalled CPU torch)"
    & python -m venv --system-site-packages "$Root\.venv" 2>&1 | Tee-Object -FilePath $LogFile -Append
    if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv" }
} else {
    Log-Cmd "Reusing existing .venv"
}

# Verify required packages inside .venv
$CheckCode = "import importlib.util; req=['torch','numpy','tokenizers','yaml']; missing=[m for m in req if importlib.util.find_spec(m) is None]; print('MISSING:' + ','.join(missing) if missing else 'OK')"
$PkgStatus = & $VenvPy -c $CheckCode
Log-Cmd "Package check: $PkgStatus"
if ($PkgStatus -like "MISSING:*") {
    $ToInstall = $PkgStatus.Substring(8).Split(",")
    foreach ($pkg in $ToInstall) {
        if ($pkg -eq "torch") {
            Log-Cmd "Installing CPU PyTorch wheel"
            & $VenvPy -m pip install --index-url https://download.pytorch.org/whl/cpu torch 2>&1 | Tee-Object -FilePath $LogFile -Append
        } else {
            Log-Cmd "Installing $pkg"
            & $VenvPy -m pip install $pkg 2>&1 | Tee-Object -FilePath $LogFile -Append
        }
        if ($LASTEXITCODE -ne 0) { throw "pip install failed for $pkg" }
    }
}

Log-Cmd "Running: $VenvPy slm/train_ternary.py"
& $VenvPy "$Root\slm\train_ternary.py" 2>&1 | Tee-Object -FilePath $LogFile -Append
if ($LASTEXITCODE -ne 0) { throw "train_ternary.py failed with exit code $LASTEXITCODE" }

Log-Cmd "Running: $VenvPy slm/export_c.py"
& $VenvPy "$Root\slm\export_c.py" 2>&1 | Tee-Object -FilePath $LogFile -Append
if ($LASTEXITCODE -ne 0) { throw "export_c.py failed with exit code $LASTEXITCODE" }

Log-Cmd "=== train.ps1 completed successfully ==="
