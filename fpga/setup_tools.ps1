# Phase 4: Check / document / fetch & extract portable Windows OSS CAD Suite (Yosys + nextpnr-ecp5)
param(
    [switch]$Download
)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$LocalBin = "$Root\tools\oss-cad-suite\bin"
$LogFile = "$Root\logs\fpga_setup.log"
New-Item -ItemType Directory -Force -Path "$Root\logs" | Out-Null

function Log-Msg($msg) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg"
    Write-Host $line
    Add-Content -Path $LogFile -Value $line
}

function Find-Tool($name) {
    $cmd = Get-Command $name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @(
        "$LocalBin\$name.exe",
        "C:\oss-cad-suite\bin\$name.exe",
        "D:\oss-cad-suite\bin\$name.exe",
        "$env:USERPROFILE\oss-cad-suite\bin\$name.exe"
    )
    foreach ($p in $candidates) {
        if (Test-Path $p) { return $p }
    }
    return $null
}

$Yosys = Find-Tool "yosys"
$NextPnr = Find-Tool "nextpnr-ecp5"

if ($Yosys) {
    Log-Msg "[setup_tools] FOUND yosys: $Yosys"
    & $Yosys -V
    if ($NextPnr) {
        Log-Msg "[setup_tools] FOUND nextpnr-ecp5: $NextPnr"
        & $NextPnr --version
    } else {
        Log-Msg "[setup_tools] nextpnr-ecp5 not found (optional; Fmax will be reported as N/A)."
    }
    exit 0
}

if ($Download) {
    Log-Msg "[setup_tools] Querying latest YosysHQ/oss-cad-suite-build release..."
    New-Item -ItemType Directory -Force -Path "$Root\tools" | Out-Null
    try {
        $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/YosysHQ/oss-cad-suite-build/releases/latest" -UseBasicParsing
        $asset = $rel.assets | Where-Object { $_.name -match "windows-x64.*\.(tgz|zip|exe)$" } | Select-Object -First 1
        if (-not $asset) { throw "Could not locate windows-x64 archive in release $($rel.tag_name)." }
        $outFile = "$Root\tools\$($asset.name)"
        Log-Msg "[setup_tools] Release $($rel.tag_name): $($asset.name) ($([math]::Round($asset.size / 1MB, 1)) MB)"

        if (-not (Test-Path $outFile) -or ((Get-Item $outFile).Length -lt $asset.size)) {
            Log-Msg "[setup_tools] Downloading via curl.exe with retries..."
            & curl.exe -fL --retry 3 --retry-delay 5 --silent --show-error -o $outFile $asset.browser_download_url
            if ($LASTEXITCODE -ne 0) { throw "curl.exe download failed with exit code $LASTEXITCODE" }
        } else {
            Log-Msg "[setup_tools] Reusing existing complete archive $outFile"
        }

        Log-Msg "[setup_tools] Extracting $outFile to $Root\tools ..."
        if ($asset.name -match "\.tgz$") {
            & tar.exe -xzf $outFile -C "$Root\tools"
            if ($LASTEXITCODE -ne 0) { throw "tar.exe extraction failed with exit code $LASTEXITCODE" }
        } elseif ($asset.name -match "\.zip$") {
            Expand-Archive -Path $outFile -DestinationPath "$Root\tools" -Force
        } else {
            & $outFile -y "-o$Root\tools"
            if ($LASTEXITCODE -ne 0) { throw "SFX extraction failed with exit code $LASTEXITCODE" }
        }

        $Yosys = Find-Tool "yosys"
        if (-not $Yosys) { throw "Extraction finished but yosys.exe was not found at $LocalBin\yosys.exe" }
        Log-Msg "[setup_tools] SUCCESS: yosys available at $Yosys"
        exit 0
    } catch {
        Log-Msg "[setup_tools] Download/extract failed: $($_.Exception.Message)"
    }
}

Write-Host ""
Write-Host "=== BLOCKED: Yosys (OSS CAD Suite) is not installed ==="
Write-Host "Install portable Windows OSS CAD Suite (free, open-source, no board required):"
Write-Host "  1. Download Windows x64 release from: https://github.com/YosysHQ/oss-cad-suite-build/releases/latest"
Write-Host "     (or run: powershell -ExecutionPolicy Bypass -File .\fpga\setup_tools.ps1 -Download)"
Write-Host "  2. Extract so that yosys.exe is located at:"
Write-Host "       $LocalBin\yosys.exe"
Write-Host "     (or add oss-cad-suite\bin to PATH)"
Write-Host "  3. Re-run: powershell -ExecutionPolicy Bypass -File .\fpga\synth.ps1"
Write-Host ""
exit 1
