# Phase 4: Lattice ECP5 synthesis with Yosys (+ optional nextpnr-ecp5 Fmax)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

New-Item -ItemType Directory -Force -Path "$Root\logs", "$Root\results", "$Root\fpga\build" | Out-Null
$LogFile = "$Root\logs\fpga_synth.log"

function Log-Msg($msg) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg"
    Write-Host $line
    Add-Content -Path $LogFile -Value $line
}

# Prepend local OSS CAD Suite bin/lib if present
$LocalBin = "$Root\tools\oss-cad-suite\bin"
$LocalLib = "$Root\tools\oss-cad-suite\lib"
if (Test-Path $LocalBin) {
    $env:PATH = "$LocalBin;$LocalLib;$env:PATH"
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

Log-Msg "=== fpga/synth.ps1 started ==="
if (-not $Yosys) {
    Log-Msg "BLOCKED: yosys not found on PATH or local OSS CAD Suite locations. No results generated."
    Write-Host "Run .\fpga\setup_tools.ps1 for installation instructions."
    exit 2
}

$YosysVer = (& $Yosys -V 2>&1) -join " "
Log-Msg "yosys path: $Yosys | version: $YosysVer"
if ($NextPnr) {
    $prevEAP = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    $NextVer = (& $NextPnr --version 2>&1) -join " "
    $ErrorActionPreference = $prevEAP
    Log-Msg "nextpnr-ecp5 path: $NextPnr | version: $NextVer"
} else {
    Log-Msg "nextpnr-ecp5: NOT FOUND (Fmax will be N/A)"
}

$Targets = @(
    @{
        Name = "top_baseline"
        Files = "fpga/vendor/RISC5.v fpga/baseline_mac_unit.v fpga/top_baseline.v"
        Notes = "RISC5 subset + 32-bit signed MAC (DSP)"
    },
    @{
        Name = "top_ternary"
        Files = "fpga/vendor/RISC5.v fpga/ternary_proj_unit.v fpga/top_ternary.v"
        Notes = "RISC5 subset + 2-bit {-1,0,+1} ADD/SUB/skip (0 DSP)"
    }
)

$Rows = @()
foreach ($t in $Targets) {
    $top = $t.Name
    $jsonOut = "fpga/build/$top.json"
    $statTxt = "fpga/build/${top}_stat.txt"
    $cmd = "read_verilog $($t.Files); synth_ecp5 -top $top -json $jsonOut; tee -o $statTxt stat -top $top"
    Log-Msg "Running Yosys for $top..."

    $prevEAP = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    $out = & $Yosys -p $cmd 2>&1
    $rc = $LASTEXITCODE
    $ErrorActionPreference = $prevEAP

    $out | Add-Content -Path $LogFile
    if ($rc -ne 0) { throw "Yosys failed for $top (exit $rc)" }
    if (-not (Test-Path $statTxt)) { throw "Yosys stat file missing: $statTxt" }

    $statRaw = Get-Content -Raw $statTxt
    function Get-CellCount($pattern) {
        $m = [regex]::Match($statRaw, $pattern)
        if ($m.Success) { return [int]$m.Groups[1].Value }
        return 0
    }

    $lut4   = Get-CellCount "(?m)^\s*(\d+)\s+LUT4\b"
    $ff     = Get-CellCount "(?m)^\s*(\d+)\s+TRELLIS_FF\b"
    $bram   = Get-CellCount "(?m)^\s*(\d+)\s+DP16KD\b"
    $dpr    = Get-CellCount "(?m)^\s*(\d+)\s+TRELLIS_DPR16X4\b"
    $dsp    = Get-CellCount "(?m)^\s*(\d+)\s+MULT18X18D\b"
    $cells  = Get-CellCount "(?m)^\s*(\d+)\s+cells\b"
    $fmax   = "N/A"

    if ($NextPnr) {
        $pnrLog = "fpga/build/${top}_pnr.log"
        Log-Msg "Running nextpnr-ecp5 (25k CABGA381, 25 MHz, lpf-allow-unconstrained) for $top..."
        $prevEAP = $ErrorActionPreference; $ErrorActionPreference = "Continue"
        $pnrOut = & $NextPnr --25k --package CABGA381 --freq 25 --lpf-allow-unconstrained --json $jsonOut --textcfg "fpga/build/$top.config" 2>&1
        $pnrRc = $LASTEXITCODE
        $ErrorActionPreference = $prevEAP

        $pnrText = ($pnrOut | ForEach-Object { "$_" }) -join "`n"
        $pnrText | Set-Content -Path $pnrLog
        if ($pnrRc -eq 0) {
            $fm = [regex]::Matches($pnrText, "Max frequency for clock[^:]*:\s*([0-9.]+)\s*MHz")
            if ($fm.Count -gt 0) {
                $fmax = $fm[$fm.Count - 1].Groups[1].Value
            }
        } else {
            $fmax = "N/A (PnR exit $pnrRc)"
            Log-Msg "WARNING: nextpnr-ecp5 failed for $top (exit $pnrRc); keeping Yosys area counts."
        }
    }

    $Rows += [PSCustomObject]@{
        Core = $top
        LUT4 = $lut4
        FF = $ff
        BRAM_DP16KD = $bram
        DPRAM_16X4 = $dpr
        DSP_MULT18X18D = $dsp
        Total_Cells = $cells
        Fmax_MHz = $fmax
        Notes = $t.Notes
    }
    Log-Msg "$top => LUT4=$lut4 FF=$ff DP16KD=$bram DPR16X4=$dpr DSP=$dsp Cells=$cells Fmax=$fmax"
}

$CsvPath = "$Root\results\area_report.csv"
$Rows | Export-Csv -Path $CsvPath -NoTypeInformation -Encoding UTF8
Log-Msg "Wrote $CsvPath"

# Write results/table2_fpga_area.md
$md = @(
    "# Table 2: FPGA Area & Timing Co-Design (Lattice ECP5, Yosys)",
    "",
    "| Core | LUT4 | FF | BRAM (DP16KD) | DSP (MULT18X18D) | Total Cells | Fmax_MHz | Notes |",
    "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"
)
foreach ($r in $Rows) {
    $md += "| ``$($r.Core)`` | $($r.LUT4) | $($r.FF) | $($r.BRAM_DP16KD) | $($r.DSP_MULT18X18D) | $($r.Total_Cells) | $($r.Fmax_MHz) | $($r.Notes) |"
}
$md += ""
$md += "Yosys: ``$YosysVer``"
if ($NextPnr) {
    $md += "nextpnr-ecp5: ``$NextVer`` (device: ECP5-25K ``CABGA381``, target: 25 MHz, ``--lpf-allow-unconstrained``)"
}
$MdPath = "$Root\results\table2_fpga_area.md"
$md -join "`n" | Set-Content -Path $MdPath -Encoding UTF8
Log-Msg "Wrote $MdPath"
Log-Msg "=== fpga/synth.ps1 completed successfully ==="
