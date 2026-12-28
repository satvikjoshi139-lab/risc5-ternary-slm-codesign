# Phase 6D: Synthesize RISC5 and RV32IM ternary SoCs on Lattice ECP5 (Yosys)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path))
Set-Location $Root
New-Item -ItemType Directory -Force -Path "$Root\fpga\build", "$Root\logs\v3", "$Root\results" | Out-Null
$LocalBin = "$Root\tools\oss-cad-suite\bin"
$LocalLib = "$Root\tools\oss-cad-suite\lib"
if (Test-Path $LocalBin) { $env:PATH = "$LocalBin;$LocalLib;$env:PATH" }

$Yosys = (Get-Command yosys -ErrorAction SilentlyContinue).Source
if (-not $Yosys) { throw "yosys not found" }

$LogFile = "$Root\logs\v3\phase6d_soc_synth.log"
"=== Phase 6D SoC Synthesis ===" | Set-Content -Path $LogFile

$Targets = @(
    @{ Name = "risc5_ternary_soc"; Files = "fpga/vendor/RISC5.v fpga/soc/ternary_simd_coproc.v fpga/soc/kv_cache_bram.v fpga/soc/dma_weight_loader.v fpga/soc/risc5_ternary_soc.v" },
    @{ Name = "rv32im_ternary_soc"; Files = "fpga/soc/ternary_simd_coproc.v fpga/soc/kv_cache_bram.v fpga/soc/dma_weight_loader.v fpga/soc/rv32im_ternary_soc.v" }
)

$Rows = @()
foreach ($t in $Targets) {
    $top = $t.Name
    $statTxt = "fpga/build/${top}_stat.txt"
    $jsonOut = "fpga/build/${top}.json"
    $cmd = "read_verilog $($t.Files); synth_ecp5 -top $top -json $jsonOut; tee -o $statTxt stat -top $top"
    $prevEAP = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $Yosys -p $cmd 2>&1 | Add-Content -Path $LogFile
    $rc = $LASTEXITCODE
    $ErrorActionPreference = $prevEAP
    if ($rc -ne 0) { throw "Yosys failed on $top" }

    $raw = Get-Content -Raw $statTxt
    function GetC($pat) { $m = [regex]::Match($raw, $pat); if ($m.Success) { [int]$m.Groups[1].Value } else { 0 } }
    $row = [PSCustomObject]@{
        SoC = $top
        LUT4 = (GetC "(?m)^\s*(\d+)\s+LUT4\b")
        FF = (GetC "(?m)^\s*(\d+)\s+TRELLIS_FF\b")
        BRAM_DP16KD = (GetC "(?m)^\s*(\d+)\s+DP16KD\b")
        DSP_MULT18X18D = (GetC "(?m)^\s*(\d+)\s+MULT18X18D\b")
        Total_Cells = (GetC "(?m)^\s*(\d+)\s+cells\b")
    }
    $Rows += $row
    Write-Host "[SOC] $top => LUT4=$($row.LUT4) FF=$($row.FF) DP16KD=$($row.BRAM_DP16KD) DSP=$($row.DSP_MULT18X18D) Cells=$($row.Total_Cells)"
    Add-Content -Path $LogFile -Value "[SOC] $top => LUT4=$($row.LUT4) FF=$($row.FF) DP16KD=$($row.BRAM_DP16KD) DSP=$($row.DSP_MULT18X18D) Cells=$($row.Total_Cells)"
}
$Rows | Export-Csv -Path "$Root\results\soc_area_report.csv" -NoTypeInformation -Encoding UTF8
