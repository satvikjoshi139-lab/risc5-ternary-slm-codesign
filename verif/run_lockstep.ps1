# Phase 6B: Run emulator <-> RTL lockstep equivalence verification via Icarus Verilog
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

New-Item -ItemType Directory -Force -Path "$Root\verif\build", "$Root\results", "$Root\logs\v3" | Out-Null
$LogFile = "$Root\logs\v3\lockstep.log"
$LocalBin = "$Root\tools\oss-cad-suite\bin"
$LocalLib = "$Root\tools\oss-cad-suite\lib"
if (Test-Path $LocalBin) { $env:PATH = "$LocalBin;$LocalLib;$env:PATH" }

function Log-Msg($msg) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg"
    Write-Host $line
    Add-Content -Path $LogFile -Value $line
}

$Iverilog = (Get-Command iverilog -ErrorAction SilentlyContinue).Source
$Vvp = (Get-Command vvp -ErrorAction SilentlyContinue).Source
if (-not $Iverilog -or -not $Vvp) {
    Log-Msg "BLOCKED: iverilog/vvp not found. Install OSS CAD Suite or apt-get install -y iverilog verilator."
    exit 2
}

$prevEAP = $ErrorActionPreference; $ErrorActionPreference = "Continue"
$IverVer = (& $Iverilog -V 2>&1 | Select-Object -First 1) -join " "
$ErrorActionPreference = $prevEAP
Log-Msg "=== verif/run_lockstep.ps1 started ==="
Log-Msg "iverilog: $Iverilog | $IverVer"

# 1. Build & run golden emulator trace generator
$EmuSrc = "$Root\emulator\oberon-risc-emu\src"
$TraceExe = "$Root\verif\build\emu_trace_gen.exe"
Log-Msg "Compiling emu_trace_gen.c against patched oberon-risc-emu/src/risc.c"
& gcc -std=c99 -O2 -I"$EmuSrc" "$Root\verif\emu_trace_gen.c" "$EmuSrc\risc.c" "$EmuSrc\risc-fp.c" -o $TraceExe
if ($LASTEXITCODE -ne 0) { throw "Failed compiling emu_trace_gen.c" }

$traceOut = & $TraceExe 2>&1
$traceOut | Tee-Object -FilePath $LogFile -Append
if ($LASTEXITCODE -ne 0) { throw "emu_trace_gen.exe failed" }

# 2. Compile & run Icarus Verilog lockstep testbench against real fpga/vendor/RISC5.v
$SimOut = "$Root\verif\build\lockstep.vvp"
$CompileCmd = "$Iverilog -g2012 -o $SimOut fpga/vendor/RISC5.v verif/lockstep_tb.v"
Log-Msg "Running: $CompileCmd"
& $Iverilog -g2012 -o $SimOut "$Root\fpga\vendor\RISC5.v" "$Root\verif\lockstep_tb.v" 2>&1 | Tee-Object -FilePath $LogFile -Append
if ($LASTEXITCODE -ne 0) { throw "iverilog compilation failed" }

$RunCmd = "$Vvp $SimOut"
Log-Msg "Running: $RunCmd"
$simText = (& $Vvp $SimOut 2>&1)
$simRc = $LASTEXITCODE
$simText | Tee-Object -FilePath $LogFile -Append

# Parse workload lines into results/lockstep_report.json
$workloads = @()
foreach ($line in $simText) {
    $m = [regex]::Match("$line", "WORKLOAD\s+(\S+)\s+steps_compared=(\d+)\s+mismatches=(\d+)\s+final_pc=(0x[0-9a-fA-F]+)\s+final_cycles=(\d+)")
    if ($m.Success) {
        $workloads += [ordered]@{
            name = $m.Groups[1].Value
            steps_compared = [int]$m.Groups[2].Value
            mismatches = [int]$m.Groups[3].Value
            final_pc = $m.Groups[4].Value
            final_cycles = [int]$m.Groups[5].Value
        }
    }
}

$report = [ordered]@{
    schema_version = "1.0"
    phase = "6B"
    status = if ($simRc -eq 0 -and $workloads.Count -gt 0) { "PASS" } else { "FAIL" }
    tools = [ordered]@{
        iverilog_path = $Iverilog
        iverilog_version = $IverVer
        vvp_path = $Vvp
    }
    commands = [ordered]@{
        trace_gen = "gcc -std=c99 -O2 -I$EmuSrc verif/emu_trace_gen.c $EmuSrc/risc.c $EmuSrc/risc-fp.c -o verif/build/emu_trace_gen.exe"
        iverilog_compile = $CompileCmd
        vvp_run = $RunCmd
    }
    workloads = $workloads
}
$report | ConvertTo-Json -Depth 5 | Set-Content -Path "$Root\results\lockstep_report.json" -Encoding UTF8
Log-Msg "Wrote results/lockstep_report.json"

if ($simRc -ne 0) { throw "Lockstep simulation failed (exit $simRc)" }
Log-Msg "=== verif/run_lockstep.ps1 completed successfully ==="
