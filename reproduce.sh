#!/usr/bin/env bash
# Cross-platform Linux/WSL reproduction script mirroring reproduce.ps1 (Phase 6A)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

SKIP_TRAIN=0
SKIP_DISTILL=0
SKIP_V3_TRAIN=0
SKIP_E2E=0
SKIP_RISCV=0
SKIP_FPGA=0
SKIP_ASIC=0
SKIP_LOCKSTEP=0
SKIP_GPU=0

for arg in "$@"; do
  case "$arg" in
    --skip-train)    SKIP_TRAIN=1 ;;
    --skip-distill)  SKIP_DISTILL=1 ;;
    --skip-v3-train) SKIP_V3_TRAIN=1 ;;
    --skip-e2e)      SKIP_E2E=1 ;;
    --skip-riscv)    SKIP_RISCV=1 ;;
    --skip-fpga)     SKIP_FPGA=1 ;;
    --skip-asic)     SKIP_ASIC=1 ;;
    --skip-lockstep) SKIP_LOCKSTEP=1 ;;
    --skip-gpu)      SKIP_GPU=1 ;;
    -h|--help)
      echo "Usage: ./reproduce.sh [--skip-train] [--skip-distill] [--skip-v3-train] [--skip-e2e] [--skip-riscv] [--skip-fpga] [--skip-asic] [--skip-lockstep]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

mkdir -p logs results runtime/build
PY="python3"
if [[ -x ".venv/bin/python" ]]; then PY=".venv/bin/python"; fi

echo "=== reproduce.sh started (skip_train=$SKIP_TRAIN skip_distill=$SKIP_DISTILL skip_e2e=$SKIP_E2E skip_riscv=$SKIP_RISCV skip_fpga=$SKIP_FPGA skip_asic=$SKIP_ASIC skip_lockstep=$SKIP_LOCKSTEP) ==="

if [[ "$SKIP_TRAIN" -eq 0 ]]; then
  echo "[reproduce.sh] Running slm/train_ternary.py + slm/export_c.py"
  "$PY" slm/train_ternary.py
  "$PY" slm/export_c.py
else
  echo "[reproduce.sh] Skipping training (--skip-train)"
fi

if [[ "$SKIP_DISTILL" -eq 0 ]]; then
  echo "[reproduce.sh] Running slm/train_distill.py"
  "$PY" slm/train_distill.py --steps 900 --teacher-steps 400 --lr 0.005 --alpha 0.5 --temp 2.0 --seeds 42 43 44
else
  echo "[reproduce.sh] Skipping distillation (--skip-distill)"
fi

# Clone pinned emulator if missing on a fresh Linux runner
if [[ ! -f "emulator/oberon-risc-emu/src/risc.c" ]]; then
  echo "[reproduce.sh] Cloning pdewacht/oberon-risc-emu at pinned commit 26c8ac5737c71811803c87ad51f1f0d6e62e71fe"
  git clone https://github.com/pdewacht/oberon-risc-emu.git emulator/oberon-risc-emu
  git -C emulator/oberon-risc-emu checkout 26c8ac5737c71811803c87ad51f1f0d6e62e71fe
  git -C emulator/oberon-risc-emu apply ../profiling.patch
fi

EMU_SRC="emulator/oberon-risc-emu/src"

echo "[reproduce.sh] Building projection kernels (main_bench + main_ablation)"
gcc -std=c99 -O0 -Iruntime -I"$EMU_SRC" -c runtime/weights_data.c -o runtime/build/weights_data.o
gcc -std=c99 -O0 -Iruntime -I"$EMU_SRC" -c runtime/weights_distilled_data.c -o runtime/build/weights_distilled_data.o
gcc -std=c99 -O2 -I"$EMU_SRC" -c "$EMU_SRC/risc.c" -o runtime/build/risc.o
gcc -std=c99 -O2 -I"$EMU_SRC" -c "$EMU_SRC/risc-fp.c" -o runtime/build/risc-fp.o
gcc -std=c99 -O2 -Wall -Wextra -Iruntime -I"$EMU_SRC" -c runtime/baseline_mac.c -o runtime/build/baseline_mac.o
gcc -std=c99 -O2 -Wall -Wextra -Iruntime -I"$EMU_SRC" -c runtime/ternary_matmul_free.c -o runtime/build/ternary_matmul_free.o
gcc -std=c99 -O2 -Wall -Wextra -Iruntime -I"$EMU_SRC" -c runtime/main_bench.c -o runtime/build/main_bench.o
gcc -O2 runtime/build/main_bench.o runtime/build/baseline_mac.o runtime/build/ternary_matmul_free.o runtime/build/weights_data.o runtime/build/risc.o runtime/build/risc-fp.o -o runtime/build/main_bench

for s in 42 43 44; do
  ./runtime/build/main_bench baseline_mac "$s" 0.3419 "results/baseline_mac_seed${s}.json"
  ./runtime/build/main_bench ternary_matmul_free "$s" 1.6594 "results/ternary_matmul_free_seed${s}.json"
done

"$PY" bench/collect_instruction_mix.py

if [[ "$SKIP_E2E" -eq 0 ]]; then
  gcc -std=c99 -O2 -Wall -Wextra -Iruntime -I"$EMU_SRC" -c runtime/main_e2e.c -o runtime/build/main_e2e.o
  gcc -O2 runtime/build/main_e2e.o runtime/build/weights_data.o runtime/build/weights_distilled_data.o runtime/build/risc.o runtime/build/risc-fp.o -o runtime/build/main_e2e
  ./runtime/build/main_e2e
  "$PY" bench/collect_e2e.py
else
  echo "[reproduce.sh] Skipping E2E (--skip-e2e)"
fi

if [[ "$SKIP_RISCV" -eq 0 ]]; then
  gcc -std=c99 -O2 -Wall -Wextra -Iruntime -I"$EMU_SRC" -c runtime/rv32im_cycle_runner.c -o runtime/build/rv32im_cycle_runner.o
  gcc -O2 runtime/build/rv32im_cycle_runner.o runtime/build/weights_data.o runtime/build/weights_distilled_data.o -o runtime/build/rv32im_cycle_runner
  ./runtime/build/rv32im_cycle_runner
  "$PY" bench/collect_rv32im.py
else
  echo "[reproduce.sh] Skipping RV32IM (--skip-riscv)"
fi

if [[ "$SKIP_FPGA" -eq 0 ]]; then
  if command -v yosys >/dev/null 2>&1; then
    echo "[reproduce.sh] Running Yosys ECP5 synthesis"
    mkdir -p fpga/build
    yosys -p "read_verilog fpga/vendor/RISC5.v fpga/baseline_mac_unit.v fpga/top_baseline.v; synth_ecp5 -top top_baseline -json fpga/build/top_baseline.json; tee -o fpga/build/top_baseline_stat.txt stat -top top_baseline" >/dev/null
    yosys -p "read_verilog fpga/vendor/RISC5.v fpga/ternary_proj_unit.v fpga/top_ternary.v; synth_ecp5 -top top_ternary -json fpga/build/top_ternary.json; tee -o fpga/build/top_ternary_stat.txt stat -top top_ternary" >/dev/null
  else
    echo "[reproduce.sh] Skipping FPGA synthesis (yosys not found)"
  fi
else
  echo "[reproduce.sh] Skipping FPGA (--skip-fpga)"
fi

if [[ "$SKIP_ASIC" -eq 0 ]]; then
  echo "[reproduce.sh] ASIC synthesis stage not yet enabled in Phase 6A (reserved for Phase 6D)."
fi

if [[ "$SKIP_LOCKSTEP" -eq 0 ]]; then
  echo "[reproduce.sh] RTL lockstep stage not yet enabled in Phase 6A (reserved for Phase 6B)."
fi

bash validate.sh
echo "=== reproduce.sh completed successfully ==="
