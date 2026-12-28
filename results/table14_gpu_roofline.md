# Table 14: Edge-to-GPU Low-Bit Roofline Comparison (Measured Colab T4 vs. Local RISC5/ECP5)

**Colab T4 JSON SHA-256:** `cda7f843cceb2f4d17c28bbfca8e9613f1544eb654f2072db3b5ce9cd37744e1` (`Tesla T4`, Driver `580.82.07`, CUDA `13.0`, `2026-12-28`).
Rows distinguish **MEASURED LOCALLY (RISC5/RV32IM/ECP5)**, **MEASURED (Colab Tesla T4)**, and **ANALYTICAL** ceilings (`*` A100/MI250, NOT measured).
Note: T4 measurements are **single-token `bs=1` MatVec microbenchmarks (`1024×256`)**, NOT batched GEMM Tensor-Core throughput.

| Platform | Source | Workload | Bytes | AI (`ops/B`) | Latency (ms) | Eff. GOPS | BW (GB/s) | % Peak BW | Regime |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| RISC5 Scalar (int8 MAC) | measured_local (oberon-risc-emu) | v3 5.84M E2E decode | 6,066,176 | 1.79 | 1390.8800 | 0.0078 | 0.216 | N/A | Compute-bound |
| RISC5 Scalar (ternary 2b zskip) | measured_local (oberon-risc-emu) | v3 5.84M E2E decode | 2,527,232 | 4.30 | 906.4500 | 0.0120 | 0.253 | N/A | Compute-bound |
| RISC5 SoC TMAC.x8 (ECP5, 0 DSP) | measured_local (Yosys + SoC sim) | v3 5.84M E2E decode | 2,527,232 | 4.30 | 216.3400 | 0.0503 | 0.227 | N/A | Memory/LM-head bound |
| RV32IM SoC TMAC.x8 (ECP5, 0 DSP) | measured_local (Yosys + SoC sim) | v3 5.84M E2E decode | 2,527,232 | 4.30 | 205.9600 | 0.0528 | 0.227 | N/A | Memory/LM-head bound |
| Tesla T4 — PyTorch FP16 mv | MEASURED (Colab Tesla T4) | 1024x256 bs=1 MatVec | 526,848 | 1.00 | 0.0174 | 30.1000 | 30.250 | 9.45% | Latency/launch-bound |
| Tesla T4 — INT8 deq mv | MEASURED (Colab Tesla T4) | 1024x256 bs=1 MatVec | 264,704 | 1.98 | 0.0286 | 18.3300 | 9.250 | 2.89% | Latency/dequant-bound |
| Tesla T4 — Triton 2b ternary mv | MEASURED (Colab Tesla T4) | 1024x256 bs=1 MatVec | 70,144 | 7.47 | 0.0265 | 19.8200 | 2.650 | 0.83% | Compute/unpack-bound (small M) |
| Tesla T4 — CUDA warp-shuffle 2b | MEASURED (Colab Tesla T4) | 1024x256 bs=1 MatVec | 70,144 | 7.47 | 0.0068 | 77.1000 | 10.320 | 3.23% | Latency/launch-bound (2.56x vs FP16) |
| NVIDIA A100-80GB (2b BW ceiling)* | ANALYTICAL (not measured) | v3 5.84M BW ceiling | 2,527,232 | 4.30 | 0.0012 | 8,777.2800 | 2,039.000 | 100% (ceiling) | BW ceiling |
| AMD MI250 (2b BW ceiling)* | ANALYTICAL (not measured) | v3 5.84M BW ceiling | 2,527,232 | 4.30 | 0.0008 | 14,105.6400 | 3,276.800 | 100% (ceiling) | BW ceiling |

## CUDA PTX Instruction Mix (`nvcc -O3 -arch=sm_75 -ptx gpu/bench_cuda.cu`)
- **`add`**: `14` | **`sub`**: `4` | **`selp`** (branchless predication): **`8`** | **`ld`**: `10` | **`mul`** (pointer/index math only): `3` | **`fma`**: **`0`**
- **Key insight:** Zero `fma` instructions exist in the compiled ternary kernel. The **`0.0068 ms`** CUDA warp-shuffle kernel is **`2.56×` faster than PyTorch FP16 `torch.mv` (`0.0174 ms`)** and **`3.90×` faster than Triton 2-bit (`0.0265 ms`)**, while shrinking weight+activation traffic by **`7.51×` (`526,848 → 70,144 B`)** and raising arithmetic intensity from **`0.995 → 7.475 ops/B`**.
- *Triton note:* Triton completed cleanly (`triton_error: null`); PTX extraction via `.cache` returned unavailable due to newer Triton API (`JITFunction` has no attribute `cache`).

## Cross-Paradigm Positioning
- **High-throughput / interactive decode:** Measured Tesla T4 CUDA warp-shuffle (`77.1 GOPS`, `0.0068 ms` per `1024×256` projection) dominates absolute throughput by >1,000× over soft-core FPGAs.
- **Sub-watt / zero-DSP edge deployment:** RISC5/RV32IM SoC `TMAC.x8` (`0.35–0.38 W`, `0 DSP`, `2 DP16KD`) trades raw throughput for orders-of-magnitude lower power and minimal silicon footprint.
