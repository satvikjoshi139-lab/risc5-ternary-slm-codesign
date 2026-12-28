# Table 14: Edge-to-GPU Low-Bit Roofline Comparison (v3 5.84M-Param Decode, `bs=1`)

> **Honesty Note:** No local NVIDIA/AMD GPU exists on this host (`torch 2.13.0+cpu`, `nvidia-smi`/`rocminfo` missing).
> Rows marked `*` are **analytical public-spec memory-bandwidth ceilings (`NOT measured GPU`)**.
> Run `gpu/bench_colab.ipynb` on a free Colab T4 for live Triton/CUDA measurements and PTX instruction counts.

| Platform | Source | Bytes/tok | AI (`ops/B`) | Cycles/tok | Eff. GOPS | Peak BW (GB/s) | TDP Est. (W) | Regime |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| RISC5 Scalar (int8 MAC) | measured_local (oberon-risc-emu) | 6,066,176 | 1.79 | 75,107,584 | 0.0078 | 0.216 | 0.25 | Compute-bound |
| RISC5 Scalar (ternary 2b zskip) | measured_local (oberon-risc-emu) | 2,527,232 | 4.30 | 57,260,439 | 0.0120 | 0.253 | 0.22 | Compute-bound |
| RISC5 SoC TMAC.x8 (ECP5, 0 DSP) | measured_local (Yosys + SoC sim) | 2,527,232 | 4.30 | 12,287,836 | 0.0503 | 0.227 | 0.35 | Memory/LM-head bound |
| RV32IM SoC TMAC.x8 (ECP5, 0 DSP) | measured_local (Yosys + SoC sim) | 2,527,232 | 4.30 | 11,698,710 | 0.0528 | 0.227 | 0.38 | Memory/LM-head bound |
| NVIDIA T4 (FP16 Tensor peak)* | analytical_peak_estimate (not measured) | 12,132,352 | 0.90 | 60,283 | 286.9400 | 320.000 | 70.00 | BW-bound (bs=1 decode) |
| NVIDIA T4 (2b ternary BW ceiling)* | analytical_peak_estimate (not measured) | 2,527,232 | 4.30 | 12,557 | 1,377.5000 | 320.000 | 70.00 | BW-bound (bs=1 decode) |
| NVIDIA A100-80GB (2b ternary BW ceiling)* | analytical_peak_estimate (not measured) | 2,527,232 | 4.30 | 1,748 | 8,777.2800 | 2,039.000 | 400.00 | BW-bound (bs=1 decode) |
| AMD MI250 (2b ternary BW ceiling)* | analytical_peak_estimate (not measured) | 2,527,232 | 4.30 | 1,311 | 14,105.6400 | 3,276.800 | 560.00 | BW-bound (bs=1 decode) |

## Cross-Paradigm Takeaway
- At **high batch / prefill**, GPUs (Tensor/Matrix Cores) dominate by orders of magnitude due to high HBM bandwidth and thousands of FP/INT lanes.
- At **single-token decode (`bs=1`)**, even T4/A100/MI250 are **severely memory-bandwidth bound** (`AI = 0.90–4.30 ops/B`), meaning 2-bit ternary packing gives up to **`4.8×`–`8×` theoretical BW reduction** vs. FP16 weights on GPUs too.
- At **sub-watt, zero-DSP edge deployments**, RISC5/RV32IM SoCs (`0.22–0.38 W`, `0 DSP`) trade raw throughput for orders-of-magnitude lower board power and silicon footprint.
