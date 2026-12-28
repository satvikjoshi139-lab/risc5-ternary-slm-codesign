#!/usr/bin/env python3
"""
Phase 7: Triton GPU low-bit / ternary microbenchmark suite.
Runs on NVIDIA CUDA GPUs (e.g., free Colab T4). Exits cleanly with BLOCKED status
on CPU-only hosts without fabricating any measurements.
"""

import json
import sys
import time
from pathlib import Path

import torch

if not torch.cuda.is_available():
    print("BLOCKED: No CUDA GPU detected (torch.cuda.is_available() == False).")
    print("Run this script on a CUDA GPU or open gpu/bench_colab.ipynb on Google Colab (free T4).")
    sys.exit(0)

import triton
import triton.language as tl


@triton.jit
def ternary_packed_matvec_kernel(
    x_ptr, w_packed_ptr, y_ptr,
    M, K_packed,
    BLOCK_K: tl.constexpr,
):
    """Unpacks 2-bit {-1, 0, +1} weights (00->0, 01->+1, 10->-1) in registers
    and accumulates into a 1D vector block, then reduces once with tl.sum
    to produce a true scalar compatible with scalar tl.store(y_ptr + row, total)."""
    row = tl.program_id(0)
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    row_off = row * K_packed

    for k0 in range(0, K_packed, BLOCK_K):
        kb = k0 + tl.arange(0, BLOCK_K)
        mask_b = kb < K_packed
        packed = tl.load(w_packed_ptr + row_off + kb, mask=mask_b, other=0).to(tl.int32)

        for slot in tl.static_range(0, 4):
            code = (packed >> (slot * 2)) & 3
            kx = kb * 4 + slot
            mask_x = kx < (K_packed * 4)
            xv = tl.load(x_ptr + kx, mask=mask_x, other=0.0).to(tl.float32)
            pos = tl.where(code == 1, xv, 0.0)
            neg = tl.where(code == 2, xv, 0.0)
            acc += (pos - neg)

    total = tl.sum(acc, axis=0)
    tl.store(y_ptr + row, total)


def bench_fn(fn, warmup: int = 20, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def main() -> None:
    dev = torch.cuda.get_device_name(0)
    M, K = 1024, 256  # v3 SLM d_ff x d_model shape
    K_packed = K // 4
    ops = 2 * M * K

    x_fp16 = torch.randn(K, device="cuda", dtype=torch.float16)
    w_fp16 = torch.randn(M, K, device="cuda", dtype=torch.float16)
    w_int8 = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
    w_packed = torch.randint(0, 256, (M, K_packed), device="cuda", dtype=torch.uint8)
    y_out = torch.empty(M, device="cuda", dtype=torch.float32)

    res = {
        "source": "measured_gpu_colab_t4",
        "device": dev,
        "shape": [M, K],
        "ops": ops,
        "fp16_mv": None,
        "int8_deq_mv": None,
        "ternary_2b_mv": None,
        "ternary_ptx_counts": "N/A",
        "triton_error": None,
    }

    try:
        t_fp16 = bench_fn(lambda: torch.mv(w_fp16, x_fp16))
        bytes_fp16 = M * K * 2 + K * 2 + M * 2
        res["fp16_mv"] = {
            "ms": round(t_fp16 * 1e3, 4),
            "gops": round(ops / t_fp16 / 1e9, 2),
            "bytes": bytes_fp16,
            "ai_ops_per_byte": round(ops / bytes_fp16, 4),
            "bw_gbs": round(bytes_fp16 / t_fp16 / 1e9, 2),
        }

        t_int8 = bench_fn(lambda: torch.mv(w_int8.to(torch.float16), x_fp16))
        bytes_int8 = M * K + K * 2 + M * 2
        res["int8_deq_mv"] = {
            "ms": round(t_int8 * 1e3, 4),
            "gops": round(ops / t_int8 / 1e9, 2),
            "bytes": bytes_int8,
            "ai_ops_per_byte": round(ops / bytes_int8, 4),
            "bw_gbs": round(bytes_int8 / t_int8 / 1e9, 2),
        }

        t_tern = bench_fn(lambda: ternary_packed_matvec_kernel[(M,)](x_fp16, w_packed, y_out, M, K_packed, BLOCK_K=32))
        bytes_tern = M * K_packed + K * 2 + M * 4
        res["ternary_2b_mv"] = {
            "ms": round(t_tern * 1e3, 4),
            "gops": round(ops / t_tern / 1e9, 2),
            "bytes": bytes_tern,
            "ai_ops_per_byte": round(ops / bytes_tern, 4),
            "bw_gbs": round(bytes_tern / t_tern / 1e9, 2),
        }

        try:
            compiled = ternary_packed_matvec_kernel.cache[0]
            key = next(iter(compiled))
            ptx_txt = compiled[key].asm.get("ptx", "")
            res["ternary_ptx_counts"] = {
                "add": ptx_txt.count("add."),
                "sub": ptx_txt.count("sub."),
                "mul": ptx_txt.count("mul."),
                "fma": ptx_txt.count("fma."),
                "selp": ptx_txt.count("selp."),
                "ld": ptx_txt.count("ld."),
            }
        except Exception as exc:
            res["ternary_ptx_counts"] = f"unavailable: {exc}"
    except Exception as exc:
        res["triton_error"] = f"{type(exc).__name__}: {exc}"

    out_path = Path("results/triton_results_t4.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
