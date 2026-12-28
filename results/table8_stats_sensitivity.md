# Table 8: Sensitivity Sweeps — Sparsity Threshold & Prompt Length (v3 Seed 42)

## Sparsity Threshold Sweep (`thresh_factor` → Realized Sparsity, Quality, RISC5 Cycles)

| `thresh_factor` | Sparsity (%) | Val Loss | PPL | Zero-Skip Proj cyc/tok | Speedup vs Baseline |
| :---: | ---: | ---: | ---: | ---: | ---: |
| 0.45 | 28.61% | 4.5013 | 90.13 | 52,577,766 | 1.2564× |
| 0.65 | 40.29% | 4.4151 | 82.69 | 49,075,299 | 1.3461× |
| 0.85 | 51.00% | 4.3775 | 79.64 | 45,319,915 | 1.4576× |
| 1.10 | 62.69% | 4.4183 | 82.96 | 40,248,061 | 1.6413× |

## Prompt-Length Sweep (Validation Quality & KV-Cache Attention Cost)

| Prompt Length (tok) | Val Loss | PPL | Est. KV Attention Cycles/tok |
| :---: | ---: | ---: | ---: |
| 16 | 4.3496 | 77.45 | 294,912 |
| 64 | 4.4400 | 84.78 | 1,179,648 |
| 128 | 4.3967 | 81.18 | 2,359,296 |
