# Table 7: Scaled 5.84M-Param Real TinyStories Quality (5 Training Seeds)

Dataset: `roneneldan/TinyStories/TinyStories-valid.txt` (`n=6000` stories, `fallback_used: false`, SHA-256 `94e431816c4cce81...`).
Architecture: `6L, d=256, H=8, d_ff=1024, vocab=2048, 5,839,360 params`.
Bytes: baseline `5,839,360 B` vs ternary `2,300,416 B` (`2.538×` total, `4.000×` projections).

| Seed | Budget (base/distill steps) | Baseline Val Loss (PPL) | Ternary Val Loss (PPL) | Sparsity (%) | Zero-Skip Proj cyc/tok | Speedup |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 42 | full (250/250) | 4.3986 (81.34) | 4.4675 (87.14) | 43.07% | 48,160,724 | 1.3717× |
| 43 | full (250/250) | 4.2056 (67.06) | 4.3086 (74.33) | 43.00% | 48,184,203 | 1.3710× |
| 44 | full (250/250) | 4.3297 (75.92) | 4.4168 (82.83) | 43.03% | 48,185,800 | 1.3709× |
| 45 | reduced (150/150) | 4.9034 (134.74) | 4.9584 (142.36) | 42.54% | 48,350,939 | 1.3663× |
| 46 | reduced (150/150) | 4.5652 (96.08) | 4.6225 (101.74) | 42.59% | 48,347,970 | 1.3664× |

## 5-Seed Summary (Mean ± Std, 95% Bootstrap CI)
- **Baseline PPL:** `91.03 ± 26.61` (95% CI: `[73.46, 113.47]`)
- **Ternary Distilled PPL:** `97.68 ± 26.88` (95% CI: `[80.30, 120.63]`)
- **Ternary Sparsity:** `42.85% ± 0.26%` (95% CI: `[42.65%, 43.04%]`)
- **Zero-Skip Proj Cycles/tok:** `48,245,927 ± 95,033` (95% CI: `[48,175,131, 48,316,998]`)
