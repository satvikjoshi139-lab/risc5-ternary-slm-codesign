# Table 4: Model Quality — v1 Baseline/Ternary vs. v2 Knowledge-Distilled Ternary

Same architecture (`4L, d=128, H=4, d_ff=512, vocab=340, 883,968 params`) and held-out validation slice
(`slm/artifacts/val_tokens.npy`). Corpus: `synthetic_tinystories(n=2000)` (`fallback_used: true`).

| Model | Training Recipe | Seeds | Val Loss | Perplexity (PPL) |
| :--- | :--- | :--- | ---: | ---: |
| `baseline` (v1 teacher) | 600 steps, CE, AdamW | 42 | 0.3419 | 1.41 |
| `ternary` (v1 scratch) | 600 steps, CE, STE | 42 | 1.6594 | 5.26 |
| `baseline` (v2 3-seed) | Cosine LR, CE | 42, 43, 44 | 0.3370 ± 0.0037 | 1.4007 ± 0.0052 |
| **`ternary_distilled` (v2)** | **900 steps, KD (α=0.5, T=2.0) + warm-start + cosine LR** | **42, 43, 44** | **0.6281 ± 0.0560** | **1.8759 ± 0.1036** |

PPL reduction vs v1 ternary (`5.26`): **+3.38 PPL** (`1.88` mean across 3 training seeds).
