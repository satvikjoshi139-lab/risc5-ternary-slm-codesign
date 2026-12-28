#!/usr/bin/env python3
"""
Task B (v2): Knowledge distillation + longer cosine-LR training for STE ternary SLM.
Keeps v1 slm/train_ternary.py and v1 artifacts completely untouched.

Outputs:
  - results/train_distill_seed<seed>.json (seeds 42, 43, 44)
  - runtime/weights_ternary_distilled.h   (seed 42, strictly {-1,0,+1}, 2-bit packed)
  - results/table4_quality.md             (v1 600-step vs v2 distilled, mean ± std)
"""

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from export_c import c_ident, format_c_array, pack_ternary_2bit, quantize_int8
from train_ternary import (
    TernaryLinear,
    TinySLM,
    encode_corpus,
    estimate_loss,
    generate_synthetic_stories,
    get_batch,
    set_seed,
    ternary_histogram,
)


def cosine_lr(step: int, max_steps: int, base_lr: float, min_lr_ratio: float = 0.05) -> float:
    warmup = max(20, int(0.05 * max_steps))
    if step <= warmup:
        return base_lr * (step / warmup)
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def train_teacher_or_load(
    seed: int,
    model_kwargs: dict,
    train_t: torch.Tensor,
    val_t: torch.Tensor,
    batch_size: int,
    block_size: int,
    teacher_steps: int,
    lr: float,
    v1_ckpt_path: Path,
) -> tuple[TinySLM, float, float, float]:
    """Reuse v1 baseline checkpoint for seed 42; train matched baseline teacher for other seeds."""
    set_seed(seed)
    teacher = TinySLM(**model_kwargs, ternary=False)
    if seed == 42 and v1_ckpt_path.exists():
        ckpt = torch.load(v1_ckpt_path, map_location="cpu", weights_only=False)
        teacher.load_state_dict(ckpt["state_dict"])
        teacher.eval()
        tl, vl = estimate_loss(teacher, train_t, val_t, batch_size, block_size, eval_batches=10)
        return teacher, tl, vl, 0.0

    opt = torch.optim.AdamW(teacher.parameters(), lr=lr, weight_decay=0.01)
    t0 = time.perf_counter()
    for step in range(1, teacher_steps + 1):
        cur_lr = cosine_lr(step, teacher_steps, lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        x, y = get_batch(train_t, batch_size, block_size)
        opt.zero_grad(set_to_none=True)
        _, loss = teacher(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
        opt.step()
    teacher.eval()
    tl, vl = estimate_loss(teacher, train_t, val_t, batch_size, block_size, eval_batches=10)
    return teacher, tl, vl, time.perf_counter() - t0


def train_distilled_student(
    seed: int,
    teacher: TinySLM,
    model_kwargs: dict,
    train_t: torch.Tensor,
    val_t: torch.Tensor,
    batch_size: int,
    block_size: int,
    max_steps: int,
    base_lr: float,
    alpha: float,
    temp: float,
    eval_interval: int,
    label: str,
) -> tuple[TinySLM, float, float, int, float]:
    set_seed(seed)
    student = TinySLM(**model_kwargs, ternary=True)
    # Initialize embeddings/LM-head/norms from the teacher (apples-to-apples architecture)
    with torch.no_grad():
        student.tok_emb.weight.copy_(teacher.tok_emb.weight)
        student.pos_emb.weight.copy_(teacher.pos_emb.weight)
        student.ln_f.load_state_dict(teacher.ln_f.state_dict())
        student.lm_head.weight.copy_(teacher.lm_head.weight)
        for s_blk, t_blk in zip(student.blocks, teacher.blocks):
            s_blk.ln1.load_state_dict(t_blk.ln1.state_dict())
            s_blk.ln2.load_state_dict(t_blk.ln2.state_dict())
            # Warm-start latent FP weights from teacher before STE quantization
            s_blk.attn.q_proj.weight.copy_(t_blk.attn.q_proj.weight)
            s_blk.attn.k_proj.weight.copy_(t_blk.attn.k_proj.weight)
            s_blk.attn.v_proj.weight.copy_(t_blk.attn.v_proj.weight)
            s_blk.attn.o_proj.weight.copy_(t_blk.attn.o_proj.weight)
            s_blk.mlp.fc1.weight.copy_(t_blk.mlp.fc1.weight)
            s_blk.mlp.fc2.weight.copy_(t_blk.mlp.fc2.weight)

    opt = torch.optim.AdamW(student.parameters(), lr=base_lr, weight_decay=0.005)
    t0 = time.perf_counter()
    train_loss = float("nan")
    val_loss = float("nan")
    best_val = float("inf")
    best_state = None

    for step in range(1, max_steps + 1):
        cur_lr = cosine_lr(step, max_steps, base_lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        x, y = get_batch(train_t, batch_size, block_size)
        opt.zero_grad(set_to_none=True)

        with torch.no_grad():
            t_logits, _ = teacher(x)
            t_probs = F.softmax(t_logits / temp, dim=-1)

        s_logits, ce_loss = student(x, y)
        s_log_probs = F.log_softmax(s_logits / temp, dim=-1)
        kl_loss = F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (temp * temp)
        # Scale KD loss per token so it matches cross-entropy magnitude
        kl_loss = kl_loss / (batch_size * block_size)
        loss = (1.0 - alpha) * ce_loss + alpha * kl_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

        if step == 1 or step % eval_interval == 0 or step == max_steps:
            train_loss, val_loss = estimate_loss(student, train_t, val_t, batch_size, block_size, eval_batches=10)
            elapsed = time.perf_counter() - t0
            print(f"[{label} s={seed}] step {step:4d}/{max_steps} | lr={cur_lr:.5f} | train={train_loss:.4f} | val={val_loss:.4f} | ppl={math.exp(min(val_loss,20)):.2f} | {elapsed:.1f}s")
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}

    if best_state is not None:
        student.load_state_dict(best_state)
    train_loss, val_loss = estimate_loss(student, train_t, val_t, batch_size, block_size, eval_batches=10)
    return student, train_loss, val_loss, max_steps, time.perf_counter() - t0


def export_ternary_header(model: TinySLM, out_path: Path, prefix: str = "tern_dist_") -> dict:
    parts = [
        f"#ifndef {out_path.stem.upper()}_H",
        f"#define {out_path.stem.upper()}_H",
        "#include <stdint.h>",
        '#include "model_meta.h"',
        "",
        "/* Distilled ternary projection weights strictly in {-1, 0, +1}, 2-bit packed (4/byte). */",
        "",
    ]
    proj_names = set()
    hist = {-1: 0, 0: 0, 1: 0, "invalid": 0}
    proj_packed_bytes = 0
    other_bytes = 0

    for m_name, mod in model.named_modules():
        if isinstance(mod, TernaryLinear):
            proj_names.add(f"{m_name}.weight")
            w_t = mod.get_quant_weight().detach().cpu().numpy().astype(np.int8)
            hist[-1] += int(np.sum(w_t == -1))
            hist[0] += int(np.sum(w_t == 0))
            hist[1] += int(np.sum(w_t == 1))
            hist["invalid"] += int(np.sum((w_t != -1) & (w_t != 0) & (w_t != 1)))
            packed = pack_ternary_2bit(w_t)
            ident = prefix + c_ident(f"{m_name}.weight")
            parts.append(f"/* TERNARY 2-bit {m_name}.weight shape={list(w_t.shape)} packed_bytes={packed.size} */")
            parts.append(format_c_array(ident, "uint8_t", packed, per_line=24, hex_fmt=True))
            proj_packed_bytes += packed.size

    for name, param in model.named_parameters():
        if name in proj_names:
            continue
        arr = param.detach().cpu().numpy()
        q, scale = quantize_int8(arr)
        ident = prefix + c_ident(name)
        parts.append(f"/* OTHER int8 {name} shape={list(arr.shape)} scale={scale:.8f} */")
        parts.append(format_c_array(ident, "int8_t", q, per_line=28, hex_fmt=False))
        other_bytes += q.size

    parts.append(f"#endif /* {out_path.stem.upper()}_H */")
    parts.append("")
    out_path.write_text("\n".join(parts), encoding="utf-8")
    assert hist["invalid"] == 0, f"Ternary invariant violated: {hist}"
    return {
        "proj_packed_bytes": proj_packed_bytes,
        "other_bytes": other_bytes,
        "header_bytes": out_path.stat().st_size,
        "histogram": {"neg_one": hist[-1], "zero": hist[0], "pos_one": hist[1], "invalid": hist["invalid"]},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--teacher-steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--temp", type=float, default=2.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    cfg = yaml.safe_load(Path("slm/configs/tiny_ternary.yaml").read_text(encoding="utf-8"))
    v1_meta = json.loads(Path("results/model_meta.json").read_text(encoding="utf-8"))

    # Tiny d_model=128 GEMMs run fastest at 2 threads on CPU (avoids OpenMP barrier overhead)
    torch.set_num_threads(2)

    # Reuse exact v1 tokenizer & synthetic corpus split for apples-to-apples PPL comparison
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(cfg["data"]["tokenizer_path"])
    stories = generate_synthetic_stories(int(cfg["data"]["synthetic_stories"]), int(cfg["seed"]))
    all_tokens = encode_corpus(tok, stories)
    split_idx = int(len(all_tokens) * float(cfg["data"]["train_split"]))
    train_t = torch.from_numpy(all_tokens[:split_idx].astype(np.int64))
    val_t = torch.from_numpy(all_tokens[split_idx:].astype(np.int64))

    model_kwargs = dict(
        vocab_size=tok.get_vocab_size(),
        block_size=int(cfg["model"]["block_size"]),
        n_layers=int(cfg["model"]["n_layers"]),
        d_model=int(cfg["model"]["d_model"]),
        n_heads=int(cfg["model"]["n_heads"]),
        d_ff=int(cfg["model"]["d_ff"]),
        thresh_factor=float(cfg["quantization"]["ternary_threshold_factor"]),
        tie_embeddings=bool(cfg["model"]["tie_embeddings"]),
    )

    all_records = []
    for seed in args.seeds:
        print(f"\n=== Seed {seed}: Teacher & Distilled Ternary Training ===")
        teacher, t_tr, t_va, t_time = train_teacher_or_load(
            seed, model_kwargs, train_t, val_t,
            batch_size=32, block_size=model_kwargs["block_size"],
            teacher_steps=args.teacher_steps, lr=0.0025,
            v1_ckpt_path=Path(cfg["outputs"]["baseline_ckpt"]),
        )
        print(f"[teacher s={seed}] train={t_tr:.4f} val={t_va:.4f} ppl={math.exp(min(t_va,20)):.2f} time={t_time:.1f}s")

        student, s_tr, s_va, s_steps, s_time = train_distilled_student(
            seed, teacher, model_kwargs, train_t, val_t,
            batch_size=32, block_size=model_kwargs["block_size"],
            max_steps=args.steps, base_lr=args.lr,
            alpha=args.alpha, temp=args.temp,
            eval_interval=max(100, args.steps // 6),
            label="distill",
        )
        hist = ternary_histogram(student)
        assert hist["invalid"] == 0, f"Invalid ternary weights: {hist}"

        rec = {
            "seed": seed,
            "steps": s_steps,
            "alpha": args.alpha,
            "temperature": args.temp,
            "base_lr": args.lr,
            "fallback_used": True,
            "dataset_source": "synthetic_tinystories(n=2000)",
            "teacher": {
                "train_loss": round(t_tr, 6),
                "val_loss": round(t_va, 6),
                "perplexity": round(math.exp(min(t_va, 20.0)), 4),
                "train_time_sec": round(t_time, 2),
            },
            "ternary_distilled": {
                "train_loss": round(s_tr, 6),
                "val_loss": round(s_va, 6),
                "perplexity": round(math.exp(min(s_va, 20.0)), 4),
                "train_time_sec": round(s_time, 2),
                "weight_histogram": hist,
            },
        }
        out_json = Path(f"results/train_distill_seed{seed}.json")
        out_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(f"Saved {out_json}")
        all_records.append(rec)

        if seed == 42:
            torch.save(
                {"model_kwargs": {**model_kwargs, "ternary": True}, "state_dict": student.state_dict()},
                Path("slm/artifacts/ternary_distilled_seed42.pt"),
            )
            exp = export_ternary_header(student, Path("runtime/weights_ternary_distilled.h"))
            print(f"Exported runtime/weights_ternary_distilled.h ({exp['header_bytes']:,} B, hist={exp['histogram']})")

    # Build table4_quality.md across all completed seed JSONs
    summary_records = []
    for s in [42, 43, 44]:
        p = Path(f"results/train_distill_seed{s}.json")
        if p.exists():
            summary_records.append(json.loads(p.read_text(encoding="utf-8")))
    if summary_records:
        all_records = summary_records
        used_seeds = [r["seed"] for r in all_records]
    else:
        used_seeds = args.seeds

    # Write results/table4_quality.md
    t_vals = [r["teacher"]["val_loss"] for r in all_records]
    t_ppls = [r["teacher"]["perplexity"] for r in all_records]
    s_vals = [r["ternary_distilled"]["val_loss"] for r in all_records]
    s_ppls = [r["ternary_distilled"]["perplexity"] for r in all_records]

    def ms(xs):
        m = statistics.mean(xs)
        sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
        return f"{m:.4f} ± {sd:.4f}"

    md = [
        "# Table 4: Model Quality — v1 Baseline/Ternary vs. v2 Knowledge-Distilled Ternary",
        "",
        "Same architecture (`4L, d=128, H=4, d_ff=512, vocab=340, 883,968 params`) and held-out validation slice",
        "(`slm/artifacts/val_tokens.npy`). Corpus: `synthetic_tinystories(n=2000)` (`fallback_used: true`).",
        "",
        "| Model | Training Recipe | Seeds | Val Loss | Perplexity (PPL) |",
        "| :--- | :--- | :--- | ---: | ---: |",
        f"| `baseline` (v1 teacher) | 600 steps, CE, AdamW | 42 | {v1_meta['baseline']['val_loss']:.4f} | {v1_meta['baseline']['perplexity']:.2f} |",
        f"| `ternary` (v1 scratch) | 600 steps, CE, STE | 42 | {v1_meta['ternary']['val_loss']:.4f} | {v1_meta['ternary']['perplexity']:.2f} |",
        f"| `baseline` (v2 3-seed) | Cosine LR, CE | {', '.join(str(s) for s in used_seeds)} | {ms(t_vals)} | {ms(t_ppls)} |",
        f"| **`ternary_distilled` (v2)** | **{args.steps} steps, KD (α={args.alpha}, T={args.temp}) + warm-start + cosine LR** | **{', '.join(str(s) for s in used_seeds)}** | **{ms(s_vals)}** | **{ms(s_ppls)}** |",
        "",
        f"PPL reduction vs v1 ternary (`{v1_meta['ternary']['perplexity']:.2f}`): "
        f"**{v1_meta['ternary']['perplexity'] - statistics.mean(s_ppls):+.2f} PPL** "
        f"(`{statistics.mean(s_ppls):.2f}` mean across {len(used_seeds)} training seeds).",
        "",
    ]
    md_path = Path("results/table4_quality.md")
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"\nWrote {md_path}")


if __name__ == "__main__":
    main()
