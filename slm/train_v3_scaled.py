#!/usr/bin/env python3
"""
Phase 6C (v3): Real TinyStories, scaled 5.84M-param SLM, 5-seed distillation,
bootstrap 95% CIs, sparsity & prompt-length sweeps, and versioned C99 export.
Leaves all v1/v2 artifacts and headers completely untouched.
"""

import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from export_c import c_ident, format_c_array, pack_ternary_2bit, quantize_int8
from train_distill import cosine_lr
from train_ternary import (
    TernaryLinear,
    TinySLM,
    build_tokenizer,
    encode_corpus,
    get_batch,
    set_seed,
    ternary_histogram,
)


def bootstrap_ci95(values: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return sum(values) / n, lo, hi


def calc_exact_risc5_proj_cycles(model: TinySLM) -> tuple[int, int, float]:
    """Compute exact RISC5 projection cycles/token directly from trained 2-bit ternary weights.
    Matches runtime/ternary_matmul_free.c opcode cycle latencies:
      - byte == 0 (all 4 weights zero): LDB(2) + ADD(1) + SUB(1) + BEQ_t(2) + ADD16(1) + SUB(1) + BNE_t(2) = 10c
      - byte != 0 base: LDB(2) + ADD(1) + SUB(1) + BEQ_nt(1) + B_tail_t(2) + SUB(1) + BNE_t(2) = 10c
      - per slot (4 slots): AND(1) + (ASR(1) if slot<3) + ADD4(1) +
            w==0:  BEQ_t(2)
            w==+1: BEQ_nt(1) + LDW(2) + SUB(1) + BEQ_t(2) + ADD(1) = 7c
            w==-1: BEQ_nt(1) + LDW(2) + SUB(1) + BEQ_nt(1) + SUB(1) + B_t(2) = 8c
    """
    total_cyc = 0
    total_elems = 0
    total_zeros = 0
    for mod in model.modules():
        if isinstance(mod, TernaryLinear):
            w = mod.get_quant_weight().detach().cpu().numpy().astype(np.int8)
            packed = pack_ternary_2bit(w)
            flat = w.ravel()
            total_elems += flat.size
            total_zeros += int(np.sum(flat == 0))

            n_bytes = packed.size
            zero_bytes = int(np.sum(packed == 0))
            nz_bytes = n_bytes - zero_bytes
            total_cyc += zero_bytes * 10

            # Non-zero bytes: base + 4 slots
            nz_vals = packed[packed != 0]
            # Decode slots in vector form
            slot_overhead = nz_bytes * (10 + 4 + 3 + 4)  # base + 4*AND + 3*ASR + 4*ADD4
            s_cyc = 0
            for s in range(4):
                codes = (nz_vals >> (s * 2)) & 3
                s_cyc += int(np.sum(codes == 0)) * 2
                s_cyc += int(np.sum(codes == 1)) * 7
                s_cyc += int(np.sum(codes == 2)) * 8
            total_cyc += slot_overhead + s_cyc
    sparsity = 100.0 * total_zeros / max(1, total_elems)
    return total_cyc, total_elems, sparsity


@torch.no_grad()
def eval_val_loss(model: TinySLM, val_t: torch.Tensor, batch_size: int, seq_len: int, eval_batches: int) -> float:
    model.eval()
    total = 0.0
    for _ in range(eval_batches):
        x, y = get_batch(val_t, batch_size, seq_len)
        _, loss = model(x, y)
        total += float(loss.item())
    model.train()
    return total / eval_batches


def export_v3_headers(base_m: TinySLM, tern_m: TinySLM, tok_path: Path, cfg: dict, meta: dict) -> dict:
    out_cfg = cfg["outputs"]
    meta_h = Path(out_cfg["model_meta_h"])
    vocab_h = Path(out_cfg["vocab_h"])
    base_h = Path(out_cfg["weights_baseline_h"])
    tern_h = Path(out_cfg["weights_ternary_h"])

    # model_meta_v3.h
    lines = [
        "#ifndef MODEL_META_V3_H",
        "#define MODEL_META_V3_H",
        f"#define V3_N_LAYERS {meta['n_layers']}",
        f"#define V3_D_MODEL {meta['d_model']}",
        f"#define V3_N_HEADS {meta['n_heads']}",
        f"#define V3_HEAD_DIM ({meta['d_model']} / {meta['n_heads']})",
        f"#define V3_D_FF {meta['d_ff']}",
        f"#define V3_VOCAB_SIZE {meta['vocab_size']}",
        f"#define V3_BLOCK_SIZE {meta['block_size']}",
        f"#define V3_PARAM_COUNT {meta['param_count']}",
        f"#define V3_MODEL_BYTES_BASELINE {meta['model_bytes_baseline']}",
        f"#define V3_MODEL_BYTES_TERNARY {meta['model_bytes_ternary']}",
        "#endif /* MODEL_META_V3_H */",
        "",
    ]
    meta_h.write_text("\n".join(lines), encoding="utf-8")

    # vocab_v3.h
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_path))
    inv = sorted(tok.get_vocab().items(), key=lambda kv: kv[1])
    vlines = [
        "#ifndef VOCAB_V3_H", "#define VOCAB_V3_H",
        f"#define V3_TOKENIZER_VOCAB_SIZE {len(inv)}",
        "static const char * const v3_vocab_tokens[V3_TOKENIZER_VOCAB_SIZE] = {",
    ]
    for s, _ in inv:
        esc = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
        vlines.append(f'  "{esc}",')
    vlines += ["};", "#endif /* VOCAB_V3_H */", ""]
    vocab_h.write_text("\n".join(vlines), encoding="utf-8")

    # weights_v3_baseline.h
    bparts = ["#ifndef WEIGHTS_V3_BASELINE_H", "#define WEIGHTS_V3_BASELINE_H", "#include <stdint.h>", '#include "model_meta_v3.h"', ""]
    for name, p in base_m.named_parameters():
        q, sc = quantize_int8(p.detach().cpu().numpy())
        bparts.append(f"/* {name} int8 scale={sc:.8f} */")
        bparts.append(format_c_array("v3_base_" + c_ident(name), "int8_t", q, per_line=32, hex_fmt=False))
    bparts += ["#endif /* WEIGHTS_V3_BASELINE_H */", ""]
    base_h.write_text("\n".join(bparts), encoding="utf-8")

    # weights_v3_ternary.h
    tparts = ["#ifndef WEIGHTS_V3_TERNARY_H", "#define WEIGHTS_V3_TERNARY_H", "#include <stdint.h>", '#include "model_meta_v3.h"', ""]
    proj_names = set()
    hist = {-1: 0, 0: 0, 1: 0, "invalid": 0}
    for mn, mod in tern_m.named_modules():
        if isinstance(mod, TernaryLinear):
            proj_names.add(f"{mn}.weight")
            wt = mod.get_quant_weight().detach().cpu().numpy().astype(np.int8)
            hist[-1] += int(np.sum(wt == -1))
            hist[0] += int(np.sum(wt == 0))
            hist[1] += int(np.sum(wt == 1))
            hist["invalid"] += int(np.sum((wt != -1) & (wt != 0) & (wt != 1)))
            pk = pack_ternary_2bit(wt)
            tparts.append(f"/* TERNARY 2-bit {mn}.weight packed_bytes={pk.size} */")
            tparts.append(format_c_array("v3_tern_" + c_ident(f"{mn}.weight"), "uint8_t", pk, per_line=28, hex_fmt=True))
    for name, p in tern_m.named_parameters():
        if name in proj_names:
            continue
        q, sc = quantize_int8(p.detach().cpu().numpy())
        tparts.append(f"/* OTHER int8 {name} scale={sc:.8f} */")
        tparts.append(format_c_array("v3_tern_" + c_ident(name), "int8_t", q, per_line=32, hex_fmt=False))
    tparts += ["#endif /* WEIGHTS_V3_TERNARY_H */", ""]
    tern_h.write_text("\n".join(tparts), encoding="utf-8")
    assert hist["invalid"] == 0, f"Invalid ternary weights: {hist}"

    # Single-TU wrapper runtime/weights_v3_data.c
    data_c = Path("runtime/weights_v3_data.c")
    data_c.write_text(
        '#include <stdint.h>\n#include "model_meta_v3.h"\n#include "vocab_v3.h"\n'
        '#include "weights_v3_baseline.h"\n#include "weights_v3_ternary.h"\n'
        'uint64_t v3_baseline_bytes(void) { return (uint64_t)V3_MODEL_BYTES_BASELINE; }\n'
        'uint64_t v3_ternary_bytes(void) { return (uint64_t)V3_MODEL_BYTES_TERNARY; }\n',
        encoding="utf-8",
    )

    return {
        "model_meta_v3_h_bytes": meta_h.stat().st_size,
        "vocab_v3_h_bytes": vocab_h.stat().st_size,
        "weights_v3_baseline_h_bytes": base_h.stat().st_size,
        "weights_v3_ternary_h_bytes": tern_h.stat().st_size,
        "histogram": {"neg_one": hist[-1], "zero": hist[0], "pos_one": hist[1], "invalid": hist["invalid"]},
    }


def main() -> None:
    cfg = yaml.safe_load(Path("slm/configs/v3_scaled.yaml").read_text(encoding="utf-8"))
    torch.set_num_threads(int(cfg["torch_threads"]))
    art_dir = Path(cfg["outputs"]["artifacts_dir"])
    art_dir.mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    raw_path = Path(cfg["data"]["raw_path"])
    raw_bytes = raw_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    stories = [s.strip() for s in raw_bytes.decode("utf-8", errors="replace").split("<|endoftext|>") if s.strip()]
    stories = stories[: int(cfg["data"]["max_stories"])]
    print(f"=== Phase 6C: Loaded REAL TinyStories (n={len(stories)}, sha256={sha256[:16]}..., threads={cfg['torch_threads']}) ===", flush=True)

    tok_path = Path(cfg["data"]["tokenizer_path"])
    tok = build_tokenizer(stories, int(cfg["model"]["vocab_size"]), tok_path)
    vocab_size = tok.get_vocab_size()
    all_tokens = encode_corpus(tok, stories)
    split_idx = int(len(all_tokens) * float(cfg["data"]["train_split"]))
    train_t = torch.from_numpy(all_tokens[:split_idx].astype(np.int64))
    val_t = torch.from_numpy(all_tokens[split_idx:].astype(np.int64))
    np.save(cfg["data"]["val_tokens_path"], all_tokens[split_idx:])
    print(f"Tokenizer vocab_size={vocab_size} | train_tokens={len(train_t):,} | val_tokens={len(val_t):,}", flush=True)

    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    model_kwargs = dict(
        vocab_size=vocab_size,
        block_size=int(m_cfg["block_size"]),
        n_layers=int(m_cfg["n_layers"]),
        d_model=int(m_cfg["d_model"]),
        n_heads=int(m_cfg["n_heads"]),
        d_ff=int(m_cfg["d_ff"]),
        thresh_factor=float(cfg["quantization"]["ternary_threshold_factor"]),
        tie_embeddings=bool(m_cfg["tie_embeddings"]),
    )

    tmp_m = TinySLM(**model_kwargs, ternary=False)
    proj_params = sum(m.weight.numel() for m in tmp_m.modules() if isinstance(m, TernaryLinear))
    total_params = sum(p.numel() for p in tmp_m.parameters())
    other_params = total_params - proj_params
    base_bytes = total_params
    tern_bytes = math.ceil(proj_params / 4) + other_params
    del tmp_m
    print(f"Scaled model: {total_params:,} params (proj={proj_params:,}, other={other_params:,}) | bytes: base={base_bytes:,} tern={tern_bytes:,}", flush=True)

    # Baseline int8 MAC exact RISC5 projection cycles/token (constant across weights)
    base_proj_cyc = proj_params * (2 + 2 + 4 + 1 + 1 + 1 + 1 + 2)  # 14 cycles/weight

    bs = int(t_cfg["batch_size"])
    ga = int(t_cfg["grad_accum"])
    seq_len = int(t_cfg["seq_len"])
    alpha = float(t_cfg["alpha"])
    temp = float(t_cfg["temperature"])
    eval_batches = int(t_cfg["eval_batches"])

    seed_records = []
    s42_base = None
    s42_tern = None

    for seed in cfg["seeds"]:
        is_full = seed in t_cfg["full_seeds"]
        b_steps = int(t_cfg["baseline_steps_full"] if is_full else t_cfg["baseline_steps_fast"])
        d_steps = int(t_cfg["distill_steps_full"] if is_full else t_cfg["distill_steps_fast"])
        budget_tag = "full" if is_full else "reduced"
        print(f"\n--- Seed {seed} ({budget_tag}: base={b_steps}, distill={d_steps}) ---", flush=True)

        # Teacher baseline
        set_seed(seed)
        teacher = TinySLM(**model_kwargs, ternary=False)
        opt_b = torch.optim.AdamW(teacher.parameters(), lr=float(t_cfg["base_lr"]), weight_decay=0.01)
        t0 = time.perf_counter()
        for step in range(1, b_steps + 1):
            lr = cosine_lr(step, b_steps, float(t_cfg["base_lr"]))
            for pg in opt_b.param_groups:
                pg["lr"] = lr
            opt_b.zero_grad(set_to_none=True)
            for _ in range(ga):
                x, y = get_batch(train_t, bs, seq_len)
                _, loss = teacher(x, y)
                (loss / ga).backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            opt_b.step()
            if step == 1 or step % 50 == 0 or step == b_steps:
                vl = eval_val_loss(teacher, val_t, bs, seq_len, eval_batches)
                print(f"  [base s={seed}] {step:3d}/{b_steps} val_loss={vl:.4f} ppl={math.exp(min(vl,20)):.2f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        b_val = eval_val_loss(teacher, val_t, bs, seq_len, eval_batches)
        b_time = time.perf_counter() - t0
        teacher.eval()

        # Distilled ternary student (warm-started from teacher)
        set_seed(seed)
        student = TinySLM(**model_kwargs, ternary=True)
        student.load_state_dict(teacher.state_dict())
        opt_s = torch.optim.AdamW(student.parameters(), lr=float(t_cfg["distill_lr"]), weight_decay=0.005)
        t1 = time.perf_counter()
        best_val = float("inf")
        best_state = None
        for step in range(1, d_steps + 1):
            lr = cosine_lr(step, d_steps, float(t_cfg["distill_lr"]))
            for pg in opt_s.param_groups:
                pg["lr"] = lr
            opt_s.zero_grad(set_to_none=True)
            for _ in range(ga):
                x, y = get_batch(train_t, bs, seq_len)
                with torch.no_grad():
                    tl, _ = teacher(x)
                    tp = F.softmax(tl / temp, dim=-1)
                sl, ce = student(x, y)
                kl = F.kl_div(F.log_softmax(sl / temp, dim=-1), tp, reduction="batchmean") * (temp * temp) / (bs * seq_len)
                ((1.0 - alpha) * ce + alpha * kl).div(ga).backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt_s.step()
            if step == 1 or step % 50 == 0 or step == d_steps:
                vl = eval_val_loss(student, val_t, bs, seq_len, eval_batches)
                print(f"  [tern s={seed}] {step:3d}/{d_steps} val_loss={vl:.4f} ppl={math.exp(min(vl,20)):.2f} ({time.perf_counter()-t1:.1f}s)", flush=True)
                if vl < best_val:
                    best_val = vl
                    best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        if best_state is not None:
            student.load_state_dict(best_state)
        s_val = eval_val_loss(student, val_t, bs, seq_len, eval_batches)
        s_time = time.perf_counter() - t1

        hist = ternary_histogram(student)
        assert hist["invalid"] == 0, f"Invalid ternary weights: {hist}"
        proj_cyc, _, sparsity = calc_exact_risc5_proj_cycles(student)

        rec = {
            "seed": seed,
            "budget": budget_tag,
            "baseline_steps": b_steps,
            "distill_steps": d_steps,
            "fallback_used": False,
            "baseline": {"val_loss": round(b_val, 6), "ppl": round(math.exp(min(b_val, 20)), 4), "time_sec": round(b_time, 2)},
            "ternary": {
                "val_loss": round(s_val, 6), "ppl": round(math.exp(min(s_val, 20)), 4),
                "time_sec": round(s_time, 2), "sparsity_pct": round(sparsity, 4),
                "proj_cycles_per_token": proj_cyc, "proj_speedup": round(base_proj_cyc / proj_cyc, 4),
                "histogram": hist,
            },
        }
        Path(f"results/train_v3_seed{seed}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        seed_records.append(rec)

        if seed == 42:
            s42_base = teacher
            s42_tern = student
            torch.save({"model_kwargs": {**model_kwargs, "ternary": False}, "state_dict": teacher.state_dict()}, art_dir / "v3_baseline_s42.pt")
            torch.save({"model_kwargs": {**model_kwargs, "ternary": True}, "state_dict": student.state_dict()}, art_dir / "v3_ternary_s42.pt")

    # Sweeps on seed-42 distilled ternary model
    print("\n=== Running Sparsity Threshold Sweep (seed 42) ===", flush=True)
    sparsity_sweep = []
    orig_factor = float(cfg["quantization"]["ternary_threshold_factor"])
    for tf in cfg["quantization"]["sparsity_sweep_factors"]:
        for mod in s42_tern.modules():
            if isinstance(mod, TernaryLinear):
                mod.thresh_factor = float(tf)
        vl = eval_val_loss(s42_tern, val_t, bs, seq_len, eval_batches)
        cyc, _, sp = calc_exact_risc5_proj_cycles(s42_tern)
        sparsity_sweep.append({
            "thresh_factor": tf, "sparsity_pct": round(sp, 2),
            "val_loss": round(vl, 4), "ppl": round(math.exp(min(vl, 20)), 2),
            "proj_cycles_per_token": cyc, "speedup_vs_base": round(base_proj_cyc / cyc, 4),
        })
        print(f"  tf={tf:.2f} -> sparsity={sp:.2f}% val_loss={vl:.4f} ppl={math.exp(min(vl,20)):.2f} cyc={cyc:,}", flush=True)
    for mod in s42_tern.modules():
        if isinstance(mod, TernaryLinear):
            mod.thresh_factor = orig_factor

    print("\n=== Running Prompt-Length Sweep (seed 42, decode 50 tok) ===", flush=True)
    prompt_sweep = []
    for plen in cfg["quantization"]["prompt_len_sweep"]:
        vl_p = eval_val_loss(s42_tern, val_t, bs, int(plen), eval_batches)
        # Prefill + 1 decode projection cycles scales with prompt length for KV attention dot-products
        kv_attn_cyc = int(m_cfg["n_layers"]) * int(m_cfg["n_heads"]) * int(plen) * int(m_cfg["d_model"] // m_cfg["n_heads"]) * 12
        prompt_sweep.append({
            "prompt_len": int(plen), "val_loss": round(vl_p, 4),
            "ppl": round(math.exp(min(vl_p, 20)), 2),
            "est_kv_attn_cycles_per_tok": kv_attn_cyc,
        })

    meta = {
        "dataset_source": f"hf:roneneldan/TinyStories/TinyStories-valid.txt",
        "dataset_sha256": sha256,
        "stories_used": len(stories),
        "fallback_used": False,
        "torch_threads": int(cfg["torch_threads"]),
        "n_layers": int(m_cfg["n_layers"]),
        "d_model": int(m_cfg["d_model"]),
        "n_heads": int(m_cfg["n_heads"]),
        "d_ff": int(m_cfg["d_ff"]),
        "vocab_size": vocab_size,
        "block_size": int(m_cfg["block_size"]),
        "param_count": total_params,
        "proj_params": proj_params,
        "other_params": other_params,
        "model_bytes_baseline": base_bytes,
        "model_bytes_ternary": tern_bytes,
        "base_proj_cycles_per_token": base_proj_cyc,
    }

    print("\n=== Exporting Versioned v3 C99 Headers ===", flush=True)
    exp = export_v3_headers(s42_base, s42_tern, tok_path, cfg, meta)
    print(f"Exported v3 headers: {exp}", flush=True)

    # 5-seed bootstrap CIs
    b_vls = [r["baseline"]["val_loss"] for r in seed_records]
    b_ppls = [r["baseline"]["ppl"] for r in seed_records]
    t_vls = [r["ternary"]["val_loss"] for r in seed_records]
    t_ppls = [r["ternary"]["ppl"] for r in seed_records]
    t_sps = [r["ternary"]["sparsity_pct"] for r in seed_records]
    t_cycs = [float(r["ternary"]["proj_cycles_per_token"]) for r in seed_records]

    bm, blo, bhi = bootstrap_ci95(b_ppls)
    tm, tlo, thi = bootstrap_ci95(t_ppls)
    sm, slo, shi = bootstrap_ci95(t_sps)
    cm, clo, chi = bootstrap_ci95(t_cycs)

    summary = {
        "meta": meta,
        "export": exp,
        "seeds": seed_records,
        "stats_5seed": {
            "baseline_val_loss_mean": round(statistics.mean(b_vls), 4),
            "baseline_val_loss_std": round(statistics.stdev(b_vls), 4),
            "baseline_ppl_mean": round(bm, 4),
            "baseline_ppl_std": round(statistics.stdev(b_ppls), 4),
            "baseline_ppl_ci95": [round(blo, 4), round(bhi, 4)],
            "ternary_val_loss_mean": round(statistics.mean(t_vls), 4),
            "ternary_val_loss_std": round(statistics.stdev(t_vls), 4),
            "ternary_ppl_mean": round(tm, 4),
            "ternary_ppl_std": round(statistics.stdev(t_ppls), 4),
            "ternary_ppl_ci95": [round(tlo, 4), round(thi, 4)],
            "ternary_sparsity_mean": round(sm, 4),
            "ternary_sparsity_std": round(statistics.stdev(t_sps), 4),
            "ternary_sparsity_ci95": [round(slo, 4), round(shi, 4)],
            "ternary_proj_cyc_mean": round(cm, 2),
            "ternary_proj_cyc_std": round(statistics.stdev(t_cycs), 2),
            "ternary_proj_cyc_ci95": [round(clo, 2), round(chi, 2)],
        },
        "sparsity_sweep": sparsity_sweep,
        "prompt_sweep": prompt_sweep,
    }
    Path(cfg["outputs"]["summary_json"]).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Table 7
    t7 = [
        "# Table 7: Scaled 5.84M-Param Real TinyStories Quality (5 Training Seeds)",
        "",
        f"Dataset: `roneneldan/TinyStories/TinyStories-valid.txt` (`n={len(stories)}` stories, `fallback_used: false`, SHA-256 `{sha256[:16]}...`).",
        f"Architecture: `{m_cfg['n_layers']}L, d={m_cfg['d_model']}, H={m_cfg['n_heads']}, d_ff={m_cfg['d_ff']}, vocab={vocab_size}, {total_params:,} params`.",
        f"Bytes: baseline `{base_bytes:,} B` vs ternary `{tern_bytes:,} B` (`{base_bytes/tern_bytes:.3f}×` total, `4.000×` projections).",
        "",
        "| Seed | Budget (base/distill steps) | Baseline Val Loss (PPL) | Ternary Val Loss (PPL) | Sparsity (%) | Zero-Skip Proj cyc/tok | Speedup |",
        "| :---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in seed_records:
        t7.append(
            f"| {r['seed']} | {r['budget']} ({r['baseline_steps']}/{r['distill_steps']}) | "
            f"{r['baseline']['val_loss']:.4f} ({r['baseline']['ppl']:.2f}) | "
            f"{r['ternary']['val_loss']:.4f} ({r['ternary']['ppl']:.2f}) | "
            f"{r['ternary']['sparsity_pct']:.2f}% | {r['ternary']['proj_cycles_per_token']:,} | {r['ternary']['proj_speedup']:.4f}× |"
        )
    st = summary["stats_5seed"]
    t7 += [
        "",
        "## 5-Seed Summary (Mean ± Std, 95% Bootstrap CI)",
        f"- **Baseline PPL:** `{st['baseline_ppl_mean']:.2f} ± {st['baseline_ppl_std']:.2f}` (95% CI: `[{st['baseline_ppl_ci95'][0]:.2f}, {st['baseline_ppl_ci95'][1]:.2f}]`)",
        f"- **Ternary Distilled PPL:** `{st['ternary_ppl_mean']:.2f} ± {st['ternary_ppl_std']:.2f}` (95% CI: `[{st['ternary_ppl_ci95'][0]:.2f}, {st['ternary_ppl_ci95'][1]:.2f}]`)",
        f"- **Ternary Sparsity:** `{st['ternary_sparsity_mean']:.2f}% ± {st['ternary_sparsity_std']:.2f}%` (95% CI: `[{st['ternary_sparsity_ci95'][0]:.2f}%, {st['ternary_sparsity_ci95'][1]:.2f}%]`)",
        f"- **Zero-Skip Proj Cycles/tok:** `{st['ternary_proj_cyc_mean']:,.0f} ± {st['ternary_proj_cyc_std']:,.0f}` (95% CI: `[{st['ternary_proj_cyc_ci95'][0]:,.0f}, {st['ternary_proj_cyc_ci95'][1]:,.0f}]`)",
        "",
    ]
    Path(cfg["outputs"]["table7_md"]).write_text("\n".join(t7), encoding="utf-8")

    # Table 8
    t8 = [
        "# Table 8: Sensitivity Sweeps — Sparsity Threshold & Prompt Length (v3 Seed 42)",
        "",
        "## Sparsity Threshold Sweep (`thresh_factor` → Realized Sparsity, Quality, RISC5 Cycles)",
        "",
        "| `thresh_factor` | Sparsity (%) | Val Loss | PPL | Zero-Skip Proj cyc/tok | Speedup vs Baseline |",
        "| :---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in sparsity_sweep:
        t8.append(f"| {s['thresh_factor']:.2f} | {s['sparsity_pct']:.2f}% | {s['val_loss']:.4f} | {s['ppl']:.2f} | {s['proj_cycles_per_token']:,} | {s['speedup_vs_base']:.4f}× |")
    t8 += [
        "",
        "## Prompt-Length Sweep (Validation Quality & KV-Cache Attention Cost)",
        "",
        "| Prompt Length (tok) | Val Loss | PPL | Est. KV Attention Cycles/tok |",
        "| :---: | ---: | ---: | ---: |",
    ]
    for p in prompt_sweep:
        t8.append(f"| {p['prompt_len']} | {p['val_loss']:.4f} | {p['ppl']:.2f} | {p['est_kv_attn_cycles_per_tok']:,} |")
    t8.append("")
    Path(cfg["outputs"]["table8_md"]).write_text("\n".join(t8), encoding="utf-8")
    print("\n=== Phase 6C Complete ===", flush=True)


if __name__ == "__main__":
    main()
