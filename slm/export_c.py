#!/usr/bin/env python3
"""
Phase 2: Export trained baseline and ternary SLM checkpoints to compact C99 headers:
  - runtime/model_meta.h
  - runtime/vocab.h
  - runtime/weights_baseline.h  (int8 weights, static const)
  - runtime/weights_ternary.h   (2-bit packed {-1,0,+1} projections + int8 embeddings/head)
Also verifies strict {-1, 0, +1} ternary invariant and writes results/export_stats.json.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml

from train_ternary import TernaryLinear, TinySLM


def quantize_int8(arr: np.ndarray) -> tuple[np.ndarray, float]:
    max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
    if max_abs == 0.0:
        return np.zeros_like(arr, dtype=np.int8), 1.0
    scale = max_abs / 127.0
    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return q, scale


def pack_ternary_2bit(arr: np.ndarray) -> np.ndarray:
    """Pack {-1, 0, +1} values into 2 bits each (4 weights per uint8).
    Encoding: 0 -> 0b00, +1 -> 0b01, -1 -> 0b10.
    """
    flat = arr.ravel().astype(np.int8)
    invalid = np.sum((flat != -1) & (flat != 0) & (flat != 1))
    if invalid != 0:
        raise ValueError(f"Non-ternary values detected: {invalid}")
    codes = np.zeros_like(flat, dtype=np.uint8)
    codes[flat == 1] = 1
    codes[flat == -1] = 2

    pad = (-len(codes)) % 4
    if pad:
        codes = np.pad(codes, (0, pad), mode="constant", constant_values=0)
    codes = codes.reshape(-1, 4)
    packed = (codes[:, 0] | (codes[:, 1] << 2) | (codes[:, 2] << 4) | (codes[:, 3] << 6)).astype(np.uint8)
    return packed


def format_c_array(name: str, ctype: str, data: np.ndarray, per_line: int = 24, hex_fmt: bool = False) -> str:
    flat = data.ravel()
    lines = [f"static const {ctype} {name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), per_line):
        chunk = flat[i : i + per_line]
        if hex_fmt:
            row = ",".join(f"0x{int(v):02X}" for v in chunk)
        else:
            row = ",".join(str(int(v)) for v in chunk)
        suffix = "," if (i + per_line) < len(flat) else ""
        lines.append(f"  {row}{suffix}")
    lines.append("};")
    return "\n".join(lines) + "\n"


def c_ident(name: str) -> str:
    return name.replace(".", "_")


def export_model_meta_h(meta: dict, out_path: Path) -> None:
    lines = [
        "#ifndef MODEL_META_H",
        "#define MODEL_META_H",
        "",
        f"#define SLM_SEED {meta['seed']}",
        f"#define SLM_N_LAYERS {meta['n_layers']}",
        f"#define SLM_D_MODEL {meta['d_model']}",
        f"#define SLM_N_HEADS {meta['n_heads']}",
        f"#define SLM_HEAD_DIM ({meta['d_model']} / {meta['n_heads']})",
        f"#define SLM_D_FF {meta['d_ff']}",
        f"#define SLM_VOCAB_SIZE {meta['vocab_size']}",
        f"#define SLM_BLOCK_SIZE {meta['block_size']}",
        f"#define SLM_PARAM_COUNT {meta['param_count']}",
        f"#define SLM_MODEL_BYTES_BASELINE {meta['model_bytes_baseline']}",
        f"#define SLM_MODEL_BYTES_TERNARY {meta['model_bytes_ternary']}",
        "",
        "/* 2-bit ternary unpack helper: 0->0, 1->+1, 2->-1 */",
        "static inline int slm_unpack_ternary(unsigned char packed, int slot) {",
        "  unsigned int code = (packed >> (slot << 1)) & 3U;",
        "  if (code == 1U) return 1;",
        "  if (code == 2U) return -1;",
        "  return 0;",
        "}",
        "",
        "#endif /* MODEL_META_H */",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def export_vocab_h(tokenizer_path: Path, out_path: Path) -> None:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    vocab = tok.get_vocab()
    inv = sorted(vocab.items(), key=lambda kv: kv[1])
    lines = [
        "#ifndef VOCAB_H",
        "#define VOCAB_H",
        "",
        f"#define SLM_TOKENIZER_VOCAB_SIZE {len(inv)}",
        "static const char * const slm_vocab_tokens[SLM_TOKENIZER_VOCAB_SIZE] = {",
    ]
    for token_str, _ in inv:
        escaped = (
            token_str.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\n", "\\n")
            .replace("\r", "\\r")
            .replace("\t", "\\t")
        )
        lines.append(f'  "{escaped}",')
    lines.append("};")
    lines.append("")
    lines.append("#endif /* VOCAB_H */")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def export_baseline_h(model: TinySLM, out_path: Path) -> dict:
    parts = [
        "#ifndef WEIGHTS_BASELINE_H",
        "#define WEIGHTS_BASELINE_H",
        "#include <stdint.h>",
        '#include "model_meta.h"',
        "",
    ]
    total_elems = 0
    for name, param in model.named_parameters():
        arr = param.detach().cpu().numpy()
        q, scale = quantize_int8(arr)
        ident = "base_" + c_ident(name)
        parts.append(f"/* {name} shape={list(arr.shape)} int8 scale={scale:.8f} */")
        parts.append(format_c_array(ident, "int8_t", q, per_line=28, hex_fmt=False))
        total_elems += q.size
    parts.append("#endif /* WEIGHTS_BASELINE_H */")
    parts.append("")
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return {"arrays_bytes": total_elems, "header_bytes": out_path.stat().st_size}


def export_ternary_h(model: TinySLM, out_path: Path) -> dict:
    parts = [
        "#ifndef WEIGHTS_TERNARY_H",
        "#define WEIGHTS_TERNARY_H",
        "#include <stdint.h>",
        '#include "model_meta.h"',
        "",
        "/* Linear/attention projection weights are strictly {-1, 0, +1}, 2-bit packed (4/byte). */",
        "",
    ]
    hist = {-1: 0, 0: 0, 1: 0, "invalid": 0}
    proj_packed_bytes = 0
    other_bytes = 0

    proj_names = set()
    for m_name, mod in model.named_modules():
        if isinstance(mod, TernaryLinear):
            proj_names.add(f"{m_name}.weight")
            w_t = mod.get_quant_weight().detach().cpu().numpy().astype(np.int8)
            hist[-1] += int(np.sum(w_t == -1))
            hist[0] += int(np.sum(w_t == 0))
            hist[1] += int(np.sum(w_t == 1))
            hist["invalid"] += int(np.sum((w_t != -1) & (w_t != 0) & (w_t != 1)))
            packed = pack_ternary_2bit(w_t)
            ident = "tern_" + c_ident(f"{m_name}.weight")
            parts.append(f"/* TERNARY 2-bit {m_name}.weight shape={list(w_t.shape)} elems={w_t.size} packed_bytes={packed.size} */")
            parts.append(format_c_array(ident, "uint8_t", packed, per_line=24, hex_fmt=True))
            proj_packed_bytes += packed.size

    for name, param in model.named_parameters():
        if name in proj_names:
            continue
        arr = param.detach().cpu().numpy()
        q, scale = quantize_int8(arr)
        ident = "tern_" + c_ident(name)
        parts.append(f"/* OTHER int8 {name} shape={list(arr.shape)} scale={scale:.8f} */")
        parts.append(format_c_array(ident, "int8_t", q, per_line=28, hex_fmt=False))
        other_bytes += q.size

    parts.append("#endif /* WEIGHTS_TERNARY_H */")
    parts.append("")
    out_path.write_text("\n".join(parts), encoding="utf-8")

    if hist["invalid"] != 0:
        raise RuntimeError(f"Ternary invariant violated: {hist}")

    return {
        "proj_packed_bytes": proj_packed_bytes,
        "other_bytes": other_bytes,
        "total_array_bytes": proj_packed_bytes + other_bytes,
        "header_bytes": out_path.stat().st_size,
        "histogram": {
            "neg_one": hist[-1],
            "zero": hist[0],
            "pos_one": hist[1],
            "invalid": hist["invalid"],
        },
    }


def main() -> None:
    cfg_path = Path("slm/configs/tiny_ternary.yaml")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_cfg = cfg["outputs"]

    meta = json.loads(Path(out_cfg["model_meta_json"]).read_text(encoding="utf-8"))

    b_ckpt = torch.load(out_cfg["baseline_ckpt"], map_location="cpu", weights_only=False)
    t_ckpt = torch.load(out_cfg["ternary_ckpt"], map_location="cpu", weights_only=False)

    b_model = TinySLM(**b_ckpt["model_kwargs"])
    b_model.load_state_dict(b_ckpt["state_dict"])
    b_model.eval()

    t_model = TinySLM(**t_ckpt["model_kwargs"])
    t_model.load_state_dict(t_ckpt["state_dict"])
    t_model.eval()

    meta_h = Path(out_cfg["model_meta_h"])
    vocab_h = Path(out_cfg["vocab_h"])
    base_h = Path(out_cfg["weights_baseline_h"])
    tern_h = Path(out_cfg["weights_ternary_h"])

    export_model_meta_h(meta, meta_h)
    export_vocab_h(Path(cfg["data"]["tokenizer_path"]), vocab_h)
    b_stats = export_baseline_h(b_model, base_h)
    t_stats = export_ternary_h(t_model, tern_h)

    export_stats = {
        "model_meta_h_bytes": meta_h.stat().st_size,
        "vocab_h_bytes": vocab_h.stat().st_size,
        "baseline": b_stats,
        "ternary": t_stats,
        "compression_ratio_proj": round(meta["proj_bytes_baseline"] / max(1, t_stats["proj_packed_bytes"]), 3),
        "compression_ratio_total": round(b_stats["arrays_bytes"] / max(1, t_stats["total_array_bytes"]), 3),
    }

    stats_path = Path("results/export_stats.json")
    stats_path.write_text(json.dumps(export_stats, indent=2), encoding="utf-8")

    print("=== Phase 2: C Header Export Complete ===")
    print(f"  model_meta.h       : {export_stats['model_meta_h_bytes']:,} B")
    print(f"  vocab.h            : {export_stats['vocab_h_bytes']:,} B")
    print(f"  weights_baseline.h : {b_stats['header_bytes']:,} B (array data={b_stats['arrays_bytes']:,} B)")
    print(f"  weights_ternary.h  : {t_stats['header_bytes']:,} B (array data={t_stats['total_array_bytes']:,} B, proj_packed={t_stats['proj_packed_bytes']:,} B)")
    print(f"  Ternary histogram  : {t_stats['histogram']}")
    print(f"  Export stats JSON  : {stats_path}")


if __name__ == "__main__":
    main()
