#!/usr/bin/env python3
"""
Phase 2: Train matched baseline and STE-ternary tiny Transformers on CPU.
Writes:
  - slm/artifacts/tokenizer.json
  - slm/artifacts/val_tokens.npy
  - slm/artifacts/baseline_model.pt
  - slm/artifacts/ternary_model.pt
  - results/model_meta.json
"""

import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TernarySTE(torch.autograd.Function):
    """Straight-through estimator mapping weights strictly to {-1, 0, +1}."""

    @staticmethod
    def forward(ctx, weight: torch.Tensor, thresh_factor: float = 0.7) -> torch.Tensor:
        abs_w = weight.abs()
        delta = thresh_factor * abs_w.mean()
        # Handle degenerate zero tensor safely
        if delta.item() == 0.0:
            return torch.zeros_like(weight)
        out = torch.zeros_like(weight)
        out = torch.where(weight > delta, torch.ones_like(weight), out)
        out = torch.where(weight < -delta, -torch.ones_like(weight), out)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


class TernaryLinear(nn.Module):
    """Linear layer with STE ternary weights in {-1, 0, +1} (no bias)."""

    def __init__(self, in_features: int, out_features: int, ternary: bool, thresh_factor: float = 0.7):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.ternary = ternary
        self.thresh_factor = thresh_factor
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def get_quant_weight(self) -> torch.Tensor:
        if self.ternary:
            return TernarySTE.apply(self.weight, self.thresh_factor)
        return self.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.get_quant_weight()
        return F.linear(x, w, None)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int, ternary: bool, thresh_factor: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = TernaryLinear(d_model, d_model, ternary, thresh_factor)
        self.k_proj = TernaryLinear(d_model, d_model, ternary, thresh_factor)
        self.v_proj = TernaryLinear(d_model, d_model, ternary, thresh_factor)
        self.o_proj = TernaryLinear(d_model, d_model, ternary, thresh_factor)
        mask = torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y)


class MLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int, ternary: bool, thresh_factor: float):
        super().__init__()
        self.fc1 = TernaryLinear(d_model, d_ff, ternary, thresh_factor)
        self.fc2 = TernaryLinear(d_ff, d_model, ternary, thresh_factor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, block_size: int, ternary: bool, thresh_factor: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, block_size, ternary, thresh_factor)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, d_ff, ternary, thresh_factor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinySLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        n_layers: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        ternary: bool = False,
        thresh_factor: float = 0.7,
        tie_embeddings: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.ternary = ternary

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([
            Block(d_model, n_heads, d_ff, block_size, ternary, thresh_factor)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

        if tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def generate_synthetic_stories(n_stories: int, seed: int) -> list[str]:
    """Deterministic TinyStories-like corpus fallback when offline."""
    rng = random.Random(seed)
    names = ["Lily", "Sam", "Mia", "Ben", "Nora", "Leo", "Toby", "Zoe", "Max", "Emma"]
    friends = ["dog", "cat", "bird", "rabbit", "duck", "frog", "turtle", "puppy", "kitten", "squirrel"]
    adjs = ["little", "happy", "brave", "kind", "small", "bright", "warm", "soft", "shiny", "quiet"]
    places = ["garden", "forest", "park", "river", "hill", "meadow", "pond", "kitchen", "room", "beach"]
    objects = ["red ball", "blue kite", "golden key", "wooden boat", "paper hat", "sweet apple", "tiny box", "yellow flower"]
    actions = ["found", "picked up", "carried", "shared", "painted", "hid", "opened", "followed"]
    endings = [
        "They smiled and walked home before sunset.",
        "Everyone cheered and they played again tomorrow.",
        "It was the best day they had all week.",
        "They learned that sharing makes every adventure better.",
        "With a happy laugh, they waved goodbye to their friend.",
    ]

    stories = []
    for _ in range(n_stories):
        a = rng.choice(names)
        b = rng.choice(names)
        while b == a:
            b = rng.choice(names)
        pet = rng.choice(friends)
        adj1 = rng.choice(adjs)
        adj2 = rng.choice(adjs)
        place = rng.choice(places)
        obj = rng.choice(objects)
        act = rng.choice(actions)
        end = rng.choice(endings)
        story = (
            f"Once upon a time, a {adj1} child named {a} went to the {place}. "
            f"There, {a} met a {adj2} {pet} and a friend named {b}. "
            f"Together they {act} a {obj} near the old tree. "
            f"\"{b}, look at this!\" said {a}. "
            f"\"{a}, we can play with it all day!\" replied {b}. "
            f"The {pet} jumped for joy in the {place}. "
            f"{end}"
        )
        stories.append(story)
    return stories


def load_corpus(cfg: dict) -> tuple[list[str], str, bool, str]:
    """Attempt TinyStories streaming download; fall back deterministically if unavailable."""
    data_cfg = cfg["data"]
    max_stories = int(data_cfg["max_stories"])
    try:
        from datasets import load_dataset
        ds = load_dataset(data_cfg["dataset_name"], split="train", streaming=True)
        stories = []
        for row in ds:
            txt = row.get("text", "").strip()
            if txt:
                stories.append(txt)
            if len(stories) >= max_stories:
                break
        if len(stories) >= 100:
            return stories, f"hf:{data_cfg['dataset_name']}(n={len(stories)})", False, ""
        raise RuntimeError(f"Insufficient stories loaded: {len(stories)}")
    except Exception as exc:
        reason = f"TinyStories download unavailable ({type(exc).__name__}: {exc}); using deterministic synthetic corpus."
        stories = generate_synthetic_stories(int(data_cfg["synthetic_stories"]), int(cfg["seed"]))
        return stories, f"synthetic_tinystories(n={len(stories)})", True, reason


def build_tokenizer(stories: list[str], vocab_size: int, out_path: Path):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
    )
    tokenizer.train_from_iterator(stories, trainer=trainer)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_path))
    return tokenizer


def encode_corpus(tokenizer, stories: list[str]) -> np.ndarray:
    bos = tokenizer.token_to_id("<bos>")
    eos = tokenizer.token_to_id("<eos>")
    ids = []
    for s in stories:
        enc = tokenizer.encode(s)
        ids.append(bos)
        ids.extend(enc.ids)
        ids.append(eos)
    return np.asarray(ids, dtype=np.int32)


def get_batch(data: torch.Tensor, batch_size: int, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = data.numel() - block_size - 1
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x, y


@torch.no_grad()
def estimate_loss(model: nn.Module, train_data: torch.Tensor, val_data: torch.Tensor,
                  batch_size: int, block_size: int, eval_batches: int) -> tuple[float, float]:
    model.eval()
    losses = {}
    for name, buf in [("train", train_data), ("val", val_data)]:
        total = 0.0
        for _ in range(eval_batches):
            x, y = get_batch(buf, batch_size, block_size)
            _, loss = model(x, y)
            total += float(loss.item())
        losses[name] = total / eval_batches
    model.train()
    return losses["train"], losses["val"]


def train_model(model: TinySLM, train_data: torch.Tensor, val_data: torch.Tensor,
                cfg: dict, label: str) -> tuple[float, float, int, float]:
    t_cfg = cfg["training"]
    m_cfg = cfg["model"]
    batch_size = int(t_cfg["batch_size"])
    block_size = int(m_cfg["block_size"])
    max_iters = int(t_cfg["max_iters"])
    eval_interval = int(t_cfg["eval_interval"])
    eval_batches = int(t_cfg["eval_batches"])
    max_wall_sec = float(t_cfg["max_wall_minutes"]) * 60.0

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(t_cfg["learning_rate"]),
        weight_decay=float(t_cfg["weight_decay"]),
    )

    t0 = time.perf_counter()
    iters_done = 0
    train_loss = float("nan")
    val_loss = float("nan")

    for step in range(1, max_iters + 1):
        x, y = get_batch(train_data, batch_size, block_size)
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(t_cfg["grad_clip"]))
        opt.step()
        iters_done = step

        if step == 1 or step % eval_interval == 0 or step == max_iters:
            train_loss, val_loss = estimate_loss(model, train_data, val_data, batch_size, block_size, eval_batches)
            elapsed = time.perf_counter() - t0
            print(f"[{label}] step {step:4d}/{max_iters} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | elapsed={elapsed:.1f}s")

        if (time.perf_counter() - t0) >= max_wall_sec:
            print(f"[{label}] Reached wall-time cap ({t_cfg['max_wall_minutes']} min) at step {step}")
            break

    elapsed_total = time.perf_counter() - t0
    return train_loss, val_loss, iters_done, elapsed_total


def compute_model_bytes(model: TinySLM, is_ternary: bool) -> dict:
    """Compute exact C-exported memory footprint in bytes."""
    proj_params = 0
    other_params = 0
    for name, module in model.named_modules():
        if isinstance(module, TernaryLinear):
            proj_params += module.weight.numel()
        elif isinstance(module, (nn.Embedding, nn.LayerNorm, nn.Linear)):
            for p in module.parameters(recurse=False):
                other_params += p.numel()

    if is_ternary:
        # 2-bit packed ternary weights (4 weights per byte) + int8 embeddings/head/norms
        proj_bytes = math.ceil(proj_params / 4)
    else:
        # int8 baseline projection weights + int8 embeddings/head/norms
        proj_bytes = proj_params
    other_bytes = other_params
    return {
        "proj_params": proj_params,
        "other_params": other_params,
        "total_params": proj_params + other_params,
        "proj_bytes": proj_bytes,
        "other_bytes": other_bytes,
        "total_bytes": proj_bytes + other_bytes,
    }


def ternary_histogram(model: TinySLM) -> dict[str, int]:
    hist = {-1: 0, 0: 0, 1: 0}
    other = 0
    for module in model.modules():
        if isinstance(module, TernaryLinear):
            w = module.get_quant_weight().detach().cpu().numpy().ravel()
            for val in (-1, 0, 1):
                hist[val] += int(np.sum(w == val))
            other += int(np.sum((w != -1) & (w != 0) & (w != 1)))
    return {
        "neg_one": hist[-1],
        "zero": hist[0],
        "pos_one": hist[1],
        "invalid": other,
    }


def main() -> None:
    cfg_path = Path("slm/configs/tiny_ternary.yaml")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    set_seed(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    out_cfg = cfg["outputs"]
    ckpt_dir = Path(out_cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    Path(out_cfg["model_meta_json"]).parent.mkdir(parents=True, exist_ok=True)

    print("=== Phase 2: Loading Corpus ===")
    stories, dataset_source, fallback_used, fallback_reason = load_corpus(cfg)
    print(f"Dataset source : {dataset_source}")
    print(f"Fallback used  : {fallback_used}")
    if fallback_reason:
        print(f"Fallback reason: {fallback_reason}")

    m_cfg = cfg["model"]
    tok_path = Path(cfg["data"]["tokenizer_path"])
    tokenizer = build_tokenizer(stories, int(m_cfg["vocab_size"]), tok_path)
    actual_vocab_size = tokenizer.get_vocab_size()
    print(f"Tokenizer built: vocab_size={actual_vocab_size} (limit={m_cfg['vocab_size']})")

    all_tokens = encode_corpus(tokenizer, stories)
    split_idx = int(len(all_tokens) * float(cfg["data"]["train_split"]))
    train_tokens = all_tokens[:split_idx]
    val_tokens = all_tokens[split_idx:]
    val_path = Path(cfg["data"]["val_tokens_path"])
    val_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(val_path, val_tokens)
    print(f"Tokens split   : train={len(train_tokens)}, val={len(val_tokens)} (saved to {val_path})")

    train_t = torch.from_numpy(train_tokens.astype(np.int64))
    val_t = torch.from_numpy(val_tokens.astype(np.int64))

    model_kwargs = dict(
        vocab_size=actual_vocab_size,
        block_size=int(m_cfg["block_size"]),
        n_layers=int(m_cfg["n_layers"]),
        d_model=int(m_cfg["d_model"]),
        n_heads=int(m_cfg["n_heads"]),
        d_ff=int(m_cfg["d_ff"]),
        thresh_factor=float(cfg["quantization"]["ternary_threshold_factor"]),
        tie_embeddings=bool(m_cfg["tie_embeddings"]),
    )

    print("\n=== Training Baseline Model (standard weights) ===")
    set_seed(seed)
    baseline_model = TinySLM(**model_kwargs, ternary=False)
    b_train_loss, b_val_loss, b_iters, b_time = train_model(baseline_model, train_t, val_t, cfg, "baseline")

    print("\n=== Training Ternary Model (STE {-1, 0, +1} projections) ===")
    set_seed(seed)
    ternary_model = TinySLM(**model_kwargs, ternary=True)
    t_train_loss, t_val_loss, t_iters, t_time = train_model(ternary_model, train_t, val_t, cfg, "ternary")

    b_ckpt = Path(out_cfg["baseline_ckpt"])
    t_ckpt = Path(out_cfg["ternary_ckpt"])
    torch.save({"model_kwargs": {**model_kwargs, "ternary": False}, "state_dict": baseline_model.state_dict()}, b_ckpt)
    torch.save({"model_kwargs": {**model_kwargs, "ternary": True}, "state_dict": ternary_model.state_dict()}, t_ckpt)

    b_bytes = compute_model_bytes(baseline_model, is_ternary=False)
    t_bytes = compute_model_bytes(ternary_model, is_ternary=True)
    hist = ternary_histogram(ternary_model)
    assert hist["invalid"] == 0, f"Found non-ternary weights: {hist}"

    meta = {
        "seed": seed,
        "dataset_source": dataset_source,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "vocab_size": actual_vocab_size,
        "block_size": int(m_cfg["block_size"]),
        "n_layers": int(m_cfg["n_layers"]),
        "d_model": int(m_cfg["d_model"]),
        "n_heads": int(m_cfg["n_heads"]),
        "d_ff": int(m_cfg["d_ff"]),
        "param_count": b_bytes["total_params"],
        "proj_params": b_bytes["proj_params"],
        "other_params": b_bytes["other_params"],
        "model_bytes_baseline": b_bytes["total_bytes"],
        "model_bytes_ternary": t_bytes["total_bytes"],
        "proj_bytes_baseline": b_bytes["proj_bytes"],
        "proj_bytes_ternary": t_bytes["proj_bytes"],
        "baseline": {
            "train_loss": round(b_train_loss, 6),
            "val_loss": round(b_val_loss, 6),
            "perplexity": round(math.exp(min(b_val_loss, 20.0)), 4),
            "iters": b_iters,
            "train_time_sec": round(b_time, 2),
        },
        "ternary": {
            "train_loss": round(t_train_loss, 6),
            "val_loss": round(t_val_loss, 6),
            "perplexity": round(math.exp(min(t_val_loss, 20.0)), 4),
            "iters": t_iters,
            "train_time_sec": round(t_time, 2),
            "weight_histogram": hist,
        },
        "train_tokens": int(len(train_tokens)),
        "val_tokens": int(len(val_tokens)),
        "total_training_time_sec": round(b_time + t_time, 2),
    }

    meta_path = Path(out_cfg["model_meta_json"])
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("\n=== Phase 2 Training Complete ===")
    print(f"Params         : {meta['param_count']:,} (proj={meta['proj_params']:,}, other={meta['other_params']:,})")
    print(f"Model bytes    : baseline={meta['model_bytes_baseline']:,} B | ternary={meta['model_bytes_ternary']:,} B")
    print(f"Baseline loss  : train={b_train_loss:.4f} val={b_val_loss:.4f} ppl={meta['baseline']['perplexity']:.2f}")
    print(f"Ternary loss   : train={t_train_loss:.4f} val={t_val_loss:.4f} ppl={meta['ternary']['perplexity']:.2f}")
    print(f"Ternary hist   : {hist}")
    print(f"Saved metadata : {meta_path}")


if __name__ == "__main__":
    main()
