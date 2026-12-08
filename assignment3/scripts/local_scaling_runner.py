"""CS336 Assignment 3 Part 2 本地等价训练与预算记账 Runner（PyTorch / RTX 4090）。

对齐官方 A3 规则：
- 同构模型：Pre-RMSNorm + QK-Norm + RoPE + SwiGLU + 无 dropout + SDPA
- 确定性单遍数据流：固定顺序读取 memmap token 文件（无 epoch 重复），固定 2^18 验证集
- 预算与防重：配置校验、SHA-256 去重、超时截断、按真实耗时累计预算并写入 JSONL
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEQ_LEN = 512
N_VAL_TOKENS = 2**18  # 262,144 tokens，与官方设定一致


@dataclass(frozen=True)
class RunConfig:
    # 模型结构
    num_hidden_layers: int = 6
    hidden_size: int = 384
    num_attention_heads: int = 6
    head_dim: int = 64
    intermediate_size: int = 1024
    vocab_size: int = 10_000
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    tie_word_embeddings: bool = False
    dtype: str = "bfloat16"

    # 优化器与学习率调度（AdamW + Warmup-Cosine）
    peak_lr: float = 1e-3
    final_lr_frac: float = 0.1
    warmup_frac: float = 0.05
    init_lr: float = 0.0
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip_norm: float = 1.0

    # 训练与评估预算
    train_batch_size: int = 32
    grad_accum_steps: int = 1
    val_batch_size: int = 32
    n_evals: int = 4
    total_train_tokens: int = 2_097_152  # 128 steps * 32 * 512
    max_runtime_seconds: float = 30.0
    model_seed: int = 0
    tag: str = ""

    def validate(self) -> None:
        if self.hidden_size != self.num_attention_heads * self.head_dim:
            raise ValueError("hidden_size must equal num_attention_heads * head_dim")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        if self.intermediate_size < self.hidden_size:
            raise ValueError("intermediate_size must be >= hidden_size")
        if self.dtype not in ("bfloat16", "float32"):
            raise ValueError(f"unsupported dtype: {self.dtype}")
        if self.train_batch_size % self.grad_accum_steps != 0:
            raise ValueError("train_batch_size must be divisible by grad_accum_steps")
        tokens_per_step = SEQ_LEN * self.train_batch_size
        if self.total_train_tokens % tokens_per_step != 0:
            raise ValueError("total_train_tokens must be divisible by 512 * train_batch_size")
        total_steps = self.total_train_tokens // tokens_per_step
        if total_steps % self.n_evals != 0:
            raise ValueError("total_optimizer_steps must be divisible by n_evals")
        if N_VAL_TOKENS % (SEQ_LEN * self.val_batch_size) != 0:
            raise ValueError("N_VAL_TOKENS must be divisible by 512 * val_batch_size")
        if self.max_runtime_seconds < 1.0:
            raise ValueError("max_runtime_seconds must be >= 1.0")

    @property
    def tokens_per_step(self) -> int:
        return SEQ_LEN * self.train_batch_size

    @property
    def total_steps(self) -> int:
        return self.total_train_tokens // self.tokens_per_step

    @property
    def steps_per_eval(self) -> int:
        return self.total_steps // self.n_evals

    def config_hash(self) -> str:
        payload = asdict(self)
        payload.pop("tag", None)
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def precompute_rope(seq_len: int, head_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(positions, freqs)  # (seq_len, head_dim/2)
    return torch.cos(angles)[None, None, :, :], torch.sin(angles)[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    x_f32 = x.float()
    x1, x2 = x_f32[..., ::2], x_f32[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2).to(x.dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: RunConfig):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, eps=cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)

        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(attn.transpose(1, 2).contiguous().view(bsz, seq_len, dim))


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: RunConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: RunConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = CausalSelfAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class ScalingCausalLM(nn.Module):
    def __init__(self, cfg: RunConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = None if cfg.tie_word_embeddings else nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, cos, sin)
        h = self.norm(h)
        if self.lm_head is None:
            return F.linear(h, self.embed_tokens.weight)
        return self.lm_head(h)

    def param_counts(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed_tokens.weight.numel()
        lm_head = 0 if self.lm_head is None else self.lm_head.weight.numel()
        return {
            "total_params": total,
            "non_emb_params_exact": total - emb - lm_head,
            "non_emb_params_12nd2": 12 * self.cfg.num_hidden_layers * (self.cfg.hidden_size**2),
        }


def get_lr(step: int, cfg: RunConfig) -> float:
    """Warmup-Cosine 学习率调度。"""
    total_steps = cfg.total_steps
    warmup_steps = int(total_steps * cfg.warmup_frac)
    end_lr = cfg.peak_lr * cfg.final_lr_frac

    if warmup_steps > 0 and step < warmup_steps:
        return cfg.init_lr + (cfg.peak_lr - cfg.init_lr) * (step / warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return end_lr + (cfg.peak_lr - end_lr) * cosine


def get_sequential_batch(
    tokens: np.ndarray,
    token_offset: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按固定顺序切出 (B, SEQ_LEN) 输入和右移 1 位的标签。"""
    span = batch_size * SEQ_LEN
    chunk = np.asarray(tokens[token_offset : token_offset + span + 1], dtype=np.int64)
    x = torch.from_numpy(chunk[:-1].reshape(batch_size, SEQ_LEN)).to(device, non_blocking=True)
    y = torch.from_numpy(chunk[1:].reshape(batch_size, SEQ_LEN)).to(device, non_blocking=True)
    return x, y


@torch.no_grad()
def evaluate_val_loss(
    model: ScalingCausalLM,
    val_tokens: np.ndarray,
    val_batch_size: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    amp_dtype: torch.dtype,
    device: torch.device,
) -> float:
    model.eval()
    n_batches = N_VAL_TOKENS // (val_batch_size * SEQ_LEN)
    total_loss = 0.0
    for i in range(n_batches):
        offset = i * val_batch_size * SEQ_LEN
        x, y = get_sequential_batch(val_tokens, offset, val_batch_size, device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
            logits = model(x, cos, sin)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        total_loss += float(loss.item())
    model.train()
    return total_loss / n_batches


def load_ledger(ledger_path: Path) -> list[dict[str, Any]]:
    if not ledger_path.exists():
        return []
    records = []
    with ledger_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def compute_budget(records: list[dict[str, Any]], total_budget_seconds: float) -> dict[str, float]:
    used = sum(float(r["billed_seconds"]) for r in records)
    return {
        "used_seconds": used,
        "remaining_seconds": total_budget_seconds - used,
        "total_budget_seconds": total_budget_seconds,
    }


def run_single_experiment(
    cfg: RunConfig,
    train_tokens: np.ndarray,
    val_tokens: np.ndarray,
    mode: str,
    ledger_path: Path,
    total_budget_seconds: float,
) -> dict[str, Any]:
    cfg.validate()
    if cfg.total_train_tokens + 1 > len(train_tokens):
        raise ValueError(f"total_train_tokens ({cfg.total_train_tokens}) exceeds train dataset ({len(train_tokens)})")
    if N_VAL_TOKENS + 1 > len(val_tokens):
        raise ValueError(f"N_VAL_TOKENS ({N_VAL_TOKENS}) exceeds val dataset ({len(val_tokens)})")

    cfg_hash = cfg.config_hash()
    records = load_ledger(ledger_path) if mode == "budget" else []

    if mode == "budget":
        if any(r.get("config_hash") == cfg_hash for r in records):
            raise RuntimeError(f"Duplicate config_hash={cfg_hash}; already exists in {ledger_path}")
        budget = compute_budget(records, total_budget_seconds)
        if cfg.max_runtime_seconds > budget["remaining_seconds"]:
            raise RuntimeError(
                f"Insufficient budget: requested {cfg.max_runtime_seconds:.1f}s, "
                f"remaining {budget['remaining_seconds']:.1f}s"
            )

    device = torch.device("cuda")
    torch.manual_seed(cfg.model_seed)
    torch.cuda.manual_seed_all(cfg.model_seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.cuda.reset_peak_memory_stats(device)

    amp_dtype = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float32
    model = ScalingCausalLM(cfg).to(device)
    params = model.param_counts()
    cos, sin = precompute_rope(SEQ_LEN, cfg.head_dim, cfg.rope_theta, device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.peak_lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
        fused=True,
    )

    init_val_loss = evaluate_val_loss(model, val_tokens, cfg.val_batch_size, cos, sin, amp_dtype, device)

    torch.cuda.synchronize(device)
    start_time = time.perf_counter()

    val_losses: list[float] = []
    tokens_seen = 0
    status = "completed"
    steps_per_eval = cfg.steps_per_eval

    model.train()
    for step in range(cfg.total_steps):
        lr = get_lr(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        micro_bs = cfg.train_batch_size // cfg.grad_accum_steps
        micro_tokens = micro_bs * SEQ_LEN
        for _ in range(cfg.grad_accum_steps):
            x, y = get_sequential_batch(train_tokens, tokens_seen, micro_bs, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                logits = model(x, cos, sin)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)) / cfg.grad_accum_steps
            loss.backward()
            tokens_seen += micro_tokens
        if cfg.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
        optimizer.step()

        if (step + 1) % steps_per_eval == 0:
            vl = evaluate_val_loss(model, val_tokens, cfg.val_batch_size, cos, sin, amp_dtype, device)
            val_losses.append(round(vl, 6))

        elapsed = time.perf_counter() - start_time
        if elapsed > cfg.max_runtime_seconds:
            status = "timeout"
            break

    torch.cuda.synchronize(device)
    actual_seconds = time.perf_counter() - start_time
    billed_seconds = (
        cfg.max_runtime_seconds
        if status == "timeout"
        else min(max(1.0, actual_seconds), cfg.max_runtime_seconds)
    )
    peak_mem_gb = torch.cuda.max_memory_allocated(device) / (1024**3)

    result = {
        "experiment_id": len(records) + 1 if mode == "budget" else 0,
        "mode": mode,
        "config_hash": cfg_hash,
        "status": status,
        "config": asdict(cfg),
        **params,
        "tokens_seen": tokens_seen,
        "flops_6nd_exact": 6.0 * params["non_emb_params_exact"] * tokens_seen,
        "flops_6nd_12nd2": 6.0 * params["non_emb_params_12nd2"] * tokens_seen,
        "used_runtime_seconds": round(actual_seconds, 3),
        "billed_seconds": round(billed_seconds, 3),
        "tokens_per_sec": round(tokens_seen / max(actual_seconds, 1e-6), 1),
        "peak_mem_gb": round(peak_mem_gb, 3),
        "init_val_loss": round(init_val_loss, 6),
        "val_losses": val_losses,
        "final_val_loss": val_losses[-1] if (status == "completed" and val_losses) else None,
    }

    if mode in ("budget", "final"):
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")

    del model, optimizer, cos, sin
    torch.cuda.empty_cache()

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="CS336 A3 Part 2 Local Equivalent Runner")
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--val-data", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, default=Path("outputs/experiments.jsonl"))
    parser.add_argument("--mode", choices=["smoke", "budget", "final"], default="smoke")
    parser.add_argument("--total-budget-seconds", type=float, default=900.0)
    parser.add_argument("--config", type=Path, default=None, help="JSON 文件（单个配置对象或配置列表）")
    parser.add_argument("--show-budget", action="store_true")
    args = parser.parse_args()

    if args.show_budget:
        records = load_ledger(args.ledger)
        print(json.dumps(compute_budget(records, args.total_budget_seconds), indent=2))
        return

    train_tokens = np.load(args.train_data, mmap_mode="r")
    val_tokens = np.load(args.val_data, mmap_mode="r")

    if args.config is None:
        configs = [RunConfig(tag="smoke_default")]
    else:
        raw = json.loads(args.config.read_text(encoding="utf-8"))
        raw_list = raw if isinstance(raw, list) else [raw]
        valid_fields = {f.name for f in dataclasses.fields(RunConfig)}
        configs = [RunConfig(**{k: v for k, v in item.items() if k in valid_fields}) for item in raw_list]

    for idx, cfg in enumerate(configs, 1):
        res = run_single_experiment(
            cfg=cfg,
            train_tokens=train_tokens,
            val_tokens=val_tokens,
            mode=args.mode,
            ledger_path=args.ledger,
            total_budget_seconds=args.total_budget_seconds,
        )
        print(
            f"[{idx}/{len(configs)}] status={res['status']} tag={cfg.tag} "
            f"N_non_emb={res['non_emb_params_exact'] / 1e6:.2f}M "
            f"D={res['tokens_seen'] / 1e6:.2f}M "
            f"time={res['used_runtime_seconds']:.2f}s "
            f"tok/s={res['tokens_per_sec']:.0f} "
            f"mem={res['peak_mem_gb']:.2f}GB "
            f"val_loss: {res['init_val_loss']:.3f} -> {res['val_losses']}"
        )

    if args.mode == "budget":
        records = load_ledger(args.ledger)
        b = compute_budget(records, args.total_budget_seconds)
        print(
            f"\nBudget summary: used={b['used_seconds']:.1f}s / "
            f"{b['total_budget_seconds']:.1f}s (remaining={b['remaining_seconds']:.1f}s)"
        )


if __name__ == "__main__":
    main()
