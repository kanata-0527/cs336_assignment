"""本地多卡 DDP 语言模型训练与固定窗口配对验证脚本。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cs336_basics.data import get_batch
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import get_cosine_lr


def file_sha256_prefix(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def get_fixed_val_windows(
    val_data: np.ndarray,
    batch_size: int,
    eval_iters: int,
    context_length: int,
    eval_seed: int = 12345,
) -> list[torch.Tensor]:
    """使用独立 RNG 预先固定验证窗口起点，保证多组实验在同一批验证样本上评估。"""
    gen = torch.Generator().manual_seed(eval_seed)
    max_start = len(val_data) - context_length - 1
    return [torch.randint(0, max_start, (batch_size,), generator=gen) for _ in range(eval_iters)]


@torch.no_grad()
def estimate_val_loss_paired(
    model: torch.nn.Module,
    val_data: np.ndarray,
    val_windows: list[torch.Tensor],
    device: str,
    context_length: int,
) -> float:
    model.eval()
    losses = torch.zeros(len(val_windows), device=device)
    for k, starts in enumerate(val_windows):
        x = torch.stack([torch.from_numpy(val_data[i : i + context_length].astype(np.int64)) for i in starts])
        y = torch.stack([torch.from_numpy(val_data[i + 1 : i + 1 + context_length].astype(np.int64)) for i in starts])
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses[k] = loss.item()
    model.train()
    return float(losses.mean().item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-bin", type=Path, required=True)
    parser.add_argument("--valid-bin", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--d-model", type=int, default=768)
    parser.add_argument("--d-ff", type=int, default=2048)
    parser.add_argument("--num-heads", type=int, default=12)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--train-batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--train-steps", type=int, default=400)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-iterations", type=int, default=50)
    parser.add_argument("--eval-seed", type=int, default=12345)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    is_ddp = int(os.environ.get("RANK", -1)) != -1
    if is_ddp:
        init_process_group(backend="nccl")
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        device = f"cuda:{local_rank}"
        torch.cuda.set_device(device)
        is_master = rank == 0
    else:
        rank, world_size, device, is_master = 0, 1, "cuda:0", True

    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    train_data = np.memmap(args.train_bin, dtype=np.uint16, mode="r")
    val_data = np.memmap(args.valid_bin, dtype=np.uint16, mode="r")
    val_windows = (
        get_fixed_val_windows(val_data, args.eval_batch_size, args.eval_iterations, args.context_length, args.eval_seed)
        if is_master
        else []
    )

    model = BasicsTransformerLM(
        vocab_size=50257,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        rope_theta=10000.0,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    if not args.no_compile:
        model = torch.compile(model)
    if is_ddp:
        model = DDP(model, device_ids=[int(os.environ["LOCAL_RANK"])])

    # 仅对二维及以上权重启用 weight decay，norm/bias 不做衰减
    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
    optim_groups = [
        {"params": [p for p in param_dict.values() if p.dim() >= 2], "weight_decay": 0.1},
        {"params": [p for p in param_dict.values() if p.dim() < 2], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(optim_groups, lr=args.lr, betas=(0.9, 0.98), eps=1e-9, fused=True)

    tokens_per_step = world_size * args.train_batch_size * args.context_length
    warmup_iters = max(1, int(args.train_steps * 0.03))
    eval_history: list[dict[str, float]] = []

    if is_master:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[start] train_bin={args.train_bin.name} ({len(train_data)/1e6:.2f}M tok) "
            f"params={n_params/1e6:.2f}M world_size={world_size} tok/step={tokens_per_step}",
            flush=True,
        )

    t0 = time.perf_counter()
    for step in range(args.train_steps):
        # Warmup + Cosine 学习率调度
        lr = get_cosine_lr(
            step,
            max_learning_rate=args.lr,
            min_learning_rate=args.lr * 0.1,
            warmup_iters=warmup_iters,
            cosine_cycle_iters=args.train_steps,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data, batch_size=args.train_batch_size, context_length=args.context_length, device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        is_eval_step = ((step + 1) % args.eval_interval == 0) or (step + 1 == args.train_steps)
        if is_master and is_eval_step:
            raw_model = model.module if is_ddp else model
            val_loss = estimate_val_loss_paired(raw_model, val_data, val_windows, device, args.context_length)
            elapsed = time.perf_counter() - t0
            ppl = math.exp(min(val_loss, 20.0))
            eval_history.append(
                {
                    "step": step + 1,
                    "tokens_seen": (step + 1) * tokens_per_step,
                    "train_loss": round(float(loss.item()), 4),
                    "val_loss": round(val_loss, 4),
                    "val_ppl": round(ppl, 2),
                    "elapsed_sec": round(elapsed, 1),
                }
            )
            print(
                f"  step={step+1:4d}/{args.train_steps} tokens={(step+1)*tokens_per_step/1e6:5.1f}M "
                f"train_loss={loss.item():.4f} val_loss={val_loss:.4f} val_ppl={ppl:.2f} elapsed={elapsed:.1f}s",
                flush=True,
            )

    if is_master:
        summary = {
            "train_bin": str(args.train_bin),
            "train_bin_sha256": file_sha256_prefix(args.train_bin),
            "valid_bin": str(args.valid_bin),
            "valid_bin_sha256": file_sha256_prefix(args.valid_bin),
            "eval_seed": args.eval_seed,
            "train_bin_tokens": int(len(train_data)),
            "params": n_params,
            "world_size": world_size,
            "train_steps": args.train_steps,
            "tokens_per_step": tokens_per_step,
            "best_val_loss": min(e["val_loss"] for e in eval_history),
            "final_val_loss": eval_history[-1]["val_loss"],
            "final_val_ppl": eval_history[-1]["val_ppl"],
            "total_seconds": round(time.perf_counter() - t0, 1),
            "eval_history": eval_history,
        }
        (args.out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(
            f"[done] {args.train_bin.name}: final_val_loss={summary['final_val_loss']:.4f} "
            f"(ppl={summary['final_val_ppl']:.2f}), best={summary['best_val_loss']:.4f}, time={summary['total_seconds']:.1f}s",
            flush=True,
        )

    if is_ddp:
        destroy_process_group()


if __name__ == "__main__":
    main()
