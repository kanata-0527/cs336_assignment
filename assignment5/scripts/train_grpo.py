"""Phase 3-5: 双 GPU (PyTorch Training + vLLM Inference) GRPO 及变体统一训练脚本。"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cs336_alignment.grpo import (
    compute_group_normalized_rewards,
    compute_rollout_rewards,
    get_response_log_probs,
    grpo_train_step,
    tokenize_prompt_and_output,
)
from cs336_alignment.profiling import ExperimentLogger, StepProfiler, query_gpu_stats
from cs336_alignment.prompts_utils import (
    classify_response_category,
    format_prompt,
    get_reward_fn,
    get_sampling_params,
    load_gsm8k_dataset,
    parse_extracted_answer,
)
from cs336_alignment.vllm_utils import VLLMServer

ALGORITHM_PRESETS: dict[str, dict[str, Any]] = {
    "grpo": {
        "baseline": "mean",
        "advantage_normalizer": "std",
        "loss_normalization": "sequence",
        "importance_reweighting_method": "none",
        "rollout_batch_size": 256,
        "train_batch_size": 256,
        "gradient_accumulation_steps": 32,
    },
    "grpo_constant": {
        "baseline": "mean",
        "advantage_normalizer": "std",
        "loss_normalization": "constant",
        "importance_reweighting_method": "none",
        "rollout_batch_size": 256,
        "train_batch_size": 256,
        "gradient_accumulation_steps": 32,
    },
    "dr_grpo": {
        "baseline": "mean",
        "advantage_normalizer": "none",
        "loss_normalization": "constant",
        "importance_reweighting_method": "none",
        "rollout_batch_size": 256,
        "train_batch_size": 256,
        "gradient_accumulation_steps": 32,
    },
    "rft": {
        "baseline": "none",
        "advantage_normalizer": "none",
        "loss_normalization": "constant",
        "importance_reweighting_method": "none",
        "rollout_batch_size": 256,
        "train_batch_size": 256,
        "gradient_accumulation_steps": 32,
    },
    "maxrl": {
        "baseline": "mean",
        "advantage_normalizer": "mean",
        "loss_normalization": "constant",
        "importance_reweighting_method": "none",
        "rollout_batch_size": 256,
        "train_batch_size": 256,
        "gradient_accumulation_steps": 32,
    },
    "offpolicy_naive": {
        "baseline": "mean",
        "advantage_normalizer": "std",
        "loss_normalization": "sequence",
        "importance_reweighting_method": "none",
        "rollout_batch_size": 256,
        "train_batch_size": 8,
        "gradient_accumulation_steps": 1,
    },
    "offpolicy_noclip": {
        "baseline": "mean",
        "advantage_normalizer": "std",
        "loss_normalization": "sequence",
        "importance_reweighting_method": "noclip",
        "rollout_batch_size": 256,
        "train_batch_size": 8,
        "gradient_accumulation_steps": 1,
    },
    "offpolicy_clip": {
        "baseline": "mean",
        "advantage_normalizer": "std",
        "loss_normalization": "sequence",
        "importance_reweighting_method": "grpo",
        "cliprange": 0.2,
        "rollout_batch_size": 256,
        "train_batch_size": 8,
        "gradient_accumulation_steps": 1,
    },
    "offpolicy_gspo": {
        "baseline": "mean",
        "advantage_normalizer": "std",
        "loss_normalization": "sequence",
        "importance_reweighting_method": "gspo",
        "cliprange": 3e-4,
        "rollout_batch_size": 256,
        "train_batch_size": 8,
        "gradient_accumulation_steps": 1,
    },
}


def resolve_policy_device(train_gpu: int) -> str:
    """将物理 GPU 编号安全映射为当前进程内的 PyTorch device 字符串。"""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd:
        visible = [x.strip() for x in cvd.split(",") if x.strip()]
        if str(train_gpu) not in visible:
            raise ValueError(
                f"train_gpu={train_gpu} is not in CUDA_VISIBLE_DEVICES={cvd}. "
                "Please include both train_gpu and vllm_gpu or unset CUDA_VISIBLE_DEVICES."
            )
        return f"cuda:{visible.index(str(train_gpu))}"
    return f"cuda:{train_gpu}"


def load_policy_and_tokenizer(model_path: str, device: str):
    """加载 BF16 策略模型与分词器；未装 flash_attn 时自动回退到 PyTorch 原生 sdpa。"""
    if device == "cpu":
        attn_impl = "eager"
        dtype = torch.float32
    elif importlib.util.find_spec("flash_attn") is not None:
        attn_impl = "flash_attention_2"
        dtype = torch.bfloat16
    else:
        attn_impl = "sdpa"
        dtype = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map=device,
        torch_dtype=dtype,
        attn_implementation=attn_impl,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer, attn_impl


@torch.no_grad()
def compute_old_log_probs_batched(
    model: torch.nn.Module,
    repeated_prompts: list[str],
    rollout_responses: list[str],
    tokenizer,
    device: str,
    batch_size: int = 16,
) -> torch.Tensor:
    """在参数更新前一次性计算旧策略 pi_0 的逐 token 对数概率 (B*G, S)。"""
    tokenized = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)
    input_ids_all = tokenized["input_ids"]
    labels_all = tokenized["labels"]
    n = input_ids_all.shape[0]
    was_training = model.training
    model.eval()

    chunks: list[torch.Tensor] = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        out = get_response_log_probs(
            model=model,
            input_ids=input_ids_all[start:end].to(device, non_blocking=True),
            labels=labels_all[start:end].to(device, non_blocking=True),
            return_token_entropy=False,
        )
        chunks.append(out["log_probs"].detach().cpu())

    if was_training:
        model.train()
    return torch.cat(chunks, dim=0)


def run_validation(
    server: VLLMServer,
    val_examples: list,
    prompt_name: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    eval_batch_size: int,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """在验证集上批量生成并计算准确率、格式分和平均回复长度。"""
    prompts = [format_prompt(prompt_name, ex.question) for ex in val_examples]
    sampling_params = get_sampling_params(
        prompt_name=prompt_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        n=1,
        seed=seed,
    )
    reward_fn = get_reward_fn(prompt_name)
    completions = server.generate_completions(prompts=prompts, sampling_params=sampling_params, batch_size=eval_batch_size)

    tot_r = 0.0
    fmt_r = 0.0
    ans_r = 0.0
    tot_tok = 0
    samples: list[dict[str, Any]] = []

    for i, (ex, comp) in enumerate(zip(val_examples, completions)):
        scores = reward_fn(comp.text, ex.ground_truth)
        r = float(scores["reward"])
        fr = float(scores.get("format_reward", 0.0))
        ar = float(scores.get("answer_reward", r))
        tlen = len(comp.token_ids) if comp.token_ids else len(comp.text.split())
        tot_r += r
        fmt_r += fr
        ans_r += ar
        tot_tok += tlen
        if i < 16:
            samples.append(
                {
                    "idx": i,
                    "question": ex.question,
                    "ground_truth": ex.ground_truth,
                    "response": comp.text,
                    "parsed_answer": parse_extracted_answer(prompt_name, comp.text),
                    "reward": r,
                    "format_reward": fr,
                    "answer_reward": ar,
                    "category": classify_response_category(fr, ar),
                    "response_tokens": tlen,
                }
            )

    n = max(1, len(val_examples))
    metrics = {
        "val_reward": round(tot_r / n, 4),
        "val_format_reward": round(fmt_r / n, 4),
        "val_answer_accuracy": round(ans_r / n, 4),
        "val_avg_response_len": round(tot_tok / n, 2),
        "val_generated_tokens": tot_tok,
    }
    return metrics, samples


def save_checkpoint(
    ckpt_dir: Path,
    model: torch.nn.Module,
    tokenizer,
    optimizer: torch.optim.Optimizer,
    step: int,
    optimizer_steps: int,
    cumulative_wall_time_s: float,
    rng_state: Any,
) -> None:
    """保存可断点续训的权重与优化器状态。"""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model_dir = ckpt_dir / "policy"
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    torch.save(
        {
            "step": step,
            "optimizer_steps": optimizer_steps,
            "cumulative_wall_time_s": cumulative_wall_time_s,
            "optimizer_state_dict": optimizer.state_dict(),
            "python_rng_state": rng_state,
            "torch_rng_state": torch.get_rng_state(),
        },
        ckpt_dir / "trainer_state.pt",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Dual-GPU GRPO / Variants / Off-policy RL trainer.")
    p.add_argument("--preset", type=str, default="grpo", choices=list(ALGORITHM_PRESETS))
    p.add_argument("--model-path", type=str, required=True)
    p.add_argument("--train-data", type=Path, default=Path("data/gsm8k/train.jsonl"))
    p.add_argument("--val-data", type=Path, default=Path("data/gsm8k/test.jsonl"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--run-name", type=str, default=None)

    # 双卡设备与端口（避免硬编码卡号与默认 8000 端口冲突）
    p.add_argument("--train-gpu", type=int, required=True)
    p.add_argument("--vllm-gpu", type=int, required=True)
    p.add_argument("--vllm-port", type=int, default=18005)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)

    # 核心超参数（对齐官方 Section 4.3）
    p.add_argument("--prompt-name", type=str, default="r1_zero", choices=["question_only", "r1_zero", "r1_zero_three_shot"])
    p.add_argument("--n-train-examples", type=int, default=6400)
    p.add_argument("--n-val-examples", type=int, default=1024)
    p.add_argument("--num-rollout-steps", type=int, default=200)
    p.add_argument("--eval-interval", type=int, default=10)
    p.add_argument("--log-rollouts-interval", type=int, default=40)
    p.add_argument("--checkpoint-interval", type=int, default=50)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--rollout-batch-size", type=int, default=None)
    p.add_argument("--train-batch-size", type=int, default=None)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--gradient-accumulation-steps", type=int, default=None)
    p.add_argument("--old-log-probs-batch-size", type=int, default=16)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--sampling-temperature", type=float, default=1.0)
    p.add_argument("--sampling-top-p", type=float, default=1.0)
    p.add_argument("--sampling-max-tokens", type=int, default=512)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)

    # 算法开关（可覆盖 preset）
    p.add_argument("--baseline", type=str, default=None, choices=["mean", "none"])
    p.add_argument("--advantage-normalizer", type=str, default=None, choices=["std", "none", "mean"])
    p.add_argument("--advantage-eps", type=float, default=1e-6)
    p.add_argument("--loss-normalization", type=str, default=None, choices=["sequence", "constant"])
    p.add_argument("--normalization-constant", type=int, default=None)
    p.add_argument("--importance-reweighting-method", type=str, default=None, choices=["none", "noclip", "grpo", "gspo"])
    p.add_argument("--cliprange", type=float, default=None)

    # 日志、断点续训与资源监控
    p.add_argument("--resume-from", type=Path, default=None)
    p.add_argument("--wandb-mode", type=str, default="offline", choices=["online", "offline", "disabled"])
    p.add_argument("--wandb-project", type=str, default="cs336-a5-grpo")
    p.add_argument("--query-gpu-util", action="store_true", help="Poll nvidia-smi once per step for utilization")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.train_gpu == args.vllm_gpu:
        raise ValueError(f"train_gpu ({args.train_gpu}) and vllm_gpu ({args.vllm_gpu}) must be distinct GPUs.")

    preset = ALGORITHM_PRESETS[args.preset]
    baseline = args.baseline or preset["baseline"]
    advantage_normalizer = args.advantage_normalizer or preset["advantage_normalizer"]
    loss_normalization = args.loss_normalization or preset["loss_normalization"]
    importance_method = args.importance_reweighting_method or preset["importance_reweighting_method"]
    cliprange = args.cliprange if args.cliprange is not None else preset.get("cliprange")
    rollout_batch_size = args.rollout_batch_size or preset["rollout_batch_size"]
    train_batch_size = args.train_batch_size or preset["train_batch_size"]
    grad_accum = args.gradient_accumulation_steps or preset["gradient_accumulation_steps"]

    if rollout_batch_size % args.group_size != 0:
        raise ValueError("rollout_batch_size must be divisible by group_size")
    if rollout_batch_size % train_batch_size != 0:
        raise ValueError("rollout_batch_size must be divisible by train_batch_size")

    norm_const = args.normalization_constant
    if loss_normalization == "constant" and norm_const is None:
        # 对齐官方 Dr. GRPO 约定：Z = train_batch_size * max_generation_length
        norm_const = train_batch_size * args.sampling_max_tokens

    n_prompts_per_step = rollout_batch_size // args.group_size
    n_train_updates_per_rollout = rollout_batch_size // train_batch_size
    is_off_policy = n_train_updates_per_rollout > 1

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = random.Random(args.seed)

    model_path = str(Path(args.model_path).expanduser())
    load_path = str(args.resume_from / "policy") if args.resume_from is not None else model_path
    policy_device = resolve_policy_device(args.train_gpu)

    train_examples = load_gsm8k_dataset(args.train_data, max_examples=args.n_train_examples)
    val_examples = load_gsm8k_dataset(args.val_data, max_examples=args.n_val_examples)
    reward_fn = get_reward_fn(args.prompt_name)

    run_name = args.run_name or f"{args.preset}_{args.prompt_name}_lr{args.learning_rate:g}_s{args.seed}"
    model, tokenizer, attn_impl = load_policy_and_tokenizer(load_path, policy_device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    start_step = 0
    optimizer_steps = 0
    cumulative_wall_time_s = 0.0
    if args.resume_from is not None:
        state = torch.load(args.resume_from / "trainer_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        start_step = int(state["step"])
        optimizer_steps = int(state["optimizer_steps"])
        cumulative_wall_time_s = float(state["cumulative_wall_time_s"])
        rng.setstate(state["python_rng_state"])
        torch.set_rng_state(state["torch_rng_state"])
        print(f"[resume] Restored from {args.resume_from} at rollout_step={start_step}", flush=True)

    config = {
        "preset": args.preset,
        "run_name": run_name,
        "model_path": model_path,
        "attn_implementation": attn_impl,
        "train_gpu": args.train_gpu,
        "vllm_gpu": args.vllm_gpu,
        "vllm_port": args.vllm_port,
        "prompt_name": args.prompt_name,
        "n_train_examples": len(train_examples),
        "n_val_examples": len(val_examples),
        "num_rollout_steps": args.num_rollout_steps,
        "learning_rate": args.learning_rate,
        "rollout_batch_size": rollout_batch_size,
        "train_batch_size": train_batch_size,
        "group_size": args.group_size,
        "gradient_accumulation_steps": grad_accum,
        "n_train_updates_per_rollout": n_train_updates_per_rollout,
        "baseline": baseline,
        "advantage_normalizer": advantage_normalizer,
        "advantage_eps": args.advantage_eps,
        "loss_normalization": loss_normalization,
        "normalization_constant": norm_const,
        "importance_reweighting_method": importance_method,
        "cliprange": cliprange,
        "sampling_temperature": args.sampling_temperature,
        "sampling_top_p": args.sampling_top_p,
        "sampling_max_tokens": args.sampling_max_tokens,
        "max_grad_norm": args.max_grad_norm,
        "seed": args.seed,
    }
    logger = ExperimentLogger(
        out_dir=args.out_dir,
        run_name=run_name,
        config=config,
        wandb_mode=args.wandb_mode,
        wandb_project=args.wandb_project,
    )

    # 启动独立物理 GPU 与独立端口上的 vLLM 推理服务，并建立 NCCL 权重同步组
    server = VLLMServer(
        model_id=model_path,
        port=args.vllm_port,
        gpu=args.vllm_gpu,
        seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    print(
        f"[init] run={run_name} train_gpu={args.train_gpu} ({policy_device}) "
        f"vllm_gpu={args.vllm_gpu} port={args.vllm_port} attn={attn_impl}",
        flush=True,
    )
    server.start()
    profiler = StepProfiler(device=policy_device)
    best_val_acc = -1.0

    try:
        server.init_weight_sync(policy_device=policy_device)
        # 确保初始评估与首轮采样权重完全同步（尤其在 resume 场景下）
        server.sync_policy_weights(model)

        # Step 0 初始验证（记录训练前的基线准确率与样本）
        if start_step == 0:
            t_val0 = time.perf_counter()
            val_metrics, val_samples = run_validation(
                server=server,
                val_examples=val_examples,
                prompt_name=args.prompt_name,
                temperature=args.sampling_temperature,
                top_p=args.sampling_top_p,
                max_tokens=args.sampling_max_tokens,
                seed=args.seed,
                eval_batch_size=args.eval_batch_size,
            )
            val_sec = round(time.perf_counter() - t_val0, 4)
            best_val_acc = max(best_val_acc, val_metrics["val_answer_accuracy"])
            logger.log_metrics(
                {
                    "step": 0,
                    "optimizer_steps": 0,
                    "cumulative_wall_time_s": 0.0,
                    "time_validation_s": val_sec,
                    **val_metrics,
                },
                step=0,
            )
            logger.log_rollouts(0, val_samples)
            print(
                f"  [step 000] val_acc={val_metrics['val_answer_accuracy']:.4f} "
                f"val_fmt={val_metrics['val_format_reward']:.4f} "
                f"avg_len={val_metrics['val_avg_response_len']:.1f} ({val_sec:.1f}s)",
                flush=True,
            )

        for step in range(start_step + 1, args.num_rollout_steps + 1):
            profiler.reset()
            torch.cuda.reset_peak_memory_stats(policy_device)

            # 1. 权重同步（首轮刚同步过，后续每轮前先将最新 policy 权重推送到 vLLM）
            if step > start_step + 1:
                with profiler.cpu_section("weight_sync"):
                    server.sync_policy_weights(model)

            # 2. 抽样 B 道题并由 vLLM 每题生成 G 条 rollout
            batch_examples = rng.sample(train_examples, k=n_prompts_per_step)
            prompts = [format_prompt(args.prompt_name, ex.question) for ex in batch_examples]
            sampling_params = get_sampling_params(
                prompt_name=args.prompt_name,
                temperature=args.sampling_temperature,
                top_p=args.sampling_top_p,
                max_tokens=args.sampling_max_tokens,
                n=args.group_size,
                seed=args.seed + step,
            )
            with profiler.cpu_section("rollout"):
                completions = server.generate_completions(prompts=prompts, sampling_params=sampling_params)

            repeated_prompts = [p for p in prompts for _ in range(args.group_size)]
            repeated_ground_truths = [ex.ground_truth for ex in batch_examples for _ in range(args.group_size)]
            rollout_responses = [c.text for c in completions]
            generated_tokens = sum(len(c.token_ids) if c.token_ids else len(c.text.split()) for c in completions)
            train_avg_resp_len = generated_tokens / max(1, len(completions))

            # 3. 统一在整批 256 条上计算 Reward 与组内 Advantage，防止 Off-policy 切分破坏 Group
            with profiler.cpu_section("reward"):
                raw_rewards, reward_meta = compute_rollout_rewards(
                    reward_fn=reward_fn,
                    rollout_responses=rollout_responses,
                    repeated_ground_truths=repeated_ground_truths,
                )
            with profiler.cpu_section("advantage"):
                advantages, adv_meta = compute_group_normalized_rewards(
                    raw_rewards=raw_rewards,
                    group_size=args.group_size,
                    baseline=baseline,
                    advantage_eps=args.advantage_eps,
                    advantage_normalizer=advantage_normalizer,
                )

            # 4. Off-policy 需要先在更新前计算旧策略 log pi_0
            old_log_probs_full: torch.Tensor | None = None
            if importance_method != "none":
                with profiler.cuda_section("old_log_probs"):
                    old_log_probs_full = compute_old_log_probs_batched(
                        model=model,
                        repeated_prompts=repeated_prompts,
                        rollout_responses=rollout_responses,
                        tokenizer=tokenizer,
                        device=policy_device,
                        batch_size=args.old_log_probs_batch_size,
                    )

            # 5. 参数更新：On-policy 走 1 步；Off-policy 按 train_batch_size 拆成多次更新
            step_losses: list[float] = []
            step_grad_norms: list[float] = []
            step_entropies: list[float] = []
            step_clip_fracs: list[float] = []
            active_tokens_total = 0

            if not is_off_policy:
                loss_t, train_meta = grpo_train_step(
                    model=model,
                    tokenizer=tokenizer,
                    optimizer=optimizer,
                    gradient_accumulation_steps=grad_accum,
                    max_grad_norm=args.max_grad_norm,
                    reward_fn=reward_fn,
                    repeated_prompts=repeated_prompts,
                    rollout_responses=rollout_responses,
                    repeated_ground_truths=repeated_ground_truths,
                    group_size=args.group_size,
                    baseline=baseline,
                    advantage_eps=args.advantage_eps,
                    advantage_normalizer=advantage_normalizer,
                    importance_reweighting_method=importance_method,
                    old_log_probs=old_log_probs_full,
                    cliprange=cliprange,
                    loss_normalization=loss_normalization,
                    normalization_constant=norm_const,
                    precomputed_advantages=advantages,
                    precomputed_reward_meta=reward_meta,
                    precomputed_adv_meta=adv_meta,
                    step_profiler=profiler,
                )
                optimizer_steps += 1
                step_losses.append(float(loss_t.item()))
                step_grad_norms.append(float(train_meta["grad_norm"]))
                step_entropies.append(float(train_meta["token_entropy"]))
                step_clip_fracs.append(float(train_meta["clip_fraction"]))
                active_tokens_total += int(train_meta["active_tokens"])
            else:
                perm = list(range(rollout_batch_size))
                rng.shuffle(perm)
                for mb_start in range(0, rollout_batch_size, train_batch_size):
                    mb_idx = perm[mb_start : mb_start + train_batch_size]
                    mb_prompts = [repeated_prompts[i] for i in mb_idx]
                    mb_resps = [rollout_responses[i] for i in mb_idx]
                    mb_gts = [repeated_ground_truths[i] for i in mb_idx]
                    mb_adv = advantages[mb_idx]
                    mb_old_lp = old_log_probs_full[mb_idx] if old_log_probs_full is not None else None

                    loss_t, train_meta = grpo_train_step(
                        model=model,
                        tokenizer=tokenizer,
                        optimizer=optimizer,
                        gradient_accumulation_steps=grad_accum,
                        max_grad_norm=args.max_grad_norm,
                        reward_fn=reward_fn,
                        repeated_prompts=mb_prompts,
                        rollout_responses=mb_resps,
                        repeated_ground_truths=mb_gts,
                        group_size=args.group_size,
                        baseline=baseline,
                        advantage_eps=args.advantage_eps,
                        advantage_normalizer=advantage_normalizer,
                        importance_reweighting_method=importance_method,
                        old_log_probs=mb_old_lp,
                        cliprange=cliprange,
                        loss_normalization=loss_normalization,
                        normalization_constant=norm_const,
                        precomputed_advantages=mb_adv,
                        precomputed_reward_meta=reward_meta,
                        precomputed_adv_meta=adv_meta,
                        step_profiler=profiler,
                    )
                    optimizer_steps += 1
                    step_losses.append(float(loss_t.item()))
                    step_grad_norms.append(float(train_meta["grad_norm"]))
                    step_entropies.append(float(train_meta["token_entropy"]))
                    step_clip_fracs.append(float(train_meta["clip_fraction"]))
                    active_tokens_total += int(train_meta["active_tokens"])

            # 6. 定期在验证集评估（先同步刚更新完的权重）
            val_metrics: dict[str, float] = {}
            is_eval = (step % args.eval_interval == 0) or (step == args.num_rollout_steps)
            if is_eval:
                with profiler.cpu_section("weight_sync"):
                    server.sync_policy_weights(model)
                with profiler.cpu_section("validation"):
                    val_metrics, val_samples = run_validation(
                        server=server,
                        val_examples=val_examples,
                        prompt_name=args.prompt_name,
                        temperature=args.sampling_temperature,
                        top_p=args.sampling_top_p,
                        max_tokens=args.sampling_max_tokens,
                        seed=args.seed,
                        eval_batch_size=args.eval_batch_size,
                    )
                if val_metrics["val_answer_accuracy"] > best_val_acc:
                    best_val_acc = val_metrics["val_answer_accuracy"]
                if (step % args.log_rollouts_interval == 0) or (step == args.num_rollout_steps):
                    logger.log_rollouts(step, val_samples)
            elif step % args.log_rollouts_interval == 0:
                train_samples = [
                    {
                        "idx": i,
                        "prompt": repeated_prompts[i],
                        "response": rollout_responses[i],
                        "ground_truth": repeated_ground_truths[i],
                        "reward": float(raw_rewards[i].item()),
                        "advantage": float(advantages[i].item()),
                    }
                    for i in range(min(16, len(rollout_responses)))
                ]
                logger.log_rollouts(step, train_samples)

            # 7. 统一同步 CUDA Event 并汇总算法与 AI Infra 指标
            timing = profiler.finalize_step()
            cumulative_wall_time_s += timing["time_total_iter_s"]
            train_compute_s = timing["time_forward_s"] + timing["time_backward_s"] + timing["time_optimizer_step_s"]
            peak_mem_mib = torch.cuda.max_memory_allocated(policy_device) / (1024**2)

            record: dict[str, Any] = {
                "step": step,
                "optimizer_steps": optimizer_steps,
                "cumulative_wall_time_s": round(cumulative_wall_time_s, 2),
                "train_loss": round(sum(step_losses) / max(1, len(step_losses)), 6),
                "grad_norm": round(sum(step_grad_norms) / max(1, len(step_grad_norms)), 4),
                "token_entropy": round(sum(step_entropies) / max(1, len(step_entropies)), 4),
                "clip_fraction": round(sum(step_clip_fracs) / max(1, len(step_clip_fracs)), 4),
                "train_reward": round(reward_meta["mean_reward"], 4),
                "train_format_reward": round(reward_meta["mean_format_reward"], 4),
                "train_answer_accuracy": round(reward_meta["mean_answer_reward"], 4),
                "train_avg_response_len": round(train_avg_resp_len, 2),
                "adv_mean": round(adv_meta["mean_advantage"], 4),
                "adv_std": round(adv_meta["std_advantage"], 4),
                "zero_advantage_ratio": round(adv_meta["zero_advantage_ratio"], 4),
                "generated_tokens": int(generated_tokens),
                "active_train_tokens": int(active_tokens_total),
                "inference_tokens_per_sec": round(generated_tokens / max(timing["time_rollout_s"], 1e-6), 1),
                "train_tokens_per_sec": round(active_tokens_total / max(train_compute_s, 1e-6), 1),
                "train_gpu_peak_mem_mib": round(peak_mem_mib, 1),
                **timing,
                **val_metrics,
            }
            if args.query_gpu_util:
                record.update(query_gpu_stats([args.train_gpu, args.vllm_gpu]))

            logger.log_metrics(record, step=step)

            if is_eval or step == 1 or step % 10 == 0:
                val_str = (
                    f" val_acc={val_metrics['val_answer_accuracy']:.4f} val_len={val_metrics['val_avg_response_len']:.1f}"
                    if val_metrics
                    else ""
                )
                print(
                    f"  [step {step:03d}/{args.num_rollout_steps}] "
                    f"tr_r={record['train_reward']:.3f} ent={record['token_entropy']:.3f} "
                    f"gn={record['grad_norm']:.2f} clip={record['clip_fraction']:.3f} "
                    f"z_adv={record['zero_advantage_ratio']:.2f} "
                    f"t_roll={timing['time_rollout_s']:.2f}s t_tr={train_compute_s:.2f}s "
                    f"t_sync={timing['time_weight_sync_s']:.2f}s{val_str}",
                    flush=True,
                )

            if args.checkpoint_interval > 0 and (step % args.checkpoint_interval == 0 or step == args.num_rollout_steps):
                save_checkpoint(
                    ckpt_dir=args.out_dir / "checkpoints" / "latest",
                    model=model,
                    tokenizer=tokenizer,
                    optimizer=optimizer,
                    step=step,
                    optimizer_steps=optimizer_steps,
                    cumulative_wall_time_s=cumulative_wall_time_s,
                    rng_state=rng.getstate(),
                )

        logger.save_summary(
            {
                "run_name": run_name,
                "preset": args.preset,
                "seed": args.seed,
                "completed_steps": args.num_rollout_steps,
                "optimizer_steps": optimizer_steps,
                "best_val_answer_accuracy": best_val_acc,
                "total_wall_time_s": round(cumulative_wall_time_s, 2),
                "config": config,
            }
        )
        print(
            f"[done] {run_name}: best_val_acc={best_val_acc:.4f}, wall_time={cumulative_wall_time_s:.1f}s",
            flush=True,
        )
    finally:
        server.stop()
        logger.close()


if __name__ == "__main__":
    main()
