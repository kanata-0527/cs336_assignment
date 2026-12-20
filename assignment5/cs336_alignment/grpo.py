"""GRPO 及其变体（Dr. GRPO / RFT / MaxRL / Off-policy / GSPO）核心训练原语。"""

from __future__ import annotations

from typing import Any, Callable, Literal

import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase


def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, torch.Tensor]:
    """将 prompt 与 output 分别分词后拼接，构造错位 labels 与 response_mask。

    返回字典中各张量形状均为 (batch_size, max(prompt_len + output_len) - 1)。
    """
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0

    prompt_ids_list = [tokenizer.encode(p, add_special_tokens=False) for p in prompt_strs]
    output_ids_list = [tokenizer.encode(o, add_special_tokens=False) for o in output_strs]

    concat_lens = [len(p) + len(o) for p, o in zip(prompt_ids_list, output_ids_list)]
    max_len = max(concat_lens)
    seq_len = max_len - 1
    batch_size = len(prompt_strs)

    input_ids = torch.full((batch_size, seq_len), pad_id, dtype=torch.long)
    labels = torch.full((batch_size, seq_len), pad_id, dtype=torch.long)
    response_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)

    for i, (p_ids, o_ids) in enumerate(zip(prompt_ids_list, output_ids_list)):
        full = p_ids + o_ids
        padded = full + [pad_id] * (max_len - len(full))
        input_ids[i] = torch.tensor(padded[:-1], dtype=torch.long)
        labels[i] = torch.tensor(padded[1:], dtype=torch.long)

        # labels[k] 对应 full[k + 1]，故 output 区间 [p_len, p_len + o_len) 映射至 [p_len - 1, p_len + o_len - 1)
        start = max(len(p_ids) - 1, 0)
        end = len(p_ids) + len(o_ids) - 1
        if end > start:
            response_mask[i, start:end] = True

    return {
        "input_ids": input_ids,
        "labels": labels,
        "response_mask": response_mask,
    }


def get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    """计算因果语言模型在每个位置的条件对数概率 log p(y_t | x, y_<t) 及可选 token 熵。

    输入:
        input_ids, labels: (B, S)
    返回:
        log_probs: (B, S)
        token_entropy (可选): (B, S)
    """
    logits = model(input_ids).logits  # (B, S, V)
    log_probs_all = F.log_softmax(logits, dim=-1)
    log_probs = torch.gather(log_probs_all, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)

    out: dict[str, torch.Tensor] = {"log_probs": log_probs}
    if return_token_entropy:
        # 使用 logsumexp 恒等式 H(p) = logsumexp(z) - sum_v p_v * z_v，避免 0 * (-inf) 产生 NaN
        log_z = torch.logsumexp(logits, dim=-1)
        probs = torch.exp(logits - log_z.unsqueeze(-1))
        out["token_entropy"] = log_z - (probs * logits).sum(dim=-1)
    return out


def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    """调用官方 reward_fn 为每条 rollout 打分，返回 raw_rewards (B*G,) 与统计信息。"""
    rewards: list[float] = []
    format_rewards: list[float] = []
    answer_rewards: list[float] = []

    for resp, gt in zip(rollout_responses, repeated_ground_truths):
        scores = reward_fn(resp, gt)
        rewards.append(float(scores["reward"]))
        format_rewards.append(float(scores.get("format_reward", 0.0)))
        answer_rewards.append(float(scores.get("answer_reward", scores["reward"])))

    raw_rewards = torch.tensor(rewards, dtype=torch.float32)
    fmt_tensor = torch.tensor(format_rewards, dtype=torch.float32)
    ans_tensor = torch.tensor(answer_rewards, dtype=torch.float32)

    metadata = {
        "mean_reward": float(raw_rewards.mean().item()) if len(rewards) > 0 else 0.0,
        "mean_format_reward": float(fmt_tensor.mean().item()) if len(rewards) > 0 else 0.0,
        "mean_answer_reward": float(ans_tensor.mean().item()) if len(rewards) > 0 else 0.0,
        "std_reward": float(raw_rewards.std().item()) if len(rewards) > 1 else 0.0,
        "min_reward": float(raw_rewards.min().item()) if len(rewards) > 0 else 0.0,
        "max_reward": float(raw_rewards.max().item()) if len(rewards) > 0 else 0.0,
    }
    return raw_rewards, metadata


def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, dict[str, float]]:
    """按组计算 Advantage，统一支持 GRPO / Dr. GRPO / RFT / MaxRL。

    raw_rewards: (B * G,) -> 变形为 (B, G) 做组内统计后再展平回 (B * G,)。
    """
    if raw_rewards.numel() % group_size != 0:
        raise ValueError(f"raw_rewards size {raw_rewards.numel()} not divisible by group_size {group_size}")

    rewards = raw_rewards.to(torch.float32).reshape(-1, group_size)
    group_mean = rewards.mean(dim=-1, keepdim=True)
    # 遵循官方要求使用默认 torch.std（带样本无偏修正）
    group_std = rewards.std(dim=-1, keepdim=True)

    if baseline == "mean":
        centered = rewards - group_mean
    elif baseline == "none":
        centered = rewards
    else:
        raise ValueError(f"Unsupported baseline: {baseline}")

    if advantage_normalizer == "std":
        advantages = centered / (group_std + advantage_eps)
    elif advantage_normalizer == "none":
        advantages = centered
    elif advantage_normalizer == "mean":
        advantages = centered / (group_mean + advantage_eps)
    else:
        raise ValueError(f"Unsupported advantage_normalizer: {advantage_normalizer}")

    flat_adv = advantages.reshape(raw_rewards.shape)
    metadata = {
        "mean_reward": float(rewards.mean().item()),
        "std_reward": float(rewards.std().item()) if rewards.numel() > 1 else 0.0,
        "mean_group_std": float(group_std.mean().item()),
        "mean_advantage": float(flat_adv.mean().item()),
        "std_advantage": float(flat_adv.std().item()) if flat_adv.numel() > 1 else 0.0,
        "min_advantage": float(flat_adv.min().item()),
        "max_advantage": float(flat_adv.max().item()),
        "zero_advantage_ratio": float((flat_adv == 0).float().mean().item()),
    }
    return flat_adv, metadata


def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """计算逐 token 策略梯度损失（返回最大化目标的负值），形状均为 (B, S)。"""
    adv = raw_rewards_or_advantages
    if adv.ndim == 1:
        adv = adv.unsqueeze(-1)  # (B, 1)

    if importance_reweighting_method == "none":
        per_token_loss = -adv * policy_log_probs
        return per_token_loss, {}

    if old_log_probs is None:
        raise ValueError(f"old_log_probs is required when importance_reweighting_method={importance_reweighting_method}")

    if importance_reweighting_method == "noclip":
        ratio = torch.exp(policy_log_probs - old_log_probs)
        per_token_loss = -adv * ratio
        return per_token_loss, {"mean_ratio": ratio.detach().mean()}

    if cliprange is None:
        raise ValueError(f"cliprange is required when importance_reweighting_method={importance_reweighting_method}")

    if importance_reweighting_method == "grpo":
        # Token 级重要性采样与 PPO/GRPO 裁剪
        ratio = torch.exp(policy_log_probs - old_log_probs)
        clipped_ratio = torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange)
        unclipped_obj = adv * ratio
        clipped_obj = adv * clipped_ratio
        per_token_loss = -torch.minimum(unclipped_obj, clipped_obj)
        clipped_mask = (clipped_obj < unclipped_obj).to(policy_log_probs.dtype)
        meta: dict[str, torch.Tensor] = {"clipped": clipped_mask}
        if response_mask is not None:
            m = response_mask.to(policy_log_probs.dtype)
            meta["clip_fraction"] = (clipped_mask * m).sum() / m.sum().clamp(min=1.0)
        else:
            meta["clip_fraction"] = clipped_mask.mean()
        return per_token_loss, meta

    if importance_reweighting_method == "gspo":
        # 序列级几何平均重要性权重：s = exp(mean_{t in resp}(log pi_theta - log pi_0))
        if response_mask is not None:
            m = response_mask.to(policy_log_probs.dtype)
        else:
            m = torch.ones_like(policy_log_probs)
        seq_lens = m.sum(dim=-1, keepdim=True).clamp(min=1.0)  # (B, 1)
        log_ratio = (policy_log_probs - old_log_probs) * m
        seq_log_ratio = log_ratio.sum(dim=-1, keepdim=True) / seq_lens
        seq_ratio = torch.exp(seq_log_ratio)
        clipped_seq_ratio = torch.clamp(seq_ratio, 1.0 - cliprange, 1.0 + cliprange)

        unclipped_obj = adv * seq_ratio
        clipped_obj = adv * clipped_seq_ratio
        seq_loss = -torch.minimum(unclipped_obj, clipped_obj)  # (B, 1)
        per_token_loss = seq_loss.expand_as(policy_log_probs)

        clipped_seq = (clipped_obj < unclipped_obj).to(policy_log_probs.dtype)
        return per_token_loss, {
            "clipped": clipped_seq.expand_as(policy_log_probs),
            "clip_fraction": clipped_seq.mean(),
        }

    raise ValueError(f"Unsupported importance_reweighting_method: {importance_reweighting_method}")


def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    """按 response_mask 聚合逐 token 策略梯度损失，返回可反向传播的标量。"""
    mask_f = mask.to(per_token_policy_gradient_loss.dtype)
    masked_loss = per_token_policy_gradient_loss * mask_f

    if loss_normalization == "sequence":
        seq_lens = mask_f.sum(dim=-1).clamp(min=1.0)  # (B,)
        per_seq_mean = masked_loss.sum(dim=-1) / seq_lens
        return per_seq_mean.mean()

    if loss_normalization == "constant":
        if normalization_constant is None or normalization_constant <= 0:
            raise ValueError("normalization_constant must be a positive int when loss_normalization='constant'")
        return masked_loss.sum() / float(normalization_constant)

    raise ValueError(f"Unsupported loss_normalization: {loss_normalization}")


def grpo_train_step(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
    *,
    precomputed_advantages: torch.Tensor | None = None,
    precomputed_reward_meta: dict[str, float] | None = None,
    precomputed_adv_meta: dict[str, float] | None = None,
    step_profiler: Any | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    """执行一次完整的 GRPO 梯度累积更新（支持零 Advantage 剪枝与可选分段计时）。"""
    device = next(model.parameters()).device
    total_batch_size = len(repeated_prompts)

    # 1. 计算或复用 Reward 与 Advantage（Off-policy 多次 minibatch 更新时可传入预计算结果）
    if precomputed_advantages is None:
        if step_profiler is not None:
            with step_profiler.cpu_section("reward"):
                raw_rewards, reward_meta = compute_rollout_rewards(
                    reward_fn=reward_fn,
                    rollout_responses=rollout_responses,
                    repeated_ground_truths=repeated_ground_truths,
                )
            with step_profiler.cpu_section("advantage"):
                advantages, adv_meta = compute_group_normalized_rewards(
                    raw_rewards=raw_rewards,
                    group_size=group_size,
                    baseline=baseline,
                    advantage_eps=advantage_eps,
                    advantage_normalizer=advantage_normalizer,
                )
        else:
            raw_rewards, reward_meta = compute_rollout_rewards(
                reward_fn=reward_fn,
                rollout_responses=rollout_responses,
                repeated_ground_truths=repeated_ground_truths,
            )
            advantages, adv_meta = compute_group_normalized_rewards(
                raw_rewards=raw_rewards,
                group_size=group_size,
                baseline=baseline,
                advantage_eps=advantage_eps,
                advantage_normalizer=advantage_normalizer,
            )
    else:
        advantages = precomputed_advantages
        reward_meta = dict(precomputed_reward_meta or {})
        adv_meta = dict(precomputed_adv_meta or {})

    # 2. 跳过零 Advantage 样本以节省前反向计算，同时保持与未剪枝版本严格的梯度等价性
    nonzero_mask = advantages != 0
    nonzero_indices = torch.nonzero(nonzero_mask, as_tuple=False).squeeze(-1)
    zero_adv_ratio = float((~nonzero_mask).float().mean().item()) if total_batch_size > 0 else 1.0

    optimizer.zero_grad(set_to_none=True)
    if nonzero_indices.numel() == 0:
        zero_loss = torch.tensor(0.0, device=device)
        meta: dict[str, torch.Tensor | float] = {
            **reward_meta,
            **adv_meta,
            "grad_norm": 0.0,
            "token_entropy": 0.0,
            "clip_fraction": 0.0,
            "zero_advantage_ratio": zero_adv_ratio,
            "active_sequences": 0,
            "active_tokens": 0,
        }
        return zero_loss, meta

    # 先按完整 batch 分词以保持与外部传入 old_log_probs 的序列长度严格对齐，再按非零索引切片
    tokenized = tokenize_prompt_and_output(repeated_prompts, rollout_responses, tokenizer)
    input_ids_all = tokenized["input_ids"][nonzero_indices]
    labels_all = tokenized["labels"][nonzero_indices]
    response_mask_all = tokenized["response_mask"][nonzero_indices]
    adv_active = advantages[nonzero_indices]

    old_lp_active: torch.Tensor | None = None
    if old_log_probs is not None:
        old_lp_active = old_log_probs[nonzero_indices]
        if old_lp_active.shape[1] > input_ids_all.shape[1]:
            old_lp_active = old_lp_active[:, : input_ids_all.shape[1]]

    # 保持 microbatch 大小不变，剪枝后减少实际 microbatch 次数
    microbatch_size = max(1, (total_batch_size + gradient_accumulation_steps - 1) // gradient_accumulation_steps)
    n_active = input_ids_all.shape[0]

    total_loss_val = torch.tensor(0.0, device=device)
    entropy_sum = 0.0
    token_count = 0
    clip_num = 0.0
    clip_den = 0.0

    for start in range(0, n_active, microbatch_size):
        end = min(start + microbatch_size, n_active)
        mb_input_ids = input_ids_all[start:end].to(device, non_blocking=True)
        mb_labels = labels_all[start:end].to(device, non_blocking=True)
        mb_mask = response_mask_all[start:end].to(device, non_blocking=True)
        mb_adv = adv_active[start:end].to(device, non_blocking=True)
        mb_old_lp = old_lp_active[start:end].to(device, non_blocking=True) if old_lp_active is not None else None

        # Forward + Loss
        if step_profiler is not None:
            step_profiler.cuda_start("forward")
        lp_out = get_response_log_probs(
            model=model,
            input_ids=mb_input_ids,
            labels=mb_labels,
            return_token_entropy=True,
        )
        policy_lp = lp_out["log_probs"]
        token_ent = lp_out["token_entropy"]

        per_token_loss, loss_meta = compute_policy_gradient_loss(
            raw_rewards_or_advantages=mb_adv,
            policy_log_probs=policy_lp,
            importance_reweighting_method=importance_reweighting_method,
            old_log_probs=mb_old_lp,
            cliprange=cliprange,
            response_mask=mb_mask,
        )
        mb_loss = aggregate_loss_across_microbatch(
            per_token_policy_gradient_loss=per_token_loss,
            mask=mb_mask,
            loss_normalization=loss_normalization,
            normalization_constant=normalization_constant,
        )

        # sequence 模式下按 (当前微批序列数 / 原始总批大小) 加权，确保剪枝后梯度与未剪枝完全等价
        if loss_normalization == "sequence":
            scaled_loss = mb_loss * ((end - start) / float(total_batch_size))
        else:
            # constant 模式下 aggregate 已除以全局常数 Z，各微批直接求和即可
            scaled_loss = mb_loss
        if step_profiler is not None:
            step_profiler.cuda_end("forward")

        # Backward
        if step_profiler is not None:
            step_profiler.cuda_start("backward")
        scaled_loss.backward()
        if step_profiler is not None:
            step_profiler.cuda_end("backward")

        total_loss_val = total_loss_val + scaled_loss.detach()

        # 统计有效 response token 的平均熵与裁剪比例
        mb_mask_f = mb_mask.to(token_ent.dtype)
        mb_tokens = int(mb_mask_f.sum().item())
        entropy_sum += float((token_ent.detach() * mb_mask_f).sum().item())
        token_count += mb_tokens

        if "clipped" in loss_meta:
            clipped_t = loss_meta["clipped"].detach()
            if importance_reweighting_method == "gspo":
                clip_num += float(clipped_t[:, 0].sum().item())
                clip_den += float(clipped_t.shape[0])
            else:
                clip_num += float((clipped_t * mb_mask_f).sum().item())
                clip_den += float(mb_tokens)

    # 3. 梯度裁剪 + 优化器更新 + 清空梯度（set_to_none=True 满足单测与显存回收要求）
    if step_profiler is not None:
        step_profiler.cuda_start("optimizer_step")
    if max_grad_norm is not None:
        grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        grad_norm = float(grad_norm_t.item())
    else:
        sq_sum = sum(p.grad.detach().pow(2).sum().item() for p in model.parameters() if p.grad is not None)
        grad_norm = float(sq_sum**0.5)

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if step_profiler is not None:
        step_profiler.cuda_end("optimizer_step")

    metadata: dict[str, torch.Tensor | float] = {
        **reward_meta,
        **adv_meta,
        "grad_norm": grad_norm,
        "token_entropy": entropy_sum / max(1, token_count),
        "clip_fraction": clip_num / max(1.0, clip_den) if clip_den > 0 else 0.0,
        "zero_advantage_ratio": zero_adv_ratio,
        "active_sequences": int(n_active),
        "active_tokens": int(token_count),
    }
    return total_loss_val, metadata
