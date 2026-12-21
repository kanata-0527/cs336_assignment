# CS336 Assignment 5 (Spring 2026) — 4×H20 实测实验日志

- **执行窗口**：`2026-12-21 06:02 – 08:40 UTC+8`（预约 `r_3c28d56a1db542aca6b2f7c3c1596b46`，GPU `4, 5, 6, 7`，已于 `08:40:21` 提前清场并 `cancel` 归还实验室；全程未触碰 GPU `0–3`）
- **模型与数据集**：`allenai/OLMo-2-0425-1B`（BF16 + PyTorch `sdpa` / vLLM `0.19.1` + NCCL `2.27.5`），`GSM8K`（训练 6,400 / 验证 1,024 / Exp1 全量评测 1,319）

---

## 1. Experiment 1：Prompting 基线（全量 GSM8K，1,319 题）

| Prompt | Answer Acc | Format Reward | Avg Tokens | Inference tok/s | 分类 (fmt1&ans1 / fmt1&ans0 / fmt0&ans0) |
|---|---:|---:|---:|---:|---|
| `question_only` | `0.30%` | `16.22%` | 269.5 | 13,633 | 4 / 210 / 1105 |
| `r1_zero` | `0.08%` | `62.85%` | 96.8 | 9,880 | 1 / 828 / 490 |
| `r1_zero_three_shot` | `18.57%` | `94.77%` | 109.2 | 8,789 | 245 / 1005 / 69 |

---

## 2. RL 算法对比（`r1_zero`，默认 `lr=1e-5`，200 Rollout Steps）

| 实验组 | 步数 | Best Val Acc | Final Val Acc | Final Avg Len | Wall Time | Zero-Adv Ratio | Peak Train VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `maxrl_s0`（MaxRL） | 200 | **46.09%** | **44.34%** | 125.2 | 39.1m | 0.43 | 43.3 GiB |
| `dr_grpo_s0`（Dr. GRPO） | 200 | **46.00%** | 42.19% | 145.6 | 39.0m | 0.44 | 33.7 GiB |
| `grpo_s0`（标准 GRPO, seed 0） | 200 | **45.90%** | 41.70% | 125.2 | 41.2m | 0.43 | 33.7 GiB |
| `grpo_s1`（标准 GRPO, seed 1） | 199 | **45.90%** | **45.31%** | 123.2 | 34.3m | 0.48 | 32.3 GiB |
| `grpo_constant_s0` | 200 | **45.51%** | 39.06% | 126.8 | 39.8m | 0.44 | 34.9 GiB |
| `rft_s0`（RFT + 零优势剪枝） | 200 | **40.72%** | 40.62% | 163.2 | 34.7m | 0.62 | 33.7 GiB |
| `offpolicy_gspo_s0`（32×, `lr=1e-5`） | 200 | `0.39%` | `0.00%` | 141.6 | 33.0m | 1.00 | 16.8 GiB |
| `offpolicy_clip_s0`（32×, `lr=1e-5`） | 200 | `0.20%` | `0.00%` | 198.2 | 34.4m | 1.00 | 16.6 GiB |

> **关键算法观察**：
> - 标准 GRPO 两随机种子均从 `0.10%` 提升至峰值 **`45.90%`**（最终均值 **`43.51%`**），大幅超越官方 25% 验收线。
> - **MaxRL (`46.09%`)** 与 **Dr. GRPO (`46.00%`)** 整体最稳、峰值最高；`grpo_constant` 在第 180 步附近出现一次短暂回撤（~25%）后恢复；**RFT (`40.72%`)** 虽因跳过 62% 零奖励样本节省 ~16% 墙钟时间，但缺少负向 baseline 压制错误推理，峰值低约 5 个百分点且回复明显变长（`163.2` vs `125.2` tokens）。
> - **32× Off-Policy (`train_batch_size=8`, `lr=1e-5`)** 在未调低学习率的冷启动（初始 acc `0.1%`）下发生坍塌：一旦早期某个稀疏正样本组被随机打散到 32 个小批中，单条负样本以 32× 有效步长更新将脆弱探索迅速压零，验证了 Section 6 关于 Off-policy 稳定性与学习率敏感性的核心结论（后续可尝试调低学习率如 `lr=1e-6–3e-6` 或按 group 保留 minibatch）。

---

## 3. AI Infra 性能剖析（2×H20 同步架构）

以标准 On-Policy GRPO（`grpo_s0`/`s1`, `dr_grpo_s0`, `maxrl_s0`, `grpo_constant_s0`）为例：
- **Training（Forward + Backward + Opt）**：**`59.6% – 63.5%`**（其中 Forward ~22%，Backward ~40%，AdamW ~0.3%；有效训练吞吐 `2,188 – 2,650 tok/s`）——**是 1B 模型在 2×H20 上的头号瓶颈**。
- **Rollout Generation（vLLM CUDA Graph + Prefix Cache）**：**`20.5% – 22.6%`**（吞吐 **`12,113 – 12,940 tok/s`**，约为 PyTorch 训练吞吐的 5 倍）。
- **Validation（每 10 步评 1,024 题）**：**`10.7% – 12.3%`**。
- **Reward Grading（CPU）**：**`3.0% – 3.5%`**。
- **NCCL Weight Sync（NVLink）**：仅 **`0.7% – 0.8%`**（单次同步仅 **~0.14 秒**）。
- **双卡空闲等待**：同步模式下，推理卡在训练阶段空等约 `62%`，训练卡在 rollout+val 阶段空等约 `33%`。
- **额外发现的 Off-policy 工程优化点**：`offpolicy_clip/gspo` 在 `z_adv=1.0` 的空批上仍计算了 `old_log_probs`，占总耗时 `51–58%`；实际部署应在算出 `advantages` 后**仅对非零 advantage 样本计算 `old_log_probs`**。

---

## 4. 训练前后 Rollout 对比样例（`grpo_s0`，GSM8K Q[0]，标准答案 `18`）

- **Step 0（训练前，reward = 0.0）**：
  > Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning, and sells the remainder every day. `</think> <answer>` Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning, and sells the remainder every day. In a day, she sells eggs to her friends... `</answer>`
- **Step 200（GRPO 训练后，reward = 1.0）**：
  > Janet starts with 16 eggs per day. She eats 3 for breakfast, so that leaves 13 eggs. She then bakes muffins for her friends, which uses 4 eggs, so 13 - 4 = 9 eggs left. If she sells these 9 eggs at $2 each, her daily earnings would be 9 * $2 = $18. `</think> <answer>18</answer>`

---

## 5. 本地已同步产物
- 全部 10 张高分辨率图表：`assignment5/outputs/figures/01_*.png` – `10_*.png`
- 原始指标：`assignment5/outputs/exp1_prompt_baseline/summary.json`、`assignment5/outputs/runs/*/metrics.jsonl`、`summary.json`、`config.json`
- Rollout 前后对照样例：`assignment5/outputs/runs/grpo_s0/rollouts/step_0000.jsonl` 与 `step_0200.jsonl`
