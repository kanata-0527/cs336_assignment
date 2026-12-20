"""实验结果分析与可视化脚本：支持单/多种子均值方差曲线与 10 项科研汇报图表。"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_run_metrics(metrics_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def discover_runs(runs_root: Path) -> dict[str, list[dict[str, Any]]]:
    """扫描 runs_root 下所有含 metrics.jsonl 的运行目录，按算法/配置分组聚合多种子。"""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for mpath in sorted(runs_root.rglob("metrics.jsonl")):
        run_dir = mpath.parent
        cfg_path = run_dir / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        group_name = cfg.get("group_name") or cfg.get("preset") or run_dir.name
        grouped[group_name].append(
            {
                "run_dir": str(run_dir),
                "seed": cfg.get("seed", 0),
                "config": cfg,
                "records": load_run_metrics(mpath),
            }
        )
    return dict(grouped)


def aggregate_series(
    runs: list[dict[str, Any]],
    x_key: str,
    y_key: str,
    ci_95: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """按步数对齐多个随机种子，返回 (x, mean, half_band, per_seed_curves)。"""
    per_seed: list[tuple[np.ndarray, np.ndarray]] = []
    step_to_vals: dict[float, list[float]] = defaultdict(list)
    step_to_x: dict[float, list[float]] = defaultdict(list)

    for run in runs:
        xs, ys = [], []
        for rec in run["records"]:
            if y_key in rec and x_key in rec and rec[y_key] is not None:
                xs.append(float(rec[x_key]))
                ys.append(float(rec[y_key]))
                step_id = float(rec["step"])
                step_to_vals[step_id].append(float(rec[y_key]))
                step_to_x[step_id].append(float(rec[x_key]))
        if xs:
            per_seed.append((np.array(xs), np.array(ys)))

    if not step_to_vals:
        return np.array([]), np.array([]), np.array([]), []

    steps = sorted(step_to_vals.keys())
    x_arr = np.array([float(np.mean(step_to_x[s])) for s in steps])
    mean_arr = np.array([float(np.mean(step_to_vals[s])) for s in steps])
    band_arr = np.array(
        [
            (1.96 * float(np.std(step_to_vals[s], ddof=1)) / np.sqrt(len(step_to_vals[s])))
            if (ci_95 and len(step_to_vals[s]) > 1)
            else (float(np.std(step_to_vals[s], ddof=1)) if len(step_to_vals[s]) > 1 else 0.0)
            for s in steps
        ]
    )
    return x_arr, mean_arr, band_arr, per_seed


def plot_metric_curves(
    grouped: dict[str, list[dict[str, Any]]],
    groups_to_plot: list[str],
    x_key: str,
    y_key: str,
    xlabel: str,
    ylabel: str,
    title: str,
    out_path: Path,
    x_scale: float = 1.0,
) -> bool:
    """绘制单指标多实验组对比图（多种子自动绘制阴影误差带与淡色单种子曲线）。"""
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    plotted = False

    for name in groups_to_plot:
        if name not in grouped:
            continue
        x, mean, band, per_seed = aggregate_series(grouped[name], x_key=x_key, y_key=y_key)
        if len(x) == 0:
            continue
        plotted = True
        label = f"{name} (n={len(per_seed)})" if len(per_seed) > 1 else name
        (line,) = ax.plot(x * x_scale, mean, linewidth=2.0, label=label)
        color = line.get_color()
        if len(per_seed) > 1:
            ax.fill_between(x * x_scale, mean - band, mean + band, color=color, alpha=0.18)
            for sx, sy in per_seed:
                ax.plot(sx * x_scale, sy, color=color, alpha=0.25, linewidth=0.8, linestyle="--")

    if not plotted:
        plt.close(fig)
        return False

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return True


def plot_time_breakdown(grouped: dict[str, list[dict[str, Any]]], out_path: Path) -> bool:
    """绘制各实验组的 Rollout / Training / Weight Sync / Other 耗时占比堆叠柱状图。"""
    names: list[str] = []
    rollout_pcts, train_pcts, sync_pcts, other_pcts = [], [], [], []

    for name, runs in grouped.items():
        t_roll = t_tr = t_sync = t_tot = 0.0
        for run in runs:
            for rec in run["records"]:
                if rec.get("step", 0) == 0:
                    continue
                t_roll += float(rec.get("time_rollout_s", 0.0))
                t_tr += (
                    float(rec.get("time_forward_s", 0.0))
                    + float(rec.get("time_backward_s", 0.0))
                    + float(rec.get("time_optimizer_step_s", 0.0))
                    + float(rec.get("time_old_log_probs_s", 0.0))
                )
                t_sync += float(rec.get("time_weight_sync_s", 0.0))
                t_tot += float(rec.get("time_total_iter_s", 0.0))
        if t_tot <= 0:
            continue
        names.append(name)
        rollout_pcts.append(100.0 * t_roll / t_tot)
        train_pcts.append(100.0 * t_tr / t_tot)
        sync_pcts.append(100.0 * t_sync / t_tot)
        other_pcts.append(max(0.0, 100.0 - rollout_pcts[-1] - train_pcts[-1] - sync_pcts[-1]))

    if not names:
        return False

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(max(7.0, 1.3 * len(names)), 4.6), dpi=150)
    b1 = np.array(rollout_pcts)
    b2 = np.array(train_pcts)
    b3 = np.array(sync_pcts)
    b4 = np.array(other_pcts)

    ax.bar(x, b1, label="Rollout (vLLM)")
    ax.bar(x, b2, bottom=b1, label="Training (Fwd+Bwd+Opt+OldLP)")
    ax.bar(x, b3, bottom=b1 + b2, label="Weight Sync (NCCL)")
    ax.bar(x, b4, bottom=b1 + b2 + b3, label="Reward / Val / Other")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Wall-clock Share (%)")
    ax.set_ylim(0, 105)
    ax.set_title("AI Infra Time Breakdown: Rollout vs Training vs Weight Sync")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 10 analysis plots from GRPO run logs.")
    parser.add_argument("--runs-dir", type=Path, required=True, help="Root directory containing run subdirectories")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for PNG figures")
    args = parser.parse_args()

    grouped = discover_runs(args.runs_dir)
    if not grouped:
        raise FileNotFoundError(f"No metrics.jsonl found under {args.runs_dir}")

    all_groups = list(grouped.keys())
    on_policy_groups = [g for g in ("grpo", "grpo_constant", "dr_grpo", "rft", "maxrl") if g in grouped]
    off_policy_groups = [
        g for g in ("grpo", "offpolicy_naive", "offpolicy_noclip", "offpolicy_clip", "offpolicy_gspo") if g in grouped
    ]

    generated: list[str] = []
    specs = [
        ("01_val_acc_vs_steps.png", all_groups, "step", "val_answer_accuracy", "Rollout Steps", "Validation Accuracy", "Validation Accuracy vs Rollout Steps", 1.0),
        ("02_val_acc_vs_wallclock.png", all_groups, "cumulative_wall_time_s", "val_answer_accuracy", "Wall-clock Time (min)", "Validation Accuracy", "Validation Accuracy vs Wall-clock Time", 1.0 / 60.0),
        ("03_train_reward_vs_steps.png", all_groups, "step", "train_reward", "Rollout Steps", "Mean Train Reward", "Training Reward vs Rollout Steps", 1.0),
        ("04_grad_norm_vs_steps.png", all_groups, "step", "grad_norm", "Rollout Steps", "Gradient Norm", "Gradient Norm vs Rollout Steps", 1.0),
        ("05_token_entropy_vs_steps.png", all_groups, "step", "token_entropy", "Rollout Steps", "Token Entropy", "Token Entropy vs Rollout Steps", 1.0),
        ("06_response_length_vs_steps.png", all_groups, "step", "train_avg_response_len", "Rollout Steps", "Avg Response Length (tokens)", "Average Response Length vs Rollout Steps", 1.0),
        ("07_clip_fraction_vs_steps.png", off_policy_groups or all_groups, "step", "clip_fraction", "Rollout Steps", "Clip Fraction", "Clip Fraction vs Rollout Steps", 1.0),
        ("08_on_policy_comparison.png", on_policy_groups, "step", "val_answer_accuracy", "Rollout Steps", "Validation Accuracy", "On-policy Algorithm Ablation (GSM8K)", 1.0),
        ("09_off_policy_comparison.png", off_policy_groups, "cumulative_wall_time_s", "val_answer_accuracy", "Wall-clock Time (min)", "Validation Accuracy", "Off-policy vs On-policy (Accuracy vs Wall-clock)", 1.0 / 60.0),
    ]

    for fname, gnames, xk, yk, xl, yl, title, xscale in specs:
        if gnames and plot_metric_curves(grouped, gnames, xk, yk, xl, yl, title, args.out_dir / fname, x_scale=xscale):
            generated.append(fname)

    if plot_time_breakdown(grouped, args.out_dir / "10_infra_time_breakdown.png"):
        generated.append("10_infra_time_breakdown.png")

    print(f"Generated {len(generated)} figures in {args.out_dir}: {generated}")


if __name__ == "__main__":
    main()
