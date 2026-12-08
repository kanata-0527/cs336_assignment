"""Chinchilla IsoFLOPs 缩放律复现（CS336 Assignment 3, Section 2）。"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import curve_fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def log10_power_law(log10_c: np.ndarray, log10_k: float, exponent: float) -> np.ndarray:
    """对数空间线性模型：log10(y) = log10(k) + a * log10(C)。"""
    return log10_k + exponent * log10_c


def fit_power_law(
    budgets: np.ndarray, values: np.ndarray
) -> tuple[float, float, float]:
    """在 log10-log10 空间拟合幂律 y = k * C^a，返回 (k, a, R^2_log)。"""
    log10_c = np.log10(budgets)
    log10_y = np.log10(values)

    # 在对数空间拟合，避免跨数量级时大数值点主导误差
    popt, _ = curve_fit(log10_power_law, log10_c, log10_y, p0=(0.0, 0.5))
    log10_k, exponent = float(popt[0]), float(popt[1])
    k = 10.0**log10_k

    pred_log10_y = log10_power_law(log10_c, log10_k, exponent)
    ss_res = float(np.sum((log10_y - pred_log10_y) ** 2))
    ss_tot = float(np.sum((log10_y - np.mean(log10_y)) ** 2))
    r2_log = 1.0 - ss_res / ss_tot
    return k, exponent, r2_log


def format_human(val: float) -> str:
    for scale, suffix in [(1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")]:
        if val >= scale:
            return f"{val / scale:.2f}{suffix}"
    return f"{val:.2f}"


def plot_scaling_law(
    budgets: np.ndarray,
    opt_values: np.ndarray,
    k: float,
    exponent: float,
    r2_log: float,
    target_budgets: list[float],
    ylabel: str,
    title: str,
    symbol: str,
    output_path: Path,
) -> None:
    """绘制双对数外推图。"""
    c_grid = np.logspace(
        np.log10(budgets.min()) - 0.1, np.log10(max(target_budgets)) + 0.15, 300
    )
    y_grid = k * (c_grid**exponent)
    target_preds = [k * (c**exponent) for c in target_budgets]

    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.plot(
        c_grid,
        y_grid,
        color="#1f77b4",
        linewidth=2.0,
        label=rf"Fit: ${symbol}_{{\mathrm{{opt}}}} = {k:.3e} \cdot C^{{{exponent:.4f}}}$ ($R^2_{{\log}}={r2_log:.5f}$)",
    )
    ax.scatter(
        budgets,
        opt_values,
        color="#d62728",
        s=55,
        zorder=5,
        label="Observed IsoFLOPs minima",
    )
    ax.scatter(
        target_budgets,
        target_preds,
        color="#2ca02c",
        marker="*",
        s=160,
        zorder=6,
        label="Extrapolated targets ($10^{23}, 10^{24}$ FLOPs)",
    )

    for c_t, y_t in zip(target_budgets, target_preds):
        exp_int = int(round(np.log10(c_t)))
        ax.annotate(
            f"$10^{{{exp_int}}}$ FLOPs:\n{format_human(y_t)} ({y_t:.2e})",
            xy=(c_t, y_t),
            xytext=(10, -88) if exp_int == 24 else (12, -78),
            textcoords="offset points",
            ha="right",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#2ca02c", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.0),
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Compute Budget $C$ (FLOPs)", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=9)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_isoflops_profiles(
    grouped_runs: dict[float, list[dict]],
    output_path: Path,
) -> None:
    """绘制各算力档位的 IsoFLOPs U 形曲线及谷底。"""
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    cmap = plt.get_cmap("viridis")
    sorted_budgets = sorted(grouped_runs.keys())

    for idx, budget in enumerate(sorted_budgets):
        runs = sorted(grouped_runs[budget], key=lambda r: r["parameters"])
        params = [r["parameters"] for r in runs]
        losses = [r["final_loss"] for r in runs]
        best = min(runs, key=lambda r: r["final_loss"])
        color = cmap(idx / max(1, len(sorted_budgets) - 1))

        ax.plot(params, losses, marker="o", markersize=4, color=color, label=f"C = {budget:.0e}")
        ax.scatter(
            [best["parameters"]],
            [best["final_loss"]],
            color=color,
            edgecolors="black",
            s=80,
            zorder=5,
        )

    ax.set_xscale("log")
    ax.set_xlabel("Model Parameters $N$", fontsize=11)
    ax.set_ylabel("Final Training Loss", fontsize=11)
    ax.set_title("IsoFLOPs Profiles (Circles with Black Border = Selected Minima)", fontsize=11.5)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(title="Compute Budget", ncol=2, fontsize=8, title_fontsize=8.5)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    repo_dir = Path(__file__).resolve().parent.parent
    data_path = repo_dir / "data" / "isoflops_curves.json"
    output_dir = repo_dir / "outputs"

    with data_path.open("r", encoding="utf-8") as f:
        records: list[dict] = json.load(f)

    # 1. 按算力预算分组
    grouped: dict[float, list[dict]] = defaultdict(list)
    for rec in records:
        grouped[float(rec["compute_budget"])].append(rec)

    sorted_budgets = sorted(grouped.keys())

    # 2. 每档预算取 final_loss 最小点，并由 C = 6ND 反推 D_opt
    budgets_list: list[float] = []
    n_opt_list: list[float] = []
    d_opt_list: list[float] = []

    print(f"Loaded {len(records)} runs across {len(sorted_budgets)} compute budgets.\n")
    print(
        f"{'Compute C (FLOPs)':>18} | {'Min Loss':>10} | {'N_opt':>14} | {'D_opt':>14} | {'D_opt / N_opt':>13}"
    )
    print("-" * 80)

    for budget in sorted_budgets:
        best_run = min(grouped[budget], key=lambda r: r["final_loss"])
        n_opt = float(best_run["parameters"])
        d_opt = budget / (6.0 * n_opt)
        min_loss = float(best_run["final_loss"])

        budgets_list.append(budget)
        n_opt_list.append(n_opt)
        d_opt_list.append(d_opt)

        print(
            f"{budget:18.2e} | {min_loss:10.4f} | {n_opt:14.3e} | {d_opt:14.3e} | {d_opt / n_opt:13.2f}"
        )

    budgets = np.array(budgets_list, dtype=float)
    n_opts = np.array(n_opt_list, dtype=float)
    d_opts = np.array(d_opt_list, dtype=float)

    # 3. 拟合幂律并做自洽检查
    k_n, a_n, r2_n = fit_power_law(budgets, n_opts)
    k_d, b_d, r2_d = fit_power_law(budgets, d_opts)

    print("\n--- Fitted Power Laws (log10-log10 curve_fit) ---")
    print(f"N_opt(C) = {k_n:.6e} * C^{a_n:.6f}   (R^2_log = {r2_n:.6f})")
    print(f"D_opt(C) = {k_d:.6e} * C^{b_d:.6f}   (R^2_log = {r2_d:.6f})")
    print(f"Sanity check: a + b = {a_n + b_d:.6f} (expected 1.0)")
    print(f"Sanity check: 6 * k_N * k_D = {6.0 * k_n * k_d:.6f} (expected 1.0)")

    # 4. 外推至 1e23 和 1e24 FLOPs 并出图
    targets = [1e23, 1e24]
    print("\n--- Extrapolated Predictions ---")
    for c_t in targets:
        n_pred = k_n * (c_t**a_n)
        d_pred = k_d * (c_t**b_d)
        print(
            f"C = {c_t:.0e} FLOPs -> "
            f"N_opt = {n_pred:.4e} ({format_human(n_pred)} params), "
            f"D_opt = {d_pred:.4e} ({format_human(d_pred)} tokens), "
            f"D/N = {d_pred / n_pred:.2f}"
        )

    model_plot = output_dir / "chinchilla_isoflops_model_size.png"
    data_plot = output_dir / "chinchilla_isoflops_dataset_size.png"
    profiles_plot = output_dir / "chinchilla_isoflops_profiles.png"

    plot_scaling_law(
        budgets=budgets,
        opt_values=n_opts,
        k=k_n,
        exponent=a_n,
        r2_log=r2_n,
        target_budgets=targets,
        ylabel="Optimal Model Size $N_{\\mathrm{opt}}$ (Parameters)",
        title="Chinchilla IsoFLOPs Scaling Law: Compute-Optimal Model Size",
        symbol="N",
        output_path=model_plot,
    )
    plot_scaling_law(
        budgets=budgets,
        opt_values=d_opts,
        k=k_d,
        exponent=b_d,
        r2_log=r2_d,
        target_budgets=targets,
        ylabel="Optimal Dataset Size $D_{\\mathrm{opt}}$ (Tokens)",
        title="Chinchilla IsoFLOPs Scaling Law: Compute-Optimal Dataset Size",
        symbol="D",
        output_path=data_plot,
    )
    plot_isoflops_profiles(grouped, profiles_plot)

    print("\nSaved figures:")
    print(f"  - {model_plot}")
    print(f"  - {data_plot}")
    print(f"  - {profiles_plot}")


if __name__ == "__main__":
    main()
