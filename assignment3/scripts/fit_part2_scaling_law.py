"""CS336 Assignment 3 Part 2：硬件吞吐建模、Chinchilla L(N, D) 联合拟合、留出验证与 60 分钟最优配置预测。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy.optimize import least_squares

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MAX_SINGLE_PASS_TOKENS = 540_000_000  # TinyStories 训练集共 541.2M tokens，保持单遍无重复
SUBOPTIMAL_LR_TAGS = {
    "lr_10M_5e-4",
    "lr_10M_1e-3",
    "lr_10M_4e-3",
    "lr_50M_5e-4",
    "lr_50M_2e-3",
}


def load_experiments(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return [r for r in records if r.get("status") == "completed" and r.get("final_val_loss") is not None]


def chinchilla_loss(N: np.ndarray, D: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Chinchilla 5 参数联合公式：L(N, D) = E + A / N^alpha + B / D^beta。"""
    log_e, log_a, alpha, log_b, beta = params
    return np.exp(log_e) + np.exp(log_a) * (N ** (-alpha)) + np.exp(log_b) * (D ** (-beta))


def fit_chinchilla(N: np.ndarray, D: np.ndarray, L: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """使用多起点 Huber 损失拟合 Chinchilla 联合缩放律。"""
    # 先把 N, D 缩放到 M（百万）量级以改善数值条件，拟合后再还原 A, B
    N_m = N / 1e6
    D_m = D / 1e6

    def residuals(p: np.ndarray) -> np.ndarray:
        return chinchilla_loss(N_m, D_m, p) - L

    bounds = (
        [np.log(0.2), np.log(1e-3), 0.05, np.log(1e-3), 0.05],
        [np.log(2.5), np.log(1e4), 1.50, np.log(1e4), 1.50],
    )
    rng = np.random.default_rng(42)
    best_res = None
    inits = [
        np.array([np.log(1.0), np.log(1.0), 0.35, np.log(2.0), 0.35]),
        np.array([np.log(1.2), np.log(0.5), 0.50, np.log(3.0), 0.40]),
        np.array([np.log(0.8), np.log(2.0), 0.25, np.log(5.0), 0.50]),
    ]
    for _ in range(15):
        inits.append(
            np.array(
                [
                    np.log(rng.uniform(0.5, 1.5)),
                    np.log(rng.uniform(0.1, 10.0)),
                    rng.uniform(0.15, 0.8),
                    np.log(rng.uniform(0.5, 20.0)),
                    rng.uniform(0.15, 0.8),
                ]
            )
        )

    for p0 in inits:
        res = least_squares(residuals, p0, bounds=bounds, loss="soft_l1", f_scale=0.02, max_nfev=5000)
        if best_res is None or res.cost < best_res.cost:
            best_res = res

    assert best_res is not None
    log_e, log_a_m, alpha, log_b_m, beta = best_res.x
    # 还原到原始参数量 / token 数尺度
    E = float(np.exp(log_e))
    A = float(np.exp(log_a_m) * (1e6**alpha))
    B = float(np.exp(log_b_m) * (1e6**beta))
    raw_params = np.array([np.log(E), np.log(A), float(alpha), np.log(B), float(beta)])

    preds = chinchilla_loss(N, D, raw_params)
    mae = float(np.mean(np.abs(preds - L)))
    rmse = float(np.sqrt(np.mean((preds - L) ** 2)))
    r2 = float(1.0 - np.sum((L - preds) ** 2) / np.sum((L - np.mean(L)) ** 2))
    metrics = {
        "E": E,
        "A": A,
        "alpha": float(alpha),
        "B": B,
        "beta": float(beta),
        "a_opt": float(beta / (alpha + beta)),
        "b_opt": float(alpha / (alpha + beta)),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }
    return raw_params, metrics


def fit_throughput_model(records: list[dict[str, Any]]) -> tuple[np.ndarray, Any]:
    """拟合 4090 吞吐模型：sec_per_Mtok(N) = c0 + c1 * (N / 1e6)^gamma。"""
    # 同一模型规模取最优配置（如 ga=2）下的平均吞吐
    by_n: dict[int, list[float]] = {}
    for r in records:
        tag = r["config"].get("tag", "")
        if tag in ("tp_25M_bs64", "tp_50M_bs64"):  # 排除未开 ga=2 的次优微批点
            continue
        n = int(r["non_emb_params_exact"])
        by_n.setdefault(n, []).append(float(r["tokens_per_sec"]))

    ns = np.array(sorted(by_n.keys()), dtype=float)
    tps = np.array([np.median(by_n[int(n)]) for n in ns], dtype=float)
    sec_per_mtok = 1e6 / tps
    n_m = ns / 1e6

    def resid(p: np.ndarray) -> np.ndarray:
        c0, c1, gamma = p
        pred = c0 + c1 * (n_m**gamma)
        return (pred - sec_per_mtok) / sec_per_mtok  # 相对误差

    res = least_squares(
        resid,
        x0=np.array([0.4, 0.25, 0.9]),
        bounds=([0.0, 1e-4, 0.5], [5.0, 5.0, 1.3]),
    )
    c0, c1, gamma = res.x

    def predict_tps(n_params: np.ndarray | float) -> np.ndarray | float:
        nm = np.asarray(n_params, dtype=float) / 1e6
        return 1e6 / (c0 + c1 * (nm**gamma))

    return res.x, predict_tps


def recommended_lr(hidden_size: int) -> float:
    """基于 Phase 2 两个尺度 LR 扫描拟合的经验学习率缩放规律。"""
    return round(2.0e-3 * ((384.0 / hidden_size) ** 1.25), 6)


def make_candidate_architectures() -> list[dict[str, Any]]:
    """构造沿固定长宽比缩放的候选 Transformer 架构列表（供 60 分钟优化搜索）。"""
    specs = [
        (4, 256, 4, 704, 1),
        (5, 320, 5, 896, 1),
        (6, 384, 6, 1024, 1),
        (7, 448, 7, 1216, 2),
        (8, 512, 8, 1408, 2),
        (9, 576, 9, 1536, 2),
        (10, 640, 10, 1728, 2),
        (11, 704, 11, 1920, 2),
        (12, 768, 12, 2048, 2),
        (14, 832, 13, 2240, 2),
        (16, 896, 14, 2432, 4),
    ]
    cands = []
    for L, d, h, d_ff, ga in specs:
        # 精确非 embedding 参数量：每层 4*d^2 + 3*d*d_ff + 2*d (RMSNorm) + 2*64 (QK-Norm)，外加最终 norm d
        n_non_emb = L * (4 * d * d + 3 * d * d_ff + 2 * d + 128) + d
        cands.append(
            {
                "num_hidden_layers": L,
                "hidden_size": d,
                "num_attention_heads": h,
                "head_dim": 64,
                "intermediate_size": d_ff,
                "grad_accum_steps": ga,
                "non_emb_params_exact": n_non_emb,
                "non_emb_params_12nd2": 12 * L * d * d,
            }
        )
    return cands


def main() -> None:
    repo_dir = Path(__file__).resolve().parent.parent
    ledger_path = repo_dir / "outputs" / "experiments.jsonl"
    output_dir = repo_dir / "outputs"
    configs_dir = repo_dir / "configs"

    all_records = load_experiments(ledger_path)
    # 过滤次优 LR 探针点，并剔除 <2M tokens（<64 步）的早期瞬态点（Chinchilla 标准做法）
    frontier = [
        r
        for r in all_records
        if r["config"].get("tag", "") not in SUBOPTIMAL_LR_TAGS
        and r["tokens_seen"] >= 2_000_000
    ]

    print(f"Total completed runs: {len(all_records)}, optimal-LR frontier runs: {len(frontier)}")

    N_all = np.array([r["non_emb_params_exact"] for r in frontier], dtype=float)
    D_all = np.array([r["tokens_seen"] for r in frontier], dtype=float)
    L_all = np.array([r["final_val_loss"] for r in frontier], dtype=float)

    # 1. 拟合全量 Chinchilla 联合缩放律
    full_params, full_m = fit_chinchilla(N_all, D_all, L_all)
    print("\n=== Full Chinchilla Fit: L(N, D) = E + A / N^alpha + B / D^beta ===")
    print(
        f"E = {full_m['E']:.4f}, A = {full_m['A']:.4e}, alpha = {full_m['alpha']:.4f}, "
        f"B = {full_m['B']:.4e}, beta = {full_m['beta']:.4f}"
    )
    print(
        f"Implied compute-optimal exponents: N_opt ~ C^{full_m['a_opt']:.4f}, "
        f"D_opt ~ C^{full_m['b_opt']:.4f}"
    )
    print(
        f"In-sample fit quality: MAE = {full_m['mae']:.4f}, "
        f"RMSE = {full_m['rmse']:.4f}, R^2 = {full_m['r2']:.5f}"
    )

    # 2. 留出验证：藏起全部 75s 档（6 组最大预算实验），只用 <=35s 数据拟合再预测 75s 档
    train_mask = np.array([not r["config"].get("tag", "").startswith("t75_") for r in frontier])
    test_mask = ~train_mask
    ho_params, ho_m = fit_chinchilla(N_all[train_mask], D_all[train_mask], L_all[train_mask])
    ho_preds = chinchilla_loss(N_all[test_mask], D_all[test_mask], ho_params)
    ho_actual = L_all[test_mask]
    ho_mae = float(np.mean(np.abs(ho_preds - ho_actual)))
    ho_rmse = float(np.sqrt(np.mean((ho_preds - ho_actual) ** 2)))
    print("\n=== Held-Out Validation (Fit on <=35s runs, Predict unseen 75s tier) ===")
    print(f"Held-out 75s tier ({int(test_mask.sum())} runs): MAE = {ho_mae:.4f}, RMSE = {ho_rmse:.4f}")
    for r, pred in zip([r for r, m in zip(frontier, test_mask) if m], ho_preds):
        print(
            f"  {r['config']['tag']:10s} | N={r['non_emb_params_exact']/1e6:5.2f}M "
            f"D={r['tokens_seen']/1e6:5.2f}M | actual={r['final_val_loss']:.4f} "
            f"pred={pred:.4f} (err={pred - r['final_val_loss']:+.4f})"
        )

    # 3. 拟合 4090 吞吐模型并搜索 T = 3600s（60 分钟）最优配置
    tp_params, predict_tps = fit_throughput_model(frontier)
    print(
        f"\n=== RTX 4090 Throughput Model: sec/Mtok = {tp_params[0]:.4f} + "
        f"{tp_params[1]:.4f} * (N/1e6)^{tp_params[2]:.4f} ==="
    )

    target_seconds = 3600.0
    align_unit = 64 * 512 * 16  # bs=64, seq=512, n_evals=16 -> 524,288 tokens
    cands = make_candidate_architectures()
    eval_rows = []
    print(
        f"\n=== 60-Minute (3600s) Candidate Optimization on RTX 4090 ===\n"
        f"{'Arch (L/d)':>11} | {'N_non_emb':>9} | {'Pred TPS':>9} | {'D (60m)':>9} | {'D/N':>6} | {'LR':>8} | {'Pred Loss':>9}"
    )
    print("-" * 78)
    for c in cands:
        n = float(c["non_emb_params_exact"])
        tps = float(predict_tps(n))
        raw_d = min(target_seconds * tps, float(MAX_SINGLE_PASS_TOKENS))
        d_aligned = int(raw_d // align_unit) * align_unit
        pred_loss = float(chinchilla_loss(np.array([n]), np.array([d_aligned]), full_params)[0])
        lr = recommended_lr(c["hidden_size"])
        row = {**c, "pred_tps": tps, "tokens_60m": d_aligned, "pred_loss": pred_loss, "peak_lr": lr}
        eval_rows.append(row)
        print(
            f"L={c['num_hidden_layers']:2d}/d={c['hidden_size']:3d} | "
            f"{n/1e6:8.2f}M | {tps:9.0f} | {d_aligned/1e6:8.2f}M | "
            f"{d_aligned/n:6.1f} | {lr:8.5f} | {pred_loss:9.4f}"
        )

    best = min(eval_rows, key=lambda x: x["pred_loss"])
    print("\n>>> Predicted Optimal 60-Minute Configuration <<<")
    print(
        f"L={best['num_hidden_layers']}, d={best['hidden_size']}, h={best['num_attention_heads']}, "
        f"d_ff={best['intermediate_size']}, N_non_emb={best['non_emb_params_exact']/1e6:.2f}M "
        f"(12*L*d^2={best['non_emb_params_12nd2']/1e6:.2f}M), "
        f"D={best['tokens_60m']/1e6:.2f}M tokens, peak_lr={best['peak_lr']}, "
        f"predicted_final_loss={best['pred_loss']:.4f}"
    )

    # 保存最终 60 分钟预测配置 JSON（供 --mode final 实跑验证）
    final_cfg = {
        "tag": "final_60min_optimal",
        "num_hidden_layers": best["num_hidden_layers"],
        "hidden_size": best["hidden_size"],
        "num_attention_heads": best["num_attention_heads"],
        "head_dim": best["head_dim"],
        "intermediate_size": best["intermediate_size"],
        "train_batch_size": 64,
        "grad_accum_steps": best["grad_accum_steps"],
        "val_batch_size": 32,
        "n_evals": 16,
        "total_train_tokens": best["tokens_60m"],
        "peak_lr": best["peak_lr"],
        "max_runtime_seconds": 3600.0,
        "predicted_final_loss": round(best["pred_loss"], 6),
    }
    final_cfg_path = configs_dir / "final_60min_prediction.json"
    final_cfg_path.write_text(json.dumps(final_cfg, indent=2) + "\n", encoding="utf-8")

    # 4. 绘制三张报告图表
    # 图 1：真实 4090 Iso-Time U 形曲线
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    tiers = [
        ("15s tier", lambda t: t.startswith("t15_") or t == "tp_85M_bs64_ga2", "#1f77b4"),
        ("35s tier", lambda t: t.startswith("t35_"), "#ff7f0e"),
        ("75s tier", lambda t: t.startswith("t75_"), "#2ca02c"),
    ]
    for label, pred_fn, color in tiers:
        pts = sorted(
            [r for r in frontier if pred_fn(r["config"].get("tag", ""))],
            key=lambda r: r["non_emb_params_exact"],
        )
        xs = [r["non_emb_params_exact"] for r in pts]
        ys = [r["final_val_loss"] for r in pts]
        best_pt = min(pts, key=lambda r: r["final_val_loss"])
        ax.plot(xs, ys, marker="o", linewidth=2.0, color=color, label=label)
        ax.scatter(
            [best_pt["non_emb_params_exact"]],
            [best_pt["final_val_loss"]],
            color=color,
            edgecolors="black",
            s=100,
            zorder=5,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Non-Embedding Parameters $N$", fontsize=11)
    ax.set_ylabel("Final Validation Loss", fontsize=11)
    ax.set_title("RTX 4090 Iso-Time Profiles (15s / 35s / 75s Wall-Clock Budgets)", fontsize=12)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(fontsize=10)
    fig.savefig(output_dir / "part2_iso_time_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 图 2：Chinchilla 联合拟合与留出验证散点图
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    full_preds = chinchilla_loss(N_all, D_all, full_params)
    ax.scatter(L_all[train_mask], full_preds[train_mask], s=55, color="#1f77b4", label="<=35s runs (in-sample)")
    ax.scatter(
        ho_actual,
        ho_preds,
        s=90,
        marker="^",
        color="#d62728",
        zorder=5,
        label=f"Held-out 75s tier (MAE={ho_mae:.4f})",
    )
    lo, hi = min(L_all.min(), full_preds.min()) - 0.1, max(L_all.max(), full_preds.max()) + 0.1
    ax.plot([lo, hi], [lo, hi], "k--", alpha=0.6, label="Perfect prediction ($y=x$)")
    ax.set_xlabel("Actual Final Validation Loss", fontsize=11)
    ax.set_ylabel("Predicted Final Validation Loss", fontsize=11)
    ax.set_title(
        f"Chinchilla $L(N,D)$ Fit & Held-Out Extrapolation ($R^2={full_m['r2']:.4f}$)", fontsize=11.5
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=9.5)
    fig.savefig(output_dir / "part2_chinchilla_fit_and_heldout.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 图 3：60 分钟目标预算下的模型大小优化曲线
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ns_c = [r["non_emb_params_exact"] for r in eval_rows]
    ls_c = [r["pred_loss"] for r in eval_rows]
    ax.plot(ns_c, ls_c, marker="o", linewidth=2.2, color="#1f77b4", label="Predicted 60-min Val Loss")
    ax.scatter(
        [best["non_emb_params_exact"]],
        [best["pred_loss"]],
        color="#d62728",
        marker="*",
        s=220,
        zorder=6,
        label=(
            f"Predicted Optimum: N={best['non_emb_params_exact']/1e6:.1f}M, "
            f"D={best['tokens_60m']/1e6:.0f}M, Loss={best['pred_loss']:.3f}"
        ),
    )
    ax.set_xscale("log")
    ax.set_xlabel("Candidate Non-Embedding Parameters $N$", fontsize=11)
    ax.set_ylabel("Predicted Final Validation Loss at $T=3600\\,$s", fontsize=11)
    ax.set_title("Compute-Optimal Model Selection for 60-Minute RTX 4090 Run", fontsize=12)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(fontsize=9.5)
    fig.savefig(output_dir / "part2_60min_optimization.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved final config to: {final_cfg_path}")
    print("Saved plots:")
    print(f"  - {output_dir / 'part2_iso_time_curves.png'}")
    print(f"  - {output_dir / 'part2_chinchilla_fit_and_heldout.png'}")
    print(f"  - {output_dir / 'part2_60min_optimization.png'}")


if __name__ == "__main__":
    main()
