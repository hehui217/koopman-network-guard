"""
viz.py - Matplotlib 可视化

输出：
- anomaly_score_curve.png：异常分数时间序列 + 阈值线 + 攻击窗口标注
- roc_pr_curve.png：ROC 曲线 + PR 曲线
- koopman_spectrum.png：Koopman 算子特征值谱随时间变化（复平面散点 + 模长曲线）
- topology_heatmap.png：网络拓扑异常热力图（边异常分数矩阵）
"""
from __future__ import annotations

import os
from typing import List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _ensure_output_dir(output_dir: str = "outputs") -> str:
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def plot_anomaly_score_curve(
    scores: np.ndarray,
    y_true: Optional[np.ndarray] = None,
    threshold: Optional[float] = None,
    attack_indices: Optional[dict] = None,
    output_dir: str = "outputs",
) -> str:
    out_dir = _ensure_output_dir(output_dir)
    path = os.path.join(out_dir, "anomaly_score_curve.png")

    plt.figure(figsize=(12, 5))
    plt.plot(scores, label="Anomaly Score", color="#1f77b4", linewidth=1.2)
    if threshold is not None:
        plt.axhline(threshold, color="#d62728", linestyle="--", linewidth=1.5, label=f"Threshold ({threshold:.3f})")
    if y_true is not None:
        attack_x = np.where(y_true == 1)[0]
        if len(attack_x) > 0:
            plt.scatter(attack_x, scores[attack_x], color="#d62728", s=12, label="Attack samples", alpha=0.7)
    if attack_indices:
        for atk_name, idx_list in attack_indices.items():
            if idx_list:
                plt.axvspan(min(idx_list), max(idx_list), color="#ff7f0e", alpha=0.15, label=f"{atk_name} window")
    plt.xlabel("Time Window Index")
    plt.ylabel("Anomaly Score")
    plt.title("Deep Koopman Network Traffic Anomaly Score")
    plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_roc_pr_curve(
    y_true: np.ndarray,
    scores: np.ndarray,
    output_dir: str = "outputs",
) -> str:
    from sklearn.metrics import roc_curve, precision_recall_curve, auc

    out_dir = _ensure_output_dir(output_dir)
    path = os.path.join(out_dir, "roc_pr_curve.png")

    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)

    fpr, tpr, _ = roc_curve(y_true, scores)
    roc_auc = auc(fpr, tpr)
    precision, recall, _ = precision_recall_curve(y_true, scores)
    pr_auc = auc(recall, precision)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(fpr, tpr, color="#1f77b4", linewidth=2, label=f"ROC (AUC = {roc_auc:.3f})")
    axes[0].plot([0, 1], [0, 1], color="#7f7f7f", linestyle="--", linewidth=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(recall, precision, color="#ff7f0e", linewidth=2, label=f"PR (AUC = {pr_auc:.3f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_koopman_spectrum(
    spectrum_history: List[np.ndarray],
    output_dir: str = "outputs",
) -> str:
    out_dir = _ensure_output_dir(output_dir)
    path = os.path.join(out_dir, "koopman_spectrum.png")

    if not spectrum_history:
        return path

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    last_eigs = spectrum_history[-1]
    axes[0].scatter(np.real(last_eigs), np.imag(last_eigs), color="#1f77b4", s=50, label="Final window", zorder=3)
    circle = plt.Circle((0, 0), 1.0, color="#7f7f7f", fill=False, linestyle="--", linewidth=1)
    axes[0].add_patch(circle)
    axes[0].axhline(0, color="black", linewidth=0.5)
    axes[0].axvline(0, color="black", linewidth=0.5)
    axes[0].set_xlabel("Real")
    axes[0].set_ylabel("Imag")
    axes[0].set_title("Koopman Eigenvalue Spectrum (Final Window)")
    axes[0].grid(alpha=0.3)
    axes[0].set_aspect("equal", adjustable="box")

    magnitudes = [np.abs(e).max() for e in spectrum_history]
    axes[1].plot(magnitudes, color="#ff7f0e", linewidth=2, marker="o", markersize=4)
    axes[1].set_xlabel("Time Window Index")
    axes[1].set_ylabel("Max |Eigenvalue|")
    axes[1].set_title("Dominant Koopman Eigenvalue Magnitude Over Time")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_topology_heatmap(
    edge_scores: np.ndarray,
    edge_list: List[Tuple[str, str]],
    output_dir: str = "outputs",
) -> str:
    out_dir = _ensure_output_dir(output_dir)
    path = os.path.join(out_dir, "topology_heatmap.png")

    if edge_scores.size == 0:
        return path

    plt.figure(figsize=(10, 6))
    im = plt.imshow(edge_scores.reshape(1, -1), aspect="auto", cmap="Reds")
    plt.colorbar(im, label="Edge Anomaly Score")
    plt.yticks([])
    if edge_list:
        plt.xticks(ticks=range(len(edge_list)), labels=[f"{s}->{d}" for s, d in edge_list], rotation=90, fontsize=6)
    plt.title("Network Topology Edge Anomaly Heatmap")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_spectral_distribution(
    X_attr: np.ndarray,
    y_attr: np.ndarray,
    feature_names: List[str],
    output_dir: str = "outputs",
    top_k: int = 5,
) -> str:
    """
    谱分布图：不同攻击类型下主导谱特征（谱熵、主导模态频率等）的箱线图分布。
    用于直观展示“攻击类型是否在谱特征上呈现可区分的簇”。
    """
    out_dir = _ensure_output_dir(output_dir)
    path = os.path.join(out_dir, "spectral_distribution.png")

    X_attr = np.asarray(X_attr, dtype=np.float64)
    y_attr = np.asarray(y_attr)
    classes = np.unique(y_attr)

    # 选取几个最具代表性的谱特征
    candidate_names = ["spectral_entropy", "spectral_centroid", "rest_mod_mean"]
    for i in range(min(top_k, 3)):
        candidate_names += [f"lambda_mod_{i}", f"dom_freq_{i}"]
    # 去重并只保留存在的特征
    seen = set()
    plot_names = []
    for nm in candidate_names:
        if nm in feature_names and nm not in seen:
            plot_names.append(nm)
            seen.add(nm)
    if not plot_names:
        # 兜底：取前 3 个特征
        plot_names = feature_names[:3]

    n_plot = len(plot_names)
    fig, axes = plt.subplots(1, n_plot, figsize=(4 * n_plot, 5), squeeze=False)
    axes = axes[0]

    for ax, name in zip(axes, plot_names):
        j = feature_names.index(name)
        col = X_attr[:, j]
        data = [col[y_attr == c] for c in classes]
        labels = [str(int(c)) for c in classes]
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, medianprops={"color": "black"})
        for patch in bp["boxes"]:
            patch.set_facecolor("#1f77b4")
            patch.set_alpha(0.6)
        ax.set_title(name.replace("_", " ").title())
        ax.set_xlabel("Attack Type")
        ax.set_ylabel("Feature Value")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_modal_energy_heatmap(
    X_attr: np.ndarray,
    y_attr: np.ndarray,
    feature_names: List[str],
    top_k: int = 5,
    output_dir: str = "outputs",
) -> str:
    """
    模态能量热力图：各攻击类型下主导模态能量占比的平均值矩阵。
    行=攻击类型，列=模态，展示能量是否集中在不同模态上。
    """
    out_dir = _ensure_output_dir(output_dir)
    path = os.path.join(out_dir, "modal_energy_heatmap.png")

    X_attr = np.asarray(X_attr, dtype=np.float64)
    y_attr = np.asarray(y_attr)
    classes = np.unique(y_attr)

    # 找出模态能量特征名（仅模态 i 的能量，排除 modal_energy_entropy）
    energy_names = [nm for nm in feature_names
                    if nm.startswith("modal_energy_") and nm.split("_")[-1].isdigit()]
    energy_names = sorted(energy_names, key=lambda nm: int(nm.split("_")[-1]))
    energy_names = energy_names[:top_k]

    if not energy_names:
        # 兜底：绘制空图
        plt.figure(figsize=(6, 4))
        plt.text(0.5, 0.5, "No modal energy features", ha="center", va="center")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        return path

    # 按攻击类型计算各模态能量平均占比
    matrix = []
    for c in classes:
        cols = [X_attr[:, feature_names.index(nm)] for nm in energy_names]
        mean_row = [float(np.mean(col[y_attr == c])) for col in cols]
        matrix.append(mean_row)
    matrix = np.array(matrix)  # (n_classes, n_modes)

    fig, ax = plt.subplots(figsize=(max(4, 0.8 * len(energy_names)), max(3, 0.5 * len(classes))))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd")
    plt.colorbar(im, ax=ax, label="Avg Modal Energy Ratio")

    ax.set_xticks(range(len(energy_names)))
    ax.set_xticklabels([nm.replace("modal_energy_", "Mode ") for nm in energy_names], rotation=45, ha="right")
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels([str(int(c)) for c in classes])
    ax.set_xlabel("Koopman Mode")
    ax.set_ylabel("Attack Type")
    ax.set_title("Average Modal Energy Ratio by Attack Type")

    # 在单元格上标注数值
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black", fontsize=8)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_effect_size_matrix(
    univariate_results: Dict[str, dict],
    output_dir: str = "outputs",
) -> str:
    """
    效应量矩阵图：Kruskal-Wallis ε² 效应量条形图（按 eps2 降序），
    并标注 BH-FDR 显著性。
    """
    out_dir = _ensure_output_dir(output_dir)
    path = os.path.join(out_dir, "effect_size_matrix.png")

    if not univariate_results:
        plt.figure(figsize=(6, 4))
        plt.text(0.5, 0.5, "No univariate results", ha="center", va="center")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        return path

    names = list(univariate_results.keys())
    eps2 = [univariate_results[n]["eps2"] for n in names]
    significant = [univariate_results[n].get("significant", False) for n in names]

    # 按 eps2 降序（已排序，但再确保一次）
    order = np.argsort(eps2)[::-1]
    names = [names[i] for i in order]
    eps2 = [eps2[i] for i in order]
    significant = [significant[i] for i in order]

    # 只取前 15 个，避免过于拥挤
    n_show = min(15, len(names))
    names_show = names[:n_show]
    eps2_show = eps2[:n_show]
    sig_show = significant[:n_show]

    fig, ax = plt.subplots(figsize=(max(8, 0.5 * n_show), 5))
    colors = ["#d62728" if sig else "#1f77b4" for sig in sig_show]
    bars = ax.bar(range(n_show), eps2_show, color=colors, alpha=0.8)

    ax.axhline(0.14, color="gray", linestyle="--", linewidth=1, label="ε² = 0.14 (large)")
    ax.set_xticks(range(n_show))
    ax.set_xticklabels(names_show, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Kruskal-Wallis ε² (effect size)")
    ax.set_title("Modal Feature Effect Sizes by Attack Type (red = BH-FDR significant)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


if __name__ == "__main__":
    scores = np.random.exponential(1.0, 200)
    y_true = np.zeros(200, dtype=int)
    y_true[150:180] = 1
    p1 = plot_anomaly_score_curve(scores, y_true=y_true, threshold=3.0)
    p2 = plot_roc_pr_curve(y_true, scores)
    print(f"Viz outputs: {p1}, {p2}")
    print("Viz self-check passed.")
