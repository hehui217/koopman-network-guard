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


if __name__ == "__main__":
    scores = np.random.exponential(1.0, 200)
    y_true = np.zeros(200, dtype=int)
    y_true[150:180] = 1
    p1 = plot_anomaly_score_curve(scores, y_true=y_true, threshold=3.0)
    p2 = plot_roc_pr_curve(y_true, scores)
    print(f"Viz outputs: {p1}, {p2}")
    print("Viz self-check passed.")
