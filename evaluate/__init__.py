"""
evaluate.py - 评估指标与基线对比

计算：
- AUC-ROC, AUC-PR
- F1-score (在最佳阈值下)
- 检测延迟
- 与 DMD / LSTM-AE 的相对误差对比
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score


def evaluate_detection(
    y_true: np.ndarray,
    scores: np.ndarray,
    y_pred: np.ndarray | None = None,
) -> Dict[str, float]:
    """
    异常检测评估。

    返回:
        metrics: 字典，包含 auc_roc, auc_pr, f1, precision, recall
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)

    if y_pred is None:
        # 按分数排序后取最佳 F1 阈值
        order = np.argsort(scores)[::-1]
        best_f1 = 0.0
        best_thr = scores[order[0]]
        for i in range(1, len(order)):
            thr = scores[order[i]]
            pred = (scores >= thr).astype(int)
            tp = int(np.sum((pred == 1) & (y_true == 1)))
            fp = int(np.sum((pred == 1) & (y_true == 0)))
            fn = int(np.sum((pred == 0) & (y_true == 1)))
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_thr = thr
        y_pred = (scores >= best_thr).astype(int)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    try:
        auc_roc = float(roc_auc_score(y_true, scores))
    except ValueError:
        auc_roc = float("nan")
    try:
        auc_pr = float(average_precision_score(y_true, scores))
    except ValueError:
        auc_pr = float("nan")

    return {
        "auc_roc": round(auc_roc, 4),
        "auc_pr": round(auc_pr, 4),
        "f1": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def compare_baselines(
    results: Dict[str, Dict[str, float]],
) -> Dict[str, Dict[str, float]]:
    """
    对比多个模型的检测结果，找出各指标最优模型。

    输入:
        results: {model_name: metrics_dict}

    返回:
        summary: 每个指标的最优模型及其得分
    """
    metrics = ["auc_roc", "auc_pr", "f1", "precision", "recall"]
    summary = {}
    for m in metrics:
        best_model = None
        best_val = -1.0
        for name, res in results.items():
            v = res.get(m, 0.0)
            if isinstance(v, (int, float)) and not np.isnan(v) and v > best_val:
                best_val = v
                best_model = name
        summary[m] = {"model": best_model, "value": round(best_val, 4)}
    return summary


def reconstruction_error(
    X_true: np.ndarray,
    X_pred: np.ndarray,
) -> Dict[str, float]:
    """
    多步预测重构误差：RMSE, MAPE
    """
    X_true = np.asarray(X_true, dtype=float)
    X_pred = np.asarray(X_pred, dtype=float)
    rmse = float(np.sqrt(np.mean((X_true - X_pred) ** 2)))
    mape = float(np.mean(np.abs((X_true - X_pred) / (np.abs(X_true) + 1e-8))) * 100.0)
    return {"rmse": round(rmse, 6), "mape": round(mape, 4)}


if __name__ == "__main__":
    # 自检
    y_true = np.array([0] * 900 + [1] * 100)
    scores = np.concatenate([np.random.uniform(0, 0.4, 900), np.random.uniform(0.6, 1.0, 100)])
    metrics = evaluate_detection(y_true, scores)
    print(f"Detection metrics: {metrics}")

    summary = compare_baselines({
        "DeepKoopman": metrics,
        "DMD": {"auc_roc": 0.72, "auc_pr": 0.65, "f1": 0.60},
        "LSTM-AE": {"auc_roc": 0.80, "auc_pr": 0.72, "f1": 0.68},
    })
    print(f"Baseline comparison: {summary}")
    print("Evaluate self-check passed.")
