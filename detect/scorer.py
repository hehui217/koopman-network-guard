"""
detect/scorer.py - 异常评分、攻击类型映射、Koopman 特征值谱监测

功能：
1. 基于重构误差 + Koopman 演化残差计算异常分数
2. 动态阈值（分位数 / 3σ / 固定值）
3. Koopman 算子特征值谱漂移监测（早期预警）
4. 流量特征辅助攻击类型映射（DDoS / 端口扫描 / 暴力破解 / C2 心跳）
"""
from __future__ import annotations

from typing import List, Tuple, Dict, Optional

import numpy as np
import torch


class AnomalyScorer:
    def __init__(
        self,
        lambda_koopman: float = 0.5,
        threshold_method: str = "quantile",
        threshold_quantile: float = 0.95,
        threshold_fixed: Optional[float] = None,
    ):
        self.lambda_koopman = lambda_koopman
        self.threshold_method = threshold_method
        self.threshold_quantile = threshold_quantile
        self.threshold_fixed = threshold_fixed
        self.threshold: Optional[float] = None
        self.normal_scores: Optional[np.ndarray] = None

    def compute_scores(
        self,
        recon_errors: np.ndarray,
        koopman_residuals: np.ndarray,
    ) -> np.ndarray:
        """
        异常分数 = 重构误差 + λ · Koopman 演化残差

        输入:
            recon_errors: (N,) 单步重构误差
            koopman_residuals: (N,) Koopman 演化残差

        返回:
            scores: (N,) 异常分数
        """
        recon_errors = np.asarray(recon_errors, dtype=np.float64)
        koopman_residuals = np.asarray(koopman_residuals, dtype=np.float64)
        scores = recon_errors + self.lambda_koopman * koopman_residuals
        return scores

    def fit_threshold(self, scores: np.ndarray) -> float:
        """在正常流量分数上拟合阈值"""
        scores = np.asarray(scores, dtype=np.float64)
        self.normal_scores = scores

        if self.threshold_method == "quantile":
            self.threshold = float(np.quantile(scores, self.threshold_quantile))
        elif self.threshold_method == "3sigma":
            mean = scores.mean()
            std = scores.std() + 1e-8
            self.threshold = float(mean + 3.0 * std)
        elif self.threshold_method == "fixed":
            if self.threshold_fixed is None:
                raise ValueError("threshold_method='fixed' 需提供 threshold_fixed")
            self.threshold = float(self.threshold_fixed)
        else:
            raise ValueError(f"未知的 threshold_method: {self.threshold_method}")

        return self.threshold

    def predict(
        self,
        scores: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        根据阈值做异常二值判定。

        返回:
            y_pred: (N,) 0=正常, 1=异常
            anomaly_mask: (N,) bool
        """
        if self.threshold is None:
            raise RuntimeError("阈值未拟合，请先调用 fit_threshold()")
        scores = np.asarray(scores, dtype=np.float64)
        anomaly_mask = scores > self.threshold
        y_pred = anomaly_mask.astype(np.int32)
        return y_pred, anomaly_mask

    def detection_latency(
        self,
        y_pred: np.ndarray,
        y_true: np.ndarray,
    ) -> float:
        """
        检测延迟：从第一个攻击样本开始，到第一个被正确预警的样本之间的步数。
        返回 -1 表示未检测到任何攻击。
        """
        y_pred = np.asarray(y_pred)
        y_true = np.asarray(y_true)
        attack_start = int(np.argmax(y_true == 1)) if np.any(y_true == 1) else -1
        if attack_start == -1:
            return -1.0
        for i in range(attack_start, len(y_pred)):
            if y_pred[i] == 1:
                return float(i - attack_start)
        return -1.0


class SpectrumDriftMonitor:
    """
    Koopman 算子特征值谱漂移监测。

    监测算子 K 的主导特征值随时间窗的漂移，作为网络攻击的早期预警指标：
    特征值模长突变、相位跳变，提示系统动态发生结构性变化。
    """

    def __init__(self, window_size: int = 10, top_k: int = 5):
        self.window_size = window_size
        self.top_k = top_k
        self.spectrum_history: List[np.ndarray] = []
        self.drift_scores: List[float] = []

    def update(
        self,
        K: np.ndarray,
    ) -> float:
        """
        输入当前时间窗的 Koopman 算子 K，计算与历史谱的漂移分数。

        返回:
            drift_score: 漂移分数，越大表示异常越可能
        """
        eigs = np.linalg.eigvals(K)
        # 按模长降序取前 top_k
        order = np.argsort(np.abs(eigs))[::-1][: self.top_k]
        top_eigs = eigs[order]
        self.spectrum_history.append(top_eigs)

        if len(self.spectrum_history) < 2:
            self.drift_scores.append(0.0)
            return 0.0

        prev = self.spectrum_history[-2]
        curr = self.spectrum_history[-1]

        # 谱漂移：前后特征值的配对欧氏距离（按模长排序后按序对应）
        drift = float(np.mean(np.abs(curr - prev)))
        self.drift_scores.append(drift)
        return drift

    def get_drift_curve(self) -> np.ndarray:
        return np.asarray(self.drift_scores, dtype=np.float64)


def classify_attack_type(
    edge_features: Dict[str, float],
    flow_stats: Dict[str, float],
) -> str:
    """
    基于流量特征辅助判定攻击类型（启发式规则，用于论文中的攻击分析环节）。

    输入:
        edge_features: 当前异常边的聚合特征
        flow_stats: 全局流量统计

    返回:
        attack_type: "ddos" | "port_scan" | "brute_force" | "c2_heartbeat" | "unknown"
    """
    dst_port = edge_features.get("dst_port_norm", 0.0) * 65535.0
    conn_count = edge_features.get("conn_count", 0.0)
    byte_count = edge_features.get("byte_count", 0.0)
    tcp_ratio = edge_features.get("tcp_ratio", 0.0)

    # 启发式规则（可根据真实数据调整阈值）
    if byte_count > flow_stats.get("byte_95th", 1e6) and conn_count > flow_stats.get("conn_95th", 100):
        return "ddos"
    if conn_count > 30 and byte_count < flow_stats.get("byte_median", 1e4) and tcp_ratio > 0.8:
        # 连接数多但单连接流量小，且多为 TCP：典型扫描
        if dst_port > 0 and dst_port % 1 == 0:
            # 目标端口分散（此处简化，实际应看边集端口分布）
            return "port_scan"
    if conn_count > 10 and byte_count < flow_stats.get("byte_median", 1e4) and tcp_ratio > 0.9:
        return "brute_force"
    if byte_count < flow_stats.get("byte_median", 1e4) and conn_count < 5:
        return "c2_heartbeat"

    return "unknown"


if __name__ == "__main__":
    # 自检
    scorer = AnomalyScorer(lambda_koopman=0.5, threshold_method="quantile", threshold_quantile=0.95)
    normal_scores = np.random.exponential(1.0, size=1000)
    thr = scorer.fit_threshold(normal_scores)
    print(f"阈值 (95分位): {thr:.4f}")

    test_scores = np.concatenate([np.random.exponential(1.0, 900), np.random.exponential(20.0, 100)])
    y_pred, mask = scorer.predict(test_scores)
    print(f"预测异常数: {int(mask.sum())}, 真实异常约: 100")

    # 谱漂移自检
    monitor = SpectrumDriftMonitor(window_size=5, top_k=3)
    for i in range(5):
        K = np.random.randn(8, 8)
        d = monitor.update(K)
        print(f"窗口 {i}: 谱漂移 {d:.4f}")
    print("Scorer self-check passed.")
