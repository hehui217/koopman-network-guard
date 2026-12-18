"""
koopman/dmd.py - 经典动态模态分解 (DMD) 基线

用于与深度 Koopman 自编码器对比，验证深度方法对非线性网络流量的优势。
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


class DMD:
    def __init__(self, rank: int | None = None):
        self.rank = rank
        self.A = None
        self.modes = None
        self.eigs = None

    def fit(self, X: np.ndarray) -> "DMD":
        """
        经典 DMD：X = [x_1, ..., x_m], X' = [x_2, ..., x_{m+1}]
        求解 A 使得 X' ≈ A X，A = X' X^+ (Moore-Penrose 伪逆)
        """
        X = X.T  # (features, time)
        X0 = X[:, :-1]
        X1 = X[:, 1:]

        # 奇异值分解
        U, S, Vh = np.linalg.svd(X0, full_matrices=False)
        if self.rank is not None:
            U = U[:, :self.rank]
            S = S[:self.rank]
            Vh = Vh[:self.rank, :]

        # A_tilde = U^* X1 V S^{-1}
        A_tilde = U.conj().T @ X1 @ Vh.conj().T @ np.diag(1.0 / S)

        # 特征分解
        eigs, W = np.linalg.eig(A_tilde)
        self.eigs = eigs
        self.modes = X1 @ Vh.conj().T @ np.diag(1.0 / S) @ W

        # 近似算子 A (在原始空间)
        self.A = X1 @ np.linalg.pinv(X0)

        return self

    def predict(self, x0: np.ndarray, steps: int) -> np.ndarray:
        """从 x0 开始递推多步预测。"""
        if self.A is None:
            raise RuntimeError("DMD 未训练，请先调用 fit()")
        x = x0.reshape(-1, 1)
        traj = [x.copy()]
        for _ in range(steps):
            x = self.A @ x
            traj.append(x.copy())
        return np.hstack(traj).T  # (steps+1, features)

    def reconstruct_error(self, X: np.ndarray) -> float:
        """重构误差 ||X - A X||²"""
        if self.A is None:
            raise RuntimeError("DMD 未训练")
        X = X.T
        X0 = X[:, :-1]
        X1 = X[:, 1:]
        X1_pred = self.A @ X0
        return float(np.mean((X1 - X1_pred) ** 2))


if __name__ == "__main__":
    # 自检
    np.random.seed(0)
    X = np.random.randn(100, 20).astype(np.float32)
    dmd = DMD(rank=10)
    dmd.fit(X)
    err = dmd.reconstruct_error(X)
    print(f"DMD reconstruct error: {err:.6f}")
    traj = dmd.predict(X[0], steps=5)
    print(f"Prediction trajectory shape: {traj.shape}")
    print("DMD self-check passed.")
