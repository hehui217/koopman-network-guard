"""
koopman/deep_koopman.py - 深度 Koopman 自编码器 (PyTorch)

架构：
    X_t (展平边特征向量)
        ↓ Encoder (MLP)
    Z_t ∈ R^koopman_dim  (高维可观测空间)
        ↓ Koopman 算子 K (线性层，无偏置)
    Ẑ_{t+1} = K · Z_t
        ↓ Decoder (MLP)
    X̂_t ∈ R^(N_edges * F)  (重构回原始空间)

损失：
    L = ||X_t - X̂_t||² + λ · ||Z_{t+1} - K · Z_t||²
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


class DeepKoopmanAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        koopman_dim: int = 32,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.koopman_dim = koopman_dim

        # Encoder: 展平特征 -> 可观测空间
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, koopman_dim),
        )

        # Koopman 算子 K：高维空间内的线性演化（无偏置，严格线性）
        self.K = nn.Linear(koopman_dim, koopman_dim, bias=False)

        # Decoder: 可观测空间 -> 原始空间
        self.decoder = nn.Sequential(
            nn.Linear(koopman_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def koopman_step(self, z: torch.Tensor) -> torch.Tensor:
        return self.K(z)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        输入:
            x: shape (B, input_dim) —— 单个时间步的展平边特征（批次）

        返回:
            z:           编码后可观测状态 (B, koopman_dim)
            z_next_pred: Koopman 算子预测的下一状态 (B, koopman_dim)
            x_recon:     重构后的原始空间 (B, input_dim)
            koopman_res: ||z_next - K z||² 的逐样本残差 (B,)
        """
        z = self.encode(x)
        z_pred = self.koopman_step(z)
        x_recon = self.decode(z)
        koopman_res = torch.sum((z - z_pred) ** 2, dim=1)  # 这里简化：自回归残差在 trainer 中用相邻时间步计算
        return z, z_pred, x_recon, koopman_res

    @torch.no_grad()
    def reconstruct_error(self, x: torch.Tensor) -> torch.Tensor:
        """单步重构误差 ||x - decoder(encoder(x))||²"""
        _, _, x_recon, _ = self.forward(x)
        return torch.sum((x - x_recon) ** 2, dim=1)

    @torch.no_grad()
    def koopman_evolution_error(self, z_t: torch.Tensor, z_t1: torch.Tensor) -> torch.Tensor:
        """Koopman 演化残差 ||z_{t+1} - K z_t||²"""
        z_pred = self.koopman_step(z_t)
        return torch.sum((z_t1 - z_pred) ** 2, dim=1)


class KoopmanPredictor:
    """基于训练好的 DeepKoopmanAE 做多步滚动预测。"""

    def __init__(self, model: DeepKoopmanAE, device: str = "cpu"):
        self.model = model
        self.model.eval()
        self.device = device
        self.model.to(device)

    @torch.no_grad()
    def predict_multi_step(
        self,
        z_0: torch.Tensor,
        steps: int,
    ) -> torch.Tensor:
        """
        从初始可观测状态 z_0 开始，利用 Koopman 算子 K 递推多步。

        输入:
            z_0: (koopman_dim,) 或 (B, koopman_dim)
            steps: 预测步数

        返回:
            zs: (steps+1, koopman_dim) 或 (B, steps+1, koopman_dim)
        """
        batched = z_0.dim() == 2
        z = z_0 if batched else z_0.unsqueeze(0)  # (B, D)
        zs = [z]
        for _ in range(steps):
            z = self.model.koopman_step(z)
            zs.append(z)
        out = torch.stack(zs, dim=1 if batched else 0)
        return out if batched else out.squeeze(1)

    @torch.no_grad()
    def decode_trajectory(
        self,
        zs: torch.Tensor,
    ) -> torch.Tensor:
        """将可观测空间轨迹解码回原始空间。"""
        batched = zs.dim() == 3
        if not batched:
            zs = zs.unsqueeze(0)  # (1, steps+1, D)
        B, S, D = zs.shape
        x_hat = self.model.decoder(zs.view(B * S, D)).view(B, S, -1)
        return x_hat if batched else x_hat.squeeze(0)


if __name__ == "__main__":
    # 简单自检
    model = DeepKoopmanAE(input_dim=160, hidden_dim=64, koopman_dim=32)
    x = torch.randn(8, 160)
    z, z_pred, x_recon, res = model(x)
    print(f"z: {z.shape}, z_pred: {z_pred.shape}, x_recon: {x_recon.shape}, res: {res.shape}")
    print("DeepKoopmanAE self-check passed.")
