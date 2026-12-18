"""
koopman/deep_koopman.py - 深度 Koopman 自编码器 (PyTorch)

架构（两种编码器可选）：
1. MLP Encoder：忽略图结构，直接对展平边特征编码（基线）
2. GCN Encoder：图卷积捕捉节点间空间拓扑，再编码到可观测空间（主方法）

    X_t (N_nodes × F)
        ↓ GCN/MLP Encoder
    Z_t ∈ R^(N_nodes × koopman_dim)  (高维可观测空间)
        ↓ Koopman 算子 K (线性演化，K ∈ R^(koopman_dim × koopman_dim))
    Ẑ_{t+1} = K · Z_t
        ↓ Decoder (MLP)
    X̂_t ∈ R^(N_nodes × F)  (重构回原始空间)

损失：
    L = MSE_recon + λ · MSE_koopman
    MSE_koopman = ||Z_{t+1} - K · Z_t||_F²  (相邻时间步演化残差)
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class GraphConvolution(nn.Module):
    """单层图卷积：H' = σ(Â · H · W)"""
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        输入:
            x: (N_nodes, in_features)
            adj: (N_nodes, N_nodes) 已归一化的邻接矩阵（带自环）
        返回:
            out: (N_nodes, out_features)
        """
        support = x @ self.weight  # (N, out)
        out = adj @ support        # (N, out)
        if self.bias is not None:
            out = out + self.bias
        return out


class GCNEncoder(nn.Module):
    """两层 GCN 编码器，捕捉网络流量图的空间拓扑结构。"""
    def __init__(self, input_dim: int, hidden_dim: int, koopman_dim: int, n_nodes: int):
        super().__init__()
        self.n_nodes = n_nodes
        self.gc1 = GraphConvolution(input_dim, hidden_dim)
        self.gc2 = GraphConvolution(hidden_dim, koopman_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        输入:
            x: (B, N_nodes, input_dim) 或 (N_nodes, input_dim)
            adj: (N_nodes, N_nodes)
        返回:
            z: (B, N_nodes, koopman_dim) 或 (N_nodes, koopman_dim)
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)  # (1, N, F)
            squeezed = True
        else:
            squeezed = False

        B, N, F = x.shape
        # 对每个批次独立做 GCN
        h = self.relu(self.gc1(x, adj))  # (B, N, H)
        h = self.dropout(h)
        z = self.gc2(h, adj)             # (B, N, D)
        z = self.relu(z)

        if squeezed:
            z = z.squeeze(0)
        return z


class DeepKoopmanAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        koopman_dim: int = 32,
        n_nodes: Optional[int] = None,
        use_gcn: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.koopman_dim = koopman_dim
        self.n_nodes = n_nodes
        self.use_gcn = use_gcn

        if use_gcn and n_nodes is not None:
            # GCN 路径：(N, F) -> GCN -> (N, D) -> 展平 -> Decoder -> (N, F)
            self.encoder = GCNEncoder(input_dim, hidden_dim, koopman_dim, n_nodes)
            # Decoder 输入是展平后的可观测空间 (N*D,)，输出展平后的原始空间 (N*F,)
            decoder_in = n_nodes * koopman_dim
            decoder_out = n_nodes * input_dim
        else:
            # MLP 路径：(F,) -> MLP -> (D,) -> (F,)
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, koopman_dim),
            )
            decoder_in = koopman_dim
            decoder_out = input_dim

        # Koopman 算子 K：高维空间内的线性演化（无偏置，严格线性）
        self.K = nn.Linear(koopman_dim, koopman_dim, bias=False)

        # Decoder：可观测空间 -> 原始空间
        self.decoder = nn.Sequential(
            nn.Linear(decoder_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, decoder_out),
        )

    def encode(self, x: torch.Tensor, adj: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.use_gcn:
            assert adj is not None and self.n_nodes is not None, "GCN 需要 adj 和 n_nodes"
            return self.encoder(x, adj)  # (B, N, D) 或 (N, D)
        return self.encoder(x)  # (B, D) 或 (D,)

    def koopman_step(self, z: torch.Tensor) -> torch.Tensor:
        """
        Koopman 算子线性演化。
        输入 z: (B, N, D) 或 (B, D) 或 (N, D) 或 (D,)
        输出 同形状
        """
        if z.dim() == 3:  # (B, N, D)
            B, N, D = z.shape
            z_flat = z.reshape(B * N, D)
            out = self.K(z_flat)
            return out.reshape(B, N, D)
        elif z.dim() == 2:
            return self.K(z)
        else:
            return self.K(z.unsqueeze(0)).squeeze(0)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if self.use_gcn and z.dim() == 3:
            B, N, D = z.shape
            z_flat = z.reshape(B, N * D)
            out = self.decoder(z_flat)  # (B, N*input_dim)
            return out.reshape(B, N, self.input_dim)
        return self.decoder(z)

    def forward(
        self,
        x: torch.Tensor,
        adj: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        输入:
            x: 单个时间步的特征
               - MLP: (B, input_dim)
               - GCN: (B, N_nodes, input_dim)
            adj: GCN 邻接矩阵 (N_nodes, N_nodes)，可选

        返回:
            z:           编码后可观测状态
            z_pred:      Koopman 算子预测的下一状态（同形状 z）
            x_recon:     重构后的原始空间 (B, input_dim)
            koopman_res: ||z - K z||² 的逐样本残差（用于调试，训练时用相邻时间步）
        """
        z = self.encode(x, adj)
        z_pred = self.koopman_step(z)
        x_recon = self.decode(z)
        # 逐样本重构残差（简化版，训练时 trainer 用相邻时间步算真正的 Koopman 残差）
        if z.dim() == 3:
            koopman_res = torch.sum((z - z_pred) ** 2, dim=(1, 2))
        else:
            koopman_res = torch.sum((z - z_pred) ** 2, dim=1)
        return z, z_pred, x_recon, koopman_res

    @torch.no_grad()
    def reconstruct_error(self, x: torch.Tensor, adj: Optional[torch.Tensor] = None) -> torch.Tensor:
        """单步重构误差 ||x - decoder(encoder(x))||²"""
        _, _, x_recon, _ = self.forward(x, adj)
        if x_recon.dim() == 2:
            return torch.sum((x - x_recon) ** 2, dim=1)
        else:
            return torch.sum((x - x_recon) ** 2, dim=(1, 2))

    @torch.no_grad()
    def koopman_evolution_error(
        self,
        z_t: torch.Tensor,
        z_t1: torch.Tensor,
        adj: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Koopman 演化残差 ||z_{t+1} - K z_t||²"""
        z_pred = self.koopman_step(z_t)
        if z_pred.dim() == 3:
            return torch.sum((z_t1 - z_pred) ** 2, dim=(1, 2))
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
        adj: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        从初始可观测状态 z_0 开始，利用 Koopman 算子 K 递推多步。

        输入:
            z_0: (N, D) 或 (B, N, D) 或 (D,) 或 (B, D)
            steps: 预测步数
            adj: GCN 邻接矩阵（可选）

        返回:
            zs: (steps+1, ...) 同输入形状
        """
        z = z_0.to(self.device)
        zs = [z]
        for _ in range(steps):
            z = self.model.koopman_step(z)
            zs.append(z)
        return torch.stack(zs, dim=0)

    @torch.no_grad()
    def decode_trajectory(
        self,
        zs: torch.Tensor,
        adj: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """将可观测空间轨迹解码回原始空间。"""
        return self.model.decode(zs, adj)


if __name__ == "__main__":
    # 简单自检
    model = DeepKoopmanAE(input_dim=160, hidden_dim=64, koopman_dim=32)
    x = torch.randn(8, 160)
    z, z_pred, x_recon, res = model(x)
    print(f"MLP: z={z.shape}, x_recon={x_recon.shape}, res={res.shape}")

    # GCN 自检
    n_nodes, feat_dim = 10, 8
    model_gcn = DeepKoopmanAE(input_dim=feat_dim, hidden_dim=32, koopman_dim=16,
                              n_nodes=n_nodes, use_gcn=True)
    x_gcn = torch.randn(4, n_nodes, feat_dim)
    adj = torch.eye(n_nodes) + torch.rand(n_nodes, n_nodes) * 0.1
    adj = adj / adj.sum(dim=1, keepdims=True)
    z_g, zp_g, xr_g, res_g = model_gcn(x_gcn, adj)
    print(f"GCN: z={z_g.shape}, x_recon={xr_g.shape}, res={res_g.shape}")
    print("DeepKoopmanAE self-check passed.")
