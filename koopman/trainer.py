"""
koopman/trainer.py - 深度 Koopman 自编码器训练循环

训练仅使用正常流量（自监督），无需攻击标签。
损失：L = MSE_recon + λ · MSE_koopman
其中 MSE_koopman = ||Z_{t+1} - K · Z_t||² 相邻时间步演化残差。
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .deep_koopman import DeepKoopmanAE


def train_deep_koopman(
    X_train: np.ndarray,
    X_val: np.ndarray | None = None,
    hidden_dim: int = 64,
    koopman_dim: int = 32,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    lambda_koopman: float = 0.5,
    device: str = "auto",
    verbose: bool = True,
) -> Tuple[DeepKoopmanAE, dict]:
    """
    训练 DeepKoopmanAE。

    输入:
        X_train: shape (T, input_dim) —— 正常流量的展平特征（每个时间步一个样本）
        X_val:   验证集，可选
        hidden_dim, koopman_dim: 模型超参
        epochs, batch_size, lr, weight_decay: 训练超参
        lambda_koopman: Koopman 演化损失权重
        device: "auto" | "cpu" | "cuda"
        verbose: 是否打印日志

    返回:
        model: 训练好的模型
        history: 训练日志字典
    """
    # 类型防御：YAML 可能把 1e-3 读成字符串，统一转成 float/int
    hidden_dim = int(hidden_dim)
    koopman_dim = int(koopman_dim)
    epochs = int(epochs)
    batch_size = int(batch_size)
    lr = float(lr)
    weight_decay = float(weight_decay)
    lambda_koopman = float(lambda_koopman)

    # 设备选择
    if device == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev = device
    device_t = torch.device(dev)

    input_dim = X_train.shape[1]
    model = DeepKoopmanAE(input_dim=input_dim, hidden_dim=hidden_dim, koopman_dim=koopman_dim).to(device_t)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    # 构造相邻时间步对 (z_t, z_{t+1}) 用于 Koopman 演化损失
    # 这里简化：在 forward 中直接对 batch 内的 x_t 和 x_{t+1} 分别编码，再计算残差
    train_tensor = torch.tensor(X_train, dtype=torch.float32)
    train_loader = DataLoader(TensorDataset(train_tensor), batch_size=batch_size, shuffle=True)

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device_t)
            B = batch_x.shape[0]

            # 为 Koopman 演化损失构造下一时刻输入：用 batch 内后移一位（循环）
            # 更严谨的做法是把连续时间步作为样本对，这里用 batch 内相邻样本近似
            batch_x_next = torch.roll(batch_x, shifts=-1, dims=0)

            optimizer.zero_grad()
            z_t, _, x_recon_t, _ = model(batch_x)
            z_t1, _, _, _ = model(batch_x_next)

            # 重构损失
            loss_recon = criterion(x_recon_t, batch_x)

            # Koopman 演化损失：||z_{t+1} - K z_t||²
            z_pred = model.koopman_step(z_t)
            loss_koopman = torch.mean(torch.sum((z_t1 - z_pred) ** 2, dim=1))

            loss = loss_recon + lambda_koopman * loss_koopman
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_train = epoch_loss / max(n_batches, 1)
        history["train_loss"].append(avg_train)

        # 验证
        if X_val is not None:
            model.eval()
            with torch.no_grad():
                val_x = torch.tensor(X_val, dtype=float32 if False else torch.float32).to(device_t)
                val_x_next = torch.roll(val_x, shifts=-1, dims=0)
                z_t, _, x_recon_t, _ = model(val_x)
                z_t1, _, _, _ = model(val_x_next)
                loss_recon = criterion(x_recon_t, val_x)
                z_pred = model.koopman_step(z_t)
                loss_koopman = torch.mean(torch.sum((z_t1 - z_pred) ** 2, dim=1))
                val_loss = (loss_recon + lambda_koopman * loss_koopman).item()
            history["val_loss"].append(val_loss)

        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            v = f", val={val_loss:.6f}" if X_val is not None else ""
            print(f"[Epoch {epoch+1}/{epochs}] train_loss={avg_train:.6f}{v}")

    return model, history


if __name__ == "__main__":
    # 自检：随机数据训练一个 epoch
    X = np.random.randn(200, 40).astype(np.float32)
    model, hist = train_deep_koopman(X, epochs=3, batch_size=32, verbose=True)
    print(f"Train history: {hist['train_loss']}")
    print("Trainer self-check passed.")
