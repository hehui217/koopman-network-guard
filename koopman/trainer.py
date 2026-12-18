"""
koopman/trainer.py - 深度 Koopman 自编码器训练循环（含早停、LR 调度、检查点）

训练仅使用正常流量（自监督），无需攻击标签。
损失：L = MSE_recon + λ · MSE_koopman
其中 MSE_koopman = ||Z_{t+1} - K · Z_t||_F²，Z_t = Encoder(X_t)，
且 (X_t, X_{t+1}) 为**真实时间相邻**的两个时窗，绝不使用 torch.roll 伪造。

新增：
- EarlyStopping：验证 Loss 不下降则提前终止
- ReduceLROnPlateau：验证 Loss 平台期自动降低学习率
- ModelCheckpoint：保存最佳模型权重
- 支持 GCN 编码器（需 adj 邻接矩阵）
- 训练集/验证集按时间顺序切分，配对构造 (X_t, X_{t+1})
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .deep_koopman import DeepKoopmanAE


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 1e-4, verbose: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_score: Optional[float] = None
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        if self.best_score is None:
            self.best_score = val_loss
        elif val_loss > self.best_score - self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f"[EarlyStopping] counter {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_loss
            self.counter = 0
        return self.early_stop


def _make_pairs(
    X: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    从时间序列 X 构造真实时间相邻配对 (X_t, X_{t+1})。

    输入:
        X: shape (T, ...) —— 时间顺序排列的特征张量

    返回:
        X_t: shape (T-1, ...) —— 时刻 t 的样本
        X_t1: shape (T-1, ...) —— 时刻 t+1 的样本（与 X_t 真实相邻）
    """
    if len(X) < 2:
        raise ValueError("X 长度必须 >= 2，无法构造时间相邻配对")
    return X[:-1], X[1:]


def train_deep_koopman(
    X_train: np.ndarray,
    X_val: np.ndarray | None = None,
    adj_train: Optional[np.ndarray] = None,
    adj_val: Optional[np.ndarray] = None,
    hidden_dim: int = 64,
    koopman_dim: int = 32,
    n_nodes: Optional[int] = None,
    use_gcn: bool = False,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    lambda_koopman: float = 0.5,
    device: str = "auto",
    patience: int = 10,
    save_path: Optional[str] = None,
    verbose: bool = True,
) -> Tuple[DeepKoopmanAE, dict]:
    """
    训练 DeepKoopmanAE。

    输入:
        X_train: shape (T, input_dim) 或 (T, N_nodes, input_dim) —— 训练集（时间顺序）
        X_val:   验证集，可选（时间顺序）
        adj_train/adg_val: GCN 邻接矩阵 (N_nodes, N_nodes)，GCN 模式下必需
        hidden_dim, koopman_dim: 模型超参
        n_nodes: GCN 模式下的节点数
        use_gcn: 是否使用 GCN 编码器
        epochs, batch_size, lr, weight_decay: 训练超参
        lambda_koopman: Koopman 演化损失权重
        device: "auto" | "cpu" | "cuda"
        patience: 早停耐心值
        save_path: 最佳模型保存路径
        verbose: 是否打印日志

    返回:
        model: 训练好的模型（加载最佳权重）
        history: 训练日志字典
    """
    # 类型防御
    hidden_dim = int(hidden_dim)
    koopman_dim = int(koopman_dim)
    epochs = int(epochs)
    batch_size = int(batch_size)
    lr = float(lr)
    weight_decay = float(weight_decay)
    lambda_koopman = float(lambda_koopman)

    # 设备
    if device == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev = device
    device_t = torch.device(dev)

    # 输入维度
    if X_train.ndim == 3:
        input_dim = X_train.shape[2]
    else:
        input_dim = X_train.shape[1]

    model = DeepKoopmanAE(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        koopman_dim=koopman_dim,
        n_nodes=n_nodes,
        use_gcn=use_gcn,
    ).to(device_t)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(3, patience // 2)
    )
    criterion = nn.MSELoss()
    early_stopping = EarlyStopping(patience=patience, verbose=verbose)

    # 构造真实时间相邻配对 (X_t, X_{t+1})
    X_train_t, X_train_t1 = _make_pairs(X_train)
    train_tensor_t = torch.tensor(X_train_t, dtype=torch.float32)
    train_tensor_t1 = torch.tensor(X_train_t1, dtype=torch.float32)
    train_loader = DataLoader(
        TensorDataset(train_tensor_t, train_tensor_t1),
        batch_size=batch_size,
        shuffle=True,  # 配对内部已固定时间相邻，batch 间可以 shuffle
    )

    history = {"train_loss": [], "val_loss": [], "lr": []}
    best_val = float("inf")
    best_state = None

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for batch_t, batch_t1 in train_loader:
            batch_t = batch_t.to(device_t)
            batch_t1 = batch_t1.to(device_t)

            optimizer.zero_grad()

            if use_gcn and adj_train is not None:
                adj_t = torch.tensor(adj_train, dtype=torch.float32).to(device_t)
                z_t, _, x_recon_t, _ = model(batch_t, adj_t)
                z_t1, _, x_recon_t1, _ = model(batch_t1, adj_t)
            else:
                z_t, _, x_recon_t, _ = model(batch_t)
                z_t1, _, x_recon_t1, _ = model(batch_t1)

            # 重构损失：重构 X_t（时刻 t 的原始输入）
            loss_recon = criterion(x_recon_t, batch_t)

            # Koopman 演化损失：||z_{t+1} - K z_t||_F²，真实时间相邻
            z_pred = model.koopman_step(z_t)
            if z_pred.dim() == 3:
                loss_koopman = torch.mean(torch.sum((z_t1 - z_pred) ** 2, dim=(1, 2)))
            else:
                loss_koopman = torch.mean(torch.sum((z_t1 - z_pred) ** 2, dim=1))

            loss = loss_recon + lambda_koopman * loss_koopman
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_train = epoch_loss / max(n_batches, 1)
        history["train_loss"].append(avg_train)

        # 验证
        val_loss = float("inf")
        if X_val is not None:
            X_val_t, X_val_t1 = _make_pairs(X_val)
            val_tensor_t = torch.tensor(X_val_t, dtype=torch.float32).to(device_t)
            val_tensor_t1 = torch.tensor(X_val_t1, dtype=torch.float32).to(device_t)
            model.eval()
            with torch.no_grad():
                if use_gcn and adj_val is not None:
                    adj_v = torch.tensor(adj_val, dtype=torch.float32).to(device_t)
                    z_t, _, x_recon_t, _ = model(val_tensor_t, adj_v)
                    z_t1, _, _, _ = model(val_tensor_t1, adj_v)
                else:
                    z_t, _, x_recon_t, _ = model(val_tensor_t)
                    z_t1, _, _, _ = model(val_tensor_t1)
                loss_recon = criterion(x_recon_t, val_tensor_t)
                z_pred = model.koopman_step(z_t)
                if z_pred.dim() == 3:
                    loss_koopman = torch.mean(torch.sum((z_t1 - z_pred) ** 2, dim=(1, 2)))
                else:
                    loss_koopman = torch.mean(torch.sum((z_t1 - z_pred) ** 2, dim=1))
                val_loss = (loss_recon + lambda_koopman * loss_koopman).item()
            history["val_loss"].append(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        history["lr"].append(current_lr)

        # 早停与 LR 调度
        if X_val is not None:
            scheduler.step(val_loss)
            if verbose and (epoch % 5 == 0 or epoch == epochs - 1):
                print(f"[Epoch {epoch+1}/{epochs}] train={avg_train:.6f}, val={val_loss:.6f}, lr={current_lr:.2e}")
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                if save_path:
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    torch.save(model.state_dict(), save_path)
            if early_stopping(val_loss):
                if verbose:
                    print(f"[EarlyStopping] 触发早停于第 {epoch+1} 轮")
                break
        else:
            if verbose and (epoch % 5 == 0 or epoch == epochs - 1):
                print(f"[Epoch {epoch+1}/{epochs}] train={avg_train:.6f}")

    # 加载最佳权重
    if best_state is not None:
        model.load_state_dict(best_state)
    elif save_path and os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path, map_location=device_t))

    return model, history


if __name__ == "__main__":
    X = np.random.randn(200, 40).astype(np.float32)
    model, hist = train_deep_koopman(X, epochs=3, batch_size=32, verbose=True)
    print(f"Train history: {hist['train_loss']}")
    print("Trainer self-check passed.")
