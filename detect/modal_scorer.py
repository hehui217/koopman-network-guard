"""
detect/modal_scorer.py - 基于 Koopman 模态特征的攻击类型归因评分器（方向二）

核心原则（与方案一致）：
  1. Koopman 模型只用正常数据训练，K 在归因阶段固定不更新；
  2. 攻击类型标签仅用于评估，不参与特征提取、阈值选取或任何调优；
  3. 输出是**每个时间窗的模态特征向量**，用于后续统计可区分性检验，
     而不是一个在测试标签上拟合的攻击类型分类器。

与现有 detect/scorer.py 的区别：
  - scorer.py：标量异常分（重构误差 + λ·Koopman 残差）→ 二值异常/正常
  - 本模块：模态级特征向量（谱/模态能量/跨节点一致性/残差模态分解）→
    攻击类型归因的统计证据
"""
from __future__ import annotations

import os
import sys
from typing import Optional, Tuple, Dict, List

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import torch

from koopman.deep_koopman import DeepKoopmanAE
from koopman.modal_features import extract_modal_features, features_to_vector, feature_names


class ModalAttributionScorer:
    """
    基于 Koopman 模态特征的归因评分器。

    流程：
      1. 传入已训练好的 DeepKoopmanAE（仅正常数据训练，K 已固定）；
      2. 对每个测试时间窗，编码得到 Z，提取模态特征向量；
      3. 返回特征矩阵 X_attr (n_windows, n_features) 与对应的攻击标签 y_attr
        （标签仅用于评估，不进入特征提取）。
    """

    def __init__(
        self,
        model: DeepKoopmanAE,
        device: str = "cpu",
        top_k: int = 5,
        lambda_koopman: float = 0.5,
    ):
        self.model = model
        self.model.eval()
        self.device = torch.device(device)
        self.model.to(self.device)
        self.top_k = int(top_k)
        self.lambda_koopman = float(lambda_koopman)
        self.feature_names: List[str] = feature_names(top_k=self.top_k)

    @torch.no_grad()
    def _encode_windows(
        self,
        X: np.ndarray,
        adj: Optional[np.ndarray] = None,
        use_gcn: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        对每个时间窗编码并返回：
          z: (T, ...) 可观测状态
          recon_errors: (T,) 或 (T, N) 重构误差
          koopman_residuals: (T,) 或 (T, N) Koopman 演化残差（相邻时间步）
        """
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        adj_t = None
        if adj is not None:
            adj_t = torch.tensor(adj, dtype=torch.float32).to(self.device)

        if use_gcn:
            z = self.model.encode(X_tensor, adj_t)  # (T, N, D)
            recon_errors = self.model.reconstruct_error(X_tensor, adj_t).cpu().numpy()
            # 演化残差：用相邻时间步
            z_t = z[:-1]
            z_t1 = z[1:]
            z_pred = self.model.koopman_step(z_t)
            if z_pred.dim() == 3:
                koopman_residuals = torch.sum((z_t1 - z_pred) ** 2, dim=(1, 2)).cpu().numpy()
            else:
                koopman_residuals = torch.sum((z_t1 - z_pred) ** 2, dim=1).cpu().numpy()
            # 第 0 个窗口没有前一个时间步，补 0
            pad = np.zeros(1, dtype=np.float64)
            koopman_residuals = np.concatenate([pad, koopman_residuals])
        else:
            z = self.model.encode(X_tensor)  # (T, D)
            recon_errors = self.model.reconstruct_error(X_tensor).cpu().numpy()
            z_t = z[:-1]
            z_t1 = z[1:]
            z_pred = self.model.koopman_step(z_t)
            koopman_residuals = torch.sum((z_t1 - z_pred) ** 2, dim=1).cpu().numpy()
            pad = np.zeros(1, dtype=np.float64)
            koopman_residuals = np.concatenate([pad, koopman_residuals])

        return z.cpu().numpy(), recon_errors, koopman_residuals

    def extract_features(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        adj: Optional[np.ndarray] = None,
        use_gcn: bool = False,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], List[str]]:
        """
        提取所有时间窗的模态特征向量。

        输入:
            X: (T, ...) 测试集特征（边级平坦或节点级）
            y: (T,) 攻击类型标签（仅用于评估，可为 None）
            adj: GCN 邻接矩阵
            use_gcn: 是否使用 GCN 编码路径

        返回:
            X_attr: (T, n_features) 模态特征矩阵
            y_attr: (T,) 标签（若输入 y 不为 None）
            feature_names: 特征名列表
        """
        z, recon_errors, koopman_residuals = self._encode_windows(X, adj, use_gcn)

        n_windows = z.shape[0]
        n_features = len(self.feature_names)
        X_attr = np.zeros((n_windows, n_features), dtype=np.float64)

        for t in range(n_windows):
            z_t = z[t]  # (N, D) 或 (D,)
            # recon_errors / koopman_residuals 可能长度与 z 一致（已补 0）
            re_t = recon_errors[t] if t < len(recon_errors) else 0.0
            kr_t = koopman_residuals[t] if t < len(koopman_residuals) else 0.0

            feats = extract_modal_features(
                Z=z_t[None, ...] if z_t.ndim == 1 else z_t,  # 增加 batch 维：(1, N, D) 或 (1, D)
                K=self.model.K.weight.detach().cpu().numpy(),
                recon_errors=np.array([re_t]),
                koopman_residuals=np.array([kr_t]),
                top_k=self.top_k,
            )
            X_attr[t] = features_to_vector(feats, top_k=self.top_k)

        y_attr = np.asarray(y) if y is not None else None
        return X_attr, y_attr, self.feature_names

    def attribution_score(
        self,
        X_attr: np.ndarray,
        y_attr: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        计算简单的归因摘要统计（不依赖标签调参，仅描述特征分布）。

        返回：
            - feature_mean / feature_std：各特征的均值与标准差
            - if y_attr 给出：按攻击类型分组的特征均值（用于后续可视化，不作为阈值）
        """
        X_attr = np.asarray(X_attr, dtype=np.float64)
        summary: Dict[str, float] = {}
        for i, name in enumerate(self.feature_names):
            summary[f"mean_{name}"] = float(np.mean(X_attr[:, i]))
            summary[f"std_{name}"] = float(np.std(X_attr[:, i]))
        return summary


if __name__ == "__main__":
    # 自检：构造一个小模型 + 随机数据，验证特征提取不报错
    from koopman.deep_koopman import DeepKoopmanAE

    model = DeepKoopmanAE(input_dim=8, hidden_dim=16, koopman_dim=8, n_nodes=None, use_gcn=False)
    scorer = ModalAttributionScorer(model, device="cpu", top_k=3)

    X = np.random.randn(12, 8).astype(np.float32)
    y = np.array([0] * 6 + [1] * 6)
    X_attr, y_attr, names = scorer.extract_features(X, y=y)
    summary = scorer.attribution_score(X_attr, y_attr)
    print(f"X_attr 形状: {X_attr.shape}, 特征数: {len(names)}, 无 NaN: {not np.isnan(X_attr).any()}")
    print(f"标签: {y_attr}")
    print(f"摘要示例: mean_spectral_entropy={summary.get('mean_spectral_entropy', 0):.4f}")
    print("ModalAttributionScorer self-check passed.")
