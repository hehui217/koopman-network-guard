"""
koopman/modal_features.py - Koopman 模态级特征提取管线（方向二：可解释归因）

每个时间窗提取四组模态特征，构成**预设、不随数据集调参**的特征向量：
  (a) 谱特征：特征值实部/虚部/模/相位、主导模态频率、谱熵、谱质心
  (b) 模态能量分布：状态/残差投影到 Koopman 模态基后的能量占比
  (c) 跨节点模态一致性：同一模态在各图节点上的能量/相位一致性（变异系数、参与因子集中度）
  (d) 残差模态分解：重构误差与演化残差在各模态上的贡献

核心原则：模型只用正常数据训练，K 在训练后固定；归因评估阶段不再更新 K，
攻击标签仅用于评估，不参与特征选择或阈值调优。
"""
from __future__ import annotations

from typing import Optional, Tuple, Dict, List

import numpy as np
import torch


def _stable_eig(K: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算 Koopman 算子 K 的特征值与特征向量，按模长降序排序。
    返回 (eigs, V)；V 的列对应各特征值的右特征向量。
    """
    eigs, V = np.linalg.eig(K)
    order = np.argsort(np.abs(eigs))[::-1]
    return eigs[order], V[:, order]


def spectral_features(
    K: np.ndarray,
    top_k: int = 5,
) -> Dict[str, float]:
    """
    (a) 谱特征。

    输入:
        K: (D, D) Koopman 算子（训练后固定）
        top_k: 主导模态数量

    返回:
        特征字典，包含：
          - top_k 个主导特征值的实部/虚部/模/相位（lambda_real_i, lambda_imag_i, lambda_mod_i, lambda_phase_i）
          - dom_freq_i：主导模态频率（相位/2π，按模长排序）
          - spectral_entropy：谱熵 H = -Σ p_i log p_i，p_i = |λ_i|² / Σ|λ_j|²
          - spectral_centroid：按模态能量加权的特征值模
    """
    eigs, _ = _stable_eig(K)
    D = eigs.shape[0]

    mod = np.abs(eigs)
    phase = np.angle(eigs)  # (-π, π]

    # 谱熵：按 |λ|² 归一化得到概率分布
    p = mod ** 2
    p_sum = p.sum()
    if p_sum > 0:
        p = p / p_sum
    else:
        p = np.ones(D) / D
    p = np.clip(p, 1e-12, 1.0)
    spectral_entropy = float(-np.sum(p * np.log(p)))

    # 谱质心：按 |λ|² 加权的特征值模
    spectral_centroid = float(np.sum(p * mod))

    feats: Dict[str, float] = {"spectral_entropy": spectral_entropy, "spectral_centroid": spectral_centroid}

    k = min(top_k, D)
    for i in range(k):
        feats[f"lambda_real_{i}"] = float(np.real(eigs[i]))
        feats[f"lambda_imag_{i}"] = float(np.imag(eigs[i]))
        feats[f"lambda_mod_{i}"] = float(mod[i])
        feats[f"lambda_phase_{i}"] = float(phase[i])
        # 主导模态频率：相位除以 2π（离散时间下近似）
        feats[f"dom_freq_{i}"] = float(phase[i] / (2.0 * np.pi))

    # 其余模态（非主导）的统计汇总，避免维度随 D 变化
    if D > k:
        rest_mod = mod[k:]
        feats["rest_mod_mean"] = float(rest_mod.mean())
        feats["rest_mod_std"] = float(rest_mod.std())
        feats["rest_mod_max"] = float(rest_mod.max())
    else:
        feats["rest_mod_mean"] = 0.0
        feats["rest_mod_std"] = 0.0
        feats["rest_mod_max"] = 0.0

    return feats


def modal_energy(
    Z: np.ndarray,
    K: np.ndarray,
    top_k: Optional[int] = None,
) -> Dict[str, float]:
    """
    (b) 模态能量分布。

    将状态矩阵 Z 投影到 Koopman 右特征向量基，计算各模态能量占比。
    模态能量定义：模态幅度的平方归一化。

    输入:
        Z: (T, N, D) 或 (T, D) —— 编码后的可观测状态序列
        K: (D, D) Koopman 算子
        top_k: 返回前 k 个模态能量占比（None 则全部返回，但为了固定维度建议取 top_k）

    返回:
        特征字典，包含：
          - modal_energy_i：第 i 个主导模态的能量占比
          - energy_concentration：前 top_k 模态能量之和（能量集中度）
          - energy_entropy：模态能量分布的熵（越分散越大）
    """
    Z = np.asarray(Z, dtype=np.float64)
    eigs, V = _stable_eig(K)
    D = V.shape[0]

    # 展平批次/节点维度：(..., D)
    orig_shape = Z.shape
    Z_flat = Z.reshape(-1, D)  # (M, D)

    # 投影到模态基：coeffs = V^{-1} Z，V 的列为特征向量
    try:
        V_inv = np.linalg.inv(V)
    except np.linalg.LinAlgError:
        V_inv = np.linalg.pinv(V)
    coeffs = Z_flat @ V_inv  # (M, D)

    energy = np.abs(coeffs) ** 2  # (M, D)
    energy_per_mode = energy.sum(axis=0)  # (D,)
    total = energy_per_mode.sum()
    if total > 0:
        energy_ratio = energy_per_mode / total
    else:
        energy_ratio = np.ones(D) / D

    # 模态能量的熵（衡量能量分散程度）
    p = np.clip(energy_ratio, 1e-12, 1.0)
    energy_entropy = float(-np.sum(p * np.log(p)))

    k = D if top_k is None else min(top_k, D)
    feats: Dict[str, float] = {"modal_energy_entropy": energy_entropy}
    for i in range(k):
        feats[f"modal_energy_{i}"] = float(energy_ratio[i])
    feats["energy_concentration"] = float(energy_ratio[:k].sum())

    # 其余模态能量汇总
    if D > k:
        feats["rest_energy_sum"] = float(energy_ratio[k:].sum())
    else:
        feats["rest_energy_sum"] = 0.0

    return feats


def cross_node_consistency(
    Z_per_node: np.ndarray,
    K: np.ndarray,
    top_k: Optional[int] = None,
) -> Dict[str, float]:
    """
    (c) 跨节点模态一致性。

    对 GCN 路径，Z_per_node 形状 (T, N_nodes, D)。对每个模态，计算其在各节点上的
    能量分布的一致性：变异系数（CV）越低，跨节点一致性越高；参与因子集中度
    越高，说明该模态能量集中在少数节点上（局部性攻击特征）。

    输入:
        Z_per_node: (T, N, D) —— 节点级可观测状态
        K: (D, D) Koopman 算子
        top_k: 主导模态数量

    返回:
        特征字典：
          - modal_cv_i：第 i 个模态在各节点能量向量的变异系数
          - modal_participation_i：第 i 个模态的参与因子集中度（参加因子 / √N，越接近 1 越集中）
          - avg_cv：各模态 CV 的平均值
          - avg_participation：各模态参与因子的平均值
    """
    Z = np.asarray(Z_per_node, dtype=np.float64)
    if Z.ndim == 2:
        # 非 GCN 路径：没有节点维度，一致性无意义，返回零特征
        return {
            "avg_modal_cv": 0.0,
            "avg_modal_participation": 0.0,
        }
    T, N, D = Z.shape
    eigs, V = _stable_eig(K)
    try:
        V_inv = np.linalg.inv(V)
    except np.linalg.LinAlgError:
        V_inv = np.linalg.pinv(V)

    k = D if top_k is None else min(top_k, D)

    # 对每个时间步、每个节点，投影到模态基并计算能量
    # coeffs: (T, N, D)
    coeffs = np.einsum("tnd,dk->tnk", Z, V_inv)  # Z @ V_inv per (t, n)
    energy = np.abs(coeffs) ** 2  # (T, N, D)
    energy_per_node = energy.sum(axis=0)  # (N, D)：各节点各模态能量

    # 各模态在各节点上的能量归一化（作为该模态的空间分布）
    mode_total = energy_per_node.sum(axis=0) + 1e-12  # (D,)
    mode_dist = energy_per_node / mode_total[None, :]  # (N, D)，各模态的空间分布

    cvs = []
    participations = []
    for i in range(k):
        dist = mode_dist[:, i]  # (N,)
        mean = dist.mean()
        std = dist.std() + 1e-12
        cv = float(std / (mean + 1e-12))
        cvs.append(cv)
        # 参与因子集中度：(Σ dist)^2 / (N * Σ dist²)，越接近 1 越集中于少数节点
        denom = np.sum(dist ** 2) + 1e-12
        partic = float((dist.sum() ** 2) / (N * denom))
        participations.append(partic)

    feats: Dict[str, float] = {
        "avg_modal_cv": float(np.mean(cvs)) if cvs else 0.0,
        "avg_modal_participation": float(np.mean(participations)) if participations else 0.0,
    }
    for i in range(k):
        feats[f"modal_cv_{i}"] = cvs[i]
        feats[f"modal_participation_{i}"] = participations[i]
    return feats


def residual_modal_decomposition(
    recon_errors: np.ndarray,
    koopman_residuals: np.ndarray,
    Z: np.ndarray,
    K: np.ndarray,
    top_k: Optional[int] = None,
) -> Dict[str, float]:
    """
    (d) 残差模态分解。

    将标量重构误差与 Koopman 演化残差“解耦”到各模态，看哪个模态贡献了最大残差。
    具体做法：对每个时间步，用该时刻的残差大小作为权重，对模态系数做加权求和，
    得到“残差主导模态”的能量分布。

    输入:
        recon_errors: (T,) 或 (T, N) —— 重构误差
        koopman_residuals: (T,) 或 (T, N) —— Koopman 演化残差
        Z: (T, N, D) 或 (T, D) —— 可观测状态
        K: (D, D) Koopman 算子
        top_k: 主导模态数量

    返回:
        特征字典：
          - residual_modal_energy_i：第 i 个模态的残差加权能量占比
          - dominant_residual_modal：残差贡献最大的模态索引
          - residual_spectral_spread：残差在谱上的分散程度（熵）
    """
    Z = np.asarray(Z, dtype=np.float64)
    recon_errors = np.asarray(recon_errors, dtype=np.float64)
    koopman_residuals = np.asarray(koopman_residuals, dtype=np.float64)

    # 统一残差：对节点维度取均值（若有）
    if recon_errors.ndim == 2:
        recon_errors = recon_errors.mean(axis=1)
    if koopman_residuals.ndim == 2:
        koopman_residuals = koopman_residuals.mean(axis=1)

    # 总残差：重构 + 演化（等权，与 scorer 中 lambda 解耦，仅用于归因）
    total_residual = recon_errors + koopman_residuals  # (T,)
    total_residual = np.clip(total_residual, 0.0, None)

    orig_shape = Z.shape
    Z_flat = Z.reshape(-1, Z.shape[-1])  # (M, D)
    T = Z_flat.shape[0]
    D = Z_flat.shape[1]

    # 将 residual 对齐到 Z 的行数（Z 可能比 residual 多一行，取前 T 行）
    if total_residual.shape[0] != T:
        n = min(T, total_residual.shape[0])
        Z_flat = Z_flat[:n]
        total_residual = total_residual[:n]
        T = n

    eigs, V = _stable_eig(K)
    try:
        V_inv = np.linalg.inv(V)
    except np.linalg.LinAlgError:
        V_inv = np.linalg.pinv(V)

    coeffs = Z_flat @ V_inv  # (T, D)
    modal_energy = np.abs(coeffs) ** 2  # (T, D)

    # 残差加权：每个时间步的模态能量乘以该步的总残差
    weights = total_residual[:, None]  # (T, 1)
    weighted_energy = modal_energy * weights  # (T, D)
    weighted_per_mode = weighted_energy.sum(axis=0)  # (D,)
    w_total = weighted_per_mode.sum()
    if w_total > 0:
        weighted_ratio = weighted_per_mode / w_total
    else:
        weighted_ratio = np.ones(D) / D

    p = np.clip(weighted_ratio, 1e-12, 1.0)
    residual_spectral_spread = float(-np.sum(p * np.log(p)))
    dominant_residual_modal = int(np.argmax(weighted_ratio))

    k = D if top_k is None else min(top_k, D)
    feats: Dict[str, float] = {
        "residual_spectral_spread": residual_spectral_spread,
        "dominant_residual_modal": float(dominant_residual_modal),
    }
    for i in range(k):
        feats[f"residual_modal_energy_{i}"] = float(weighted_ratio[i])
    if D > k:
        feats["residual_rest_energy"] = float(weighted_ratio[k:].sum())
    else:
        feats["residual_rest_energy"] = 0.0

    return feats


def extract_modal_features(
    Z: np.ndarray,
    K: np.ndarray,
    recon_errors: Optional[np.ndarray] = None,
    koopman_residuals: Optional[np.ndarray] = None,
    top_k: int = 5,
) -> Dict[str, float]:
    """
    一站式提取一个时间窗（或一组窗口）的全部模态特征。

    输入:
        Z: (T, N, D) 或 (T, D) —— 编码后可观测状态
        K: (D, D) Koopman 算子
        recon_errors / koopman_residuals: 用于 (d) 残差模态分解，可选
        top_k: 主导模态数量

    返回:
        合并后的特征字典（键名唯一，可直接构造 DataFrame）。
    """
    feats: Dict[str, float] = {}

    # (a) 谱特征（K 固定，对所有窗口相同；仍记录以保持特征向量完整）
    feats.update(spectral_features(K, top_k=top_k))

    # (b) 模态能量
    feats.update(modal_energy(Z, K, top_k=top_k))

    # (c) 跨节点一致性（仅 GCN 路径有意义）
    feats.update(cross_node_consistency(Z, K, top_k=top_k))

    # (d) 残差模态分解
    if recon_errors is not None and koopman_residuals is not None:
        feats.update(residual_modal_decomposition(
            recon_errors, koopman_residuals, Z, K, top_k=top_k
        ))

    return feats


def feature_names(top_k: int = 5) -> List[str]:
    """
    返回 extract_modal_features 会产生的所有特征名（按固定顺序），
    用于构造固定维度的特征矩阵，避免键名缺失导致列对齐问题。
    """
    names: List[str] = []
    names += ["spectral_entropy", "spectral_centroid", "rest_mod_mean", "rest_mod_std", "rest_mod_max"]
    for i in range(top_k):
        names += [f"lambda_real_{i}", f"lambda_imag_{i}", f"lambda_mod_{i}", f"lambda_phase_{i}", f"dom_freq_{i}"]
    names += ["modal_energy_entropy", "energy_concentration", "rest_energy_sum"]
    for i in range(top_k):
        names += [f"modal_energy_{i}"]
    names += ["avg_modal_cv", "avg_modal_participation"]
    for i in range(top_k):
        names += [f"modal_cv_{i}", f"modal_participation_{i}"]
    names += ["residual_spectral_spread", "dominant_residual_modal", "residual_rest_energy"]
    for i in range(top_k):
        names += [f"residual_modal_energy_{i}"]
    return names


def features_to_vector(
    feats: Dict[str, float],
    top_k: int = 5,
) -> np.ndarray:
    """
    将特征字典转换为固定顺序的向量，缺失键填 0.0。
    """
    names = feature_names(top_k)
    return np.array([float(feats.get(name, 0.0)) for name in names], dtype=np.float64)


if __name__ == "__main__":
    # 自检
    D, T, N = 16, 20, 8
    rng = np.random.default_rng(0)
    # 构造一个稳定的 K（谱半径 < 1）
    A = rng.standard_normal((D, D)) * 0.1
    K = A / (np.linalg.norm(A, 2) + 1e-8) * 0.9

    Z = rng.standard_normal((T, N, D)).astype(np.float64)
    recon = rng.exponential(1.0, size=(T, N))
    koopman_res = rng.exponential(1.0, size=(T, N))

    feats = extract_modal_features(Z, K, recon, koopman_res, top_k=5)
    vec = features_to_vector(feats, top_k=5)
    print(f"特征数: {len(feats)}, 向量长度: {vec.shape[0]}, 无 NaN: {not np.isnan(vec).any()}")
    print("样本特征:", {k: round(v, 4) for k, v in list(feats.items())[:6]})
    print("Modal features self-check passed.")
