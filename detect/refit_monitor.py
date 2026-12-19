"""
detect/refit_monitor.py - 定理 A+D 落地：逐窗算子重拟合 + 标定虚警地板

数学依据（docs/theory_program.md 定理 A / 定理 D）:
  K̂ = Z'Z^T (ZZ^T + εI)^{-1}
  K̂ − K_cal ≈ ΔK_true(ZZ^T)(ZZ^T+εI)^{-1} + 噪声差分   （岭偏差在差分中对消）
  零假设地板 ‖K̂−K_cal‖ ≈ σ_w√D/γ，与窗长无关；τ_α 用正常验证窗的经验分位数标定。

输入约定: z 数组为时间顺序的编码序列 (T, N, D)（GCN 路径）或 (T, D)（MLP 路径）。
算子约定: 与 nn.Linear 一致，z_{t+1} ≈ z_t @ K^T（行向量右乘）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class RefitCalibration:
    K_cal: np.ndarray        # 基线算子（正常验证窗池化重拟合）
    eps: float               # 岭参数（由验证噪声水平决定，标定后冻结）
    sigma_w2: float          # 每坐标噪声/失配功率估计（学习算子残差）
    gamma: float             # 持久激发常数经验估计 median[σ_min(Z_w)/√T]
    tau_alpha: float         # 虚警 α 的漂移阈值（经验分位数）
    floor_analytic: float    # σ̂_w·√D/γ̂ 解析地板（交叉核对用）
    alpha: float
    null_drifts: np.ndarray  # 正常窗零假设漂移分布（检验/绘图用）


class OnlineKoopmanRefitter:
    def __init__(self, K_mat: np.ndarray):
        """K_mat: 学习算子 (D, D)，预测约定 z' ≈ z @ K^T。"""
        self.K = np.asarray(K_mat, dtype=np.float64)
        assert self.K.ndim == 2 and self.K.shape[0] == self.K.shape[1]

    # ---------- 基础件 ----------
    @staticmethod
    def _pair_columns(z: np.ndarray):
        """(T, ..., D) → 相邻时间配对堆叠 Z, Z' ∈ R^{D×(M(T−1))}，列 k=(t,m) 对齐。"""
        zz = z.reshape(z.shape[0], -1, z.shape[-1])
        D = zz.shape[-1]
        Z = zz[:-1].reshape(-1, D).T
        Zp = zz[1:].reshape(-1, D).T
        if Z.shape[1] < D:
            raise ValueError(f"窗内配对列数 {Z.shape[1]} < 状态维数 {D}，"
                             f"需增大 window_T（要求 M·(T_w−1) ≥ D）或启用跨窗配对")
        return Z, Zp

    @staticmethod
    def _windows(z: np.ndarray, window_T: int) -> List[np.ndarray]:
        T = z.shape[0]
        return [z[i:i + window_T] for i in range(0, T - window_T + 1, window_T)]

    @staticmethod
    def refit(Z: np.ndarray, Zp: np.ndarray, eps: float) -> np.ndarray:
        """定理 A 的岭重拟合。eps>0。"""
        G = Z @ Z.T
        return Zp @ Z.T @ np.linalg.inv(G + eps * np.eye(G.shape[0]))

    def residual_power(self, z: np.ndarray) -> float:
        """σ̂_w²：学习算子在 z 上的每坐标残差功率（H0 下残差≈噪声+失配）。"""
        zz = z.reshape(z.shape[0], -1, z.shape[-1])
        r = zz[1:] - zz[:-1] @ self.K.T
        return float(np.mean(r ** 2))

    # ---------- 标定（只跑一次，之后冻结） ----------
    def calibrate(self, z_val: np.ndarray, window_T: int, alpha: float = 0.05,
                  window_labels: Optional[np.ndarray] = None,
                  ridge_rel: float = 1e-3) -> RefitCalibration:
        """
        z_val: 正常验证段编码 (T_val, ...)。
        window_labels: 与 z_val 等长的 0/1 攻击标签（可选但强烈建议）——
                       只用全正常窗标定，防攻击段污染地板。
        """
        D = self.K.shape[0]
        # 1) 噪声水平（若给标签，仅用正常步）
        if window_labels is not None:
            lab_step = np.repeat(np.asarray(window_labels), window_T)[: z_val.shape[0]]
            z_clean = z_val[lab_step == 0] if np.any(lab_step == 0) else z_val
        else:
            z_clean = z_val
        sw2 = self.residual_power(z_clean)

        # 2) 逐窗统计
        wins = self._windows(z_val, window_T)
        pairs, smins, keep = [], [], []
        for i, zw in enumerate(wins):
            Z, Zp = self._pair_columns(zw)
            pairs.append((Z, Zp))
            smins.append(np.linalg.svd(Z, compute_uv=False)[-1] / np.sqrt(Z.shape[1]))
            if window_labels is None:
                keep.append(True)
            else:
                wlab = window_labels[i * window_T:(i + 1) * window_T]
                keep.append(bool(np.max(wlab) == 0) if len(wlab) == window_T else False)
        if not any(keep):
            raise ValueError("验证段没有全正常窗，无法标定（检查 window_labels / 划分）")
        gamma = float(np.median(np.asarray(smins)[keep]))

        # 3) ε：噪声水平岭（抑制激励<噪声水平的方向），数值下限防奇异
        G0 = pairs[0][0] @ pairs[0][0].T
        eps = float(max(sw2 * D, ridge_rel * np.trace(G0) / D, 1e-12))

        # 4) 基线 = 正常窗池化重拟合
        Z_all = np.hstack([pairs[i][0] for i in range(len(pairs)) if keep[i]])
        Zp_all = np.hstack([pairs[i][1] for i in range(len(pairs)) if keep[i]])
        K_cal = self.refit(Z_all, Zp_all, eps)

        # 5) 零假设漂移分布 → τ_α（分布无关标定）
        null = np.array([np.linalg.norm(self.refit(Z, Zp, eps) - K_cal, "fro")
                         for i, (Z, Zp) in enumerate(pairs) if keep[i]])
        tau = float(np.quantile(null, 1 - alpha))
        floor_analytic = float(np.sqrt(sw2 * D) / max(gamma, 1e-12))
        return RefitCalibration(K_cal, eps, sw2, gamma, tau, floor_analytic,
                                alpha, null)

    # ---------- 在线监测 ----------
    def monitor(self, z_seq: np.ndarray, calib: RefitCalibration,
                window_T: int, top_k: int = 5, excite_ratio: float = 0.5) -> List[dict]:
        """
        返回逐窗记录:
          op_drift   ‖K̂_w − K_cal‖_F   ——定理 D 统计量（判定用；Frobenius ≥ op 范数，偏保守）
          spec_drift top-k 特征值最优匹配平均距离 ——定理 B/C 证书（解释/指纹用）
          alarm      op_drift > τ_α
          well_excited  σ_min(Z_w)/√T ≥ ratio·γ̂（不满足则该窗地板不可信，仅标记不报警）
        """
        recs = []
        lam_cal = np.linalg.eigvals(calib.K_cal)
        for w0, zw in enumerate(self._windows(z_seq, window_T)):
            Z, Zp = self._pair_columns(zw)
            K_hat = self.refit(Z, Zp, calib.eps)
            op = float(np.linalg.norm(K_hat - calib.K_cal, "fro"))
            lam = np.linalg.eigvals(K_hat)
            ia = np.argsort(-np.abs(lam))[:top_k]
            ib = np.argsort(-np.abs(lam_cal))[:top_k]
            cost = np.abs(lam[ia][:, None] - lam_cal[ib][None, :])
            ri, ci = linear_sum_assignment(cost)
            spec = float(np.mean(cost[ri, ci]))
            smin = float(np.linalg.svd(Z, compute_uv=False)[-1] / np.sqrt(Z.shape[1]))
            recs.append({
                "win": w0, "K_hat": K_hat,
                "op_drift": op, "spec_drift": spec,
                "alarm": bool(op > calib.tau_alpha),
                "well_excited": bool(smin >= excite_ratio * calib.gamma),
                "excitation": smin,
            })
        return recs

    @staticmethod
    def alarms_to_steps(recs: List[dict], window_T: int, n_steps: int) -> np.ndarray:
        """窗级报警展开为步级 0/1（对齐 run_demo 的 detection_latency）。"""
        y = np.zeros(n_steps, dtype=int)
        for r in recs:
            if r["alarm"]:
                s, e = r["win"] * window_T, min((r["win"] + 1) * window_T, n_steps)
                y[s:e] = 1
        return y


if __name__ == "__main__":
    # 纯 numpy 流水线自检（不依赖 torch）:
    #  H0 报警率 ≈ α（标定自检） + 强攻击检出 + 边界攻击演示（链式判据的可见性边界）
    rng = np.random.default_rng(11)
    d, M, Tw, T = 8, 4, 10, 600
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    K_true = Q @ np.diag(rng.uniform(0.3, 0.9, d)) @ Q.T

    def sim(Tn, delta_scale=0.0, K_learn=None, seed=0):
        r = np.random.default_rng(1000 + seed)
        Kl = K_true if K_learn is None else K_learn
        z = r.standard_normal(d) * 0.5
        b = r.standard_normal(d) / np.sqrt(d)
        c = r.standard_normal(d) / np.sqrt(d)
        Delta = np.outer(b, c) * delta_scale          # 秩一算子攻击
        zs = []
        for _ in range(Tn):
            zs.append(z)
            z = (Kl + Delta) @ z + r.standard_normal(d) * 0.05
            z = np.clip(z, -4.0, 4.0)  # 流量饱和(真实网络有上限); 否则 ρ(K+ΔK)>1 时
                                       # 状态指数爆炸→Gram 含 inf。正常段 std≈0.1,
                                       # 裁剪界≈30σ, 不影响零假设段。
        return np.stack(zs)

    def sim_nodes(Tn, delta_scale, K_learn):
        return np.stack([sim(Tn, delta_scale, K_learn, seed=s)
                         for s in range(M)], axis=1)   # (T, M, d) 多节点

    K_learn = K_true + np.random.default_rng(5).standard_normal((d, d)) * 0.01
    z_val = sim_nodes(300, 0.0, K_learn)
    z_test = sim_nodes(300, 0.0, K_learn)
    z_atk_strong = sim_nodes(200, 2.0, K_learn)       # 明显高于地板
    z_atk_border = sim_nodes(200, 0.6, K_learn)       # 链式判据的可见性边界附近

    rf = OnlineKoopmanRefitter(K_learn)
    calib = rf.calibrate(z_val, window_T=Tw, alpha=0.05)
    recs0 = rf.monitor(z_test, calib, window_T=Tw)
    fa = np.mean([r["alarm"] for r in recs0])
    tp_strong = np.mean([r["alarm"] for r in rf.monitor(z_atk_strong, calib, window_T=Tw)])
    tp_border = np.mean([r["alarm"] for r in rf.monitor(z_atk_border, calib, window_T=Tw)])
    med0 = np.median([r["op_drift"] for r in recs0])

    print(f"ε={calib.eps:.2e}  γ̂={calib.gamma:.4f}  τ_α={calib.tau_alpha:.4f}")
    print(f"解析地板(最坏情形上界, 各向异性下偏松)={calib.floor_analytic:.4f}"
          f"  正常窗 op_drift 中位={med0:.4f}")
    print(f"H0 虚警率 = {fa:.3f}（标定检查：应 ≈ α，30 窗下 MC 噪声内）")
    print(f"强攻击检出率 = {tp_strong:.3f}；边界攻击(0.6)检出率 = {tp_border:.3f}")
    assert fa <= 0.15, "H0 虚警超标：验证窗不具代表性或标定流程有误"
    assert tp_strong >= 0.8, "强攻击未检出：检查攻击强度是否高于链式判据地板"
    assert tp_border < tp_strong, "边界攻击检出率应低于强攻击（单调性）"
    print("RefitMonitor self-check passed.")
