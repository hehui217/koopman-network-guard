"""
run_demo.py - maha-gpd-guard 完整实验运行脚本（原 Koopman-Network-Guard）

流程：
1. 加载数据（合成网络流量 fallback，保证 100% 可运行）
2. 构建时空图 → 特征张量 + 邻接矩阵（GCN 模式）
3. 训练深度 Koopman 自编码器（早停 + LR 调度 + 检查点）
4. 异常评分 + 动态阈值判定
5. 检测延迟计算
6. 多基线对比（DMD / LSTM-AE / Isolation Forest）
7. 参数敏感性分析（隐藏层 / Koopman 维度 / λ）
8. 所有实验记录自动落盘到 outputs/experiments/
9. 可视化输出

实验结果：outputs/metrics.json + outputs/experiments/exp_*.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import itertools
from datetime import datetime
from typing import Optional, Tuple, Dict, List

import numpy as np
import torch

from detect.modal_scorer import ModalAttributionScorer
from evaluate.attribution import (
    univariate_attribution,
    multivariate_attribution,
    attribution_report,
    baseline_comparison,
)
from viz import (
    plot_anomaly_score_curve,
    plot_roc_pr_curve,
    plot_koopman_spectrum,
    plot_topology_heatmap,
    plot_spectral_distribution,
    plot_modal_energy_heatmap,
    plot_effect_size_matrix,
)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from data.fetch import load_data
from graph.builder import (
    aggregate_to_temporal_graphs,
    graphs_to_feature_tensor,
    graphs_to_node_feature_tensor,
    build_adjacency_from_graphs,
    standardize_train_test,
)
from koopman.deep_koopman import DeepKoopmanAE, KoopmanPredictor
from koopman.trainer import train_deep_koopman
from koopman.dmd import DMD
from detect.scorer import AnomalyScorer, SpectrumDriftMonitor
from evaluate import evaluate_detection, compare_baselines
from viz import (
    plot_anomaly_score_curve,
    plot_roc_pr_curve,
    plot_koopman_spectrum,
    plot_topology_heatmap,
)


# ==================== 工具函数 ====================

def load_config(config_path: str = "config.yaml") -> dict:
    import yaml
    path = os.path.join(CURRENT_DIR, config_path)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def make_labels_from_attack_windows(
    n_timestamps: int,
    attack_window_indices: dict,
    timestamps: List[float],
    window_seconds: int,
    offset: int = 0,
) -> np.ndarray:
    """
    根据攻击时间窗索引构造每个时间窗的真实标签（0=正常，1=攻击）。

    timestamps 列表按时间顺序排列，第 i 个元素对应窗口索引 i。
    attack_window_indices 中的 w 已是绝对窗口索引（如 int(ts // window_seconds)），
    直接映射到位置 w - offset。
    """
    y = np.zeros(n_timestamps, dtype=int)
    for atk_type, wins in attack_window_indices.items():
        for w in wins:
            adj = w - offset
            if 0 <= adj < n_timestamps:
                y[adj] = 1
    return y


def detection_latency(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    检测延迟：从第一个攻击窗口开始，到第一个被正确预警的窗口之间的步数。
    返回 -1 表示未检测到任何攻击。
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    attack_start = int(np.argmax(y_true == 1)) if np.any(y_true == 1) else -1
    if attack_start == -1:
        return -1.0
    for i in range(attack_start, len(y_pred)):
        if y_pred[i] == 1:
            return float(i - attack_start)
    return -1.0


# ==================== 基线模型 ====================

class LSTMAE(torch.nn.Module):
    """LSTM 自编码器基线，用于与深度 Koopman 对比。"""
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        self.encoder = torch.nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.decoder = torch.nn.LSTM(hidden_dim, input_dim, num_layers, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc_out, (h_n, c_n) = self.encoder(x)
        rep = h_n[-1].unsqueeze(1).repeat(1, x.size(1), 1)
        dec_out, _ = self.decoder(rep)
        return dec_out


def train_lstm_ae(
    X_train: np.ndarray,
    seq_len: int = 10,
    hidden_dim: int = 64,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    device: str = "cpu",
    max_samples: int = 2000,
) -> LSTMAE:
    # YAML 可能把 1e-3 读成字符串，统一转成 float/int
    seq_len = int(seq_len)
    hidden_dim = int(hidden_dim)
    epochs = int(epochs)
    batch_size = int(batch_size)
    lr = float(lr)

    dev = torch.device(device)
    input_dim = X_train.shape[-1]
    model = LSTMAE(input_dim, hidden_dim).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.MSELoss()

    # 构造序列样本，限制样本数避免内存爆炸（高维边级特征）
    n = len(X_train) - seq_len + 1
    if n > max_samples:
        idx = np.linspace(0, n - 1, max_samples).astype(int)
        seqs = np.stack([X_train[i:i+seq_len] for i in idx], axis=0)
    else:
        seqs = np.stack([X_train[i:i+seq_len] for i in range(n)], axis=0)
    train_tensor = torch.tensor(seqs, dtype=torch.float32)
    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(train_tensor),
        batch_size=batch_size, shuffle=True
    )

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(dev)
            optimizer.zero_grad()
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
    return model


def lstm_ae_reconstruct_error(model: LSTMAE, X: np.ndarray, seq_len: int, device: str = "cpu") -> np.ndarray:
    """LSTM-AE 重构误差，返回与 X 等长的数组（前 seq_len-1 补 0）"""
    dev = torch.device(device)
    model.eval()
    n = len(X) - seq_len + 1
    errors = np.zeros(n, dtype=np.float64)
    with torch.no_grad():
        for i in range(n):
            seq = torch.tensor(X[i:i+seq_len], dtype=torch.float32).unsqueeze(0).to(dev)
            recon = model(seq)
            err = torch.sum((recon[0, -1] - seq[0, -1]) ** 2).item()
            errors[i] = err
    pad = np.zeros(seq_len - 1, dtype=np.float64)
    return np.concatenate([pad, errors])


def isolation_forest_scores(X_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """Isolation Forest 基线异常分数"""
    from sklearn.ensemble import IsolationForest
    model = IsolationForest(n_estimators=100, contamination=0.1, random_state=42, n_jobs=-1)
    model.fit(X_train)
    return -model.decision_function(X_test)


# ==================== 主实验 ====================

def _koopman_residuals_for_z(
    model: DeepKoopmanAE,
    z: np.ndarray,
    dev: torch.device,
    use_gcn: bool,
) -> np.ndarray:
    """计算 Koopman 演化残差 ||z_{t+1} - K z_t||²"""
    z_t = torch.tensor(z[:-1], dtype=torch.float32).to(dev)
    z_t1 = torch.tensor(z[1:], dtype=torch.float32).to(dev)
    with torch.no_grad():
        z_pred = model.koopman_step(z_t)
    if z_pred.dim() == 3:  # (B, N, D)
        res = torch.sum((z_t1 - z_pred) ** 2, dim=(1, 2)).cpu().numpy()
    else:
        res = torch.sum((z_t1 - z_pred) ** 2, dim=1).cpu().numpy()
    # 前一个时间步没有残差，补 0
    pad = np.zeros(1, dtype=np.float64)
    return np.concatenate([pad, res])


def run_single_experiment(
    cfg: dict,
    exp_id: str,
    output_dir: str,
) -> dict:
    """运行单次实验，返回指标字典"""
    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("train", {})
    detect_cfg = cfg.get("detect", {})

    os.makedirs(output_dir, exist_ok=True)
    exp_dir = os.path.join(output_dir, "experiments")
    os.makedirs(exp_dir, exist_ok=True)

    # 1. 加载数据
    syn = data_cfg.get("synthetic", {})
    records, meta = load_data(
        source=data_cfg.get("source", "synthetic"),
        local_csv_path=data_cfg.get("local_csv_path", ""),
        csv_files=data_cfg.get("csv_files"),
        max_rows=data_cfg.get("max_rows"),
        n_nodes=syn.get("n_nodes", 20) if data_cfg.get("source") == "synthetic" else None,
        n_timestamps=syn.get("n_timestamps", 500) if data_cfg.get("source") == "synthetic" else None,
        window_seconds=data_cfg.get("window_seconds", 300),
        normal_ratio=syn.get("normal_ratio", 0.8) if data_cfg.get("source") == "synthetic" else None,
        attack_types=syn.get("attack_types") if data_cfg.get("source") == "synthetic" else None,
        noise_level=syn.get("noise_level", 0.05) if data_cfg.get("source") == "synthetic" else None,
        seed=syn.get("seed", 42) if data_cfg.get("source") == "synthetic" else None,
    )
    window_seconds = data_cfg.get("window_seconds", 300)

    # 2. 构建时空图
    graphs, node_list, timestamps = aggregate_to_temporal_graphs(records, window_seconds=window_seconds)
    T = len(graphs)
    n_nodes = len(node_list)

    # 边级特征（MLP 路径）
    X_edge = graphs_to_feature_tensor(graphs, node_list)  # (T, N_edges, F)
    n_e, n_f = X_edge.shape[1], X_edge.shape[2]
    X_edge_flat = X_edge.reshape(T, n_e * n_f)

    # 节点级特征（GCN 路径）
    X_node = graphs_to_node_feature_tensor(graphs, node_list)  # (T, N_nodes, F)

    # 邻接矩阵（GCN 用）
    adj = build_adjacency_from_graphs(graphs, node_list, window_seconds)

    # 3. 划分数据集（按时间顺序，且验证集只用正常窗口，避免攻击污染）
    train_ratio = train_cfg.get("train_ratio", 0.7)
    val_ratio = train_cfg.get("val_ratio", 0.15)
    n_train = int(T * train_ratio)
    n_val = int(T * val_ratio)

    # 合成数据中正常窗口在前 normal_ratio 部分，攻击在之后
    syn = data_cfg.get("synthetic", {})
    normal_ratio = syn.get("normal_ratio", 0.8) if data_cfg.get("source") == "synthetic" else 1.0
    n_normal = int(T * normal_ratio)

    # 验证集不能包含攻击窗口：若 n_train+n_val 超出正常范围，截断到正常区间
    if n_train + n_val > n_normal:
        n_val = max(1, n_normal - n_train)

    # 标准化仅基于训练段统计量（切分后），防测试段信息泄漏
    X_edge_std = standardize_train_test(X_edge_flat, n_train)
    X_node_std = standardize_train_test(X_node, n_train)

    # 测试标签
    attack_window_indices = meta.get("attack_window_indices", {})

    # 4. 训练深度 Koopman
    use_gcn = model_cfg.get("use_gcn", False)
    device_cfg = train_cfg.get("device", "auto")
    if device_cfg == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_cfg

    if use_gcn:
        X_train = X_node_std[:n_train]
        X_val = X_node_std[n_train:n_train + n_val]
        X_test = X_node_std[n_train + n_val:]
        input_dim = n_f
    else:
        X_train = X_edge_std[:n_train]
        X_val = X_edge_std[n_train:n_train + n_val]
        X_test = X_edge_std[n_train + n_val:]
        input_dim = n_e * n_f

    y_test = make_labels_from_attack_windows(
        len(X_test), attack_window_indices, timestamps, window_seconds, offset=n_train + n_val
    )

    model, history = train_deep_koopman(
        X_train=X_train,
        X_val=X_val,
        adj_train=adj if use_gcn else None,
        adj_val=adj if use_gcn else None,
        hidden_dim=model_cfg.get("hidden_dim", 64),
        koopman_dim=model_cfg.get("koopman_dim", 32),
        n_nodes=n_nodes if use_gcn else None,
        use_gcn=use_gcn,
        epochs=train_cfg.get("epochs", 100),
        batch_size=train_cfg.get("batch_size", 32),
        lr=train_cfg.get("lr", 1e-3),
        weight_decay=train_cfg.get("weight_decay", 1e-5),
        lambda_koopman=detect_cfg.get("lambda_koopman", 0.5),
        device=device,
        patience=train_cfg.get("patience", 10),
        save_path=os.path.join(output_dir, "best_model.pt"),
        verbose=False,
    )

    # 5. 异常评分
    model.eval()
    dev = torch.device(device)
    model.to(dev)

    with torch.no_grad():
        # 训练集拟合阈值
        if use_gcn:
            X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(dev)
            adj_t = torch.tensor(adj, dtype=torch.float32).to(dev)
            train_recon = model.reconstruct_error(X_train_tensor, adj_t).cpu().numpy()
            z_train = model.encode(X_train_tensor, adj_t).cpu().numpy()  # (T_train, N, D)
        else:
            X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(dev)
            train_recon = model.reconstruct_error(X_train_tensor).cpu().numpy()
            z_train = model.encode(X_train_tensor).cpu().numpy()  # (T_train, D)

        train_koopman = _koopman_residuals_for_z(model, z_train, dev, use_gcn)

    scorer = AnomalyScorer(
        lambda_koopman=detect_cfg.get("lambda_koopman", 0.5),
        threshold_method=detect_cfg.get("threshold_method", "quantile"),
        threshold_quantile=detect_cfg.get("threshold_quantile", 0.95),
    )
    train_scores = train_recon + detect_cfg.get("lambda_koopman", 0.5) * train_koopman
    thr = scorer.fit_threshold(train_scores)

    # 测试集评分
    with torch.no_grad():
        if use_gcn:
            X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(dev)
            recon_errors = model.reconstruct_error(X_test_tensor, adj_t).cpu().numpy()
            z_test = model.encode(X_test_tensor, adj_t).cpu().numpy()
        else:
            X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(dev)
            recon_errors = model.reconstruct_error(X_test_tensor).cpu().numpy()
            z_test = model.encode(X_test_tensor).cpu().numpy()

        koopman_residuals = _koopman_residuals_for_z(model, z_test, dev, use_gcn)

    test_scores = recon_errors + detect_cfg.get("lambda_koopman", 0.5) * koopman_residuals
    y_pred, anomaly_mask = scorer.predict(test_scores)

    # 6. 评估指标
    metrics = evaluate_detection(y_test, test_scores, y_pred=y_pred)
    metrics["detection_latency"] = detection_latency(y_test, y_pred)
    metrics["threshold"] = float(thr)
    metrics["n_train"] = n_train
    metrics["n_val"] = n_val
    metrics["n_test"] = len(X_test)
    metrics["data_source"] = meta.get("source", "unknown")
    metrics["attack_types"] = meta.get("attack_types", [])
    metrics["use_gcn"] = use_gcn

    # 7. 基线对比
    baseline_results = {"DeepKoopman": metrics.copy()}

    # DMD（边级平坦特征）
    dmd = DMD(rank=min(16, n_e * n_f // 2))
    dmd.fit(X_edge_flat[:n_train + n_val])
    dmd_err = np.zeros(len(X_test))
    start = n_train + n_val
    for i in range(len(X_test)):
        idx = start + i
        if idx + 1 < len(X_edge_flat):
            x_t = X_edge_flat[idx]
            x_next = X_edge_flat[idx + 1]
            x_pred = dmd.A @ x_t
            dmd_err[i] = float(np.sum((x_next - x_pred) ** 2))
    # 基线各自独立评估，不复用 DeepKoopman 在训练集上拟合的阈值
    baseline_results["DMD"] = evaluate_detection(y_test, dmd_err)

    # LSTM-AE（边级平坦特征）
    lstm_model = train_lstm_ae(
        X_edge_flat[:n_train + n_val],
        seq_len=train_cfg.get("seq_len", 10),
        hidden_dim=model_cfg.get("hidden_dim", 64),
        epochs=min(train_cfg.get("epochs", 100), 50),
        batch_size=train_cfg.get("batch_size", 32),
        lr=train_cfg.get("lr", 1e-3),
        device=device,
    )
    lstm_err = lstm_ae_reconstruct_error(
        lstm_model, X_edge_flat, train_cfg.get("seq_len", 10), device=device
    )
    # 对齐到测试集
    lstm_err_aligned = np.zeros(len(X_test))
    for i in range(len(X_test)):
        idx = start + i
        if idx < len(lstm_err):
            lstm_err_aligned[i] = lstm_err[idx]
    baseline_results["LSTM-AE"] = evaluate_detection(y_test, lstm_err_aligned)

    # Isolation Forest（边级平坦特征）
    if_err = isolation_forest_scores(X_edge_flat[:n_train + n_val], X_edge_flat[start:])
    baseline_results["IsolationForest"] = evaluate_detection(y_test, if_err)

    # 8. 基线对比摘要
    summary = compare_baselines(baseline_results)
    metrics["baseline_summary"] = summary

    # 9. 可视化
    plot_anomaly_score_curve(
        test_scores, y_true=y_test, threshold=thr,
        attack_indices=attack_window_indices,
        output_dir=output_dir,
    )
    plot_roc_pr_curve(y_test, test_scores, output_dir=output_dir)

    # Koopman 特征值谱
    K = model.K.weight.detach().cpu().numpy()
    monitor = SpectrumDriftMonitor(window_size=10, top_k=5)
    spectrum_history = []
    for _ in range(min(10, len(X_test))):
        monitor.update(K)
        spectrum_history.append(np.linalg.eigvals(K))
    plot_koopman_spectrum(spectrum_history, output_dir=output_dir)

    # 10. 保存实验记录
    exp_record = {
        "exp_id": exp_id,
        "timestamp": datetime.now().isoformat(),
        "config": cfg,
        "metrics": metrics,
        "baseline_summary": summary,
        "baseline_results": baseline_results,
        "n_nodes": n_nodes,
        "n_edges": n_e,
        "n_features": n_f,
        "time_windows": T,
        "use_gcn": use_gcn,
    }
    exp_path = os.path.join(exp_dir, f"exp_{exp_id}.json")
    with open(exp_path, "w", encoding="utf-8") as f:
        json.dump(exp_record, f, ensure_ascii=False, indent=2, default=str)

    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(exp_record, f, ensure_ascii=False, indent=2, default=str)

    print(f"[{exp_id}] 完成: AUC-ROC={metrics['auc_roc']}, AUC-PR={metrics['auc_pr']}, "
          f"F1={metrics['f1']}, 延迟={metrics['detection_latency']}窗")
    return exp_record


def make_attack_type_labels(
    n_timestamps: int,
    attack_window_indices: dict,
    offset: int = 0,
) -> np.ndarray:
    """
    构造每个时间窗的攻击类型标签（整数编码）。

    编码：0 = 正常，1 = ddos, 2 = port_scan, 3 = brute_force, 4 = c2_heartbeat。
    如果同一窗口有多类攻击，以后出现的类型覆盖前面的（合成数据中攻击窗口不重叠）。

    标签仅用于归因评估，不参与模型训练或特征提取。
    """
    type_to_id = {"ddos": 1, "port_scan": 2, "brute_force": 3, "c2_heartbeat": 4}
    y = np.zeros(n_timestamps, dtype=int)
    for atk_type, wins in attack_window_indices.items():
        cls_id = type_to_id.get(atk_type, len(type_to_id) + 1)
        for w in wins:
            adj = w - offset
            if 0 <= adj < n_timestamps:
                y[adj] = cls_id
    return y


def _compile_cic_windows(
    records: List,
    meta: dict,
    timestamps: List[float],
    window_seconds: int,
) -> dict:
    """把 CIC 流量记录按时间窗汇总为：每窗的 weekday（多数）与该窗内各攻击标签的票数。

    返回 {"days": List[str] 长度 T, "votes": {window_pos: {LABEL: count}}}。
    """
    win_index = {int(w): i for i, w in enumerate(timestamps)}
    day_counts = [dict() for _ in timestamps]
    votes = [dict() for _ in timestamps]
    for r in records:
        w = int(r.timestamp // window_seconds) * window_seconds
        i = win_index.get(w)
        if i is None:
            continue
        day = getattr(r, "weekday", "Unknown")
        dc = day_counts[i]
        dc[day] = dc.get(day, 0) + 1
        lbl = getattr(r, "label", "BENIGN")
        if lbl.upper() != "BENIGN":
            v = votes[i]
            v[lbl] = v.get(lbl, 0) + 1
    days = [max(dc, key=dc.get) if dc else "Unknown" for dc in day_counts]
    return {"days": days, "votes": {i: v for i, v in enumerate(votes) if v}}


def run_attribution_experiment(
    cfg: dict,
    output_dir: str,
) -> dict:
    """
    方向二：基于 Koopman 模态的攻击类型可解释归因实验。

    流程：
      1. 加载数据（合成数据，保证 100% 可运行）
      2. 构建时空图 → 节点级特征（GCN 路径）
      3. 仅用正常时间窗训练 DeepKoopmanAE（K 固定，不再更新）
      4. 对测试集提取模态特征向量（ModalAttributionScorer）
      5. 统计归因评估：Kruskal-Wallis + BH-FDR + ε² + 交叉验证
      6. 与“仅残差”“DMD”基线同协议对比
      7. 输出 attribution_report.json + 可视化图表

    核心原则：攻击标签仅在第 5 步评估时使用，不参与训练与特征选择。
    """
    os.makedirs(output_dir, exist_ok=True)
    exp_dir = os.path.join(output_dir, "experiments")
    os.makedirs(exp_dir, exist_ok=True)

    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("train", {})
    detect_cfg = cfg.get("detect", {})

    # ===== 1. 加载数据 =====
    syn = data_cfg.get("synthetic", {})
    records, meta = load_data(
        source=data_cfg.get("source", "synthetic"),
        local_csv_path=data_cfg.get("local_csv_path", ""),
        csv_files=data_cfg.get("csv_files"),
        max_rows=data_cfg.get("max_rows"),
        n_nodes=syn.get("n_nodes", 20) if data_cfg.get("source") == "synthetic" else None,
        n_timestamps=syn.get("n_timestamps", 500) if data_cfg.get("source") == "synthetic" else None,
        window_seconds=data_cfg.get("window_seconds", 300),
        normal_ratio=syn.get("normal_ratio", 0.8) if data_cfg.get("source") == "synthetic" else None,
        attack_types=syn.get("attack_types") if data_cfg.get("source") == "synthetic" else None,
        noise_level=syn.get("noise_level", 0.05) if data_cfg.get("source") == "synthetic" else None,
        seed=syn.get("seed", 42) if data_cfg.get("source") == "synthetic" else None,
    )
    window_seconds = data_cfg.get("window_seconds", 300)

    # ===== 2. 构建时空图 =====
    graphs, node_list, timestamps = aggregate_to_temporal_graphs(records, window_seconds=window_seconds)
    T = len(graphs)
    n_nodes = len(node_list)
    n_f = 8

    X_node = graphs_to_node_feature_tensor(graphs, node_list)  # (T, N_nodes, F)
    adj = build_adjacency_from_graphs(graphs, node_list, window_seconds)

    # 归因实验使用节点级特征 (T, N, F)，必须走 GCN 路径
    use_gcn = True
    device_cfg = train_cfg.get("device", "auto")
    if device_cfg == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device_cfg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("config 指定 device=cuda，但当前 torch.cuda.is_available()=False")
    else:
        device = device_cfg

    # ===== 3. 仅正常数据训练 =====
    is_cic = data_cfg.get("source") == "cic_ids"
    n_normal = 0
    train_indices = None
    test_indices = None
    window_labels = None

    if is_cic:
        # CIC-IDS-2017 子集协议：
        #   Monday 全为 BENIGN → 训练/标定段（按 80/20 时间顺序切分：拟合段 + 正常验证段）
        #   Friday DDoS / PortScan → 仅评估段；训练只使用 Monday
        # 每个窗口的 weekday 与攻击投票在 fetch 阶段已写入 meta["window_info"]。
        compiled = _compile_cic_windows(records, meta, timestamps, window_seconds)
        window_days = compiled["days"]
        window_votes = compiled["votes"]
        atk_type_to_id = {"BOT": 1, "BOTNET": 1, "DDOS": 2, "PORTSCAN": 3}

        train_mask = np.array([d in ("Monday", "Tuesday", "Wednesday", "Thursday") for d in window_days])
        test_mask = np.array([d == "Friday" for d in window_days])

        train_indices = np.where(train_mask)[0]
        test_indices = np.where(test_mask)[0]
        if len(train_indices) < 10 or len(test_indices) < 5:
            raise RuntimeError(f"CIC 子集窗口太少: train={len(train_indices)}, test={len(test_indices)}")

        window_labels = np.zeros(T, dtype=int)
        for pos in test_indices:
            votes = window_votes.get(pos, {})
            if votes:
                # 选票最多的已知攻击类型
                best = max(votes.items(), key=lambda kv: kv[1])[0]
                window_labels[pos] = atk_type_to_id.get(best, 0)
    else:
        # 合成数据中正常窗口在前 normal_ratio 部分，攻击在之后
        normal_ratio = syn.get("normal_ratio", 0.8) if data_cfg.get("source") == "synthetic" else 1.0
        n_normal = int(T * normal_ratio)
        train_indices = np.arange(n_normal)
        test_indices = np.arange(n_normal, T)
        y_test = make_attack_type_labels(len(test_indices), meta.get("attack_window_indices", {}), offset=n_normal)
        window_labels = np.zeros(T, dtype=int)
        window_labels[n_normal:n_normal + len(y_test)] = y_test

    # 标准化：仅用训练段统计量（切分后），防止测试段信息泄漏
    # CIC：Monday 窗口从 0 开始连续；合成：正常窗口也从 0 开始连续
    X_all_std = standardize_train_test(X_node, int(train_indices[0]) + len(train_indices))
    X_train_all = X_all_std[train_indices]

    # 分支后取各自的 X_test（统一用标准化后的张量）
    if is_cic:
        X_test = X_all_std[test_indices]
        y_test = window_labels[test_indices]
    else:
        X_test = X_all_std[test_indices]

    # CIC：训练段前 80% 拟合，后 20% 作为正常验证窗（用于 refit 标定）
    n_fit = int(len(train_indices) * 0.8)
    if is_cic:
        fit_indices = train_indices[:n_fit]
        val_indices = train_indices[n_fit:]
        X_fit = X_all_std[fit_indices]
        X_val = X_all_std[val_indices]
        y_val = window_labels[val_indices]
    else:
        X_fit = X_train_all
        X_val = None
        y_val = None
        n_fit = len(train_indices)

    # 训练 DeepKoopman（仅正常数据）
    model, history = train_deep_koopman(
        X_train=X_fit,
        X_val=X_val,  # CIC：Monday 后 20% 作为早停验证（全正常）；合成：不用验证
        adj_train=adj if use_gcn else None,
        adj_val=adj if (use_gcn and X_val is not None) else None,
        hidden_dim=model_cfg.get("hidden_dim", 64),
        koopman_dim=model_cfg.get("koopman_dim", 32),
        n_nodes=n_nodes if use_gcn else None,
        use_gcn=use_gcn,
        epochs=train_cfg.get("epochs", 100),
        batch_size=train_cfg.get("batch_size", 32),
        lr=train_cfg.get("lr", 1e-3),
        weight_decay=train_cfg.get("weight_decay", 1e-5),
        lambda_koopman=detect_cfg.get("lambda_koopman", 0.5),
        device=device,
        patience=train_cfg.get("patience", 10),
        save_path=os.path.join(output_dir, "best_model_attribution.pt"),
        verbose=False,
    )

    # ===== 4. 提取测试集模态特征 =====
    dev = torch.device(device)
    model.eval()
    model.to(dev)

    with torch.no_grad():
        adj_t = torch.tensor(adj, dtype=torch.float32).to(dev) if use_gcn else None
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(dev)
        z_test = model.encode(X_test_tensor, adj_t).cpu().numpy()  # (T_test, N, D)
        recon_errors = model.reconstruct_error(X_test_tensor, adj_t).cpu().numpy()

        # Koopman 演化残差（相邻时间步，第 0 窗补 0）
        z_t = z_test[:-1]
        z_t1 = z_test[1:]
        z_pred = model.koopman_step(torch.tensor(z_t, dtype=torch.float32).to(dev))
        koopman_residuals = torch.sum((torch.tensor(z_t1, dtype=torch.float32).to(dev) - z_pred) ** 2, dim=(1, 2)).cpu().numpy()
        koopman_residuals = np.concatenate([np.zeros(1, dtype=np.float64), koopman_residuals])

    top_k = int(detect_cfg.get("attribution_top_k", 5))
    scorer = ModalAttributionScorer(model, device=device, top_k=top_k)
    X_attr, y_attr, feature_names = scorer.extract_features(
        X=X_test,
        y=y_test,
        adj=adj,
        use_gcn=use_gcn,
    )

    # ===== 5. 统计归因评估 =====
    alpha = 0.05
    report = attribution_report(
        X_attr=X_attr,
        y_attr=y_attr,
        feature_names=feature_names,
        output_dir=os.path.join(output_dir, "attribution"),
        alpha=alpha,
    )

    # 多变量结果
    mv = report["multivariate"]
    print(f"[Attribution] 样本={report['n_samples']}, 特征={report['n_features']}, 类别={report['n_classes']}")
    print(f"[Attribution] 类别分布: {report['class_sizes']}")
    print(f"[Attribution] 多变量 cv_f1_macro={mv['cv_f1_macro']} (随机猜测={mv['random_chance_f1']})")

    uni = report["univariate"]
    n_sig = sum(1 for v in uni.values() if v.get("significant", False))
    print(f"[Attribution] 显著特征: {n_sig} / {report['n_features']} (BH-FDR alpha={alpha})")

    # ===== 6. 基线对比（仅残差 / DMD） =====
    # 仅残差特征：每个窗口 [重构误差, Koopman 残差]
    X_residual = np.column_stack([recon_errors, koopman_residuals])

    # DMD 特征：用 DMD 在训练拟合段（正常数据）上 fit，测试集重构误差
    dmd = DMD(rank=min(16, X_fit.size // 2))
    dmd.fit(X_fit.reshape(len(X_fit), -1))
    X_flat_test = X_test.reshape(len(X_test), -1)
    dmd_err = np.zeros(len(X_test))
    for i in range(len(X_test)):
        x_t = X_flat_test[i]
        if i + 1 < len(X_flat_test):
            x_next = X_flat_test[i + 1]
        else:
            x_next = x_t
        x_pred = dmd.A @ x_t
        dmd_err[i] = float(np.sum((x_next - x_pred) ** 2))
    X_dmd = dmd_err.reshape(-1, 1)

    comp = baseline_comparison(X_attr, X_residual, X_dmd, y_attr, feature_names)
    print(f"[BaselineCompare] modal sig={comp['modal']['n_significant']}, "
          f"cv_f1={comp['modal']['cv_f1_macro']}")
    print(f"[BaselineCompare] residual sig={comp['residual_only']['n_significant']}, "
          f"cv_f1={comp['residual_only']['cv_f1_macro']}")
    print(f"[BaselineCompare] dmd sig={comp['dmd']['n_significant']}, "
          f"cv_f1={comp['dmd']['cv_f1_macro']}")

    # 保存基线对比
    with open(os.path.join(output_dir, "attribution", "baseline_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(comp, f, ensure_ascii=False, indent=2, default=str)

    # ===== 7. 可视化 =====
    attr_out = os.path.join(output_dir, "attribution")
    plot_spectral_distribution(X_attr, y_attr, feature_names, output_dir=attr_out, top_k=top_k)
    plot_modal_energy_heatmap(X_attr, y_attr, feature_names, top_k=top_k, output_dir=attr_out)
    plot_effect_size_matrix(uni, output_dir=attr_out)

    # Koopman 谱图（固定 K）
    K = model.K.weight.detach().cpu().numpy()
    from detect.scorer import SpectrumDriftMonitor
    monitor = SpectrumDriftMonitor(window_size=10, top_k=5)
    spectrum_history = []
    for _ in range(min(10, len(X_test))):
        monitor.update(K)
        spectrum_history.append(np.linalg.eigvals(K))
    plot_koopman_spectrum(spectrum_history, output_dir=attr_out)

    # 保存实验记录
    exp_record = {
        "exp_id": "attribution",
        "timestamp": datetime.now().isoformat(),
        "config": cfg,
        "attribution_report": report,
        "baseline_comparison": comp,
        "n_windows_total": int(T),
        "n_train_windows": int(len(train_indices)),
        "n_fit_windows": int(n_fit),
        "n_val_windows": int(len(train_indices) - n_fit),
        "n_test": len(X_test),
        "n_normal": int(len(train_indices)) if is_cic else n_normal,
        "n_nodes": n_nodes,
        "use_gcn": use_gcn,
        "device": device,
        "feature_names": feature_names,
        "class_sizes": report["class_sizes"],
        "loaded_paths": [os.path.basename(p) for p in meta.get("loaded_paths", [])],
        "subset": meta.get("subset"),
        "day_meta": meta.get("day_meta"),
        "test_window_indices": [int(i) for i in test_indices],
        "test_window_labels": [int(v) for v in y_test],
        "test_window_timestamps": [float(timestamps[i]) for i in test_indices],
    }
    exp_path = os.path.join(exp_dir, "exp_attribution.json")
    with open(exp_path, "w", encoding="utf-8") as f:
        json.dump(exp_record, f, ensure_ascii=False, indent=2, default=str)

    print(f"[Attribution] 归因实验完成，结果目录：{attr_out}/")
    return exp_record


def _attribution_core(
    records: List,
    meta: dict,
    window_seconds: int,
    use_gcn: bool,
    top_k: int,
    seed: int,
    model_cfg: dict,
    train_cfg: dict,
    detect_cfg: dict,
    output_dir: str,
    exp_id: str,
    draw_figs: bool = False,
) -> dict:
    """
    归因实验核心逻辑（供单次运行与消融复用）。
    返回：{n_samples, n_features, n_classes, class_sizes, cv_f1_macro, cv_f1_std,
           n_significant, baseline_comparison, ...}
    """
    import json as _json
    import torch as _torch

    graphs, node_list, timestamps = aggregate_to_temporal_graphs(records, window_seconds=window_seconds)
    T = len(graphs)
    n_nodes = len(node_list)
    n_f = 8

    # 边级平坦特征（MLP 路径）和节点级特征（GCN 路径）
    X_edge = graphs_to_feature_tensor(graphs, node_list)  # (T, N_edges, F)
    X_edge_flat = X_edge.reshape(T, -1)
    X_node = graphs_to_node_feature_tensor(graphs, node_list)  # (T, N_nodes, F)
    adj = build_adjacency_from_graphs(graphs, node_list, window_seconds)

    normal_ratio = 0.8
    n_normal = int(T * normal_ratio)

    # 标准化仅基于训练段统计量（防测试段信息泄漏）
    X_edge_std = standardize_train_test(X_edge_flat, n_normal)
    X_node_std = standardize_train_test(X_node, n_normal)

    attack_window_indices = meta.get("attack_window_indices", {})
    y_test = make_attack_type_labels(len(X_node) - n_normal, attack_window_indices, offset=n_normal)

    device_cfg = train_cfg.get("device", "auto")
    if device_cfg == "auto":
        device = "cuda" if _torch.cuda.is_available() else "cpu"
    else:
        device = device_cfg

    if use_gcn:
        X_train = X_node_std[:n_normal]
        X_test = X_node_std[n_normal:]
    else:
        X_train = X_edge_std[:n_normal]
        X_test = X_edge_std[n_normal:]

    # 仅正常数据训练
    model, history = train_deep_koopman(
        X_train=X_train,
        X_val=None,
        adj_train=adj if use_gcn else None,
        adj_val=None,
        hidden_dim=model_cfg.get("hidden_dim", 64),
        koopman_dim=model_cfg.get("koopman_dim", 32),
        n_nodes=n_nodes if use_gcn else None,
        use_gcn=use_gcn,
        epochs=train_cfg.get("epochs", 100),
        batch_size=train_cfg.get("batch_size", 32),
        lr=train_cfg.get("lr", 1e-3),
        weight_decay=train_cfg.get("weight_decay", 1e-5),
        lambda_koopman=detect_cfg.get("lambda_koopman", 0.5),
        device=device,
        patience=train_cfg.get("patience", 10),
        save_path=os.path.join(output_dir, f"best_model_{exp_id}.pt"),
        verbose=False,
    )

    dev = _torch.device(device)
    model.eval()
    model.to(dev)

    with _torch.no_grad():
        X_test_tensor = _torch.tensor(X_test, dtype=_torch.float32).to(dev)
        adj_t = _torch.tensor(adj, dtype=_torch.float32).to(dev) if use_gcn else None
        z_test = model.encode(X_test_tensor, adj_t).cpu().numpy()  # (T_test, N, D) 或 (T_test, D)
        recon_errors = model.reconstruct_error(X_test_tensor, adj_t).cpu().numpy()

        z_t = z_test[:-1]
        z_t1 = z_test[1:]
        z_pred = model.koopman_step(_torch.tensor(z_t, dtype=_torch.float32).to(dev))
        if z_pred.dim() == 3:  # GCN 路径：(B, N, D)
            koopman_residuals = _torch.sum((_torch.tensor(z_t1, dtype=_torch.float32).to(dev) - z_pred) ** 2, dim=(1, 2)).cpu().numpy()
        else:  # MLP 路径：(B, D)
            koopman_residuals = _torch.sum((_torch.tensor(z_t1, dtype=_torch.float32).to(dev) - z_pred) ** 2, dim=1).cpu().numpy()
        koopman_residuals = np.concatenate([np.zeros(1, dtype=np.float64), koopman_residuals])

    scorer = ModalAttributionScorer(model, device=device, top_k=top_k)
    X_attr, y_attr, feature_names = scorer.extract_features(
        X=X_test,
        y=y_test,
        adj=adj,
        use_gcn=use_gcn,
    )

    # 统计归因
    alpha = 0.05
    report = attribution_report(
        X_attr=X_attr,
        y_attr=y_attr,
        feature_names=feature_names,
        output_dir=None,  # 消融时不落单次 JSON，避免文件过多
        alpha=alpha,
    )
    mv = report["multivariate"]
    uni = report["univariate"]
    n_sig = sum(1 for v in uni.values() if v.get("significant", False))

    # 基线对比（仅残差 / DMD）
    X_residual = np.column_stack([recon_errors, koopman_residuals])
    dmd = DMD(rank=min(16, X_train.size // 2))
    dmd.fit(X_train.reshape(len(X_train), -1))
    X_flat_test = X_test.reshape(len(X_test), -1)
    dmd_err = np.zeros(len(X_test))
    for i in range(len(X_test)):
        x_t = X_flat_test[i]
        x_next = X_flat_test[i + 1] if i + 1 < len(X_flat_test) else x_t
        x_pred = dmd.A @ x_t
        dmd_err[i] = float(np.sum((x_next - x_pred) ** 2))
    X_dmd = dmd_err.reshape(-1, 1)

    comp = baseline_comparison(X_attr, X_residual, X_dmd, y_attr, feature_names)

    # 可选可视化
    if draw_figs:
        attr_out = os.path.join(output_dir, "attribution")
        os.makedirs(attr_out, exist_ok=True)
        plot_spectral_distribution(X_attr, y_attr, feature_names, output_dir=attr_out, top_k=top_k)
        plot_modal_energy_heatmap(X_attr, y_attr, feature_names, top_k=top_k, output_dir=attr_out)
        plot_effect_size_matrix(uni, output_dir=attr_out)
        K = model.K.weight.detach().cpu().numpy()
        from detect.scorer import SpectrumDriftMonitor
        monitor = SpectrumDriftMonitor(window_size=10, top_k=5)
        spectrum_history = []
        for _ in range(min(10, len(X_test))):
            monitor.update(K)
            spectrum_history.append(np.linalg.eigvals(K))
        plot_koopman_spectrum(spectrum_history, output_dir=attr_out)

    return {
        "exp_id": exp_id,
        "n_samples": int(report["n_samples"]),
        "n_features": int(report["n_features"]),
        "n_classes": int(report["n_classes"]),
        "class_sizes": report["class_sizes"],
        "cv_f1_macro": mv.get("cv_f1_macro", 0.0),
        "cv_f1_std": mv.get("cv_f1_std", 0.0),
        "random_chance_f1": mv.get("random_chance_f1", 0.0),
        "n_significant": n_sig,
        "feature_results": uni,
        "baseline_comparison": comp,
        "use_gcn": use_gcn,
        "top_k": top_k,
        "seed": seed,
    }


def run_ablation_experiment(cfg: dict, output_dir: str) -> List[dict]:
    """
    消融实验：GCN vs MLP × 主导模态数 top_k × 随机种子 seed。

    固定 window_seconds（合成数据），对每个组合跑一次完整归因流程，
    报告 cv_f1_macro（均值±标准差，多 seed 重复）、显著特征数、基线对比。
    输出 ablation_summary.json。
    """
    os.makedirs(output_dir, exist_ok=True)
    exp_dir = os.path.join(output_dir, "experiments")
    os.makedirs(exp_dir, exist_ok=True)

    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("train", {})
    detect_cfg = cfg.get("detect", {})

    syn = data_cfg.get("synthetic", {})
    window_seconds = data_cfg.get("window_seconds", 300)

    encoders = [True, False]          # True=GCN, False=MLP
    top_ks = [3, 5, 8]
    seeds = [42, 123, 456]

    results: List[dict] = []

    for use_gcn in encoders:
        enc_name = "gcn" if use_gcn else "mlp"
        for top_k in top_ks:
            seed_results = []
            for seed in seeds:
                exp_id = f"ablation_{enc_name}_k{top_k}_seed{seed}"
                # 每个 seed 重新生成合成数据，保证独立重复
                records, meta = load_data(
                    source="synthetic",
                    n_nodes=syn.get("n_nodes", 20),
                    n_timestamps=syn.get("n_timestamps", 500),
                    window_seconds=window_seconds,
                    normal_ratio=syn.get("normal_ratio", 0.8),
                    attack_types=syn.get("attack_types"),
                    noise_level=syn.get("noise_level", 0.05),
                    seed=seed,
                )
                try:
                    res = _attribution_core(
                        records=records,
                        meta=meta,
                        window_seconds=window_seconds,
                        use_gcn=use_gcn,
                        top_k=top_k,
                        seed=seed,
                        model_cfg=model_cfg,
                        train_cfg=train_cfg,
                        detect_cfg=detect_cfg,
                        output_dir=output_dir,
                        exp_id=exp_id,
                        draw_figs=False,
                    )
                    results.append(res)
                    seed_results.append(res)
                    print(
                        f"[{exp_id}] cv_f1={res['cv_f1_macro']:.4f} "
                        f"(rand={res['random_chance_f1']:.3f}), "
                        f"sig={res['n_significant']}/{res['n_features']}, "
                        f"use_gcn={use_gcn}, k={top_k}, seed={seed}"
                    )
                except Exception as e:
                    print(f"[{exp_id}] 失败: {e}")
                    results.append({
                        "exp_id": exp_id, "use_gcn": use_gcn, "top_k": top_k, "seed": seed,
                        "error": str(e),
                    })

            # 同一 (encoder, top_k) 下多 seed 均值±标准差
            valid = [r for r in seed_results if "error" not in r]
            if valid:
                f1s = [r["cv_f1_macro"] for r in valid]
                sigs = [r["n_significant"] for r in valid]
                print(
                    f"[Ablation] enc={enc_name} k={top_k}: "
                    f"cv_f1={np.mean(f1s):.4f}±{np.std(f1s):.4f}, "
                    f"sig={np.mean(sigs):.1f}±{np.std(sigs):.1f} (n={len(valid)})"
                )

    # 按 encoder 和 top_k 汇总
    summary = {}
    for r in results:
        if "error" in r:
            continue
        key = f"{'gcn' if r['use_gcn'] else 'mlp'}_k{r['top_k']}"
        summary.setdefault(key, []).append(r)

    ablation_summary = []
    for key, group in sorted(summary.items()):
        f1s = [g["cv_f1_macro"] for g in group]
        sigs = [g["n_significant"] for g in group]
        ablation_summary.append({
            "config": key,
            "n_runs": len(group),
            "cv_f1_macro_mean": round(float(np.mean(f1s)), 4),
            "cv_f1_macro_std": round(float(np.std(f1s)), 4),
            "n_significant_mean": round(float(np.mean(sigs)), 2),
            "n_significant_std": round(float(np.std(sigs)), 2),
        })

    sens_path = os.path.join(exp_dir, "ablation_summary.json")
    with open(sens_path, "w", encoding="utf-8") as f:
        json.dump({
            "ablation_summary": ablation_summary,
            "all_runs": results,
        }, f, ensure_ascii=False, indent=2, default=str)

    print(f"[Ablation] 消融实验完成，汇总已保存：{sens_path}")
    return results


def run_parameter_sensitivity(
    base_cfg: dict,
    output_dir: str,
) -> List[dict]:
    """参数敏感性分析：隐藏层 / Koopman 维度 / λ"""
    results = []
    param_grid = {
        "hidden_dim": [32, 64, 128],
        "koopman_dim": [16, 32, 64],
        "lambda_koopman": [0.1, 0.5, 1.0],
    }

    keys = list(param_grid.keys())
    for combo in itertools.product(*[param_grid[k] for k in keys]):
        cfg = json.loads(json.dumps(base_cfg))
        for k, v in zip(keys, combo):
            cfg["model"][k] = v
        exp_id = "_".join(f"{k}{v}" for k, v in zip(keys, combo))
        try:
            rec = run_single_experiment(cfg, exp_id, output_dir)
            results.append({
                "exp_id": exp_id,
                **{k: v for k, v in zip(keys, combo)},
                "auc_roc": rec["metrics"]["auc_roc"],
                "auc_pr": rec["metrics"]["auc_pr"],
                "f1": rec["metrics"]["f1"],
                "detection_latency": rec["metrics"]["detection_latency"],
            })
        except Exception as e:
            print(f"[{exp_id}] 失败: {e}")
            results.append({
                "exp_id": exp_id,
                **{k: v for k, v in zip(keys, combo)},
                "error": str(e),
            })

    sens_path = os.path.join(output_dir, "experiments", "sensitivity_summary.json")
    with open(sens_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    print(f"参数敏感性分析已保存：{sens_path}")
    return results


def _set_seed(seed: int = 42):
    """固定随机种子，保证实验可复现。"""
    import random as _random
    import numpy as _np
    import torch as _torch
    _random.seed(seed)
    _np.random.seed(seed)
    _torch.manual_seed(seed)
    if _torch.cuda.is_available():
        _torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="maha-gpd-guard 实验运行脚本")
    parser.add_argument("--mode", choices=["detection", "attribution", "ablation"], default="detection",
                        help="detection: 异常检测（默认）；attribution: 攻击类型可解释归因；ablation: 消融实验（GCN/MLP × top_k × seed）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    args = parser.parse_args()

    _set_seed(args.seed)

    cfg = load_config()
    output_cfg = cfg.get("output", {})
    output_dir = output_cfg.get("dir", "outputs")
    os.makedirs(output_dir, exist_ok=True)

    if args.mode == "attribution":
        run_attribution_experiment(cfg, output_dir)
    elif args.mode == "ablation":
        run_ablation_experiment(cfg, output_dir)
    else:
        run_single_experiment(cfg, "default", output_dir)
        if cfg.get("sensitivity", {}).get("enable", False):
            run_parameter_sensitivity(cfg, output_dir)

    print(f"\n全部实验完成，结果目录：{os.path.abspath(output_dir)}/")


if __name__ == "__main__":
    main()
