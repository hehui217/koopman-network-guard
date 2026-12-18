"""
run_demo.py - Koopman-Network-Guard 完整实验运行脚本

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

import json
import os
import sys
import itertools
from datetime import datetime
from typing import Optional, Tuple, Dict, List

import numpy as np
import torch

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from data.fetch import load_data
from graph.builder import (
    aggregate_to_temporal_graphs,
    graphs_to_feature_tensor,
    graphs_to_node_feature_tensor,
    build_adjacency_from_graphs,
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

    # 3. 划分数据集
    train_ratio = train_cfg.get("train_ratio", 0.7)
    val_ratio = train_cfg.get("val_ratio", 0.15)
    n_train = int(T * train_ratio)
    n_val = int(T * val_ratio)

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
        X_train = X_node[:n_train]
        X_val = X_node[n_train:n_train + n_val]
        X_test = X_node[n_train + n_val:]
        input_dim = n_f
    else:
        X_train = X_edge_flat[:n_train]
        X_val = X_edge_flat[n_train:n_train + n_val]
        X_test = X_edge_flat[n_train + n_val:]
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
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    dmd_y_pred, _ = scorer.predict(dmd_err)
    baseline_results["DMD"] = evaluate_detection(y_test, dmd_err, y_pred=dmd_y_pred)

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
    lstm_y_pred, _ = scorer.predict(lstm_err_aligned)
    baseline_results["LSTM-AE"] = evaluate_detection(y_test, lstm_err_aligned, y_pred=lstm_y_pred)

    # Isolation Forest（边级平坦特征）
    if_err = isolation_forest_scores(X_edge_flat[:n_train + n_val], X_edge_flat[start:])
    if_y_pred, _ = scorer.predict(if_err)
    baseline_results["IsolationForest"] = evaluate_detection(y_test, if_err, y_pred=if_y_pred)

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


def main():
    cfg = load_config()
    output_cfg = cfg.get("output", {})
    output_dir = output_cfg.get("dir", "outputs")
    os.makedirs(output_dir, exist_ok=True)

    run_single_experiment(cfg, "default", output_dir)

    if cfg.get("sensitivity", {}).get("enable", False):
        run_parameter_sensitivity(cfg, output_dir)

    print(f"\n全部实验完成，结果目录：{os.path.abspath(output_dir)}/")


if __name__ == "__main__":
    main()
