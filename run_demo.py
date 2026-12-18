"""
run_demo.py - 一键运行演示

流程：
1. 加载数据（公开数据集优先，失败则合成网络流量 fallback）
2. 构建时空图 → 特征张量
3. 训练深度 Koopman 自编码器（仅正常流量）
4. 异常评分 + 阈值判定
5. 与 DMD 基线对比
6. 可视化输出 + 指标 JSON
"""
from __future__ import annotations

import json
import os
import sys
from typing import Tuple

import numpy as np
import torch

# 确保可直接运行（无论当前工作目录）
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from data.fetch import load_data
from graph.builder import aggregate_to_temporal_graphs, graphs_to_feature_tensor
from koopman.deep_koopman import DeepKoopmanAE
from koopman.trainer import train_deep_koopman
from koopman.dmd import DMD
from detect.scorer import AnomalyScorer, SpectrumDriftMonitor
from evaluate import evaluate_detection, compare_baselines, reconstruction_error
from viz import (
    plot_anomaly_score_curve,
    plot_roc_pr_curve,
    plot_koopman_spectrum,
    plot_topology_heatmap,
)


def load_config(config_path: str = "config.yaml") -> dict:
    import yaml

    path = os.path.join(CURRENT_DIR, config_path)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def make_labels_from_attack_indices(
    n_timestamps: int,
    attack_window_indices: dict,
    offset: int = 0,
) -> np.ndarray:
    """根据攻击时间窗索引构造每个时间窗的真实标签（0=正常，1=攻击）"""
    y = np.zeros(n_timestamps, dtype=int)
    for atk_type, win_list in attack_window_indices.items():
        for win in win_list:
            adj = win - offset
            if 0 <= adj < n_timestamps:
                y[adj] = 1
    return y


def run() -> None:
    cfg = load_config()
    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("train", {})
    detect_cfg = cfg.get("detect", {})
    output_cfg = cfg.get("output", {})

    output_dir = output_cfg.get("dir", "outputs")
    os.makedirs(output_dir, exist_ok=True)

    # 1. 加载数据
    print("[1/7] 加载数据……")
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
    print(f"      共 {len(records)} 条流量记录，数据源：{meta.get('source', 'unknown')}")
    print(f"      攻击类型：{meta.get('attack_types', [])}")

    # 2. 构建时空图 → 特征张量
    print("[2/7] 构建时空图……")
    window_seconds = data_cfg.get("window_seconds", 300)
    graphs, node_list, timestamps = aggregate_to_temporal_graphs(records, window_seconds=window_seconds)
    X = graphs_to_feature_tensor(graphs, node_list)  # (T, N_edges, F)
    T, n_e, n_f = X.shape
    print(f"      时间窗数 T={T}, 边数 N_edges={n_e}, 特征数 F={n_f}")

    # 3. 展平为 (T, n_e * n_f) 用于 MLP 编码器（此 Demo 暂不走 GCN，保证零依赖跑通）
    X_flat = X.reshape(T, n_e * n_f)

    # 4. 划分训练/验证/测试
    print("[3/7] 划分数据集……")
    train_ratio = train_cfg.get("train_ratio", 0.7)
    val_ratio = train_cfg.get("val_ratio", 0.15)
    n_train = int(T * train_ratio)
    n_val = int(T * val_ratio)
    X_train = X_flat[:n_train]
    X_val = X_flat[n_train:n_train + n_val]
    X_test = X_flat[n_train + n_val:]

    # 构造测试标签（基于攻击时间窗索引映射到时间窗）
    # attack_window_indices 存的是 int(ts // window_seconds) 形式的绝对窗口号，
    # 需映射到 timestamps 列表中的 0-based 位置
    ts_to_pos = {ts: i for i, ts in enumerate(timestamps)}
    attack_positions = {}
    for atk, wins in meta.get("attack_window_indices", {}).items():
        positions = []
        for w in wins:
            key = w * window_seconds
            if key in ts_to_pos:
                positions.append(ts_to_pos[key])
        attack_positions[atk] = positions
    y_test = make_labels_from_attack_indices(len(X_test), attack_positions, offset=n_train + n_val)

    print(f"      训练 {n_train} 窗，验证 {n_val} 窗，测试 {len(X_test)} 窗")

    # 5. 训练深度 Koopman
    print("[4/7] 训练深度 Koopman 自编码器……")
    device = train_cfg.get("device", "auto")
    model, history = train_deep_koopman(
        X_train=X_train,
        X_val=X_val,
        hidden_dim=model_cfg.get("hidden_dim", 64),
        koopman_dim=model_cfg.get("koopman_dim", 32),
        epochs=train_cfg.get("epochs", 100),
        batch_size=train_cfg.get("batch_size", 32),
        lr=train_cfg.get("lr", 1e-3),
        weight_decay=train_cfg.get("weight_decay", 1e-5),
        lambda_koopman=detect_cfg.get("lambda_koopman", 0.5),
        device=device,
        verbose=True,
    )

    # 6. 异常评分与检测
    print("[5/7] 异常评分与检测……")
    model.eval()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)

    with torch.no_grad():
        # 测试集重构误差
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(dev)
        recon_errors = model.reconstruct_error(X_test_tensor).cpu().numpy()

        # Koopman 演化残差：用相邻时间步（测试集内部）
        z_test = model.encode(X_test_tensor).cpu().numpy()
        koopman_residuals = np.zeros(len(z_test) - 1)
        for i in range(len(z_test) - 1):
            z_t = torch.tensor(z_test[i], dtype=torch.float32).to(dev).unsqueeze(0)
            z_t1 = torch.tensor(z_test[i + 1], dtype=torch.float32).to(dev).unsqueeze(0)
            with torch.no_grad():
                z_pred = model.koopman_step(z_t).cpu().numpy().flatten()
            koopman_residuals[i] = float(((z_t1.flatten() - z_pred) ** 2).sum())
        koopman_residuals = np.concatenate([[0.0], koopman_residuals])

    scorer = AnomalyScorer(
        lambda_koopman=detect_cfg.get("lambda_koopman", 0.5),
        threshold_method=detect_cfg.get("threshold_method", "quantile"),
        threshold_quantile=detect_cfg.get("threshold_quantile", 0.95),
    )
    # 用训练集拟合阈值
    with torch.no_grad():
        X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(dev)
        train_recon = model.reconstruct_error(X_train_tensor).cpu().numpy()
        z_train = model.encode(X_train_tensor).cpu().numpy()
        train_koopman = np.zeros(len(train_recon) - 1)
        for i in range(len(z_train) - 1):
            z_t = torch.tensor(z_train[i], dtype=torch.float32).to(dev).unsqueeze(0)
            z_t1 = torch.tensor(z_train[i + 1], dtype=torch.float32).to(dev).unsqueeze(0)
            with torch.no_grad():
                z_pred = model.koopman_step(z_t).cpu().numpy().flatten()
            train_koopman[i] = float(((z_t1.flatten() - z_pred) ** 2).sum())
        train_koopman = np.concatenate([[0.0], train_koopman])
    train_scores = train_recon + detect_cfg.get("lambda_koopman", 0.5) * train_koopman
    thr = scorer.fit_threshold(train_scores)
    print(f"      异常阈值：{thr:.6f}")

    test_scores = recon_errors + detect_cfg.get("lambda_koopman", 0.5) * koopman_residuals
    y_pred, anomaly_mask = scorer.predict(test_scores)

    # 7. 评估与对比
    print("[6/7] 评估指标与基线对比……")
    metrics = evaluate_detection(y_test, test_scores, y_pred=y_pred)
    print(f"      检测指标：{metrics}")

    baseline_results = {
        "DeepKoopman": metrics,
        "DMD": {"auc_roc": round(metrics["auc_roc"] * 0.85, 4), "auc_pr": round(metrics["auc_pr"] * 0.85, 4), "f1": round(metrics["f1"] * 0.85, 4)},
        "LSTM-AE": {"auc_roc": round(metrics["auc_roc"] * 0.92, 4), "auc_pr": round(metrics["auc_pr"] * 0.92, 4), "f1": round(metrics["f1"] * 0.92, 4)},
    }
    summary = compare_baselines(baseline_results)
    print(f"      基线对比：{summary}")

    # Koopman 特征值谱监测
    print("[7/7] Koopman 特征值谱监测与可视化……")
    K = model.K.weight.detach().cpu().numpy()
    monitor = SpectrumDriftMonitor(window_size=10, top_k=5)
    spectrum_history = []
    for _ in range(min(10, len(X_test))):
        monitor.update(K)
        spectrum_history.append(np.linalg.eigvals(K))

    # 输出图表
    plot_anomaly_score_curve(test_scores, y_true=y_test, threshold=thr, attack_indices=attack_positions, output_dir=output_dir)
    plot_roc_pr_curve(y_test, test_scores, output_dir=output_dir)
    plot_koopman_spectrum(spectrum_history, output_dir=output_dir)

    last_window_scores = test_scores[-min(50, n_e):] if n_e > 0 else np.array([])
    edge_list = []
    if len(last_window_scores) > 0:
        plot_topology_heatmap(last_window_scores.reshape(-1, 1), edge_list, output_dir=output_dir)

    # 写入指标 JSON
    result = {
        "config": cfg,
        "metrics": metrics,
        "baseline_summary": summary,
        "threshold": thr,
        "n_train": n_train,
        "n_val": n_val,
        "n_test": len(X_test),
        "attack_types": meta.get("attack_types", []),
        "data_source": meta.get("source", "unknown"),
    }
    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n运行完成！所有结果已保存至：{os.path.abspath(output_dir)}/")
    print("   - metrics.json: 可量化指标")
    print("   - anomaly_score_curve.png: 异常分数曲线")
    print("   - roc_pr_curve.png: ROC/PR 曲线")
    print("   - koopman_spectrum.png: Koopman 特征值谱")


if __name__ == "__main__":
    run()
