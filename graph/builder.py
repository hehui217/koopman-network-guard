"""
graph/builder.py - 时空图构建

将流量记录聚合为时变加权图序列：
- 节点：IP 地址（或 /24 网段，减少节点规模）
- 边：时间窗内双向流量特征
- 边特征：byte_count, packet_count, duration, 协议分布、目标端口、连接数
"""
from __future__ import annotations

from typing import List, Tuple, Dict

import networkx as nx
import numpy as np

from data.synthetic import FlowRecord, records_to_feature_matrix


def aggregate_to_temporal_graphs(
    records: List[FlowRecord],
    window_seconds: int = 300,
    aggregate_by_subnet: bool = True,
) -> Tuple[List[nx.DiGraph], List[str], List[float]]:
    """
    将流量记录聚合为一系列时变有向图。

    返回:
        graphs: 每个时间窗一个 DiGraph
        node_list: 节点列表（IP 或 /24 网段）
        timestamps: 每个时间窗的时间戳
    """
    if not records:
        return [], [], []

    # IP 聚合到 /24 网段（可选，减少节点规模）
    def _node_key(ip: str) -> str:
        if aggregate_by_subnet:
            parts = ip.split(".")
            return ".".join(parts[:3]) + ".0/24"
        return ip

    # 按时间窗分组
    from collections import defaultdict
    window_flows: Dict[float, List[FlowRecord]] = defaultdict(list)
    for r in records:
        w = int(r.timestamp // window_seconds) * window_seconds
        window_flows[w].append(r)

    timestamps = sorted(window_flows.keys())

    # 收集所有节点
    all_nodes = set()
    for w in timestamps:
        for r in window_flows[w]:
            all_nodes.add(_node_key(r.src_ip))
            all_nodes.add(_node_key(r.dst_ip))
    node_list = sorted(all_nodes)
    n_index = {n: i for i, n in enumerate(node_list)}

    graphs: List[nx.DiGraph] = []
    for w in timestamps:
        g = nx.DiGraph()
        g.add_nodes_from(node_list)

        # 聚合边特征
        edge_agg: Dict[Tuple[str, str], Dict] = defaultdict(lambda: {
            "byte_count": 0, "packet_count": 0, "duration": 0.0,
            "tcp": 0, "udp": 0, "icmp": 0, "port_sum": 0.0, "count": 0
        })

        for r in window_flows[w]:
            src = _node_key(r.src_ip)
            dst = _node_key(r.dst_ip)
            e = edge_agg[(src, dst)]
            e["byte_count"] += r.byte_count
            e["packet_count"] += r.packet_count
            e["duration"] += r.duration
            if r.protocol == 6:
                e["tcp"] += 1
            elif r.protocol == 17:
                e["udp"] += 1
            elif r.protocol == 1:
                e["icmp"] += 1
            e["port_sum"] += r.dst_port
            e["count"] += 1

        for (src, dst), feat in edge_agg.items():
            cnt = feat["count"] if feat["count"] > 0 else 1
            g.add_edge(
                src, dst,
                byte_count=np.log1p(feat["byte_count"]),
                packet_count=np.log1p(feat["packet_count"]),
                duration=np.log1p(feat["duration"]),
                tcp_ratio=feat["tcp"] / cnt,
                udp_ratio=feat["udp"] / cnt,
                icmp_ratio=feat["icmp"] / cnt,
                dst_port_norm=(feat["port_sum"] / cnt) / 65535.0,
                conn_count=np.log1p(feat["count"]),
                weight=feat["byte_count"],  # 权重用字节数，便于可视化
            )

        graphs.append(g)

    return graphs, node_list, timestamps


def graphs_to_feature_tensor(
    graphs: List[nx.DiGraph],
    node_list: List[str],
) -> np.ndarray:
    """
    将图序列转换为边级特征张量。

    返回:
        X: shape (T, N_edges, F) —— T 个时间窗，N_edges 条边（全图边集并集），F 个特征
    """
    if not graphs:
        return np.zeros((0, 0, 8), dtype=np.float32)

    # 全图边集并集（固定边顺序，便于张量对齐）
    all_edges = set()
    for g in graphs:
        for src, dst in g.edges():
            all_edges.add((src, dst))
    edge_list = sorted(all_edges)
    e_index = {e: i for i, e in enumerate(edge_list)}

    n_t = len(graphs)
    n_e = len(edge_list)
    n_f = 8
    X = np.zeros((n_t, n_e, n_f), dtype=np.float32)

    for ti, g in enumerate(graphs):
        for src, dst in g.edges():
            ei = e_index[(src, dst)]
            d = g[src][dst]
            X[ti, ei, 0] = d.get("byte_count", 0.0)
            X[ti, ei, 1] = d.get("packet_count", 0.0)
            X[ti, ei, 2] = d.get("duration", 0.0)
            X[ti, ei, 3] = d.get("tcp_ratio", 0.0)
            X[ti, ei, 4] = d.get("udp_ratio", 0.0)
            X[ti, ei, 5] = d.get("icmp_ratio", 0.0)
            X[ti, ei, 6] = d.get("dst_port_norm", 0.0)
            X[ti, ei, 7] = d.get("conn_count", 0.0)

    # 不在 builder 内做全局标准化，防止训练/测试切分前数据泄漏。
    # 标准化由调用方在切分后、仅基于训练集统计量完成（见 run_demo.py）。

    return X


def graphs_to_node_feature_tensor(
    graphs: List[nx.DiGraph],
    node_list: List[str],
) -> np.ndarray:
    """
    将图序列转换为节点级特征张量（GCN 编码器使用）。

    每个节点的特征 = 其所有出边与入边特征的均值聚合。
    节点特征维度与边特征一致（8 维）。

    返回:
        X: shape (T, N_nodes, F) —— T 个时间窗，N_nodes 个节点，F 个特征
        node_list: 节点列表
    """
    if not graphs:
        return np.zeros((0, 0, 8), dtype=np.float32)

    n_index = {node: i for i, node in enumerate(node_list)}
    n_t = len(graphs)
    n_nodes = len(node_list)
    n_f = 8
    X = np.zeros((n_t, n_nodes, n_f), dtype=np.float32)

    for ti, g in enumerate(graphs):
        # 累加每个节点的出边与入边特征
        node_feat_sum = np.zeros((n_nodes, n_f), dtype=np.float32)
        node_deg = np.zeros(n_nodes, dtype=np.float32)

        for src, dst in g.edges():
            if src not in n_index or dst not in n_index:
                continue
            d = g[src][dst]
            feat = np.array([
                d.get("byte_count", 0.0),
                d.get("packet_count", 0.0),
                d.get("duration", 0.0),
                d.get("tcp_ratio", 0.0),
                d.get("udp_ratio", 0.0),
                d.get("icmp_ratio", 0.0),
                d.get("dst_port_norm", 0.0),
                d.get("conn_count", 0.0),
            ], dtype=np.float32)

            # 出边特征计入源节点
            si = n_index[src]
            node_feat_sum[si] += feat
            node_deg[si] += 1

            # 入边特征计入目标节点（权重减半，区分方向）
            di = n_index[dst]
            node_feat_sum[di] += feat * 0.5
            node_deg[di] += 0.5

        # 避免除零
        node_deg[node_deg == 0] = 1.0
        X[ti] = node_feat_sum / node_deg[:, None]

    # 不在 builder 内做全局标准化，防止训练/测试切分前数据泄漏。
    # 标准化由调用方在切分后、仅基于训练集统计量完成（见 run_demo.py 的 standardize_train_test）。
    return X


def standardize_train_test(
    X: np.ndarray,
    n_train: int,
) -> np.ndarray:
    """用前 n_train 个时间窗（训练段）的统计量标准化整个张量，防止测试段信息泄漏。

    X: (T, ..., F)，返回同形状的 float32 数组。
    """
    X = np.asarray(X, dtype=np.float32)
    if n_train <= 0 or n_train > len(X):
        raise ValueError(f"n_train={n_train} 超出范围 (T={len(X)})")
    axes = tuple(range(X.ndim - 1))
    mean = X[:n_train].mean(axis=axes, keepdims=True)
    std = X[:n_train].std(axis=axes, keepdims=True) + 1e-8
    return ((X - mean) / std).astype(np.float32)


def build_adjacency_from_graphs(
    graphs, node_list: List[str], window_seconds: int = 300
) -> np.ndarray:
    """
    从时变图序列构建静态邻接矩阵（GCN 用）。
    取所有时间窗边的并集，权重归一化，添加自环并做对称归一化。
    """
    n = len(node_list)
    n_index = {node: i for i, node in enumerate(node_list)}
    adj = np.zeros((n, n), dtype=np.float32)

    for g in graphs:
        for src, dst in g.edges():
            if src in n_index and dst in n_index:
                w = g[src][dst].get("weight", 1.0)
                adj[n_index[src], n_index[dst]] = max(adj[n_index[src], n_index[dst]], w)

    # 添加自环
    adj += np.eye(n, dtype=np.float32)
    # 对称归一化：D^{-1/2} A D^{-1/2}
    deg = adj.sum(axis=1) + 1e-8
    deg_inv_sqrt = np.power(deg, -0.5)
    adj_norm = adj * deg_inv_sqrt[:, None] * deg_inv_sqrt[None, :]
    return adj_norm


if __name__ == "__main__":
    from data.synthetic import generate_synthetic_dataset
    records, meta = generate_synthetic_dataset(n_nodes=15, n_timestamps=200)
    graphs, nodes, ts = aggregate_to_temporal_graphs(records)
    X_edge = graphs_to_feature_tensor(graphs, nodes)
    X_node = graphs_to_node_feature_tensor(graphs, nodes)
    adj = build_adjacency_from_graphs(graphs, nodes)
    print(f"Graphs: {len(graphs)}, Nodes: {len(nodes)}")
    print(f"Edge tensor: {X_edge.shape}, Node tensor: {X_node.shape}, Adj: {adj.shape}")
