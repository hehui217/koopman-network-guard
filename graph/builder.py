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
    将图序列转换为特征张量。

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

    # 全局 Z-Score 标准化
    mean = X.mean(axis=(0, 1), keepdims=True)
    std = X.std(axis=(0, 1), keepdims=True) + 1e-8
    X = (X - mean) / std

    return X


if __name__ == "__main__":
    from data.synthetic import generate_synthetic_dataset
    records, meta = generate_synthetic_dataset(n_nodes=15, n_timestamps=200)
    graphs, nodes, ts = aggregate_to_temporal_graphs(records)
    X = graphs_to_feature_tensor(graphs, nodes)
    print(f"Graphs: {len(graphs)}, Nodes: {len(nodes)}, Edges: {X.shape[1]}, Features: {X.shape[2]}")
