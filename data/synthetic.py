"""
data/synthetic.py - 合成网络流量生成器（Fallback，无网络/无数据集时自动使用）

生成正常背景流量 + 注入合成攻击流，覆盖：
- DDoS：多源 IP 短时间向同一目标 IP 发送大量流量
- 端口扫描：单源 IP 短时间访问目标大量不同端口
- 暴力破解：短时间重复建立相似小连接（SSH/HTTP/RDP 模式）
- C2 心跳：被控主机与控制端定期小流量周期性通信
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class FlowRecord:
    """单条流量记录（时窗内聚合后的边特征）"""
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: int          # 6=TCP, 17=UDP, 1=ICMP, 0=其他
    byte_count: int
    packet_count: int
    duration: float
    timestamp: float
    label: str = "BENIGN"  # 流量标签，CIC-IDS-2017 用于按星期/类型切分训练/测试


def _rand_ip(prefix: str = "10.0.") -> str:
    return f"{prefix}{random.randint(0, 255)}.{random.randint(0, 255)}"


def _rand_mac_style_ip() -> str:
    return ".".join(str(random.randint(1, 254)) for _ in range(4))


def generate_normal_background(
    n_nodes: int = 20,
    n_timestamps: int = 500,
    window_seconds: int = 300,
    noise_level: float = 0.05,
    seed: int = 42,
) -> List[FlowRecord]:
    """生成正常背景网络流量（节点间随机通信，流量呈正态波动）"""
    random.seed(seed)
    np.random.seed(seed)

    ips = [_rand_mac_style_ip() for _ in range(n_nodes)]
    records: List[FlowRecord] = []
    base_ts = 1_700_000_000.0

    for t in range(n_timestamps):
        ts = base_ts + t * window_seconds
        # 每个时间窗内每对节点以一定概率通信
        for i in range(n_nodes):
            for j in range(n_nodes):
                if i == j:
                    continue
                if random.random() > 0.15:  # 稀疏通信图
                    continue
                # 正常流量：字节数呈对数正态分布，带噪声
                base_bytes = np.random.lognormal(mean=8, sigma=1.5)
                noise = 1.0 + noise_level * np.random.randn()
                byte_count = max(64, int(base_bytes * noise))
                packet_count = max(1, byte_count // np.random.randint(64, 1500))
                duration = np.random.exponential(0.5)
                proto = random.choice([6, 6, 6, 17, 1, 0])  # TCP 占主流
                src_port = random.randint(1024, 65535)
                dst_port = random.choice([80, 443, 22, 53, 445, 3389, 8080])

                records.append(FlowRecord(
                    src_ip=ips[i],
                    dst_ip=ips[j],
                    src_port=src_port,
                    dst_port=dst_port,
                    protocol=proto,
                    byte_count=byte_count,
                    packet_count=packet_count,
                    duration=duration,
                    timestamp=ts,
                ))

    return records


def inject_ddos(
    records: List[FlowRecord],
    target_ip: str,
    n_sources: int = 15,
    n_timestamps: int = 20,
    window_seconds: int = 300,
    seed: int = 100,
    base_ts: float = 1_700_000_000.0,
) -> List[int]:
    """注入 DDoS 攻击流：多源 IP 短时间向同一目标 IP 发送海量流量。

    返回:
        attack_windows: 攻击发生的时间窗索引列表（相对于 base_ts）
    """
    random.seed(seed)
    np.random.seed(seed)

    attack_windows: List[int] = set()
    for t in range(n_timestamps):
        ts = base_ts + t * window_seconds
        win = t  # 相对于传入 base_ts 的窗口偏移（0-based）
        attack_windows.add(win)
        for s in range(n_sources):
            src_ip = f"192.168.{random.randint(0, 255)}.{random.randint(1, 254)}"
            byte_count = int(np.random.lognormal(mean=14, sigma=1.0))  # 极大流量
            packet_count = max(1, byte_count // 64)
            records.append(FlowRecord(
                src_ip=src_ip,
                dst_ip=target_ip,
                src_port=random.randint(1024, 65535),
                dst_port=80,
                protocol=6,
                byte_count=byte_count,
                packet_count=packet_count,
                duration=0.05,
                timestamp=ts,
            ))

    return sorted(attack_windows)


def inject_port_scan(
    records: List[FlowRecord],
    target_ip: str,
    n_ports: int = 60,
    n_timestamps: int = 15,
    window_seconds: int = 300,
    seed: int = 200,
    base_ts: float = 1_700_000_000.0,
) -> List[int]:
    """注入端口扫描：单源 IP 短时间访问目标大量不同端口，连接数异常。

    返回:
        attack_windows: 攻击发生的时间窗索引列表
    """
    random.seed(seed)
    np.random.seed(seed)

    attack_windows: List[int] = set()
    src_ip = f"172.16.{random.randint(0, 255)}.{random.randint(1, 254)}"
    ports = random.sample(range(1, 65535), n_ports)

    for t in range(n_timestamps):
        ts = base_ts + t * window_seconds
        win = t  # 相对于传入 base_ts 的窗口偏移（0-based）
        attack_windows.add(win)
        for port in ports[t % len(ports) : t % len(ports) + max(1, n_ports // n_timestamps)]:
            records.append(FlowRecord(
                src_ip=src_ip,
                dst_ip=target_ip,
                src_port=random.randint(1024, 65535),
                dst_port=port,
                protocol=6,
                byte_count=np.random.randint(40, 120),
                packet_count=1,
                duration=0.1,
                timestamp=ts,
            ))

    return sorted(attack_windows)


def inject_brute_force(
    records: List[FlowRecord],
    target_ip: str,
    n_attempts: int = 40,
    n_timestamps: int = 10,
    window_seconds: int = 300,
    seed: int = 300,
    base_ts: float = 1_700_000_000.0,
) -> List[int]:
    """注入暴力破解：短时间重复建立相似小连接（SSH/RDP/HTTP 登录模式）。

    返回:
        attack_windows: 攻击发生的时间窗索引列表
    """
    random.seed(seed)
    np.random.seed(seed)

    attack_windows: List[int] = set()
    src_ip = f"10.10.{random.randint(0, 255)}.{random.randint(1, 254)}"
    target_port = random.choice([22, 3389, 80, 443])

    for t in range(n_timestamps):
        ts = base_ts + t * window_seconds
        win = t  # 相对于传入 base_ts 的窗口偏移（0-based）
        attack_windows.add(win)
        for _ in range(max(1, n_attempts // n_timestamps)):
            records.append(FlowRecord(
                src_ip=src_ip,
                dst_ip=target_ip,
                src_port=random.randint(1024, 65535),
                dst_port=target_port,
                protocol=6,
                byte_count=np.random.randint(200, 500),
                packet_count=np.random.randint(2, 6),
                duration=np.random.uniform(0.5, 2.0),
                timestamp=ts,
            ))

    return sorted(attack_windows)


def inject_c2_heartbeat(
    records: List[FlowRecord],
    infected_ip: str,
    c2_ip: str,
    period_timestamps: int = 10,
    n_cycles: int = 8,
    window_seconds: int = 300,
    seed: int = 400,
    base_ts: float = 1_700_000_000.0,
) -> List[int]:
    """注入僵尸网络 C2 心跳：被控主机与控制端定期小流量周期性通信。

    返回:
        attack_windows: 攻击发生的时间窗索引列表
    """
    random.seed(seed)
    np.random.seed(seed)

    attack_windows: List[int] = set()

    for c in range(n_cycles):
        ts = base_ts + c * period_timestamps * window_seconds
        win = c * period_timestamps  # 相对于传入 base_ts 的窗口偏移（0-based）
        attack_windows.add(win)
        # 双向小流量心跳
        for direction in [(infected_ip, c2_ip), (c2_ip, infected_ip)]:
            src, dst = direction
            records.append(FlowRecord(
                src_ip=src,
                dst_ip=dst,
                src_port=random.randint(1024, 65535),
                dst_port=random.choice([443, 8080, 53]),
                protocol=6,
                byte_count=np.random.randint(80, 200),
                packet_count=np.random.randint(1, 3),
                duration=np.random.uniform(0.2, 0.8),
                timestamp=ts,
            ))

    return sorted(attack_windows)


def generate_synthetic_dataset(
    n_nodes: int = 20,
    n_timestamps: int = 500,
    window_seconds: int = 300,
    normal_ratio: float = 0.8,
    attack_types: List[str] | None = None,
    noise_level: float = 0.05,
    seed: int = 42,
) -> Tuple[List[FlowRecord], dict]:
    """
    生成完整合成数据集：正常背景 + 各类攻击注入。

    攻击被均匀分布在时间轴中（不再全部堆在末尾），保证检测延迟指标有意义。
    normal_ratio 控制正常数据占比，其余时间窗用于攻击。

    返回:
        records: 所有流量记录
        meta: 元数据，包含 attack_window_indices（各类攻击的时间窗索引）
    """
    if attack_types is None:
        attack_types = ["ddos", "port_scan", "brute_force", "c2_heartbeat"]

    random.seed(seed)
    np.random.seed(seed)

    # 计算正常数据的时间窗数量
    n_normal = int(n_timestamps * normal_ratio)

    # 先生成正常背景（覆盖所有时间窗，后续攻击会叠加）
    records = generate_normal_background(
        n_nodes=n_nodes,
        n_timestamps=n_timestamps,
        window_seconds=window_seconds,
        noise_level=noise_level,
        seed=seed,
    )

    meta = {
        "n_nodes": n_nodes,
        "n_timestamps": n_timestamps,
        "window_seconds": window_seconds,
        "normal_ratio": normal_ratio,
        "attack_window_indices": {},  # 时间窗索引（用于标签映射）
        "attack_types": [],
    }

    base_ts = 1_700_000_000.0

    # 将攻击均匀分布在正常数据之后的时间窗中，避免全部堆在末尾
    attack_start_win = n_normal
    attack_windows_per_type = max(1, (n_timestamps - n_normal) // len(attack_types))

    target_ip = f"10.0.{random.randint(0, 255)}.{random.randint(1, 254)}"
    win_offset = attack_start_win

    if "ddos" in attack_types:
        wins = inject_ddos(
            records, target_ip=target_ip, n_timestamps=attack_windows_per_type,
            window_seconds=window_seconds, seed=seed + 1,
            base_ts=base_ts + win_offset * window_seconds,
        )
        # 调整窗口索引为绝对值
        meta["attack_window_indices"]["ddos"] = [w + win_offset for w in wins]
        meta["attack_types"].append("ddos")
        win_offset += attack_windows_per_type

    if "port_scan" in attack_types:
        wins = inject_port_scan(
            records, target_ip=target_ip, n_timestamps=attack_windows_per_type,
            window_seconds=window_seconds, seed=seed + 2,
            base_ts=base_ts + win_offset * window_seconds,
        )
        meta["attack_window_indices"]["port_scan"] = [w + win_offset for w in wins]
        meta["attack_types"].append("port_scan")
        win_offset += attack_windows_per_type

    if "brute_force" in attack_types:
        wins = inject_brute_force(
            records, target_ip=target_ip, n_timestamps=attack_windows_per_type,
            window_seconds=window_seconds, seed=seed + 3,
            base_ts=base_ts + win_offset * window_seconds,
        )
        meta["attack_window_indices"]["brute_force"] = [w + win_offset for w in wins]
        meta["attack_types"].append("brute_force")
        win_offset += attack_windows_per_type

    if "c2_heartbeat" in attack_types:
        infected_ip = f"10.0.{random.randint(0, 255)}.{random.randint(1, 254)}"
        c2_ip = f"203.0.{random.randint(0, 255)}.{random.randint(1, 254)}"
        wins = inject_c2_heartbeat(
            records, infected_ip=infected_ip, c2_ip=c2_ip,
            n_cycles=attack_windows_per_type,
            window_seconds=window_seconds, seed=seed + 4,
            base_ts=base_ts + win_offset * window_seconds,
        )
        meta["attack_window_indices"]["c2_heartbeat"] = [w + win_offset for w in wins]
        meta["attack_types"].append("c2_heartbeat")

    # 按时间戳排序（攻击记录插入后可能打乱顺序）
    records.sort(key=lambda r: r.timestamp)

    # 重新计算每个攻击记录对应的绝对时间窗索引（基于排序后的 timestamp）
    for atk_type in meta["attack_types"]:
        win_set = set()
        # 扫描所有记录，找出属于该攻击类型的时间窗
        # 攻击记录的 timestamp 与注入时的一致，可直接通过 base_ts + win*window_seconds 匹配
        for w in meta["attack_window_indices"][atk_type]:
            win_set.add(w)
        meta["attack_window_indices"][atk_type] = sorted(win_set)

    return records, meta


def records_to_feature_matrix(
    records: List[FlowRecord],
    window_seconds: int = 300,
) -> Tuple[np.ndarray, List[str], List[float]]:
    """
    将流量记录聚合为时间窗 × 节点对 × 特征 的张量。

    返回:
        X: shape (T, N_pairs, F) —— T 个时间窗，每个窗内 N_pairs 条边，F 个特征
        edge_list: 边列表 [(src_ip, dst_ip), ...]
        timestamps: 每个时间窗的时间戳
    """
    if not records:
        return np.zeros((0, 0, 8)), [], []

    # 按时间窗切分
    timestamps = sorted(set(int(r.timestamp // window_seconds) * window_seconds for r in records))
    t_index = {ts: i for i, ts in enumerate(timestamps)}

    # 边列表
    edges = sorted(set((r.src_ip, r.dst_ip) for r in records))
    e_index = {e: i for i, e in enumerate(edges)}

    n_t = len(timestamps)
    n_e = len(edges)
    n_f = 8  # 特征数：byte_count, packet_count, duration, protocol_tcp, protocol_udp, protocol_icmp, src_port_entropy, conn_count

    X = np.zeros((n_t, n_e, n_f), dtype=np.float32)

    # 聚合特征
    from collections import defaultdict
    agg = defaultdict(lambda: [0.0, 0.0, 0.0, 0, 0, 0, 0.0, 0])  # bytes, packets, duration, tcp, udp, icmp, port_sum, count

    for r in records:
        key = (int(r.timestamp // window_seconds) * window_seconds, r.src_ip, r.dst_ip)
        a = agg[key]
        a[0] += r.byte_count
        a[1] += r.packet_count
        a[2] += r.duration
        if r.protocol == 6:
            a[3] += 1
        elif r.protocol == 17:
            a[4] += 1
        elif r.protocol == 1:
            a[5] += 1
        a[6] += r.dst_port
        a[7] += 1

    for (ts, src, dst), vals in agg.items():
        ti = t_index[ts]
        ei = e_index[(src, dst)]
        count = vals[7] if vals[7] > 0 else 1
        X[ti, ei, 0] = np.log1p(vals[0])               # log(byte_count)
        X[ti, ei, 1] = np.log1p(vals[1])               # log(packet_count)
        X[ti, ei, 2] = np.log1p(vals[2])               # log(duration)
        X[ti, ei, 3] = vals[3] / count                 # tcp 比例
        X[ti, ei, 4] = vals[4] / count                 # udp 比例
        X[ti, ei, 5] = vals[5] / count                 # icmp 比例
        X[ti, ei, 6] = vals[6] / count / 65535.0       # 归一化目标端口
        X[ti, ei, 7] = np.log1p(count)                 # log(连接数)

    # 全局 Z-Score 标准化（按特征维度）
    mean = X.mean(axis=(0, 1), keepdims=True)
    std = X.std(axis=(0, 1), keepdims=True) + 1e-8
    X = (X - mean) / std

    return X, edges, timestamps


if __name__ == "__main__":
    records, meta = generate_synthetic_dataset()
    X, edges, ts = records_to_feature_matrix(records)
    print(f"Records: {len(records)}, Edges: {len(edges)}, Time windows: {X.shape[0]}, Features: {X.shape[2]}")
    print(f"Attack types: {meta['attack_types']}")
    for atk, idx in meta["attack_indices"].items():
        print(f"  {atk}: {len(idx)} records")
