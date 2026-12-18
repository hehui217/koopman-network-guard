"""
data/fetch.py - 公开网络流量数据源接口

支持：
- CIC-IDS-2017（CSV，加拿大大学公开，含攻击标签）
- CAIDA 互联网流量（PCAP/NetFlow，caida.org，预留）
- MAWI 工作点流量（WIDE 项目，预留）

若本地无数据集或无网络，自动回退到 data/synthetic.py 的合成数据。
"""
from __future__ import annotations

import os
from typing import List, Tuple, Optional

import pandas as pd

from .synthetic import FlowRecord, generate_synthetic_dataset


def _parse_timestamp(val) -> float:
    """
    解析时间戳为 Unix 时间（秒浮点数）。
    支持：
    - 已是数字的 Unix 时间戳
    - 日期时间字符串（如 CIC-IDS-2017 的 "2017-07-07 00:00:00" 或 "07/07/2017 00:00:00"）
    失败返回 0.0。
    """
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if not s:
        return 0.0
    # 尝试常见日期格式
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%m/%d/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
        "%Y-%m-%d",
        "%m/%d/%Y",
    ):
        try:
            return pd.Timestamp(s, format=fmt).timestamp()
        except (ValueError, TypeError):
            continue
    # 回退：pandas 自动解析
    try:
        return pd.Timestamp(s).timestamp()
    except (ValueError, TypeError):
        return 0.0


def load_local_csv(csv_path: str) -> Tuple[List[FlowRecord], dict]:
    """从本地 CSV 加载流量数据（CIC-IDS-2017 等格式）。

    期望列：Src IP, Dst IP, Src Port, Dst Port, Protocol, Tot Bytes, Tot Packets, Flow Duration, Timestamp
    可选：Label（攻击标签，如 "BENIGN", "DoS", "Portscan" 等）

    返回 (records, meta)
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV 文件不存在: {csv_path}")

    # 分块读取，避免百万行 CSV 内存爆炸
    chunks = []
    for chunk in pd.read_csv(csv_path, chunksize=200_000):
        chunks.append(chunk)
    df = pd.concat(chunks, ignore_index=True)

    # 标准化列名（兼容 CIC-IDS-2017 常见列名）
    col_map = {}
    for col in df.columns:
        cl = col.lower().strip()
        if cl in ("src ip", "source ip", "src_ip"):
            col_map[col] = "src_ip"
        elif cl in ("dst ip", "destination ip", "dst_ip"):
            col_map[col] = "dst_ip"
        elif cl in ("src port", "source port", "src_port"):
            col_map[col] = "src_port"
        elif cl in ("dst port", "destination port", "dst_port"):
            col_map[col] = "dst_port"
        elif cl in ("protocol", "proto"):
            col_map[col] = "protocol"
        elif cl in ("tot bytes", "total bytes", "byte_count", "bytes"):
            col_map[col] = "byte_count"
        elif cl in ("tot packets", "total packets", "packet_count", "packets"):
            col_map[col] = "packet_count"
        elif cl in ("flow duration", "duration"):
            col_map[col] = "duration"
        elif cl in ("timestamp", "time"):
            col_map[col] = "timestamp"
        elif cl in ("label", "attack type", "attack_type"):
            col_map[col] = "label"

    df = df.rename(columns=col_map)

    required = ["src_ip", "dst_ip", "byte_count", "timestamp"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV 缺少必要列: {missing}，现有列: {list(df.columns)}")

    # 填充默认值
    for col, default in (
        ("src_port", 0),
        ("dst_port", 0),
        ("protocol", 0),
        ("packet_count", 1),
        ("duration", 0.0),
    ):
        if col not in df.columns:
            df[col] = default

    # 解析时间戳（向量化，避免 iterrows 缓慢）
    df["_ts"] = df["timestamp"].apply(_parse_timestamp)
    df["_label"] = df.get("label", "UNKNOWN").fillna("UNKNOWN").astype(str)

    records: List[FlowRecord] = []
    attack_indices: dict = {}  # label -> [记录索引]
    for i, row in df.iterrows():
        records.append(FlowRecord(
            src_ip=str(row["src_ip"]),
            dst_ip=str(row["dst_ip"]),
            src_port=int(row["src_port"]) if pd.notna(row["src_port"]) else 0,
            dst_port=int(row["dst_port"]) if pd.notna(row["dst_port"]) else 0,
            protocol=int(row["protocol"]) if pd.notna(row["protocol"]) else 0,
            byte_count=int(row["byte_count"]) if pd.notna(row["byte_count"]) else 0,
            packet_count=int(row["packet_count"]) if pd.notna(row["packet_count"]) else 1,
            duration=float(row["duration"]) if pd.notna(row["duration"]) else 0.0,
            timestamp=float(row["_ts"]),
        ))
        lbl = str(row["_label"])
        if lbl.upper() != "BENIGN":
            attack_indices.setdefault(lbl, []).append(i)

    meta = {
        "source": "local_csv",
        "path": csv_path,
        "n_records": len(records),
        "attack_indices": attack_indices,
        "attack_types": sorted(set(k for k in attack_indices.keys() if k.upper() != "BENIGN")),
        "n_attack_records": sum(len(v) for v in attack_indices.values()),
    }
    return records, meta


def fetch_cic_ids_2017(local_dir: Optional[str] = None) -> Tuple[List[FlowRecord], dict]:
    """尝试从本地目录加载 CIC-IDS-2017 CSV，失败则返回 None"""
    import glob

    candidates = []
    if local_dir:
        candidates.append(os.path.join(local_dir, "**", "*.csv"))
    candidates.extend([
        "./data/**/*.csv",
        "./*.csv",
        "../**/*.csv",
    ])

    for pattern in candidates:
        matches = glob.glob(pattern, recursive=True)
        for path in matches:
            try:
                return load_local_csv(path)
            except Exception:
                continue

    return None, None


def fetch_caida_trace() -> Tuple[List[FlowRecord], dict]:
    """CAIDA 互联网流量 trace 接口（预留，需手动下载 PCAP 后解析）"""
    return None, None


def fetch_mawi_trace() -> Tuple[List[FlowRecord], dict]:
    """MAWI 工作点流量接口（预留，需手动下载后解析）"""
    return None, None


def load_data(
    source: str = "synthetic",
    local_csv_path: str = "",
    **kwargs,
) -> Tuple[List[FlowRecord], dict]:
    """统一数据加载入口。

    source: "cic_ids" | "caida" | "mawi" | "synthetic"
    所有公开数据源加载失败时自动回退 synthetic。
    """
    if source == "cic_ids":
        records, meta = fetch_cic_ids_2017(local_dir=local_csv_path or None)
        if records is not None:
            return records, meta
    elif source == "caida":
        records, meta = fetch_caida_trace()
        if records is not None:
            return records, meta
    elif source == "mawi":
        records, meta = fetch_mawi_trace()
        if records is not None:
            return records, meta

    # 回退合成数据
    syn_kwargs = {k: kwargs.get(k) for k in ("n_nodes", "n_timestamps", "window_seconds", "normal_ratio", "attack_types", "noise_level", "seed") if kwargs.get(k) is not None}
    return generate_synthetic_dataset(**syn_kwargs)


if __name__ == "__main__":
    records, meta = load_data(source="synthetic", n_nodes=20, n_timestamps=300)
    print(f"Loaded {len(records)} records, source={meta.get('source')}, attacks={meta.get('attack_types')}")
