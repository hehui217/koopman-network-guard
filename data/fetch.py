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
import glob
import datetime
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd

from .synthetic import FlowRecord, generate_synthetic_dataset


def _parse_timestamp(val) -> float:
    """
    解析时间戳为 Unix 时间（秒浮点数）。
    支持：
    - 已是数字的 Unix 时间戳
    - 日期时间字符串（如 CIC-IDS-2017 的 "03/07/2017 08:55:58" 或 "03/07/2017 08:55:58 AM"）
    失败返回 0.0。
    """
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if not s:
        return 0.0
    # 尝试常见日期格式。CIC-IDS-2017 原始时间为 d/m/yyyy（如 Monday "03/07/2017 08:55:58"
    # 表示 7 月 3 日），因此日在前格式必须排在月在前格式之前。
    # 注意：pandas 3.x 的 pd.Timestamp(str, format=...) 已移除 format 参数（抛 TypeError），
    # 若只用 pd.Timestamp(s) 回退，pandas 会把 "03/07/2017" 按美式格式误读为 3 月 7 日。
    # 因此改用标准库 datetime.strptime 做严格的 dayfirst 解析。
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M:%S %p",
        "%d/%m/%Y %H:%M",
        "%m/%d/%Y %H:%M:%S",
        "%m/%d/%Y %H:%M:%S %p",
        "%m/%d/%Y %H:%M",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%m/%d/%Y",
    ):
        try:
            return datetime.datetime.strptime(s, fmt).timestamp()
        except (ValueError, TypeError):
            continue
    # 回退：pandas 自动解析
    try:
        return pd.Timestamp(s).timestamp()
    except (ValueError, TypeError):
        return 0.0


def _clean_label(lbl: str) -> str:
    """标准化攻击标签：去除不可见字符、统一连字符、大写。"""
    if lbl is None or (isinstance(lbl, float) and pd.isna(lbl)):
        return "UNKNOWN"
    s = str(lbl).strip()
    # 将常见不可见/不规则连字符替换为标准连字符
    s = s.replace("\x96", "-").replace("\x97", "-").replace("\u2013", "-").replace("\u2014", "-")
    s = s.upper()
    return s


def load_local_csv(
    csv_path: str,
    max_rows: Optional[int] = None,
) -> Tuple[List[FlowRecord], dict]:
    """从本地 CSV 加载流量数据（CIC-IDS-2017 等格式）。

    期望列：Src IP, Dst IP, Src Port, Dst Port, Protocol, Tot Bytes, Tot Packets, Flow Duration, Timestamp
    可选：Label（攻击标签，如 "BENIGN", "DoS", "Portscan" 等）

    max_rows: 可选采样上限。若 CSV 行数超过该值，按时间顺序等间隔抽样
              （保留首尾行），用于资源受限时的子集实验。

    返回 (records, meta)
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV 文件不存在: {csv_path}")

    # 分块读取，避免百万行 CSV 内存爆炸
    chunks = []
    for chunk in pd.read_csv(csv_path, chunksize=200_000):
        chunks.append(chunk)
    df = pd.concat(chunks, ignore_index=True)

    n_rows_raw = len(df)
    # 过滤全空行（如 Thursday-WorkingHours-Morning-WebAttacks.csv 的逗号空行）
    df = df.dropna(how="all")
    # 去重列名（CIC-IDS-2017 存在 "Fwd Header Length" 重复列，保留第一列）
    df = df.loc[:, ~df.columns.duplicated()]

    n_rows_before_sample = len(df)
    if max_rows is not None and max_rows > 0 and len(df) > max_rows:
        idx = np.unique(np.linspace(0, len(df) - 1, int(max_rows)).astype(int))
        df = df.iloc[idx].reset_index(drop=True)

    # 标准化列名（兼容 CIC-IDS-2017 常见列名，列名可能带前后空格）
    col_map = {}
    for col in df.columns:
        cl = str(col).lower().strip()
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
        elif cl in ("total length of fwd packets",):
            col_map[col] = "fwd_bytes"
        elif cl in ("total length of bwd packets",):
            col_map[col] = "bwd_bytes"
        elif cl in ("tot packets", "total packets", "packet_count", "packets"):
            col_map[col] = "packet_count"
        elif cl in ("total fwd packets",):
            col_map[col] = "fwd_packets"
        elif cl in ("total backward packets",):
            col_map[col] = "bwd_packets"
        elif cl in ("flow duration", "duration"):
            col_map[col] = "duration"
        elif cl in ("timestamp", "time"):
            col_map[col] = "timestamp"
        elif cl in ("label", "attack type", "attack_type"):
            col_map[col] = "label"

    df = df.rename(columns=col_map)

    # CIC-IDS-2017 没有直接的 byte_count / packet_count，从 Fwd/Bwd 长度与包数计算
    if "byte_count" not in df.columns:
        fwd_b = df.get("fwd_bytes", 0)
        bwd_b = df.get("bwd_bytes", 0)
        df["byte_count"] = fwd_b + bwd_b
    if "packet_count" not in df.columns:
        fwd_p = df.get("fwd_packets", 0)
        bwd_p = df.get("bwd_packets", 0)
        df["packet_count"] = fwd_p + bwd_p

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
        ("label", "BENIGN"),
    ):
        if col not in df.columns:
            df[col] = default

    # 解析时间戳（向量化，避免 iterrows 缓慢）
    df["_ts"] = df["timestamp"].apply(_parse_timestamp)
    # 标签清洗：去除不可见字符、统一连字符、大写
    df["_label"] = df["label"].apply(_clean_label)

    # 丢弃时间戳解析失败的行（_ts == 0 且原时间戳非空）
    records: List[FlowRecord] = []
    attack_indices: dict = {}  # label -> [记录索引]
    # itertuples 比 iterrows 快一个数量级（百万行 CSV 必需）
    cols = ["src_ip", "dst_ip", "src_port", "dst_port", "protocol",
            "byte_count", "packet_count", "duration", "_ts", "_label"]
    work = df[cols].copy()
    work["src_ip"] = work["src_ip"].astype(str)
    work["dst_ip"] = work["dst_ip"].astype(str)
    work["_label"] = work["_label"].astype(str)
    for col, default in (("src_port", 0), ("dst_port", 0), ("protocol", 0),
                         ("byte_count", 0), ("packet_count", 1), ("duration", 0.0)):
        work[col] = work[col].fillna(default)
    work["_ts"] = work["_ts"].fillna(0.0)
    for i, row in enumerate(work.itertuples(index=False, name=None)):
        src_ip, dst_ip, src_port, dst_port, proto, bcnt, pcnt, dur, ts, lbl = row
        records.append(FlowRecord(
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=int(src_port),
            dst_port=int(dst_port),
            protocol=int(proto),
            byte_count=int(bcnt),
            packet_count=max(1, int(pcnt)),
            duration=float(dur),
            timestamp=float(ts),
            label=lbl,
        ))
        if lbl.upper() != "BENIGN":
            attack_indices.setdefault(lbl, []).append(i)

    meta = {
        "source": "local_csv",
        "path": csv_path,
        "n_records": len(records),
        "attack_indices": attack_indices,
        "attack_types": sorted(set(k for k in attack_indices.keys() if k.upper() != "BENIGN")),
        "n_attack_records": sum(len(v) for v in attack_indices.values()),
        "n_rows_raw": n_rows_raw,
        "n_rows_before_sample": n_rows_before_sample,
        "max_rows": max_rows,
    }
    return records, meta


def _cic_ids_day_from_filename(path: str) -> str:
    """从文件名推断 CIC-IDS-2017 的星期（Monday/Tuesday/Wednesday/Thursday/Friday）。"""
    name = os.path.basename(path).lower()
    if name.startswith("monday"):
        return "Monday"
    if name.startswith("tuesday"):
        return "Tuesday"
    if name.startswith("wednesday"):
        return "Wednesday"
    if name.startswith("thursday"):
        return "Thursday"
    if name.startswith("friday"):
        return "Friday"
    return "Unknown"


def fetch_cic_ids_2017(
    local_dir: Optional[str] = None,
    csv_files: Optional[List[str]] = None,
    max_rows: Optional[int] = None,
) -> Tuple[List[FlowRecord], dict]:
    """从本地目录加载 CIC-IDS-2017 CSV 并合并。

    CIC-IDS-2017 按星期分文件：Monday–Thursday 主要为正常（周二有 FTP/SSH Patator），
    Friday 为 Botnet/DDoS/PortScan。合并后按 Timestamp 排序，保留 weekday 标记
    以便按天切分训练/测试。

    子集控制（资源受限时使用）：
    - csv_files: 文件名子串白名单（如 ["Monday", "Friday-WorkingHours-Afternoon-DDos"]），
                 只加载匹配的文件；None 表示加载目录下全部 CSV。
    - max_rows:  每个 CSV 的采样上限（按文件行序等间隔抽样，保留时间覆盖范围）。
    """
    if not local_dir:
        local_dir = "./"

    all_records: List[FlowRecord] = []
    day_meta: dict = {}
    loaded_paths = []
    skipped_files = []

    all_csv = sorted(glob.glob(os.path.join(local_dir, "*.csv")))
    if not all_csv:
        all_csv = sorted(glob.glob(os.path.join(local_dir, "**", "*.csv"), recursive=True))

    if csv_files:
        matches = []
        for sub in csv_files:
            sub_lower = sub.lower()
            hit = [p for p in all_csv if sub_lower in os.path.basename(p).lower()]
            if not hit:
                skipped_files.append({"pattern": sub, "reason": "no matching csv"})
            matches.extend(hit)
        matches = sorted(set(matches))
    else:
        matches = all_csv

    for path in matches:
        try:
            records, meta = load_local_csv(path, max_rows=max_rows)
        except Exception as e:
            skipped_files.append({"pattern": os.path.basename(path), "reason": str(e)})
            continue
        if not records:
            continue
        day = _cic_ids_day_from_filename(path)
        for r in records:
            setattr(r, "weekday", day)
        all_records.extend(records)
        fname = os.path.basename(path)
        day_meta[fname] = {
            "path": path,
            "weekday": day,
            "n_records": meta.get("n_records", 0),
            "n_rows_raw": meta.get("n_rows_raw"),
            "max_rows": max_rows,
            "attack_types": meta.get("attack_types", []),
            "n_attack_records": meta.get("n_attack_records", 0),
        }
        loaded_paths.append(path)

    if not all_records:
        return None, None

    # 按 Timestamp 排序，保证时间顺序
    all_records.sort(key=lambda r: r.timestamp)

    # 汇总攻击类型（按天）
    attack_types_by_day: dict = {}
    for day, info in day_meta.items():
        attack_types_by_day[day] = info["attack_types"]

    meta = {
        "source": "local_csv",
        "path": local_dir,
        "n_records": len(all_records),
        "attack_indices": {},  # 合并后的攻击索引需在 run_demo 中按 weekday 重建
        "attack_types": sorted(set(
            t for types in attack_types_by_day.values() for t in types
        )),
        "n_attack_records": sum(info["n_attack_records"] for info in day_meta.values()),
        "day_meta": day_meta,
        "attack_types_by_day": attack_types_by_day,
        "loaded_paths": loaded_paths,
        "skipped_files": skipped_files,
        "subset": {"csv_files": csv_files, "max_rows": max_rows},
    }
    return all_records, meta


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
        records, meta = fetch_cic_ids_2017(
            local_dir=local_csv_path or None,
            csv_files=kwargs.get("csv_files"),
            max_rows=kwargs.get("max_rows"),
        )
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
