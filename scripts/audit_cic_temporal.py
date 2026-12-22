"""Read-only audit of the eight raw CIC-IDS-2017 TrafficLabelling CSVs.

Why this exists: the exploratory route-A pipeline (data/fetch.py) sampled rows
by raw file position (np.linspace over row index). For the temporal-split study
we need the un-subsampled, chronologically sorted data with explicit counts of
every anomaly in the raw files. This script only reads; it writes a JSON+CSV
audit to results/temporal_split/.

Clock convention (identical to data/split.py:_wall_seconds): the published CSV
carries naive local clock strings; hours 01:00-05:59 on each capture day are a
known capture-clock quirk and are read as 13:00-17:59 before ordering. Raw hours
8-12 stay unchanged. Both the raw and the mapped hour histograms are recorded.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(r'E:\datasets\CIC-IDS-2017\TrafficLabelling')
OUT = ROOT / 'results/temporal_split'
USECOLS = {
    'Flow ID': 'flow_id', 'Source IP': 'src_ip', 'Destination IP': 'dst_ip',
    'Source Port': 'src_port', 'Destination Port': 'dst_port', 'Protocol': 'protocol',
    'Timestamp': 'timestamp', 'Flow Duration': 'duration',
    'Total Fwd Packets': 'fwd_packets', 'Total Backward Packets': 'bwd_packets',
    'Total Length of Fwd Packets': 'fwd_bytes', 'Total Length of Bwd Packets': 'bwd_bytes',
    'Label': 'label',
}


def clean_label(value: str) -> str:
    s = str(value).strip().replace('\x96', '-').replace('\x97', '-')
    s = s.replace('\u2013', '-').replace('\u2014', '-')
    return ' '.join(s.upper().split())


def parse_wall(raw: pd.Series) -> pd.Series:
    s = raw.astype('string').str.strip()
    t = pd.to_datetime(s, format='%d/%m/%Y %H:%M:%S', errors='coerce')
    t2 = pd.to_datetime(s, format='%d/%m/%Y %H:%M', errors='coerce')
    return t.fillna(t2)


def mapped_clock(t: pd.Series) -> pd.Series:
    mapped_hour = t.dt.hour.mask(t.dt.hour.between(1, 5), t.dt.hour + 12)
    return (t.dt.normalize() + pd.to_timedelta(mapped_hour, unit='h')
            + pd.to_timedelta(t.dt.minute, unit='m')
            + pd.to_timedelta(t.dt.second, unit='s'))


def audit_file(path: Path) -> dict:
    df = pd.read_csv(path, encoding='latin-1', low_memory=False,
                     usecols=lambda c: str(c).strip() in USECOLS)
    df = df.rename(columns={c: USECOLS[str(c).strip()] for c in df.columns})
    df = df.loc[:, ~df.columns.duplicated()]
    n_raw = len(df)
    empty_rows = int(df.isna().all(axis=1).sum())
    df = df.loc[~df.isna().all(axis=1)]
    t_raw = parse_wall(df['timestamp'])
    bad = int(t_raw.isna().sum())
    label = df['label'].astype('string').map(clean_label)
    ok = t_raw.notna() & label.notna()
    df, t_raw, label = df.loc[ok].copy(), t_raw.loc[ok].copy(), label.loc[ok].copy()
    wall = mapped_clock(t_raw)
    # Explicit cast: pandas 3 keeps datetime64[us], so raw .astype('int64') is not seconds.
    wall_sec = wall.astype('datetime64[s]').astype('int64').to_numpy()
    hours_raw = sorted(t_raw.dt.hour.value_counts().sort_index().to_dict().items())
    hours_map = sorted(wall.dt.hour.value_counts().sort_index().to_dict().items())
    neg_steps_before = int((np.diff(wall_sec) < 0).sum())
    order = np.argsort(wall_sec, kind='stable')
    ssec = wall_sec[order]
    slabel = label.to_numpy()[order]
    attack = slabel != 'BENIGN'
    dur = pd.to_numeric(df['duration'], errors='coerce').to_numpy()
    fwd = pd.to_numeric(df['fwd_packets'], errors='coerce').to_numpy()
    bwd = pd.to_numeric(df['bwd_packets'], errors='coerce').to_numpy()
    fb = pd.to_numeric(df['fwd_bytes'], errors='coerce').to_numpy()
    bb = pd.to_numeric(df['bwd_bytes'], errors='coerce').to_numpy()
    ports = pd.to_numeric(df['dst_port'], errors='coerce').to_numpy()
    proto = pd.to_numeric(df['protocol'], errors='coerce').to_numpy()
    ip_blank = int((df['src_ip'].astype(str).str.strip() == '').sum()
                   + (df['dst_ip'].astype(str).str.strip() == '').sum())
    numeric_issues = {
        'duration': [int(np.isnan(dur).sum()), float(np.nanmin(dur)), float(np.nanmax(dur))],
        'fwd_packets': [int(np.isnan(fwd).sum()), float(np.nanmin(fwd)), float(np.nanmax(fwd))],
        'bwd_packets': [int(np.isnan(bwd).sum()), float(np.nanmin(bwd)), float(np.nanmax(bwd))],
        'fwd_bytes': [int(np.isnan(fb).sum()), float(np.nanmin(fb)), float(np.nanmax(fb))],
        'bwd_bytes': [int(np.isnan(bb).sum()), float(np.nanmin(bb)), float(np.nanmax(bb))],
        'dst_port': [int(np.isnan(ports).sum()), float(np.nanmin(ports)), float(np.nanmax(ports))],
        'protocol': [int(np.isnan(proto).sum()), float(np.nanmin(proto)), float(np.nanmax(proto))],
    }
    # duplicates (after dropping all-empty rows; on the parsed/renamed frame)
    fid_dup = int(df['flow_id'].astype(str).duplicated().sum())
    exact_dup = int(df.duplicated().sum())
    # minute grid over the mapped working clock
    minutes = ssec // 60
    grid = np.arange(minutes.min(), minutes.max() + 1)
    counts = np.bincount(minutes - minutes.min())
    benign_minutes = np.bincount(minutes[~attack] - minutes.min(), minlength=len(grid))
    attack_minutes = np.bincount(minutes[attack] - minutes.min(), minlength=len(grid))
    pure_attack = (benign_minutes == 0) & (attack_minutes > 0)
    subtype = sorted(set(slabel[attack]))
    def clock(x):
        return pd.Timestamp(int(x) * 60, unit='s').strftime('%Y-%m-%d %H:%M')
    return dict(
        file=path.name, bytes=path.stat().st_size,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        rows_raw=n_raw, all_empty_rows=empty_rows, rows_valid=len(df), bad_timestamps=bad,
        labels=dict(sorted(Counter(slabel.tolist()).items())),
        attack_subtypes=subtype,
        wall_min=clock(minutes.min()), wall_max=clock(minutes.max()),
        raw_hour_hist=dict(hours_raw), mapped_hour_hist=dict(hours_map),
        negative_steps_before_sort=neg_steps_before,
        monotonic_after_stable_sort=bool(np.all(np.diff(ssec) >= 0)),
        equal_timestamp_adjacent_pairs_after_sort=int((np.diff(ssec) == 0).sum()),
        flow_id_duplicates=fid_dup, exact_duplicate_rows_after_drop=exact_dup,
        blank_ip_fields=ip_blank,
        numeric_min_max=numeric_issues,
        grid_minutes=int(len(grid)), empty_minutes=int((counts == 0).sum()),
        minutes_with_benign=int((benign_minutes > 0).sum()),
        pure_attack_minutes_no_benign=int(pure_attack.sum()),
        attack_flows_in_pure_attack_minutes=int(attack_minutes[pure_attack].sum()),
        attack_flow_minutes=int((attack_minutes > 0).sum()),
        min_benign_flows_per_benign_minute=int(benign_minutes[benign_minutes > 0].min()),
        median_benign_flows_per_benign_minute=float(np.median(benign_minutes[benign_minutes > 0])),
        max_benign_flows_per_benign_minute=int(benign_minutes.max()),
        min_flows_per_nonempty_minute=int(counts[counts > 0].min()),
        median_flows_per_nonempty_minute=float(np.median(counts[counts > 0])),
        max_flows_per_nonempty_minute=int(counts.max()),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(RAW.glob('*.csv')):
        r = audit_file(path)
        rows.append(r)
        print(f"{r['file']}: rows={r['rows_valid']} (raw {r['rows_raw']}, empty {r['all_empty_rows']}) "
              f"wall {r['wall_min']}..{r['wall_max']} negsteps_before={r['negative_steps_before_sort']} "
              f"grid={r['grid_minutes']} empty={r['empty_minutes']} benign_min={r['minutes_with_benign']} "
              f"pure_attack_min={r['pure_attack_minutes_no_benign']} fid_dup={r['flow_id_duplicates']} "
              f"exact_dup={r['exact_duplicate_rows_after_drop']}", flush=True)
    (OUT / 'data_audit.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf8')
    flat = []
    for r in rows:
        flat.append({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)
                     for k, v in r.items()})
    pd.DataFrame(flat).to_csv(OUT / 'data_audit.csv', index=False, encoding='utf-8')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()

