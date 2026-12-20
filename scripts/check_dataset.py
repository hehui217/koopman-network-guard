"""Raw-data quality audit for the three CIC-IDS-2017 CSVs used by the V1 split.

Read-only: streams the original CSVs in chunks and writes a JSON/Markdown-ready
report. Verifies timestamp ordering and conversion assumptions, label
vocabulary, missing/negative fields and source-IP hash-bucket collisions at
the small-subset sampling rate actually used (max_rows=20000 per file).
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

FILES = [
    ('Monday-WorkingHours', '2017-07-03', True),
    ('Friday-WorkingHours-Afternoon-DDos', '2017-07-07', False),
    ('Friday-WorkingHours-Afternoon-PortScan', '2017-07-07', False),
]
NODES = 96
MAX_ROWS = 20000
USECOLS = ['Timestamp', 'Label', 'Source IP', 'Destination IP', 'Destination Port',
           'Protocol', 'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
           'Total Length of Fwd Packets', 'Total Length of Bwd Packets']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def bucket(ip, nodes=NODES):
    return int.from_bytes(hashlib.blake2b(str(ip).encode(), digest_size=8).digest(), 'big') % nodes


def find(root, stem):
    hits = [p for p in Path(root).glob('*.csv') if p.name.lower().startswith(stem.lower())]
    if len(hits) != 1:
        raise FileNotFoundError(f'{stem}: expected 1 file, found {len(hits)}')
    return hits[0]


def audit_file(path):
    frames = []
    bad_timestamp = 0
    for chunk in pd.read_csv(path, chunksize=200_000,
                             usecols=lambda c: c.strip() in USECOLS, low_memory=False):
        chunk = chunk.dropna(how='all')
        if chunk.empty:
            continue
        frames.append(chunk)
    df = pd.concat(frames, ignore_index=True)
    # Column names in CIC CSVs carry a leading space.
    df.columns = [c.strip() for c in df.columns]
    n = len(df)
    raw_ts = df['Timestamp'].str.strip()
    ts = pd.to_datetime(raw_ts, format='%d/%m/%Y %H:%M:%S', errors='coerce')
    mn = pd.to_datetime(raw_ts, format='%d/%m/%Y %H:%M', errors='coerce')
    ts = ts.fillna(mn)
    bad_timestamp = int(ts.isna().sum())
    if bad_timestamp:
        raise ValueError(f'{path.name}: {bad_timestamp} unparsed timestamps; columns={list(df.columns)}')
    valid = ts.dropna()
    out = dict(
        file=path.name, sha256=sha256(path), bytes=path.stat().st_size,
        rows=n, columns_total=len(pd.read_csv(path, nrows=0).columns),
        timestamp_min=str(valid.min()), timestamp_max=str(valid.max()),
        timestamp_unparsed=bad_timestamp,
        seconds_precision=int((valid.dt.second != 0).sum()),
        distinct_minute_values=int(valid.dt.floor('min').nunique()),
        timestamp_first=str(ts.iloc[0]), timestamp_last=str(ts.iloc[-1]),
        n_decrease=int((ts.diff().dt.total_seconds() < 0).sum()),
        n_non_monotonic=int((ts.diff().dt.total_seconds() < 0).sum()),
        n_duplicate_rows=int(df.duplicated().sum()),
    )
    labels = df['Label'].astype(str).str.strip().str.upper()
    out['labels'] = labels.value_counts().to_dict()
    out['labels_lower_raw'] = sorted(set(df['Label'].astype(str).str[0].tolist()))
    # Missing and negative values in the fields actually consumed by data/split.py.
    fields = ['Protocol', 'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
              'Total Length of Fwd Packets', 'Total Length of Bwd Packets', 'Destination Port']
    out['missing'] = {c: int(df[c].isna().sum()) for c in fields}
    out['negative'] = {c: int((pd.to_numeric(df[c], errors='coerce') < 0).sum()) for c in fields}
    out['infinite'] = {c: int(np.isinf(pd.to_numeric(df[c], errors='coerce')).sum()) for c in fields}
    # Clock anomaly documented in data/PROTOCOL.md: hours 01-05 read as 13-17.
    hours = valid.dt.hour.value_counts().sort_index()
    out['hours_raw'] = {int(k): int(v) for k, v in hours.items()}
    # Source IP collision structure at the full-file level and at the sampled level.
    src = df['Source IP'].astype(str).str.strip()
    dst = df['Destination IP'].astype(str).str.strip()
    out['n_unique_src'] = int(src.nunique())
    out['n_unique_dst'] = int(dst.nunique())
    non_benign = labels.ne('BENIGN')
    out['attack_src_unique'] = sorted(src[non_benign].unique().tolist())
    out['attack_flow_counts'] = labels[non_benign].value_counts().to_dict()
    # Equal-position sampling exactly as data.fetch.load_local_csv does it.
    idx = np.unique(np.linspace(0, n - 1, min(MAX_ROWS, n)).astype(int))
    s = df.iloc[idx].reset_index(drop=True)
    sts = ts.iloc[idx].reset_index(drop=True)
    slab = labels.iloc[idx].reset_index(drop=True)
    ssrc = src.iloc[idx].reset_index(drop=True)
    out['sample'] = dict(rows=len(idx), attack_flows=int(slab.ne('BENIGN').sum()),
                         labels=slab.value_counts().to_dict(),
                         first=str(sts.iloc[0]), last=str(sts.iloc[-1]),
                         seconds_precision=int((sts.dt.second != 0).sum()))
    # Is the raw row order already chronological? If yes, equal-position sampling
    # is equivalent to equal-count sampling in time order; if not, report how far
    # the sampled rows deviate from the sorted order.
    order_ok = bool((ts.diff().dt.total_seconds().fillna(0) >= 0).all())
    out['raw_row_order_is_chronological'] = order_ok
    if not order_ok:
        out['sample_time_inversions'] = int((sts.diff().dt.total_seconds() < 0).sum())
    # Bucket collisions among active source IPs in each sampled row's minute window.
    minute = sts.dt.floor('min')
    collisions = []
    for m, grp in ssrc.groupby(minute):
        uniq = set(grp)
        buckets = {bucket(ip) for ip in uniq}
        collisions.append((len(uniq), len(buckets)))
    c = np.array(collisions)
    out['sampled_active_sources_mean'] = float(c[:, 0].mean())
    out['sampled_active_buckets_mean'] = float(c[:, 1].mean())
    out['sampled_collision_window_share'] = float((c[:, 0] > c[:, 1]).mean())
    out['sampled_collision_extra_ips_mean'] = float((c[:, 0] - c[:, 1]).mean())
    out['sampled_collision_extra_ips_max'] = int((c[:, 0] - c[:, 1]).max())
    return out


def main(root):
    report = dict(root=str(root), nodes=NODES, max_rows=MAX_ROWS, files=[])
    for stem, day, monday in FILES:
        path = find(root, stem)
        r = audit_file(path)
        r['expected_day'] = day
        r['force_12h_shift'] = monday
        report['files'].append(r)
        print(r['file'], r['rows'], 'rows;', r['labels'], '; monotonic:', r['raw_row_order_is_chronological'])
    return report


if __name__ == '__main__':
    root = sys.argv[1] if len(sys.argv) > 1 else r'E:\datasets\CIC-IDS-2017\TrafficLabelling'
    rep = main(root)
    Path('results/dataset_audit.json').write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding='utf-8')
    print('written results/dataset_audit.json')
