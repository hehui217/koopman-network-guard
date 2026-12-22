"""Chronology-faithful CIC-IDS-2017 windows for the temporal-split study.

Complements (does NOT replace) the exploratory pipeline in data/split.py.

Differences from the exploratory pipeline (data/fetch.load_local_csv):
  * reads ALL valid flows of the eight raw TrafficLabelling CSVs, no row sampling;
  * parses both raw timestamp formats ("03/07/2017 08:55:58" and "7/7/2017 3:30")
    with latin-1 decoding, strips header whitespace, drops all-empty rows;
  * applies the same capture-clock mapping as data/split.py (hours 01-05 -> 13-17)
    so that the published "working hours" files line up on one clock per day;
  * builds one minute grid per capture day, never merges days;
  * a window is positive iff it contains at least one labelled attack flow.

Unchanged from the exploratory protocol:
  * the 8-dimensional node feature sums (src weight 1, dst weight 0.5);
  * the BLAKE2b 8-byte IP bucket hash modulo `nodes`;
  * negative durations clipped to 0, protocol ratios divided by the node flow
    count, log1p on bytes/packets/duration/flow-count;
  * fit-only standardization and fit-only adjacency.

Per day we keep TWO float64 tensors:
  X_all     built from every flow of the day (used for testing);
  X_benign  built from the BENIGN-labelled flows only (used for fitting and for
            calibration windows).  For windows with zero attack flows the two
            are identical; this is asserted.
Labels are therefore consumed only to (a) remove attack flows from the benign
reference and (b) score the held-out windows after thresholds are frozen.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DEFAULT = r'E:\datasets\CIC-IDS-2017\TrafficLabelling'
NODES = 96
SECONDS = 60
WARMUP = 4

USECOLS = {
    'Flow ID': 'flow_id', 'Source IP': 'src_ip', 'Destination IP': 'dst_ip',
    'Source Port': 'src_port', 'Destination Port': 'dst_port', 'Protocol': 'protocol',
    'Timestamp': 'timestamp', 'Flow Duration': 'duration',
    'Total Fwd Packets': 'fwd_packets', 'Total Backward Packets': 'bwd_packets',
    'Total Length of Fwd Packets': 'fwd_bytes', 'Total Length of Bwd Packets': 'bwd_bytes',
    'Label': 'label',
}

DAY_FILES = {
    'Monday': ['Monday-WorkingHours'],
    'Tuesday': ['Tuesday-WorkingHours'],
    'Wednesday': ['Wednesday-workingHours'],
    'Thursday': ['Thursday-WorkingHours-Morning-WebAttacks',
                 'Thursday-WorkingHours-Afternoon-Infilteration'],
    'Friday': ['Friday-WorkingHours-Morning',
               'Friday-WorkingHours-Afternoon-PortScan',
               'Friday-WorkingHours-Afternoon-DDos'],
}
DAY_ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']


def clean_label(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ''
    s = str(value).strip()
    s = (s.replace('\x96', '-').replace('\x97', '-')
          .replace('\u2013', '-').replace('\u2014', '-'))
    return ' '.join(s.upper().split())


def parse_timestamp(raw: pd.Series) -> pd.Series:
    """Day-first parse of both published formats; pandas 3 safe."""
    s = raw.astype('string').str.strip()
    t = pd.to_datetime(s, format='%d/%m/%Y %H:%M:%S', errors='coerce')
    t2 = pd.to_datetime(s, format='%d/%m/%Y %H:%M', errors='coerce')
    return t.fillna(t2)


def wall_seconds(t: pd.Series) -> np.ndarray:
    """Mapped capture clock (hours 01-05 -> 13-17) as UTC epoch seconds."""
    mapped = t.dt.hour.mask(t.dt.hour.between(1, 5), t.dt.hour + 12)
    wall = (t.dt.normalize() + pd.to_timedelta(mapped, unit='h')
            + pd.to_timedelta(t.dt.minute, unit='m') + pd.to_timedelta(t.dt.second, unit='s'))
    # pandas 3 keeps datetime64[us]; raw .astype('int64') would not be seconds.
    return wall.astype('datetime64[s]').astype('int64').to_numpy()


@lru_cache(maxsize=None)
def _bucket(ip: str, nodes: int = NODES) -> int:
    import hashlib
    return int.from_bytes(hashlib.blake2b(ip.encode(), digest_size=8).digest(), 'big') % nodes


@dataclass
class Day:
    day: str
    grid: np.ndarray                 # epoch seconds at window start (mapped wall clock)
    X_all: np.ndarray                # (T, nodes, 8) float32 processed features, all flows
    X_benign: np.ndarray             # (T, nodes, 8) float32 processed features, benign flows only
    labels: np.ndarray               # (T,) int: 0 benign else attack-type id (global)
    flows: np.ndarray                # (T,) all flows
    attack_flows: np.ndarray         # (T,) attack-labelled flows
    adj_benign: np.ndarray           # (nodes, nodes) benign flow counts over the whole day
    subtype_names: list = field(default_factory=list)
    subtypes: list = field(default_factory=list)   # per-window Counter over attack subtype names
    files: list = field(default_factory=list)

    @property
    def pure_benign(self) -> np.ndarray:
        return self.attack_flows == 0

    def clock(self, i: int) -> str:
        return pd.Timestamp(int(self.grid[i]), unit='s').strftime('%Y-%m-%d %H:%M:%S')


# Global, deterministic attack-subtype ids (sorted by name; stable across runs).
ALL_SUBTYPES = [
    'BOT', 'DDOS', 'DOS GOLDENEYE', 'DOS HULK', 'DOS SLOWHTTPTEST', 'DOS SLOWLORIS',
    'FTP-PATATOR', 'HEARTBLEED', 'INFILTRATION', 'PORTSCAN', 'SSH-PATATOR',
    'WEB ATTACK - BRUTE FORCE', 'WEB ATTACK - SQL INJECTION', 'WEB ATTACK - XSS',
]
LABEL_ID = {name: i + 1 for i, name in enumerate(ALL_SUBTYPES)}
ID_LABEL = {i + 1: name for i, name in enumerate(ALL_SUBTYPES)}


def _finalize(raw: np.ndarray) -> np.ndarray:
    X = raw.copy()
    X[:, :, 3:7] /= np.maximum(X[:, :, 7:], 0.5)
    X[:, :, :3] = np.log1p(X[:, :, :3])
    X[:, :, 7] = np.log1p(X[:, :, 7])
    return X.astype(np.float32)


def load_day(raw_root: str | Path, day: str, nodes: int = NODES,
             seconds: int = SECONDS) -> Day:
    frames, paths = [], []
    for stem in DAY_FILES[day]:
        hits = [p for p in Path(raw_root).glob('*.csv') if p.name.lower().startswith(stem.lower())]
        if len(hits) != 1:
            raise FileNotFoundError(f'Expected exactly one CSV for {stem}, found {len(hits)}')
        paths.append(hits[0])
        df = pd.read_csv(hits[0], encoding='latin-1', low_memory=False,
                         usecols=lambda c: str(c).strip() in USECOLS)
        df = df.rename(columns={c: USECOLS[str(c).strip()] for c in df.columns})
        df = df.loc[:, ~df.columns.duplicated()]
        df = df.loc[~df.isna().all(axis=1)]
        t = parse_timestamp(df['timestamp'])
        lab = df['label'].map(clean_label)
        ok = t.notna() & (lab != '')
        if not ok.all():
            raise ValueError(f'{day}: {int((~ok).sum())} rows with unparseable timestamp/label')
        rec = pd.DataFrame({
            'sec': wall_seconds(t), 'src': df['src_ip'].astype(str).str.strip(),
            'dst': df['dst_ip'].astype(str).str.strip(),
            'proto': pd.to_numeric(df['protocol'], errors='coerce').to_numpy(float),
            'dport': pd.to_numeric(df['dst_port'], errors='coerce').to_numpy(float),
            'dur': pd.to_numeric(df['duration'], errors='coerce').to_numpy(float),
            'fwd_p': pd.to_numeric(df['fwd_packets'], errors='coerce').to_numpy(float),
            'bwd_p': pd.to_numeric(df['bwd_packets'], errors='coerce').to_numpy(float),
            'fwd_b': pd.to_numeric(df['fwd_bytes'], errors='coerce').to_numpy(float),
            'bwd_b': pd.to_numeric(df['bwd_bytes'], errors='coerce').to_numpy(float),
            'label': lab.to_numpy(),
        })
        num = ['sec', 'proto', 'dport', 'dur', 'fwd_p', 'bwd_p', 'fwd_b', 'bwd_b']
        if not np.isfinite(rec[num].to_numpy(float)).all():
            raise ValueError(f'{day}/{hits[0].name}: non-finite numeric values')
        frames.append(rec)
    rec = pd.concat(frames, ignore_index=True)
    sec = rec['sec'].to_numpy(np.int64)
    lab = rec['label'].to_numpy()
    unknown = sorted(set(lab.tolist()) - set(ALL_SUBTYPES) - {'BENIGN'})
    if unknown:
        raise ValueError(f'{day}: unexpected labels {unknown}')
    start_min = int(sec.min()) // seconds * seconds
    end_min = int(sec.max()) // seconds * seconds
    grid = np.arange(start_min, end_min + seconds, seconds, dtype=np.int64)
    T = len(grid)
    win = (sec // seconds * seconds - start_min) // seconds
    if win.min() < 0 or win.max() >= T:
        raise AssertionError('window index out of range')

    src = rec['src'].to_numpy()
    dst = rec['dst'].to_numpy()
    # Cached BLAKE2b buckets: the vocabulary is built from the day's own IPs only
    # (hash of the IP string, never fitted to labels); test days use the same rule.
    a = np.fromiter((_bucket(x, nodes) for x in src), dtype=np.int64, count=len(rec))
    b = np.fromiter((_bucket(x, nodes) for x in dst), dtype=np.int64, count=len(rec))
    proto = rec['proto'].to_numpy(float)
    dport = rec['dport'].to_numpy(float)
    if dport.min() < 0 or dport.max() > 65535:
        raise ValueError(f'{day}: destination port out of range')
    rows = np.empty((len(rec), 8), dtype=np.float64)
    rows[:, 0] = np.maximum(0.0, rec['fwd_b'].to_numpy(float) + rec['bwd_b'].to_numpy(float))
    rows[:, 1] = np.maximum(1.0, np.maximum(0.0, rec['fwd_p'].to_numpy(float) + rec['bwd_p'].to_numpy(float)))
    rows[:, 2] = np.maximum(0.0, rec['dur'].to_numpy(float))
    rows[:, 3] = proto == 6
    rows[:, 4] = proto == 17
    rows[:, 5] = proto == 1
    rows[:, 6] = dport / 65535.
    rows[:, 7] = 1.0
    benign = lab == 'BENIGN'
    attack = ~benign

    raw_all = np.zeros((T, nodes, 8), dtype=np.float64)
    np.add.at(raw_all, (win, a), rows)
    np.add.at(raw_all, (win, b), 0.5 * rows)
    raw_ben = np.zeros((T, nodes, 8), dtype=np.float64)
    wb, ab, bb = win[benign], a[benign], b[benign]
    np.add.at(raw_ben, (wb, ab), rows[benign])
    np.add.at(raw_ben, (wb, bb), 0.5 * rows[benign])
    X_all = _finalize(raw_all)
    X_benign = _finalize(raw_ben)

    adj = np.zeros((nodes, nodes), dtype=np.float64)
    np.add.at(adj, (ab, bb), 1.0)

    subtypes = [Counter() for _ in range(T)]
    for i, name in zip(win[attack], lab[attack]):
        subtypes[int(i)][name] += 1
    labels = np.zeros(T, dtype=np.int64)
    for i, c in enumerate(subtypes):
        if c:
            top = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            labels[i] = LABEL_ID[top]
    flows = np.bincount(win, minlength=T).astype(np.int64)
    atk_flows = np.bincount(win[attack], minlength=T).astype(np.int64)
    # Windows without attack flows must be identical in both views (same rule).
    if not np.allclose(X_all[atk_flows == 0], X_benign[atk_flows == 0]):
        raise AssertionError(f'{day}: benign view differs on pure-benign windows')
    if not np.isfinite(X_all).all() or not np.isfinite(X_benign).all():
        raise FloatingPointError(f'{day}: non-finite features')
    return Day(day=day, grid=grid, X_all=X_all, X_benign=X_benign, labels=labels,
               flows=flows, attack_flows=atk_flows, adj_benign=adj,
               subtype_names=sorted(set(lab[attack].tolist())), subtypes=subtypes,
               files=[p.name for p in paths])


def load_all(raw_root: str | Path = RAW_DEFAULT, nodes: int = NODES,
             seconds: int = SECONDS) -> dict:
    return {d: load_day(raw_root, d, nodes, seconds) for d in DAY_ORDER}

