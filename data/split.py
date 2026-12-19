"""Chronological CIC-IDS-2017 slices and a separate offline system demo."""
from __future__ import annotations

import csv
import hashlib
from collections import Counter
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from .fetch import load_local_csv


FILES = ('Monday-WorkingHours', 'Friday-WorkingHours-Afternoon-DDos',
         'Friday-WorkingHours-Afternoon-PortScan')
LABELS = {'BENIGN': 0, 'DDOS': 2, 'PORTSCAN': 3}


def _wall_seconds(ts, monday):
    # fetch parses naive clock text as local time. Undo that conversion before
    # encoding the dataset's wall clock independently of the host timezone.
    dt = datetime.fromtimestamp(ts)
    if dt.date() != date(2017, 7, 3 if monday else 7):
        raise ValueError(f'Invalid CIC date: {dt}')
    if 1 <= dt.hour <= 5:
        dt = dt.replace(hour=dt.hour + 12)
    if not (8 if monday else 13) <= dt.hour <= 17:
        raise ValueError(f'Unexpected CIC working hour: {dt}')
    return int(dt.replace(tzinfo=timezone.utc).timestamp())


def _finish(out, X, adj, ntrain, timestamps, labels, sources, candidates,
            names, flows, attacks, demo=False):
    nfit = ntrain * 4 // 5
    if not 0 < nfit < ntrain < len(X) or np.any(labels[:ntrain]):
        raise ValueError('Expected separate normal fit/calibration and held-out test')
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError('Timestamps must be strictly increasing')
    fit = X[:nfit]
    std = fit.std(axis=(0, 1))
    X = ((X - fit.mean(axis=(0, 1))) / np.where(std > 1e-8, std, 1)).astype(np.float32)
    A = np.log1p(adj + adj.T) + np.eye(len(names))
    scale = A.sum(axis=1) ** -0.5
    A = (scale[:, None] * A * scale[None, :]).astype(np.float32)
    if not (np.isfinite(X).all() and np.isfinite(A).all()):
        raise ValueError('Non-finite node features or adjacency')

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'split.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['dataset', 'index', 'split', 'timestamp', 'wall_clock', 'label',
                         'flows', 'attack_flows', 'attack_sources', 'active_sources',
                         'active_source_buckets', 'source_collisions'])
        for i, t in enumerate(timestamps):
            count = sum(map(len, candidates[i].values()))
            bins = len(candidates[i])
            part = 'fit' if i < nfit else 'calibration' if i < ntrain else 'test'
            clock = datetime.fromtimestamp(int(t), timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
            writer.writerow(['demo' if demo else 'CIC-IDS-2017', i, part, t, clock,
                             labels[i], flows[i], attacks[i], len(sources[i]), count,
                             bins, count - bins])
    return dict(X=X, adj=A, nfit=nfit, ntrain=ntrain, timestamps=timestamps,
                labels=labels, sources=sources, candidates=candidates, names=names)


def prepare(root, out, max_rows=20000, seconds=60, nodes=96, *, structure=False):
    """Read exactly three CIC files. No fallback or data-dependent node vocabulary."""
    if min(max_rows, seconds, nodes) < 1 or 86400 % seconds:
        raise ValueError('Positive limits and a window dividing 86400 seconds required')
    days = [[], []]
    for i, stem in enumerate(FILES):
        paths = [p for p in Path(root).glob('*.csv') if p.name.lower().startswith(stem.lower())]
        if len(paths) != 1:
            raise FileNotFoundError(f'Expected exactly one {stem} CSV; found {len(paths)}')
        records, _ = load_local_csv(str(paths[0]), max_rows=max_rows)
        if not records:
            raise ValueError(f'Empty CIC file: {stem}')
        for r in records:
            if r.label not in LABELS or (i == 0 and r.label != 'BENIGN'):
                raise ValueError(f'Unexpected {stem} label: {r.label}')
            start = _wall_seconds(r.timestamp, i == 0) // seconds * seconds
            days[int(i > 0)].append((start, r))

    grids = [np.arange(min(t for t, _ in day), max(t for t, _ in day) + seconds,
                       seconds, dtype=np.int64) for day in days]
    timestamps = np.concatenate(grids)
    ntrain = len(grids[0])
    nfit = ntrain * 4 // 5
    positions = {t: i for i, t in enumerate(timestamps)}
    T = len(timestamps)
    X = np.zeros((T, nodes, 8), dtype=np.float64)
    adj = np.zeros((nodes, nodes), dtype=np.float64)
    votes = [Counter() for _ in range(T)]
    sources = [set() for _ in range(T)]
    active = [{} for _ in range(T)]
    flows = np.zeros(T, dtype=int)
    if structure:
        ports, peers = {}, {}
        direction = np.zeros((T, nodes, 4))

    @lru_cache(maxsize=None)
    def bucket(ip):
        return int.from_bytes(hashlib.blake2b(ip.encode(), digest_size=8).digest(), 'big') % nodes

    for day in days:
        for t, r in day:
            i = positions[t]
            a, b = bucket(r.src_ip), bucket(r.dst_ip)
            active[i].setdefault(a, set()).add(r.src_ip)
            if structure:
                ports.setdefault((i, a), set()).add(r.dst_port)
                peers.setdefault((i, a), set()).add(r.dst_ip)
                direction[i, a, 0] += 1
                direction[i, b, 1] += 1
            flows[i] += 1
            if i < nfit:
                adj[a, b] += 1
            if r.label != 'BENIGN':
                votes[i][LABELS[r.label]] += 1
                sources[i].add(r.src_ip)
            row = np.array([max(0, r.byte_count), max(0, r.packet_count), max(0, r.duration),
                            r.protocol == 6, r.protocol == 17, r.protocol == 1,
                            r.dst_port / 65535., 1.])
            X[i, a] += row
            X[i, b] += 0.5 * row
    X[:, :, 3:7] /= np.maximum(X[:, :, 7:], 0.5)
    X[:, :, :3] = np.log1p(X[:, :, :3])
    X[:, :, 7] = np.log1p(X[:, :, 7])
    if structure:
        for key in ports:
            direction[key][2:] = len(ports[key]), len(peers[key])
        X = np.concatenate((X, np.log1p(direction)), axis=-1)
    labels = np.array([min(v, key=lambda k: (-v[k], k)) if v else 0 for v in votes])
    candidates = [{k: sorted(ips) for k, ips in bins.items()} for bins in active]
    return _finish(out, X, adj, ntrain, timestamps, labels, sources, candidates,
                   [f'bucket-{i:03d}' for i in range(nodes)], flows,
                   [sum(v.values()) for v in votes])


def prepare_demo(out, seed=42):
    """Standalone synthetic tensor path, never called by prepare()."""
    rng = np.random.default_rng(seed)
    T, N, ntrain = 240, 24, 150
    timestamps = 1609459200 + np.arange(T, dtype=np.int64) * 60
    X = rng.normal(0, 0.2, size=(T, N, 8)) + np.sin(np.arange(T)[:, None, None] / 10)
    adj = np.roll(np.eye(N), 1, axis=0)
    labels = np.zeros(T, dtype=int)
    names = [f'192.0.2.{i + 1}' for i in range(N)]
    candidates = [{i: [ip] for i, ip in enumerate(names)} for _ in range(T)]
    sources = [set() for _ in range(T)]
    for start, end, label, node in [(170, 185, 2, 4), (210, 228, 3, 15)]:
        labels[start:end] = label
        X[start:end, node, :4 if label == 2 else 8] += 7
        for i in range(start, end):
            sources[i].add(names[node])
    return _finish(out, X, adj, ntrain, timestamps, labels, sources, candidates,
                   names, [''] * T, [''] * T, demo=True)
