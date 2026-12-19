"""Event and window metrics. Labels are consumed only after scores are frozen."""
from math import comb
import hashlib
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix


def episodes(labels):
    edges = np.flatnonzero(np.diff(np.r_[0, labels, 0]))
    return [(int(a), int(b), int(labels[a])) for a, b in zip(edges, edges[1:]) if labels[a]]


def summary(values):
    return np.percentile(values, [25, 50, 75]).tolist() if values else [None]*3


def first(mask, a, b):
    hits = np.flatnonzero(mask[a:b])
    return int(hits[0]) if hits.size else None


def detection(labels, score, threshold):
    y, flag = labels > 0, score > threshold
    tn, fp, fn, tp = map(int, confusion_matrix(y, flag, labels=[False, True]).ravel())
    delays = [first(flag, a, b) for a, b, _ in episodes(labels)]
    found = [d for d in delays if d is not None]
    return dict(threshold=float(threshold), tn=tn, fp=fp, fn=fn, tp=tp,
                acc=(tn+tp)/len(y), precision=tp/max(tp+fp, 1), recall=tp/(tp+fn),
                f1=2*tp/(2*tp+fp+fn), fpr=fp/(tn+fp), auc=float(roc_auc_score(y, score)),
                ap=float(average_precision_score(y, score)), events=len(delays),
                detected=len(found), delay_median=summary(found)[1])


def warning(labels, flag, alarm, horizon=5):
    # Only rising edges in an entirely clean lookback count as advance signals.
    starts = flag & ~np.r_[True, flag[:-1]]
    rows = []
    for a, b, kind in episodes(labels):
        eligible = a >= horizon and not labels[a-horizon:a].any()
        # Window a-1 closes exactly at onset; it provides no positive lead.
        offset = first(starts, a-horizon, a-1) if eligible else None
        delay, w = first(alarm, a, b), first(flag, a, b)
        rows.append(dict(kind=kind, start=a, stop=b, eligible=bool(eligible),
                         lead=None if offset is None else horizon-offset-1,
                         alarm_delay=delay, drift_delay=w,
                         vs_alarm=delay-w if delay is not None and w is not None else None))
    result = []
    for kind in sorted(set(r['kind'] for r in rows)):
        group = [r for r in rows if r['kind']==kind]
        leads = [r['lead'] for r in group if r['lead'] is not None]
        q1, median, q3 = summary(leads)
        result.append(dict(kind=kind, events=len(group), eligible=sum(r['eligible'] for r in group),
                           warned=len(leads), q1=q1, median=median, q3=q3,
                           during=sum(r['drift_delay'] is not None for r in group),
                           fpr=float(flag[labels==0].mean())))
    return result, rows


def rank(bucket_scores, candidates):
    # A stable, label-blind tie break, independent of row order and IP magnitude.
    pairs = [(ip, float(bucket_scores[j])) for j, ips in candidates.items() for ip in ips]
    return sorted(pairs, key=lambda p: (-p[1], hashlib.sha256(p[0].encode()).digest()))


def localization(labels, alarm, candidates, sources, methods):
    indices = np.flatnonzero((labels>0) & alarm)
    result = []
    for method, scores in {**methods, 'random_expected': None}.items():
        for k in (1, 3, 5, 10):
            hits = 0.0
            for i in indices:
                pool = {ip for ips in candidates[i].values() for ip in ips}
                truth = sources[i]
                if not truth or not truth <= pool:
                    raise ValueError('Ground truth missing from active source set')
                if scores is None:
                    n, m = len(pool), len(truth)
                    hits += 1-comb(n-m, min(k,n))/comb(n, min(k,n))
                else:
                    hits += int(any(ip in truth for ip, _ in rank(scores[i], candidates[i])[:k]))
            result.append(dict(method=method, k=k, alarms=len(indices), attacks=int((labels>0).sum()),
                               hits=hits, conditional=hits/len(indices) if len(indices) else None,
                               end_to_end=hits/int((labels>0).sum())))
    return result
