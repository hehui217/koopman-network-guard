"""Event and window metrics. Labels are consumed only after scores are frozen."""
from math import comb
import hashlib
import numpy as np
from scipy.optimize import minimize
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


def gpd_fit_excesses(excesses):
    """Fit GPD to positive exceedances over a high benign quantile.

    Uses probability-weighted moments (PWM) initialization followed by
    maximum-likelihood refinement. Returns (xi, beta, u) where u is the
    threshold, xi is the shape parameter and beta is the scale parameter.
    Only benign scores should be passed; labels must not influence the fit.
    """
    x = np.asarray(excesses, dtype=float)
    x = x[np.isfinite(x)]
    x = x[x > 0]
    if x.size < 10:
        raise ValueError('Too few exceedances for GPD fit')
    u = float(np.quantile(x, 0.90))
    exceed = x[x > u] - u
    if exceed.size < 5:
        raise ValueError('Too few exceedances above quantile for GPD fit')

    # PWM initial guess for GPD shape/scale.
    s = np.sort(exceed)
    n = s.size
    beta0 = float(s.mean())
    weights = (np.arange(n) / max(n - 1, 1))
    beta1 = float(np.sum(weights * s) / n)
    denom = 2 * beta1 - beta0
    xi0 = float(2 * (beta0 / denom) - 1) if abs(denom) > 1e-12 else 0.1
    xi0 = float(np.clip(xi0, -0.45, 0.45))
    beta0 = float(max(beta0, 1e-12))

    def neg_loglik(params):
        xi, log_beta = params
        beta = float(np.exp(np.clip(log_beta, -30, 30)))
        if abs(xi) < 1e-7:
            return float(np.sum(exceed / beta) + n * np.log(beta))
        z = 1 + xi * exceed / beta
        if np.any(z <= 0):
            return 1e12
        return float(np.sum(np.log(beta) + (1 + 1 / xi) * np.log(z)))

    # Joint (shape, log-scale) maximum likelihood with two starts so the
    # profile likelihood cannot pin the shape at an arbitrary bound.
    best_nll, best_params = np.inf, (xi0, float(np.log(beta0)))
    for start in [(xi0, float(np.log(beta0))), (0.0, float(np.log(beta0))),
                  (0.1, float(np.log(beta0)))]:
        res = minimize(neg_loglik, np.asarray(start, dtype=float),
                       method='Nelder-Mead',
                       options=dict(xatol=1e-7, fatol=1e-9, maxiter=2000))
        if np.isfinite(res.fun) and res.fun < best_nll:
            best_nll, best_params = float(res.fun), tuple(res.x)
    xi = float(np.clip(best_params[0], -0.5, 5.0))
    beta = float(np.exp(np.clip(best_params[1], -30, 30)))
    if not np.isfinite(xi) or not np.isfinite(beta) or beta <= 0:
        xi, beta = xi0, beta0
    return xi, beta, u


def gpd_threshold_from_fpr(xi, beta, u, benign_scores, target_fpr=0.01):
    """Invert GPD tail to a threshold for a target false positive rate."""
    x = np.asarray(benign_scores, dtype=float)
    x = x[np.isfinite(x)]
    p_u = float(np.mean(x > u))
    if p_u <= 0 or p_u >= 1:
        raise ValueError('Invalid empirical exceedance fraction')
    if target_fpr >= p_u:
        return float(u)
    ratio = target_fpr / p_u
    if abs(xi) < 1e-9:
        y = -beta * np.log(ratio)
    else:
        y = beta * (ratio ** (-xi) - 1) / xi
    return float(u + y)


def evt_threshold(benign_scores, target_fpr=0.01, quantile=0.90):
    """Return an EVT/GPD threshold for a target FPR on benign scores only."""
    xi, beta, u = gpd_fit_excesses(np.asarray(benign_scores, dtype=float))
    return gpd_threshold_from_fpr(xi, beta, u, np.asarray(benign_scores, dtype=float), target_fpr)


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
