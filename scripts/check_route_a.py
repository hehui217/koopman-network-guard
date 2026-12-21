"""Read-only independent numerical reconciliation on frozen route-A artifacts.

Does not import project scoring/training/calibration code. NumPy/SciPy implement
GPD fitting and covariance algebra; sklearn/scipy provide metric and statistical
primitives. Checks calculation reproducibility, NOT retraining, external
validity, causality, or human visual review. Never writes input artifacts.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.metrics import average_precision_score, roc_auc_score

SEEDS = (42, 123, 456, 789, 1024)
ROOT = Path(__file__).resolve().parents[1]


def _diff(actual, expected):
    a, e = np.asarray(actual, float), np.asarray(expected, float)
    if a.shape != e.shape or not np.isfinite(a).all() or np.isnan(e).any():
        raise AssertionError(f'invalid recomputation: shape {a.shape}/{e.shape}, finite={np.isfinite(a).all()}')
    return float(np.max(np.abs(a - e))) if a.size else 0.0


def close(name, actual, expected, atol, rtol=0.0, record=None):
    a, e = np.asarray(actual, float), np.asarray(expected, float)
    diff = _diff(a, e)
    errors = np.abs(a - e)
    limits = atol + rtol * np.abs(e)
    if np.any(errors > limits):
        ix = np.unravel_index(np.argmax(errors - limits), errors.shape)
        raise AssertionError(f'{name}: diff={errors[ix]:.12g} > {limits[ix]:.12g} at {ix}; actual={a[ix]}, stored={e[ix]}')
    if record is not None:
        record[name] = max(record.get(name, 0.0), diff)
    return diff


# Parameter envelope for replaying the frozen estimator. The archived fit and
# this reimplementation run the SAME algorithm, but not the same floating-point
# path (library build, reduction order, SIMD width), so the simplex stops a few
# ulp apart. These envelopes are the observed worst case over all 540 ablation,
# 30 bucket, 22 probe and 15 EVT tau targets, rounded up -- an empirical
# envelope, NOT a proven error bound.
GPD_XI_DEV = 1.0e-7
GPD_BETA_DEV = 1.0e-5

# Diagnostics recorded into verification.json: how often the post-hoc clip, not
# the likelihood, decided the reported shape.
GPD_CLIP = {'fits': 0, 'xi_at_lower_bound': 0, 'xi_at_upper_bound': 0}


def gpd_param_close(name, actual, expected, field, record):
    tol = dict(xi=2e-7, beta=1e-5, u=1e-9, p_u=1e-12, train_fpr=1e-12)[field]
    return close(name, [actual], [expected], tol, 0.0, record)


def gpd_tau_bound(xi, beta, p_u, target):
    """First-order bound on |d tau| induced by the parameter envelope above.

    tau = u + beta * g(xi), g = (r**(-xi) - 1) / xi, r = target / p_u.
    u is a plain empirical quantile of the same order statistics in both
    implementations, so its contribution is excluded here.
    """
    if target >= p_u:
        return 0.0
    c = float(np.log(float(target) / p_u))
    if abs(xi) < 1e-9:
        d_beta, d_xi = -c, .5 * beta * c ** 2
    else:
        e = float(np.exp(-xi * c))
        d_beta = (e - 1.0) / xi
        d_xi = beta * ((-c * e) * xi - (e - 1.0)) / xi ** 2
    return abs(d_xi) * GPD_XI_DEV + abs(d_beta) * GPD_BETA_DEV


def gpd_tau_close(name, actual, expected, xi, beta, p_u, target, record, bounds):
    a, e = float(actual), float(expected)
    bound = gpd_tau_bound(xi, beta, p_u, target)
    diff = abs(a - e)
    if diff > bound:
        raise AssertionError(f'{name}: |diff|={diff:.6g} exceeds propagated bound {bound:.6g} '
                             f'(xi={xi:.6g}, beta={beta:.6g}, p_u={p_u:.6g}, target={target})')
    record[name] = max(record.get(name, 0.0), diff)
    bounds[name] = max(bounds.get(name, 0.0), bound)
    return diff


def gpd_fit(values):
    """Reimplementation of the estimator that produced the frozen archives.

    This is deliberately NOT a constrained maximum-likelihood fit, because the
    archived numbers were not produced by one. The archived estimator is

      1. linear empirical Q90 of the positive scores -> threshold u,
      2. strict exceedances y = x[x > u] - u,
      3. PWM shape guess clamped to [-.45, .45], scale guess = mean(y),
      4. three-start Nelder-Mead on (xi, log beta) stopped at finite tolerance
         (xatol=1e-7, fatol=1e-9, maxiter=2000),
      5. a POST-HOC clip of the returned shape to [-.5, 5] that does NOT
         re-optimise the scale.

    Consequences, reported in verification.json rather than hidden:
      * xi=-.5 marks "the optimiser walked into the negative support region and
        was clamped afterwards"; it is not the constrained MLE and the stored
        beta is not conditional on xi=-.5.
      * Two independent implementations of step 4 start from numerically
        different scores, so they follow different simplex paths and stop at
        slightly different points. Reconciliation tolerances below are measured
        against that divergence, not justified analytically.
    """
    x = np.asarray(values, float).ravel()
    x = np.sort(x[np.isfinite(x) & (x > 0)])
    if x.size < 10:
        raise ValueError('fewer than 10 positive scores')
    u = float(np.quantile(x, .90))
    exceed = x[x > u] - u
    n = exceed.size
    if n < 5:
        raise ValueError('fewer than 5 exceedances')
    s = np.sort(exceed)
    beta0 = float(s.mean())
    beta1 = float(np.sum((np.arange(n) / max(n - 1, 1)) * s) / n)
    denom = 2 * beta1 - beta0
    xi0 = float(np.clip(2 * (beta0 / denom) - 1, -.45, .45)) if abs(denom) > 1e-12 else .1
    beta0 = float(max(beta0, 1e-12))

    def nll(params):
        xi, log_beta = params
        beta = float(np.exp(np.clip(log_beta, -30, 30)))
        if abs(xi) < 1e-7:
            return float(np.sum(exceed / beta) + n * np.log(beta))
        z = 1 + xi * exceed / beta
        if np.any(z <= 0):
            return 1e12
        return float(np.sum(np.log(beta) + (1 + 1 / xi) * np.log(z)))

    starts = ((xi0, float(np.log(beta0))), (0.0, float(np.log(beta0))), (0.1, float(np.log(beta0))))
    best_nll, best = np.inf, None
    for start in starts:
        res = optimize.minimize(nll, np.asarray(start, float), method='Nelder-Mead',
                                options=dict(xatol=1e-7, fatol=1e-9, maxiter=2000))
        if np.isfinite(res.fun) and res.fun < best_nll:
            best_nll, best = float(res.fun), tuple(res.x)
    if best is None or best_nll >= 1e11:
        raise RuntimeError('GPD Nelder-Mead failed on every start')
    GPD_CLIP['fits'] += 1
    if best[0] < -.5:
        GPD_CLIP['xi_at_lower_bound'] += 1
    elif best[0] > 5.0:
        GPD_CLIP['xi_at_upper_bound'] += 1
    xi = float(np.clip(best[0], -.5, 5.0))
    beta = float(np.exp(np.clip(best[1], -30, 30)))
    if not np.isfinite(xi) or not np.isfinite(beta) or beta <= 0:
        xi, beta = xi0, beta0
    return xi, beta, u


def gpd_inverse(xi, beta, u, scores, target):
    s = np.asarray(scores, float)
    p_u = float(np.mean(s > u))
    if target >= p_u:
        return float(u)
    ratio = float(target) / p_u
    if abs(xi) < 1e-9:
        return float(u - beta * np.log(ratio))
    return float(u + beta * np.expm1(-xi * np.log(ratio)) / xi)


def gpd_cdf(xi, beta, excess):
    y = np.asarray(excess, float)
    if abs(xi) < 1e-9:
        return -np.expm1(-y / beta)
    base = 1 + xi * y / beta
    if np.any(base <= 0):
        raise ValueError('outside GPD support')
    return -np.expm1(-np.log(base) / xi)


def cov_estimate(train, kind):
    """Shrinkage covariances recomputed directly from centered data.

    LW uses S=X'X/n, delta_=||X'X||_F^2/n^2, beta_=sum_j (sum_i Xij^4),
    beta=(beta_/n-delta_)/(p*n), delta=(delta_-2 mu*sum_j Sjj+p mu^2)/p.
    OAS uses alpha=mean(S^2), (alpha+mu^2)/((n+1)(alpha-mu^2/p)).
    """
    x = np.asarray(train, float)
    n, p = x.shape
    centered = x - x.mean(axis=0)
    scatter = (centered.T @ centered) / n
    mu = float(np.trace(scatter) / p)
    if kind == 'mle':
        return scatter, 0.0
    if kind == 'oas':
        alpha = float(np.mean(scatter ** 2))
        num, den = alpha + mu ** 2, (n + 1) * (alpha - mu ** 2 / p)
        w = 1.0 if den == 0 else min(num / den, 1.0)
    elif kind == 'lw':
        squared = centered ** 2
        traces = squared.sum(axis=0) / n
        delta_ = float(np.sum((centered.T @ centered) ** 2) / n ** 2)
        beta = (float(np.sum(squared.T @ squared)) / n - delta_) / (p * n)
        delta = (delta_ - 2 * mu * float(traces.sum()) + p * mu ** 2) / p
        beta = min(beta, delta)
        w = 0.0 if beta == 0 else beta / delta
    else:
        raise ValueError(kind)
    return (1 - w) * scatter + w * mu * np.eye(p), w


def scores_from_rec(rec, a, transform, estimator, geometry):
    if transform == 'log1p':
        y = np.log1p(rec)
    elif transform == 'sqrt':
        y = np.sqrt(rec)
    elif transform == 'none':
        y = np.array(rec, float)
    else:
        raise ValueError(transform)
    if not np.isfinite(y).all():
        raise ValueError('nonfinite transformed residual')
    delta = y - y[:a].mean(axis=0)
    if geometry == 'euclidean':
        return np.einsum('ij,ij->i', delta, delta)
    cov, _ = cov_estimate(y[:a], estimator)
    if not np.allclose(cov, cov.T, atol=1e-13, rtol=1e-13):
        raise ValueError('asymmetric covariance')
    if geometry == 'mahalanobis':
        precision = np.linalg.inv(cov)
        return np.einsum('ij,jk,ik->i', delta, precision, delta)
    if geometry == 'diagonal':
        return np.sum(delta ** 2 / np.diag(cov), axis=1)
    raise ValueError(geometry)


def split_data():
    split = pd.read_csv(ROOT / 'outputs/drift_control/data/split.csv')
    a = int(split['split'].eq('fit').sum()); b = int(split['split'].isin(['fit', 'calibration']).sum())
    if (a, b, len(split)) != (389, 487, 730):
        raise AssertionError('unexpected frozen split lengths')
    cal, test = np.arange(a + 4, b), np.arange(b + 4, len(split))
    if cal.size != 94 or test.size != 239 or np.any(split.label.to_numpy()[cal] != 0):
        raise AssertionError('invalid frozen calibration/test indices')
    return split, a, cal, test


def metrics(y, score, tau, tables=False):
    flags = score > tau
    tp = int(np.sum(flags & y)); fp = int(np.sum(flags & ~y)); fn = int(np.sum(~flags & y)); tn = int(np.sum(~flags & ~y))
    out = dict(tp=tp, fp=fp, fn=fn, tn=tn, alarms=tp + fp)
    out.update(f1=2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0, fpr=fp / (fp + tn) if (fp + tn) > 0 else 0.0, recall=tp / (tp + fn) if (tp + fn) > 0 else 0.0, precision=tp / (tp + fp) if (tp + fp) > 0 else 0.0, auc=float(roc_auc_score(y, score)), ap=float(average_precision_score(y, score)))
    if tables:
        out['acc'] = (tn + tp) / len(y)
    return out


def evt_audit(out):
    split, a, cal, test = split_data()
    y = split.label.to_numpy()[test] > 0
    st = pd.read_csv(ROOT / 'results/evt_calibration/metrics.csv'); ft = pd.read_csv(ROOT / 'results/evt_calibration/gpd_fits.csv')
    if len(st) != 120 or len(ft) != 45 or ft.duplicated(['seed', 'score', 'target_fpr']).any() or ft.groupby(['seed', 'score']).size().ne(3).any() or st.duplicated(['seed', 'score', 'calibrator', 'param']).any():
        raise AssertionError(f'evt table shape: metrics={len(st)}, fits={len(ft)}; fits are one row per seed, stream and target (three targets per benign fit)')
    # The wide CSV writers appended a summary after a repeated header row. Keep
    # the original convention, but require every non-label row to be numeric.
    stored = pd.read_csv(ROOT / 'results/evt_calibration/summary.csv', header=[0, 1])
    is_label = pd.to_numeric(stored.iloc[:, 2], errors='coerce').isna()
    if int(is_label.sum()) != 1 or list(stored.iloc[0, :3]) != ['score', 'calibrator', 'param'] or not is_label.iloc[0]:
        raise AssertionError('unexpected evt summary header rows')
    dashes = {}
    rows, fits = [], []
    for seed in SEEDS:
        with np.load(ROOT / f'outputs/drift_control/states_{seed}.npz') as state:
            rec, dyn = state['rec'], state['dyn']
        if rec.shape != (730, 96) or dyn.shape != (730,) or not np.isfinite(rec).all() or not np.isfinite(dyn).all() or (rec < 0).any():
            raise AssertionError('invalid withK cache')
        mhd, _ = cov_estimate(np.log1p(rec[:a]), 'lw')
        delta = np.log1p(rec) - np.log1p(rec[:a]).mean(axis=0)
        d2 = np.einsum('ij,jk,ik->i', delta, np.linalg.inv(mhd), delta)
        for name, stream in {'maha_lw': d2, 'scalar_rec': rec.mean(axis=1), 'joint_full': rec.mean(axis=1) + .5 * dyn}.items():
            benign = stream[cal]
            for q in (.90, .95):
                tau = float(np.quantile(benign, q))
                rows.append(dict(seed=seed, score=name, calibrator='pctl', param=q, threshold=tau, **metrics(y, stream[test], tau)))
            for target in (.01, .05, .10):
                tau = float(np.quantile(benign, 1 - target))
                rows.append(dict(seed=seed, score=name, calibrator='empirical', param=target, threshold=tau, **metrics(y, stream[test], tau)))
            xi, beta, u = gpd_fit(benign)
            pu = float(np.mean(benign > u))
            exc = benign[benign > u] - u
            # Compare conditional survival at fitted tau, plus deterministic support grid.
            fitdiffs = {}
            for target in (.01, .05, .10):
                tau = gpd_inverse(xi, beta, u, benign, target)
                fits.append(dict(seed=seed, score=name, target_fpr=target, xi=xi, beta=beta, u=u, p_u=pu, train_fpr=float(np.mean(benign > tau))))
                rows.append(dict(seed=seed, score=name, calibrator='gpd', param=target, threshold=tau, xi=xi, beta=beta, p_u=pu, **metrics(y, stream[test], tau)))
                close('evt_cdf_vs_scipy', [gpd_cdf(xi, beta, np.array([tau - u]))[0]], [float(stats.genpareto.cdf(tau - u, c=xi, scale=beta))], 2e-12)
                if target < pu:
                    implied = pu * float(stats.genpareto.sf(tau - u, c=xi, scale=beta))
                    close('evt_tail_inversion', [implied], [target], 1e-10)
            if name == 'maha_lw':
                close('evt_genpareto_cdf_all_exceedances', gpd_cdf(xi, beta, exc), stats.genpareto.cdf(exc, c=xi, scale=beta), 2e-12)
                dashes[seed] = dict(xi=xi, beta=beta, u=u, tau=tau, p_u=pu)
    own, ownf = pd.DataFrame(rows), pd.DataFrame(fits)
    for row in st.itertuples(index=False):
        m = own[(own.seed == row.seed) & (own.score == row.score) & (own.calibrator == row.calibrator) & np.isclose(own.param, row.param)]
        if len(m) != 1:
            raise AssertionError('evt lookup')
        e = m.iloc[0]
        for key in ('tp', 'fp', 'fn', 'tn', 'alarms'):
            if int(getattr(row, key)) != int(e[key]):
                raise AssertionError(f'evt counts {row.seed}/{row.score}/{row.calibrator}/{row.param} {key}: stored {getattr(row,key)}, recomputed {e[key]}')
        is_gpd = row.calibrator == 'gpd'
        for key in ('threshold', 'f1', 'fpr', 'recall', 'precision', 'ap', 'auc'):
            if key == 'threshold':
                if is_gpd:
                    # Nonlinear in (xi, beta); bounded by first-order propagation
                    # of the estimator's floating-point stop envelope, per cell.
                    gpd_tau_close('evt.' + key, e[key], getattr(row, key), e['xi'], e['beta'], e['p_u'],
                                  float(row.param), out.setdefault('evt_diff', {}), out.setdefault('gpd_tau_bound', {}))
                else:
                    # Empirical/pctl thresholds are plain order statistics: identical data, identical code path.
                    close('evt.' + key, [e[key]], [getattr(row, key)], 1e-9, 1e-12, out.setdefault('evt_diff', {}))
            else:
                close('evt.' + key, [e[key]], [getattr(row, key)], 2e-8, 1e-10, out.setdefault('evt_diff', {}))
    for row in ft.itertuples(index=False):
        m = ownf[(ownf.seed == row.seed) & (ownf.score == row.score) & np.isclose(ownf.target_fpr, row.target_fpr)]
        if len(m) != 1:
            raise AssertionError('evt fit lookup')
        e = m.iloc[0]
        for key in ('xi', 'beta', 'u', 'p_u', 'train_fpr'):
            gpd_param_close('fit.' + key, e[key], getattr(row, key), key, out.setdefault('evt_fit_diff', {}))
    agg = own.groupby(['score', 'calibrator', 'param'])[['f1', 'fpr', 'recall', 'precision', 'ap', 'alarms', 'threshold']].agg(['mean', 'std']).round(4)
    stored = stored.loc[~is_label].copy()
    param_num = pd.to_numeric(stored.iloc[:, 2]).astype(float)
    if len(stored) != len(agg):
        raise AssertionError(f'evt summary row count {len(stored)} vs {len(agg)}')
    out['evt_diff_summary'] = {}
    for key, vals in agg.iterrows():
        m = stored[stored.iloc[:, 0].eq(key[0]) & stored.iloc[:, 1].eq(key[1]) & np.isclose(param_num, key[2])]
        if len(m) != 1:
            raise AssertionError('evt summary lookup')
        for col in ('f1', 'fpr', 'recall', 'precision', 'ap', 'alarms', 'threshold'):
            for stat in ('mean', 'std'):
                close('evt_summary', [vals[(col, stat)]], [m[(col, stat)].iloc[0]], 5.001e-5, 0, out['evt_diff_summary'])
    out['evt_calibration'] = dict(passed=True, operating_points=len(st), gpd_point_fits=len(ft), summary_rows=len(stored), gpd_main=dashes)


def ab_audit(out):
    split, a, cal, test = split_data(); y = split.label.to_numpy()[test] > 0
    st = pd.read_csv(ROOT / 'results/maha_ablation/metrics.csv')
    keys = ['arm', 'seed', 'transform', 'estimator', 'distance', 'rule', 'target']
    if len(st) != 810 or st.duplicated(keys).any():
        raise AssertionError('ablation raw count/keys')
    rows, thresholds = [], {}
    for arm, prefix in (('with_k', 'states'), ('no_k', 'no_k_states')):
        for seed in SEEDS:
            with np.load(ROOT / f'outputs/drift_control/{prefix}_{seed}.npz') as state:
                rec = state['rec']
            if rec.shape != (730, 96) or not np.isfinite(rec).all() or (rec < 0).any():
                raise AssertionError('invalid noK or withK cache')
            for transform in ('log1p', 'none', 'sqrt'):
                for estimator in ('lw', 'oas', 'mle'):
                    base = dict(arm=arm, seed=seed, transform=transform, estimator=estimator)
                    for geometry in ('mahalanobis', 'diagonal', 'euclidean'):
                        score = scores_from_rec(rec, a, transform, estimator, geometry)
                        benign = score[cal]; tau95 = float(np.quantile(benign, .95))
                        rows.append(dict(**base, distance=geometry, rule='p95', target=np.nan, threshold=tau95, **metrics(y, score[test], tau95)))
                        # euclidean ignores the covariance estimator mathematically, but the
                        # frozen CSV still records all estimator arms, so each is recomputed.
                        xi, beta, u = gpd_fit(benign)
                        p_u = float(np.mean(benign > u))
                        thresholds[(arm, seed, transform, estimator, geometry)] = dict(xi=xi, beta=beta, u=u)
                        for target in (.01, .05):
                            tau = gpd_inverse(xi, beta, u, benign, target)
                            rows.append(dict(**base, distance=geometry, rule='gpd', target=target, threshold=tau,
                                             xi=xi, beta=beta, p_u=p_u, **metrics(y, score[test], tau)))
    own = pd.DataFrame(rows)
    if len(own) != 810 or own.duplicated(keys).any():
        raise AssertionError('own ablation row count')
    lookup = {(r.arm, r.seed, r.transform, r.estimator, r.distance, r.rule, None if pd.isna(r.target) else float(r.target)): r for r in own.itertuples(index=False)}
    out['ablation_diff'] = {}
    for row in st.itertuples(index=False):
        key = (row.arm, row.seed, row.transform, row.estimator, row.distance, row.rule, None if pd.isna(row.target) else float(row.target))
        e = lookup.get(key)
        if e is None:
            raise AssertionError(f'ablation key {key}')
        for f in ('tp', 'fp', 'fn', 'tn', 'alarms'):
            if int(getattr(row, f)) != int(getattr(e, f)):
                raise AssertionError(f'ablation counts {key} {f}: stored {getattr(row,f)}, recomputed {getattr(e,f)}')
        for f in ('threshold', 'f1', 'fpr', 'recall', 'precision', 'ap', 'auc'):
            if f == 'threshold':
                if row.rule == 'gpd':
                    gpd_tau_close('ablation.' + f, getattr(e, f), getattr(row, f), e.xi, e.beta, e.p_u,
                                  float(row.target), out['ablation_diff'], out.setdefault('gpd_tau_bound', {}))
                else:
                    # Empirical P95 is one order statistic of the same benign array.
                    close('ablation.' + f, [getattr(e, f)], [getattr(row, f)], 1e-9, 1e-12, out['ablation_diff'])
            else:
                close('ablation.' + f, [getattr(e, f)], [getattr(row, f)], 2e-8, 1e-10, out['ablation_diff'])
    group = ['arm', 'transform', 'estimator', 'distance', 'rule', 'target']; mcols = ['f1', 'fpr', 'recall', 'precision', 'ap', 'auc']
    agg = own.groupby(group)[mcols].agg(['mean', 'std']).round(4)
    stored = pd.read_csv(ROOT / 'results/maha_ablation/summary.csv', header=[0, 1])
    is_label = pd.to_numeric(stored.iloc[:, 5], errors='coerce').isna()
    if int(is_label.sum()) != 1 or list(stored.iloc[0, :6]) != ['arm', 'transform', 'estimator', 'distance', 'rule', 'target'] or not is_label.iloc[0]:
        raise AssertionError('unexpected ablation summary header rows')
    stored = stored.loc[~is_label].copy()
    target_num = pd.to_numeric(stored.iloc[:, 5]).astype(float)
    if len(stored) != len(agg) or len(stored) != 108:
        raise AssertionError(f'ablation summary rows {len(stored)} vs {len(agg)}')
    out['ablation_diff_summary'] = {}
    # Per-design cell means (rounded summary agreement); geometry-level pooling is
    # computed separately below under 'axes', so keep the two dicts distinct.
    cells = {}
    for key, vals in agg.iterrows():
        m = stored
        for i, part in enumerate(key[:5]):
            m = m[m.iloc[:, i].eq(part)]
        m = m[np.isclose(target_num.loc[m.index], key[5])]
        if len(m) != 1:
            raise AssertionError(f'ablation summary lookup {key} ({len(m)})')
        for col in mcols:
            for stat in ('mean', 'std'):
                close('ablation_summary', [vals[(col, stat)]], [m[(col, stat)].iloc[0]], 5.001e-5, 0, out['ablation_diff_summary'])
        if key[4] == 'gpd' and np.isclose(key[5], .01):
            cell = cells.setdefault(f'{key[0]}|{key[1]}|{key[2]}|{key[3]}', {})
            for col in ('f1', 'fpr'):
                for stat in ('mean', 'std'):
                    cell[f'{col}_{stat}'] = float(vals[(col, stat)])
    # Summary/ranking from OUR raw metrics (not rounded summary).
    ranking = pd.read_csv(ROOT / 'results/maha_ablation/ranking.csv')
    # ranking.csv deliberately ranks only the GPD arms at both targets (108 rows),
    # not empirical P95 rows. Reproduce that scope and ordering from raw recomputation.
    gpd_own = own[own.rule.eq('gpd')]
    mt = gpd_own.groupby(group)[['f1', 'fpr']].mean().reset_index()
    if len(mt) != 108 or set(mt.target.astype(float).unique()) != {0.01, 0.05}:
        raise AssertionError('ranking source design')
    ranked = mt.sort_values(['arm', 'f1'], ascending=[True, False]).reset_index(drop=True)
    if len(ranking) != 108:
        raise AssertionError(f'ranking shape: stored={len(ranking)}')
    out['ranking_diff'] = {}
    for row in ranking.to_dict('records'):
        m = ranked[(ranked.arm == row['arm']) & (ranked['transform'] == row['transform']) & (ranked.estimator == row['estimator']) & (ranked.distance == row['distance']) & (ranked.rule == row['rule']) & np.isclose(ranked.target.astype(float), row['target'])]
        if len(m) != 1:
            raise AssertionError(f'ranking key {row}: {len(m)} matches')
        for f in ('f1', 'fpr'):
            close('ranking.' + f, [m[f].iloc[0]], [row[f]], 1e-11, 1e-10, out['ranking_diff'])
    for arm in ('with_k', 'no_k'):
        if np.any(np.diff(ranking.loc[ranking.arm.eq(arm), 'f1'].to_numpy()) > 1e-12):
            raise AssertionError('ranking not descending')
        if len(ranked[ranked.arm.eq(arm)]) != 54:
            raise AssertionError('ranking arm count')
    g1 = own[own.rule.eq('gpd') & np.isclose(own.target.fillna(-1), .01)].reset_index(drop=True)
    p95 = own[own.rule.eq('p95')].reset_index(drop=True); g5 = own[own.rule.eq('gpd') & np.isclose(own.target.fillna(-1), .05)].reset_index(drop=True)
    if not (len(g1) == len(p95) == len(g5) == 270) or not (g1[keys[:5]].equals(p95[keys[:5]]) and g1[keys[:5]].equals(g5[keys[:5]])):
        raise AssertionError('rule pair alignment')
    pairs = dict(total=len(g1), gpd1_f1_greater=int((g1.f1.to_numpy() > p95.f1.to_numpy()).sum()), p95_f1_greater=int((p95.f1.to_numpy() > g1.f1.to_numpy()).sum()), equal=int((p95.f1.to_numpy() == g1.f1.to_numpy()).sum()))
    delta = g1.f1.to_numpy() - p95.f1.to_numpy()
    pairs.update(median_delta=float(np.median(delta)), min_delta=float(delta.min()), max_delta=float(delta.max()))
    out['ablation_diff_delta'] = {}
    close('delta_range', [delta.min(), delta.max()], [pairs['min_delta'], pairs['max_delta']], 1e-8, 1e-10, out['ablation_diff_delta'])
    wins = {}
    for (arm, dist), idx in g1.groupby(['arm', 'distance']).groups.items():
        idx = list(idx); sel = p95.loc[idx]
        if len(sel) != len(idx):
            raise AssertionError('nonunique ablation pair index')
        wins[f'{arm}:{dist}'] = dict(n=len(idx), gpd1_f1_wins=int((g1.loc[idx].f1.to_numpy() > sel.f1.to_numpy()).sum()), p95_f1_wins=int((sel.f1.to_numpy() > g1.loc[idx].f1.to_numpy()).sum()),
                                    ties=int((sel.f1.to_numpy() == g1.loc[idx].f1.to_numpy()).sum()), pooled_gpd1_f1=float(g1.loc[idx].f1.mean()), pooled_gpd1_fpr=float(g1.loc[idx].fpr.mean()),
                                    pooled_p95_f1=float(sel.f1.mean()), pooled_p95_fpr=float(sel.fpr.mean()), p95_f1_greater_than_gpd5=int((sel.f1.to_numpy() > g5.loc[idx].f1.to_numpy()).sum()), gpd5_f1_greater_than_p95=int((g5.loc[idx].f1.to_numpy() > sel.f1.to_numpy()).sum()), p95_gpd5_ties=int((g5.loc[idx].f1.to_numpy() == sel.f1.to_numpy()).sum()))
    d5 = g1.f1.to_numpy() - g5.f1.to_numpy()
    pairs['gpd1_vs_gpd5'] = dict(total=len(d5), gpd1_greater=int((d5 > 0).sum()), gpd5_greater=int((d5 < 0).sum()), equal=int((d5 == 0).sum()))
    axes = {}
    for geom in ('mahalanobis', 'diagonal', 'euclidean'):
        for arm in ('with_k', 'no_k'):
            g = g1[g1.arm.eq(arm) & g1.distance.eq(geom)]
            if len(g) != 45:
                raise AssertionError('axis subset count')
            ps = g.groupby('seed')[['f1', 'fpr']].mean()
            axes[f'{arm}:{geom}'] = {f: dict(mean=float(ps[f].mean()), sample_sd=float(ps[f].std(ddof=1)), per_seed=[float(v) for v in ps[f]]) for f in ('f1', 'fpr')}
            axes[f'{arm}:{geom}']['pooled_f1'] = float(g.f1.mean()); axes[f'{arm}:{geom}']['pooled_fpr'] = float(g.fpr.mean())
    paired = {}
    main = g1[g1['transform'].eq('log1p') & g1['estimator'].eq('lw') & g1.distance.eq('mahalanobis')]
    for arm in ('with_k', 'no_k'):
        g = main[main.arm.eq(arm)].sort_values('seed')
        paired[arm] = {f: dict(mean=float(g[f].mean()), sample_sd=float(g[f].std(ddof=1)), per_seed=[float(v) for v in g[f]]) for f in ('f1', 'fpr', 'recall', 'precision', 'ap', 'auc', 'threshold', 'alarms')}
    w = main[main.arm.eq('with_k')].set_index('seed').loc[list(SEEDS)]; n = main[main.arm.eq('no_k')].set_index('seed').loc[list(SEEDS)]
    d = w.f1 - n.f1; tt = stats.ttest_rel(w.f1, n.f1)
    paired['paired_t'] = dict(differences=[float(v) for v in d], mean=float(d.mean()), sample_sd=float(d.std(ddof=1)), with_k_higher=int((d > 0).sum()), equal=int((d == 0).sum()), t=float(tt.statistic), p_two_sided=float(tt.pvalue), df=4)
    xis = np.array([v['xi'] for v in thresholds.values()])
    out['maha_ablation'] = dict(passed=True, independent_rows=len(own), stored_rows=len(st), gpd_fits=len(xis), summary_rows=len(stored), ranking_rows=len(ranking),
                                estimator='Replay of the archived estimator (Q90 + strict exceedances + PWM start + three-start Nelder-Mead, then a POST-HOC shape clip to [-.5,5] without rescaling beta). NOT a constrained maximum-likelihood fit; the archived thresholds are reproduced, not re-derived from an optimum.',
                                shape_clipped_lower_bound=int((xis < -.4999).sum()), shape_clipped_upper_bound=int((xis > 4.999).sum()),
                                cells_from_rounded_summary=cells, axes_from_recomputed_raw=axes,
                                paired_from_unrounded_raw=paired, rule_pairs=pairs, direction_by_arm_distance=wins)


def delay_first(labels, flags):
    edges = np.flatnonzero(np.diff(np.r_[0, labels, 0]))
    intervals = [(int(s), int(e)) for s, e in zip(edges, edges[1:]) if labels[s] > 0]
    found = []
    for s, e in intervals:
        hit = np.flatnonzero(flags[s:e])
        if hit.size:
            found.append(int(hit[0]))
    return len(intervals), len(found), float(np.percentile(found, 50)) if found else np.nan


def bucket_audit(out):
    split, a, cal, test = split_data(); labels = split.label.to_numpy()[test]; y = labels > 0
    st = pd.read_csv(ROOT / 'results/bucket_sensitivity/metrics.csv')
    if len(st) != 30:
        raise AssertionError('bucket count')
    out['bucket_diff'] = {}; out['bucket_fit_diff'] = {}
    rows, diffs = {}, {}
    for n in (32, 64, 96, 128, 256):
        for seed in (42, 123, 456):
            with np.load(ROOT / f'results/bucket_sensitivity/rec_n{n}_s{seed}.npz') as z:
                if z.files != ['rec']:
                    raise AssertionError('cache keys')
                rec = z['rec']
            if rec.shape != (730, n) or not np.isfinite(rec).all() or (rec < 0).any():
                raise AssertionError('cache shape/domain')
            if n == 96:
                with np.load(ROOT / f'outputs/drift_control/states_{seed}.npz') as z:
                    old = z['rec']
                diffs[seed] = _diff(rec, old)
                if diffs[seed] != 0.0:
                    raise AssertionError('N96 must exactly match frozen rec')
            score = scores_from_rec(rec, a, 'log1p', 'lw', 'mahalanobis')
            benign = score[cal]; xi, beta, u = gpd_fit(benign)
            p_u = float(np.mean(benign > u))
            gtau = gpd_inverse(xi, beta, u, benign, .01)
            for rule, tau in (('gpd', gtau), ('p95', float(np.quantile(benign, .95)))):
                m = metrics(y, score[test], tau, tables=True); ev, det, med = delay_first(labels, score[test] > tau)
                rows[n, seed, rule] = dict(xi=xi, beta=beta, u=u, p_u=p_u, threshold=tau, events=ev, detected=det, delay_median=med, **m)
    for row in st.itertuples(index=False):
        e = rows.get((row.nodes, row.seed, row.rule))
        if e is None:
            raise AssertionError('bucket lookup')
        for f in ('tn', 'fp', 'fn', 'tp', 'events', 'detected'):
            if int(getattr(row, f)) != int(e[f]):
                raise AssertionError(f'bucket count {row.nodes}/{row.seed}/{row.rule} {f}: recorded {getattr(row,f)}, recomputed {e[f]}')
        # Both rules record the same fitted parameters, so check them once per row.
        for f in ('xi', 'beta', 'u'):
            gpd_param_close('bucket.' + f, e[f], getattr(row, f), f, out['bucket_fit_diff'])
        if row.rule == 'gpd':
            gpd_tau_close('bucket.threshold', e['threshold'], row.threshold, e['xi'], e['beta'], e['p_u'],
                          .01, out['bucket_diff'], out.setdefault('gpd_tau_bound', {}))
        else:
            close('bucket.threshold', [e['threshold']], [row.threshold], 1e-9, 1e-12, out['bucket_diff'])
        for f in ('acc', 'precision', 'recall', 'f1', 'fpr', 'auc', 'ap'):
            close('bucket.' + f, [e[f]], [getattr(row, f)], 2e-8, 1e-10, out['bucket_diff'])
        if pd.isna(row.delay_median) or pd.isna(e['delay_median']):
            if not (pd.isna(row.delay_median) and pd.isna(e['delay_median'])):
                raise AssertionError(f'bucket delay presence mismatch {row.nodes}/{row.seed}/{row.rule}')
        else:
            close('bucket.delay_median', [e['delay_median']], [row.delay_median], 0.0, 0.0, out['bucket_diff'])
        if not (np.isfinite(row.fit_seconds) and row.fit_seconds > 0):
            raise AssertionError('fit seconds invalid')
        if row.nodes == 96:
            close('bucket.cache_max_diff', [float(row.cache_max_diff)], [diffs[row.seed]], 1e-6, 0.0)
        elif not pd.isna(row.cache_max_diff):
            raise AssertionError('non96 maxdiff should be missing')
        if row.rule == 'p95' and not pd.isna(row.target_fpr):
            raise AssertionError('p95 target should be missing')
        if row.rule == 'gpd' and not np.isclose(row.target_fpr, .01):
            raise AssertionError('gpd target')
    summary = pd.read_csv(ROOT / 'results/bucket_sensitivity/summary.csv', header=[0, 1])
    cols = ['f1', 'fpr', 'recall', 'precision', 'ap', 'auc', 'threshold', 'xi']
    agg = pd.DataFrame(rows).T.reset_index(); agg.columns = ['nodes', 'seed', 'rule', *agg.columns[3:]]
    agg = agg.groupby(['nodes', 'rule'])[cols].agg(['mean', 'std']).round(4)
    # Column 0 holds the node count; only the repeated label row is non-numeric there.
    is_label = pd.to_numeric(summary.iloc[:, 0], errors='coerce').isna()
    if int(is_label.sum()) != 1 or list(summary.iloc[0, :2]) != ['nodes', 'rule'] or not is_label.iloc[0]:
        raise AssertionError('unexpected bucket summary header rows')
    summary = summary.loc[~is_label].copy()
    nodes_num = pd.to_numeric(summary.iloc[:, 0]).astype(int)
    if len(summary) != len(agg):
        raise AssertionError(f'bucket summary rows {len(summary)} vs {len(agg)}')
    out['bucket_diff_summary'] = {}
    for key, vals in agg.iterrows():
        m = summary[nodes_num.eq(key[0]) & summary.iloc[:, 1].eq(key[1])]
        if len(m) != 1:
            raise AssertionError('bucket summary key')
        for col in cols:
            for stat in ('mean', 'std'):
                close('bucket_summary', [vals[(col, stat)]], [m[(col, stat)].iloc[0]], 5.001e-5, 0, out['bucket_diff_summary'])
    tb = pd.DataFrame(rows).T.reset_index(); tb.columns = ['nodes', 'seed', 'rule', *tb.columns[3:]]
    axes = {}
    for rule in ('gpd', 'p95'):
        for n in (32, 64, 96, 128, 256):
            g = tb[tb.nodes.eq(n) & tb.rule.eq(rule)]
            axes[f'{rule}:{n}'] = {f: dict(mean=float(g[f].mean()), sample_sd=float(g[f].std(ddof=1))) for f in ('f1', 'fpr', 'recall', 'precision', 'threshold')}
    out['bucket_sensitivity'] = dict(passed=True, caches=15, observations=len(st), n96_withK_rec_max_abs_diff=diffs, fit_seconds_range=[float(st.fit_seconds.min()), float(st.fit_seconds.max())], fit_seconds_note='Recorded historical timing; not independently reproduced and not online latency.', axes_from_recomputed_metrics=axes)


def probe_audit(out):
    split, a, cal, test = split_data()
    pst = pd.read_csv(ROOT / 'results/koopman_mechanism/probe.csv'); mg = pd.read_csv(ROOT / 'results/koopman_mechanism/marginal_normality.csv')
    stored_json = json.loads((ROOT / 'results/koopman_mechanism/summary.json').read_text(encoding='utf8'))
    if len(pst) != 10 or len(mg) != 960 or set(stored_json) != {'scope', 'summary'}:
        raise AssertionError('probe table shape')
    out['probe_diff'] = {}; out['marg_diff'] = {}; out['probe_fit_diff'] = {}
    rows = []; mrows = []
    for arm, prefix in (('with_k', 'states'), ('no_k', 'no_k_states')):
        for seed in SEEDS:
            with np.load(ROOT / f'outputs/drift_control/{prefix}_{seed}.npz') as z:
                rec = z['rec']
            if rec.shape != (730, 96) or not np.isfinite(rec).all() or (rec < 0).any():
                raise AssertionError('probe cache invalid')
            y = np.log1p(rec); cov, w = cov_estimate(y[:a], 'lw')
            centered = y[cal] - y[:a].mean(axis=0)
            d2 = np.einsum('ij,jk,ik->i', centered, np.linalg.inv(cov), centered)
            for node in range(96):
                v = y[cal, node]; sw = stats.shapiro(v)
                mrows.append(dict(arm=arm, seed=seed, node=node, shapiro_w=float(sw.statistic), shapiro_p=float(sw.pvalue), skew=float(stats.skew(v)), excess_kurtosis=float(stats.kurtosis(v))))
            xi, beta, u = gpd_fit(d2)
            sw = stats.shapiro(d2); da = stats.normaltest(d2); ks = stats.kstest(d2, 'chi2', args=(96,))
            rows.append(dict(arm=arm, seed=seed, shrinkage=w, xi=xi, beta=beta, u=u, p_u=float(np.mean(d2 > u)), tau_gpd_1pct=gpd_inverse(xi, beta, u, d2, .01), tau_gpd_5pct=gpd_inverse(xi, beta, u, d2, .05),
                             skew=float(stats.skew(d2)), excess_kurtosis=float(stats.kurtosis(d2)), shapiro_w=float(sw.statistic), shapiro_p=float(sw.pvalue), dagostino_p=float(da.pvalue),
                             d2_mean=float(d2.mean()), d2_sd=float(d2.std(ddof=1)), chi2_96_ref_mean=96.0, chi2_96_ref_sd=float(np.sqrt(192)), ks_chi2_96=float(ks.statistic),
                             q50_over_chi2_median=float(np.median(d2) / stats.chi2.ppf(.5, 96)), q95_over_chi2_q95=float(np.quantile(d2, .95) / stats.chi2.ppf(.95, 96)),
                             frac_gt_chi2_95=float(np.mean(d2 > stats.chi2.ppf(.95, 96))), frac_gt_chi2_99=float(np.mean(d2 > stats.chi2.ppf(.99, 96)))))
    pfields = ['shrinkage', 'xi', 'beta', 'u', 'p_u', 'tau_gpd_1pct', 'tau_gpd_5pct', 'skew', 'excess_kurtosis', 'shapiro_w', 'shapiro_p', 'dagostino_p', 'd2_mean', 'd2_sd', 'chi2_96_ref_mean', 'chi2_96_ref_sd', 'ks_chi2_96', 'q50_over_chi2_median', 'q95_over_chi2_q95', 'frac_gt_chi2_95', 'frac_gt_chi2_99']
    missing = set(pfields) - set(pst.columns)
    if missing:
        raise AssertionError(f'expected probe fields not recorded: {missing}')
    own = pd.DataFrame(rows); lookup = {(r.arm, r.seed): r for r in own.itertuples(index=False)}
    for row in pst.itertuples(index=False):
        e = lookup[getattr(row, 'arm'), row.seed]
        for f in pfields:
            actual, expected = float(getattr(e, f)), float(getattr(row, f))
            if f.endswith('_p'):
                if expected == 0.0:
                    raise AssertionError(f'stored {arm}.{f} underflowed to zero; recomputed {actual}; cannot assert agreement or sign from printed zero')
                else:
                    close('probe.' + f, [actual], [expected], 1e-300, 1e-6, out['probe_diff'])
            elif f in ('xi', 'beta', 'u'):
                gpd_param_close('probe.' + f, actual, expected, f, out['probe_fit_diff'])
            elif f in ('tau_gpd_1pct', 'tau_gpd_5pct'):
                target = .01 if f.endswith('1pct') else .05
                gpd_tau_close('probe.' + f, actual, expected, e.xi, e.beta, e.p_u, target,
                              out['probe_diff'], out.setdefault('gpd_tau_bound', {}))
            else:
                close('probe.' + f, [actual], [expected], 3e-8, 1e-9, out['probe_diff'])
    om = pd.DataFrame(mrows); ml = {(r.arm, r.seed, r.node): r for r in om.itertuples(index=False)}
    for row in mg.itertuples(index=False):
        e = ml[(row.arm, row.seed, row.node)]
        for f in ('shapiro_w', 'shapiro_p', 'skew', 'excess_kurtosis'):
            actual, expected = float(getattr(e, f)), float(getattr(row, f))
            if f == 'shapiro_p' and expected == 0.0:
                if actual != 0.0:
                    raise AssertionError('marginal p underflow mismatch: stored zero, recomputed positive')
                close('marginal.' + f, [actual], [expected], 0.0, 0.0, out['marg_diff'])  # only zero==zero; do not let sign flip pass
            else:
                close('marginal.' + f, [actual], [expected], 1e-300 if f == 'shapiro_p' else 2e-8, 1e-6 if f == 'shapiro_p' else 1e-9, out['marg_diff'])
    if not ((om.shapiro_p < .05).all() and len(om) == 960):
        raise AssertionError('not all 960 marginal tests reject at alpha .05')
    # Any stored p that underflowed to exactly zero was already required above to be
    # zero in the recomputation too. Count both sides so the record shows how many
    # rows carry no usable magnitude on either side.
    zero_stored = int((mg.shapiro_p == 0.0).sum()); zero_actual = int((om.shapiro_p == 0.0).sum())
    if zero_stored != zero_actual:
        raise AssertionError(f'marginal Shapiro underflow rows differ: stored={zero_stored}, recomputed={zero_actual}')
    out.setdefault('marginal_note', {})['shapiro_p_zero_rows'] = zero_stored
    summary = {}
    for arm in ('with_k', 'no_k'):
        g = own[own.arm.eq(arm)]; x = om[om.arm.eq(arm)]
        summary[arm] = {c: dict(mean=float(g[c].mean()), sd=float(g[c].std(ddof=1))) for c in ['shrinkage', 'xi', 'beta', 'u', 'tau_gpd_1pct', 'tau_gpd_5pct', 'skew', 'excess_kurtosis', 'shapiro_w', 'dagostino_p', 'ks_chi2_96', 'd2_mean', 'd2_sd', 'frac_gt_chi2_95', 'frac_gt_chi2_99']}
        gx = g.copy()
        summary[arm].update(marginal_shapiro_rejected=int((x.shapiro_p < .05).sum()), marginal_shapiro_tests=len(x), marginal_max_shapiro_p=float(x.shapiro_p.max()),
                            marginal_w_median=[float(x[x.seed.eq(s)].shapiro_w.median()) for s in SEEDS], marginal_w_min=[float(x[x.seed.eq(s)].shapiro_w.min()) for s in SEEDS],
                            marginal_skew_median=[float(x[x.seed.eq(s)]['skew'].median()) for s in SEEDS], marginal_excess_kurtosis_median=[float(x[x.seed.eq(s)].excess_kurtosis.median()) for s in SEEDS],
                            cv_xi=float(g.xi.std(ddof=1) / g.xi.mean()), cv_tau_1pct=float(g.tau_gpd_1pct.std(ddof=1) / g.tau_gpd_1pct.mean()), cv_tau_5pct=float(g.tau_gpd_5pct.std(ddof=1) / g.tau_gpd_5pct.mean()),
                            p_u_min=float(g.p_u.min()), p_u_max=float(g.p_u.max()), min_tau_gpd_1pct=float(g.tau_gpd_1pct.min()), max_tau_gpd_1pct=float(g.tau_gpd_1pct.max()),
                            min_tau_gpd_5pct=float(g.tau_gpd_5pct.min()), max_tau_gpd_5pct=float(g.tau_gpd_5pct.max()), with_k_higher_count={}, max_shapiro_p=float(g.shapiro_p.max()),
                            per_seed={s: {f: float(g[g.seed.eq(s)][f].iloc[0]) for f in ('shrinkage', 'xi', 'beta', 'u', 'tau_gpd_1pct', 'tau_gpd_5pct', 'skew', 'excess_kurtosis', 'shapiro_w', 'shapiro_p', 'dagostino_p', 'ks_chi2_96', 'd2_mean', 'd2_sd', 'frac_gt_chi2_95', 'frac_gt_chi2_99')} for s in SEEDS})
        for c in ['xi', 'tau_gpd_1pct', 'tau_gpd_5pct', 'skew', 'excess_kurtosis', 'shapiro_w', 'ks_chi2_96']:
            a = own[own.arm.eq('with_k')].sort_values('seed')[c].to_numpy(); b = own[own.arm.eq('no_k')].sort_values('seed')[c].to_numpy()
            if arm == 'with_k':
                summary[arm]['with_k_higher_count'][c] = int((a > b).sum())
    expected = stored_json['summary']; sd = {'mean_sd_cv_max': 0.0, 'p_mean_abs': 0.0}
    for arm in ('with_k', 'no_k'):
        # The archive is authoritative for which keys must agree; this script also
        # records extra diagnostics (per-seed rows, marginal medians) for the report,
        # so only stored keys are required, not set equality.
        missing_keys = set(expected[arm]) - set(summary[arm])
        if missing_keys:
            raise AssertionError(f'stored summary keys not recomputed for {arm}: {sorted(missing_keys)}')
        sd[f'{arm}_extra_keys'] = sorted(set(summary[arm]) - set(expected[arm]))
        for k, exp in expected[arm].items():
            val = summary[arm][k]
            if isinstance(val, dict) and k == 'with_k_higher_count' and not exp and arm == 'no_k':
                continue  # Stored no_k dictionary is empty; directional counts are reported once under with_k.
            if isinstance(exp, dict):
                if set(exp) != set(val):
                    raise AssertionError(f'nested keys {arm}.{k}')
                for name, number in exp.items():
                    if k == 'dagostino_p' and name == 'mean':
                        err = abs(val[name] - number)
                        if err > 2e-37:
                            raise AssertionError(f'D Agostino p mean abs diff {err}')
                        sd['p_mean_abs'] = max(sd['p_mean_abs'], err)
                    elif k in ('xi', 'beta', 'tau_gpd_1pct', 'tau_gpd_5pct'):
                        # Means of values that each carry the estimator stop envelope.
                        close(f'summary.{arm}.{k}.{name}', [val[name]], [number], 2e-6, 1e-7, sd)
                    else:
                        close(f'summary.{arm}.{k}.{name}', [val[name]], [number], 1e-300 if k.endswith('_p') else 2e-8, 1e-6 if k.endswith('_p') else 1e-8, sd)
            elif isinstance(val, (int, np.integer)):
                if int(val) != int(exp):
                    raise AssertionError(f'count mismatch {arm}.{k}: {val} != {exp}')
            else:
                close(f'summary.{arm}.{k}', [val], [exp], 1e-300, 1e-8 if k.endswith('_p') else 1e-7, sd)
    out['koopman_mechanism'] = dict(passed=True, probe_rows=len(pst), marginal_tests=len(mg), all_marginal_p_below_005=True, summary_diff=sd, recomputed=summary, caution='Descriptive calibration-only diagnostics, same-data retraining, n=5 seeds one dataset, no CI or independent samples.')


def figures_audit(out):
    from PIL import Image
    names = ['fig4_1_mechanism_diagnostics.png', 'fig5_1_route_a_architecture.png', 'fig6_1_main_threshold_operating_points.png', 'fig6_2_distance_arm_ablation.png', 'fig6_3_bucket_sensitivity.png']
    result = {}
    for name in names:
        p = ROOT / 'results/route_a' / name; raw = p.read_bytes()
        if raw[:8] != b'\x89PNG\r\n\x1a\n':
            raise AssertionError('bad PNG signature ' + name)
        width, height = int.from_bytes(raw[16:20], 'big'), int.from_bytes(raw[20:24], 'big')
        offset = 8; chunks = 0
        while offset < len(raw):
            ln = int.from_bytes(raw[offset:offset + 4], 'big'); tag = raw[offset + 4:offset + 8]; payload = raw[offset + 8:offset + 8 + ln]
            crc = int.from_bytes(raw[offset + 8 + ln:offset + 12 + ln], 'big')
            if __import__('zlib').crc32(tag + payload) & 0xffffffff != crc:
                raise AssertionError('PNG CRC ' + name)
            offset += 12 + ln; chunks += 1
        if tag != b'IEND' or offset != len(raw):
            raise AssertionError('PNG trailer ' + name)
        with Image.open(p) as im:
            im.load()
            if im.size != (width, height) or im.mode not in ('RGB', 'RGBA'):
                raise AssertionError('PNG decode ' + name)
            rgba = np.asarray(im.convert('RGBA')); visible = (rgba[..., 3] > 0) & np.any(rgba[..., :3] < 250, axis=2); yy, xx = np.nonzero(visible)
            bbox = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
            margins = [bbox[0], bbox[1], width - bbox[2], height - bbox[3]]
            if not len(xx) or min(margins) < 4 or np.mean(visible) < .005:
                raise AssertionError('suspicious figure ink bounds ' + name)
            result[name] = dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), width=width, height=height, png_chunks=chunks, nonwhite_bbox_xyxy=bbox, edge_margins_px=margins, ink_fraction=float(np.mean(visible)))
    out['figures'] = dict(passed=True, pngs=result, visual_review=False, scope='PNG integrity and raster bounds only. Axes recorded numerically from CSV; no OCR or visual/rendering review of labels or aesthetics. fig4_1 right panel: per-arm five-seed tau@1% bars with CV annotations.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default=str(ROOT / 'results/route_a/verification.json'))
    args = parser.parse_args()
    out = dict(schema=1, scope=('Post-hoc frozen-artifact numerical reconciliation, not retraining and not independent data; no visual review. '
                                'GPD numbers are recomputed by replaying the archived estimator: Q90 threshold, strict exceedances, PWM start, three-start Nelder-Mead at '
                                'finite tolerance, then a post-hoc shape clip that does not rescale beta. Agreement therefore shows the archives are reproducible, NOT that the '
                                'archived shapes are constrained maximum-likelihood estimates. Threshold tolerances are first-order propagated from the floating-point stop '
                                'envelope between two implementations of the same algorithm; that envelope is empirical, not a proven error bound.'),
              python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=__import__('scipy').__version__, sklearn=__import__('sklearn').__version__)
    evt_audit(out); ab_audit(out); bucket_audit(out); probe_audit(out); figures_audit(out)
    out['passed'] = True
    out['gpd_fit_calls'] = dict(GPD_CLIP)
    files = ['results/evt_calibration/metrics.csv', 'results/evt_calibration/gpd_fits.csv', 'results/maha_ablation/metrics.csv', 'results/maha_ablation/summary.csv', 'results/maha_ablation/ranking.csv', 'results/bucket_sensitivity/metrics.csv', 'results/koopman_mechanism/probe.csv', 'results/koopman_mechanism/marginal_normality.csv', 'results/koopman_mechanism/summary.json']
    out['input_sha256'] = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    print(json.dumps({k: out[k]['passed'] for k in ('evt_calibration', 'maha_ablation', 'bucket_sensitivity', 'koopman_mechanism', 'figures')}))


if __name__ == '__main__':
    main()
