"""Temporal-split study for the route-A main detector on CIC-IDS-2017.

All flows of the eight raw TrafficLabelling CSVs are used (no row subsampling).
Protocols (thresholds use benign calibration windows only):
  A  fit      : Monday + Tuesday, benign-flow view (975 windows of 60 s)
     calibr.  : Wednesday pure-benign windows, first 4 dropped
     test     : Thursday + Friday, all flows, first 4 windows of each day dropped
  B  LODO     : for each held-out day D, fit on the benign-flow view of the three
                earliest remaining days, calibrate on pure-benign windows of the
                latest remaining day, test on D.  Monday has no attack windows, so
                its fold reports FPR only (F1/AUC/AP undefined -> NaN).

The neural encoder, graph, score transform, covariance estimator, GPD fitter and
both threshold rules are exactly those of route_a_baselines.py.  Every seed is
trained from scratch for every (protocol, fold).

Outputs (suffix by protocol set run):
  results/temporal_split/temporal_matrix_<AB>.csv   per seed x fold x rule x scope
  results/temporal_split/temporal_stats_<AB>.csv    aggregates with bootstrap CIs
  results/temporal_split/temporal_summary_<AB>.json aggregates, paired tests, config
  results/temporal_split/scores_<AB>.csv            per-window scores for audits
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf
from scipy import stats

from data.cic_temporal import (DAY_ORDER, ID_LABEL, RAW_DEFAULT, SECONDS, WARMUP,
                               load_all)
from baselines.gnn_ae import GraphAE
from route_a_baselines import bootstrap_ci, gpd_tau
from evaluate.study_metrics import detection

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/temporal_split'
SEEDS = [42, 123, 456, 789, 1024]
EPOCHS = 50
TARGET = 0.01
QUANTILE = 0.95
BOOTSTRAP_SEED, BOOTSTRAP_B = 20261222, 10000
EXPLORATORY = ROOT / 'results/route_a/baseline_matrix.csv'


def main_score(rec, nfit):
    """Route-A main score. Copy of route_a_baselines.route_a_main_score with the
    covariance fitted ONLY on the fit rows y[:nfit] (same as the original: the
    mean and covariance both use y[:nfit])."""
    y = np.log1p(np.asarray(rec, float))
    if not np.isfinite(y).all():
        raise FloatingPointError('non-finite reconstruction energies')
    lw = LedoitWolf().fit(y[:nfit])
    d = y - y[:nfit].mean(axis=0)
    return np.einsum('ij,jk,ik->i', d, np.linalg.inv(lw.covariance_), d)


def protocol_specs():
    a = dict(protocol='A', fold='A', fit_days=['Monday', 'Tuesday'], cal_day='Wednesday',
             test_days=['Thursday', 'Friday'])
    b = []
    for d in DAY_ORDER:
        ref = [x for x in DAY_ORDER if x != d]
        # fit = the three earliest remaining days; calibration = latest remaining day
        # that has pure-benign windows with >= 50 usable rows; test = held-out day.
        b.append(dict(protocol='B', fold=d, fit_days=ref[:3], cal_day=ref[3], test_days=[d]))
    return [a] + b


def build(spec, days):
    fit_X = np.concatenate([days[d].X_benign for d in spec['fit_days']], axis=0)
    adj = np.zeros_like(days[spec['fit_days'][0]].adj_benign)
    for d in spec['fit_days']:
        adj = adj + days[d].adj_benign
    cal = days[spec['cal_day']]
    cal_idx = np.flatnonzero(cal.pure_benign)[WARMUP:]
    if len(cal_idx) < 50:
        raise ValueError(f'{spec}: too few calibration windows ({len(cal_idx)})')
    mu = fit_X.mean(axis=(0, 1))
    sd = fit_X.std(axis=(0, 1))
    sd = np.where(sd > 1e-8, sd, 1.0)

    def norm(x):
        return ((x - mu) / sd).astype(np.float32)

    fit_s = norm(fit_X)
    cal_s = norm(cal.X_benign[cal_idx])
    parts = [fit_s, cal_s]
    slices, offset = {}, len(fit_s) + len(cal_s)
    for d in spec['test_days']:
        dd = days[d]
        idx = np.arange(len(dd.grid))[WARMUP:]
        parts.append(norm(dd.X_all[idx]))
        slices[d] = (offset, offset + len(idx), idx)
        offset += len(idx)
    X = np.concatenate(parts, axis=0)
    A = np.log1p(adj + adj.T) + np.eye(adj.shape[0])
    scale = A.sum(axis=1) ** -0.5
    A = (scale[:, None] * A * scale[None, :]).astype(np.float32)
    if not (np.isfinite(X).all() and np.isfinite(A).all()):
        raise FloatingPointError(f'{spec}: non-finite input')
    if not np.allclose(A, A.T, atol=1e-6):
        raise AssertionError('adjacency not symmetric')
    return dict(X=X, A=A, nfit=len(fit_s), cal_slice=slice(len(fit_s), len(fit_s) + len(cal_s)),
                cal_idx=cal_idx, test_slices=slices, n_fit=len(fit_s), n_cal=len(cal_s),
                mu=mu, sd=sd)


def detect(y, score, tau):
    if np.sum(y > 0) == 0:
        flag = score > tau
        n = len(y)
        tn, fp = int((~flag).sum()), int(flag.sum())
        nan = float('nan')
        return dict(tn=tn, fp=fp, fn=0, tp=0, acc=tn / max(n, 1), precision=nan, recall=nan,
                    f1=nan, fpr=fp / max(fp + tn, 1), auc=nan, ap=nan, events=0, detected=0,
                    delay_median=None)
    return detection(y, score, tau)


def run_one(spec, days, seed):
    buf = build(spec, days)
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    model = GraphAE(buf['A'], buf['X'].shape[-1], device='cuda', epochs=EPOCHS).fit(buf['X'][:buf['nfit']])
    xt = model.tensor(buf['X'])
    with torch.no_grad():
        z, _ = model(xt)
        rec = (model.decoder(z) - xt).square().mean(-1).cpu().numpy().astype(float)
    elapsed = time.perf_counter() - t0
    if rec.shape != buf['X'].shape[:2] or not np.isfinite(rec).all():
        raise AssertionError('bad reconstruction energies')
    score = main_score(rec, buf['nfit'])
    if score.shape[0] != buf['X'].shape[0] or not np.isfinite(score).all():
        raise AssertionError('bad window scores')
    cal_scores = score[buf['cal_slice']]
    # Thresholds: benign calibration windows only.
    tau_p95 = float(np.quantile(cal_scores, QUANTILE))
    tau_gpd, extra = gpd_tau(cal_scores, TARGET)
    rules = {'p95': (tau_p95, {}), 'gpd1': (tau_gpd, extra)}
    test_y = {d: days[d].labels[idx] for d, (_, _, idx) in buf['test_slices'].items()}  # 0 = benign, >0 = attack id
    test_sc = {d: score[a:b] for d, (a, b, _) in buf['test_slices'].items()}
    scopes = {}
    if len(spec['test_days']) > 1:
        scopes['pooled'] = (np.concatenate([test_y[d] for d in spec['test_days']]),
                            np.concatenate([test_sc[d] for d in spec['test_days']]))
        for d in spec['test_days']:
            scopes[d] = (test_y[d], test_sc[d])
    else:
        d = spec['test_days'][0]
        scopes[d] = (test_y[d], test_sc[d])
    rows = []
    for rule, (tau, ex) in rules.items():
        for scope, (y, sc) in scopes.items():
            det = detect(y, sc, tau)
            rows.append(dict(protocol=spec['protocol'], fold=spec['fold'], seed=seed, rule=rule,
                             scope=scope, tau=float(tau), **ex, **det))
    # per-window score rows (calibration + test rows only; fit rows omitted)
    score_rows = []
    dd = days[spec['cal_day']]
    for k, i in enumerate(buf['cal_idx']):
        score_rows.append(dict(protocol=spec['protocol'], fold=spec['fold'], seed=seed, part='calibration',
                               day=spec['cal_day'], index=int(i), wall_clock=dd.clock(int(i)), label='BENIGN',
                               attack_flows=0, score=float(score[buf['nfit'] + k])))
    for d, (a, b, idx) in buf['test_slices'].items():
        dd = days[d]
        for k, i in enumerate(idx):
            score_rows.append(dict(protocol=spec['protocol'], fold=spec['fold'], seed=seed, part=f'test:{d}',
                                   day=d, index=int(i), wall_clock=dd.clock(int(i)),
                                   label=ID_LABEL.get(int(dd.labels[int(i)]), 'BENIGN'),
                                   attack_flows=int(dd.attack_flows[int(i)]), score=float(score[a + k])))
    return rows, score_rows, dict(sizes=(buf['n_fit'], buf['n_cal'], buf['X'].shape[0]),
                                  elapsed=elapsed, tau_p95=tau_p95, tau_gpd=tau_gpd)


def clean(v):
    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
        return None
    return v


def sanitize(o):
    if isinstance(o, dict):
        return {k: sanitize(v) for k, v in o.items()}
    if isinstance(o, list):
        return [sanitize(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (float, np.floating)):
        return clean(float(o))
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def aggregate(df, rng):
    metrics = ['f1', 'fpr', 'recall', 'precision', 'auc', 'ap', 'tp', 'fp', 'fn', 'events', 'detected']
    agg = []
    for (proto, fold, rule, scope), g in df.groupby(['protocol', 'fold', 'rule', 'scope']):
        g = g.sort_values('seed')
        e = dict(protocol=proto, fold=fold, rule=rule, scope=scope, n_seeds=len(g))
        for k in metrics:
            v = g[k].to_numpy(float)
            valid = np.isfinite(v)
            if valid.sum() == 0:
                e[f'{k}_mean'] = np.nan
                e[f'{k}_sd'] = np.nan
                continue
            e[f'{k}_mean'] = float(v[valid].mean())
            if k in ('tp', 'fp', 'fn', 'events', 'detected'):
                e[f'{k}_mean'] = float(v[valid].mean())
            e[f'{k}_sd'] = float(v[valid].std(ddof=1)) if valid.sum() > 1 else np.nan
            if k in ('f1', 'fpr') and valid.sum() > 1:
                lo, hi = bootstrap_ci(v[valid], rng)
                e[f'{k}_ci95_lo'], e[f'{k}_ci95_hi'] = lo, hi
        for col in ('xi', 'beta', 'tau'):
            v = g[col].to_numpy(float) if col in g.columns else np.array([np.nan])
            valid = np.isfinite(v)
            e[f'{col}_mean'] = float(v[valid].mean()) if valid.any() else np.nan
        agg.append(e)
    return pd.DataFrame(agg)


def paired(df, rng):
    piv_f1 = df.pivot_table(index=['protocol', 'fold', 'scope', 'seed'], columns='rule', values='f1').reset_index()
    piv_fpr = df.pivot_table(index=['protocol', 'fold', 'scope', 'seed'], columns='rule', values='fpr').reset_index()
    gains = []
    for (proto, fold, scope), g in piv_f1.groupby(['protocol', 'fold', 'scope']):
        g = g.sort_values('seed')
        gf = piv_fpr[(piv_fpr.protocol == proto) & (piv_fpr.fold == fold) & (piv_fpr.scope == scope)].sort_values('seed')
        d = (g['gpd1'] - g['p95']).to_numpy(float)
        dfp = (gf['gpd1'] - gf['p95']).to_numpy(float)
        if not np.isfinite(d).any():
            gains.append(dict(protocol=proto, fold=fold, scope=scope, gain_f1_mean=None,
                              gain_fpr_mean=float(dfp.mean()), note='no attack windows: F1 undefined'))
            continue
        sd = float(d.std(ddof=1)) if len(d) > 1 else float('nan')
        tt = stats.ttest_rel(g['gpd1'].to_numpy(float), g['p95'].to_numpy(float)) if len(d) > 1 else None
        lo, hi = bootstrap_ci(d, rng) if len(d) > 1 else (float('nan'), float('nan'))
        gains.append(dict(protocol=proto, fold=fold, scope=scope, gain_f1_mean=float(d.mean()),
                          gain_f1_sd=sd,
                          gain_f1_ci95_lo=lo, gain_f1_ci95_hi=hi,
                          t=float(tt.statistic) if tt is not None else None,
                          p=float(tt.pvalue) if tt is not None else None,
                          cohen_dz=float(d.mean() / sd) if sd and np.isfinite(sd) and sd > 0 else None,
                          wins=int((d > 0).sum()), losses=int((d < 0).sum()), ties=int((d == 0).sum()),
                          gain_fpr_mean=float(dfp.mean()), gain_fpr_sd=float(dfp.std(ddof=1)),
                          f1_gpd1=[float(x) for x in g['gpd1']], f1_p95=[float(x) for x in g['p95']],
                          fpr_gpd1=[float(x) for x in gf['gpd1']], fpr_p95=[float(x) for x in gf['p95']],
                          seeds=[int(x) for x in g['seed']]))
    return gains


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else 'AB'
    if which not in ('A', 'B', 'AB'):
        raise SystemExit('usage: temporal_split.py [A|B|AB]')
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    days = load_all(RAW_DEFAULT)
    load_seconds = time.perf_counter() - t0
    print(f'loaded {sum(len(d.grid) for d in days.values())} windows in {load_seconds:.1f}s', flush=True)

    meta_rows = []
    for name, d in days.items():
        for i in range(len(d.grid)):
            top = sorted(d.subtypes[i].items(), key=lambda kv: (-kv[1], kv[0]))
            meta_rows.append(dict(day=name, index=i, wall_clock=d.clock(i), epoch_s=int(d.grid[i]),
                                  flows=int(d.flows[i]), attack_flows=int(d.attack_flows[i]),
                                  label=ID_LABEL.get(int(d.labels[i]), 'BENIGN'),
                                  subtypes=';'.join(f'{k}:{v}' for k, v in top)))
    pd.DataFrame(meta_rows).to_csv(OUT / 'windows.csv', index=False)
    day_summary = {}
    for name, d in days.items():
        atk = d.labels > 0
        day_summary[name] = dict(windows=int(len(d.grid)), flows=int(d.flows.sum()),
                                 attack_flows=int(d.attack_flows.sum()),
                                 attack_windows=int(atk.sum()), pure_benign_windows=int(d.pure_benign.sum()),
                                 first=d.clock(0), last=d.clock(len(d.grid) - 1),
                                 subtypes=d.subtype_names, files=d.files)
    (OUT / 'day_summary.json').write_text(json.dumps(day_summary, indent=1), encoding='utf8')

    specs = [s for s in protocol_specs() if s['protocol'] in which]
    rows, score_rows, fit_log = [], [], []
    for spec in specs:
        for seed in SEEDS:
            r, sr, diag = run_one(spec, days, seed)
            rows.extend(r)
            score_rows.extend(sr)
            fit_log.append(dict(protocol=spec['protocol'], fold=spec['fold'], seed=seed,
                                fit_days=spec['fit_days'], cal_day=spec['cal_day'], test_days=spec['test_days'],
                                fit_windows=diag['sizes'][0], cal_windows=diag['sizes'][1],
                                evaluated_rows=diag['sizes'][2], seconds=diag['elapsed'],
                                tau_p95=diag['tau_p95'], tau_gpd=diag['tau_gpd']))
            print(f"{spec['protocol']}/{spec['fold']} seed {seed}: {diag['elapsed']:.1f}s  "
                  f"tau_gpd={diag['tau_gpd']:.4g} tau_p95={diag['tau_p95']:.4g}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / f'temporal_matrix_{which}.csv', index=False)
    pd.DataFrame(score_rows).to_csv(OUT / f'scores_{which}.csv', index=False)
    print('matrix', df.shape, list(df.columns))

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    agg_df = aggregate(df, rng)
    agg_df.to_csv(OUT / f'temporal_stats_{which}.csv', index=False)
    gains = paired(df, rng)

    # Reference: exploratory equidistant-sampling matrix (route-A main, same code).
    ref = pd.read_csv(EXPLORATORY)
    ref = ref[ref.method == 'route_a_main']
    ref_summary = {}
    for label, sub in [('all20', ref), ('prereg5', ref[ref.seed.isin(SEEDS)])]:
        ref_summary[label] = {}
        for rule, g in sub.groupby('rule'):
            ref_summary[label][rule] = dict(n=int(len(g)), f1_mean=float(g.f1.mean()), f1_sd=float(g.f1.std(ddof=1)),
                                            fpr_mean=float(g.fpr.mean()), fpr_sd=float(g.fpr.std(ddof=1)),
                                            recall_mean=float(g.recall.mean()), precision_mean=float(g.precision.mean()),
                                            auc_mean=float(g.auc.mean()), ap_mean=float(g.ap.mean()))

    summary = dict(
        generated_by='temporal_split.py', which=which,
        config=dict(seeds=SEEDS, epochs=EPOCHS, target_gpd=TARGET, quantile_p95=QUANTILE, warmup=WARMUP,
                    seconds=SECONDS, nodes=96, raw_root=RAW_DEFAULT, torch=str(torch.__version__),
                    device='cuda', encoder='GraphAE(32,16) as route_a_baselines.main_rec',
                    score='log1p -> fit-only LedoitWolf mean/cov -> squared Mahalanobis',
                    rules=['p95: empirical Q0.95 of benign calibration scores',
                           'gpd1: GPD Q90 tail on benign calibration scores, target FPR 1%']),
        load_seconds=round(load_seconds, 1), day_summary=day_summary, fit_log=fit_log,
        aggregate=agg_df.to_dict('records'), gains=gains, exploratory_reference=ref_summary,
        notes=[
            'Temporal protocol uses all flows of the eight CSVs; the exploratory pipeline subsampled 20,000 rows per file by row position.',
            'Protocol A: fit = Monday+Tuesday benign-flow view; calibration = Wednesday pure-benign windows; test = Thursday+Friday all flows.',
            'Protocol B: each held-out day is tested with the three earliest remaining days for fit and pure-benign windows of the latest remaining day for calibration (Monday fold: fit Tue+Wed+Thu, calibrate Fri).',
            'Monday contains no attack flows: its LODO fold reports FPR only; F1/AUC/AP are undefined.',
            'Seeds are training seeds only; calibration thresholds come from benign windows of the training period.',
        ])
    (OUT / f'temporal_summary_{which}.json').write_text(json.dumps(sanitize(summary), indent=1, ensure_ascii=False), encoding='utf8')
    print('total %.1fs' % (time.perf_counter() - t0))
    print(agg_df[['protocol', 'fold', 'rule', 'scope', 'f1_mean', 'f1_sd', 'fpr_mean', 'recall_mean', 'auc_mean']].to_string(index=False))


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    main()
