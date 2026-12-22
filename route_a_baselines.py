"""Baseline matrix under the route-A evaluation protocol.

Every method is scored on the SAME windows, calibrated on the SAME 94 benign
calibration windows, and evaluated on the SAME 239 test windows under BOTH
threshold rules (empirical P95 and frozen GPD at target FPR 1%). The comparison
therefore isolates the scoring method, not the operating point.

OCSVM returns strictly negative scores and gpd_fit_excesses filters to x>0.
GPD exceedances above the calibration Q90 are invariant to an additive shift,
so a recorded constant is added before the frozen fitter and subtracted from
the resulting threshold. This is an exact affine re-expression (asserted on
the recovered u), not an approximation, and no method's score ordering or
threshold rule changes.

Outputs:
  results/route_a/baseline_matrix.csv        per seed x method x rule
  results/route_a/baseline_matrix_summary.json  aggregates, paired tests, checks
"""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import LedoitWolf

from data.split import prepare
from baselines import fit_all
from evaluate.study_metrics import detection, gpd_fit_excesses, gpd_threshold_from_fpr

ROOT = Path(__file__).resolve().parent
SEEDS = [42, 123, 456, 789, 1024]
METHODS = ['full', 'iforest', 'ocsvm', 'lstm_ae', 'gnn_ae', 'dmd', 'no_graph', 'latent_dmd']
MAIN = 'route_a_main'          # with-K rec, log1p, fit-only Ledoit-Wolf, squared Mahalanobis
RAW = r'E:\datasets\CIC-IDS-2017\TrafficLabelling'
OUT = ROOT / 'outputs/route_a_baselines'
RES = ROOT / 'results/route_a'
DRIFT = ROOT / 'outputs/drift_control'
TARGET, QUANTILE, EPOCHS = 0.01, 0.95, 50


def gpd_tau(benign, target):
    """Frozen GPD threshold on the original score scale (shift-invariant)."""
    b = np.asarray(benign, float)
    if not np.isfinite(b).all():
        raise ValueError('nonfinite calibration scores')
    lo = float(b.min())
    shift = -lo + 1e-9 if lo <= 0 else 0.0
    shifted = b + shift
    xi, beta, u = gpd_fit_excesses(shifted)
    tau = gpd_threshold_from_fpr(xi, beta, u, shifted, target)
    u_orig = float(np.quantile(b, 0.90))
    if abs((u - shift) - u_orig) > 1e-9 * max(1.0, abs(u_orig)):
        raise AssertionError('shift bookkeeping failed: u did not recover on original scale')
    return float(tau - shift), dict(xi=float(xi), beta=float(beta), u=float(u - shift),
                                   shift=float(shift), p_u=float(np.mean(b > u_orig)))


def route_a_main_score(rec, nfit):
    y = np.log1p(np.asarray(rec, float))
    lw = LedoitWolf().fit(y[:nfit])
    d = y - y[:nfit].mean(axis=0)
    return np.einsum('ij,jk,ik->i', d, np.linalg.inv(lw.covariance_), d)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, order-preserving."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(running, 1.0)
    return adj


def main():
    t_start = time.perf_counter()
    RES.mkdir(parents=True, exist_ok=True)
    data = prepare(RAW, OUT, 20000, 60, 96)
    X, adj = data['X'], data['adj']
    nfit, ntrain = int(data['nfit']), int(data['ntrain'])
    labels = np.asarray(data['labels'])
    val = slice(nfit + 4, ntrain)          # 94 benign calibration windows
    test = slice(ntrain + 4, None)         # 239 test windows
    y = labels[test] > 0
    if y.sum() == 0 or y.all():
        raise AssertionError('test labels must contain both classes')
    # Protocol identity: the window table must equal the frozen V1 split.
    mine = pd.read_csv(OUT / 'split.csv')
    frozen = pd.read_csv(ROOT / 'outputs/cic/split.csv')
    split_identical = bool(mine.equals(frozen))
    if not split_identical:
        raise AssertionError('window split differs from frozen outputs/cic/split.csv')

    rows = []
    fit_seconds = {}
    for seed in SEEDS:
        t0 = time.perf_counter()
        m = fit_all(X, adj, nfit, 'cuda', seed, EPOCHS)
        fit_seconds[seed] = time.perf_counter() - t0
        with np.load(DRIFT / f'states_{seed}.npz') as z:
            rec = z['rec']
        if rec.shape != X.shape[:2]:
            raise AssertionError('rec cache shape mismatch')
        scores = dict(m['scores'])
        scores[MAIN] = route_a_main_score(rec, nfit)
        for name, sc in scores.items():
            sc = np.asarray(sc, float)
            if sc.shape != (len(X),) or not np.isfinite(sc).all():
                raise AssertionError(f'bad score array for {name}/{seed}')
            benign = sc[val]
            for rule, tau, extra in (
                    ('p95', float(np.quantile(benign, QUANTILE)), {}),
                    ('gpd1', *gpd_tau(benign, TARGET))):
                det = detection(labels[test], sc[test], tau)
                rows.append(dict(seed=seed, method=name, rule=rule, **extra, **det))
        print(f'seed {seed} done in {fit_seconds[seed]:.1f}s', flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RES / 'baseline_matrix.csv', index=False)

    metrics = ['f1', 'fpr', 'recall', 'precision', 'ap', 'auc']
    agg = {}
    for (method, rule), g in df.groupby(['method', 'rule']):
        agg.setdefault(method, {})[rule] = {f'{k}_{s}': float(v) for k in metrics
                                            for s, v in (('mean', g[k].mean()), ('sd', g[k].std(ddof=1)))}

    # Paired comparison: route-A main vs each baseline, at the same GPD@1% rule.
    pivot = df.pivot_table(index='seed', columns=['method', 'rule'], values='f1')
    main_gpd = pivot[(MAIN, 'gpd1')].loc[SEEDS]
    paired = {}
    base_names = [b for b in METHODS if (b, 'gpd1') in pivot.columns]
    pvals = []
    for b in base_names:
        base_gpd = pivot[(b, 'gpd1')].loc[SEEDS]
        tt = stats.ttest_rel(main_gpd.to_numpy(), base_gpd.to_numpy())
        paired[b] = dict(mean_diff=float((main_gpd - base_gpd).mean()),
                         t=float(tt.statistic), p=float(tt.pvalue),
                         main_f1=[float(v) for v in main_gpd],
                         baseline_f1=[float(v) for v in base_gpd])
        pvals.append(float(tt.pvalue))
    for b, p in zip(base_names, holm(pvals)):
        paired[b]['p_holm'] = float(p)
        paired[b]['significant_005'] = bool(p < 0.05)

    # Cross-checks against frozen artifacts (pipeline validation, not acceptance).
    v1 = pd.read_csv(ROOT / 'results/cic/main.csv')
    v1_diff = {}
    for b in ['full', 'iforest', 'ocsvm', 'lstm_ae', 'gnn_ae', 'dmd']:
        for seed in (42, 123, 456):
            mine_f1 = float(df[(df.method == b) & (df.rule == 'p95') & (df.seed == seed)].f1.iloc[0])
            frozen_f1 = float(v1[(v1.method == b) & (v1.seed == seed)].f1.iloc[0])
            v1_diff[f'{b}/{seed}'] = dict(mine=mine_f1, frozen=frozen_f1, abs_diff=abs(mine_f1 - frozen_f1))
    evt = pd.read_csv(ROOT / 'results/evt_calibration/metrics.csv')
    evt_main = evt[(evt.score == 'maha_lw') & (evt.calibrator.isin(['gpd', 'pctl']))]
    main_diff = {}
    for seed in SEEDS:
        for rule, cal, par in (('gpd1', 'gpd', 0.01), ('p95', 'pctl', 0.95)):
            mine_f1 = float(df[(df.method == MAIN) & (df.rule == rule) & (df.seed == seed)].f1.iloc[0])
            ref = evt_main[(evt_main.seed == seed) & (evt_main.calibrator == cal) & np.isclose(evt_main.param, par)]
            frozen_f1 = float(ref.f1.iloc[0])
            main_diff[f'{seed}/{rule}'] = dict(mine=mine_f1, frozen=frozen_f1, abs_diff=abs(mine_f1 - frozen_f1))

    summary = dict(
        protocol=dict(calibration_windows=int(ntrain - nfit - 4), test_windows=int(len(X) - test.start),
                      test_attacks=int(y.sum()), seeds=SEEDS, rules={'p95': QUANTILE, 'gpd1': TARGET},
                      epochs=EPOCHS, device='cuda', split_identical_to_frozen_v1=split_identical,
                      gpd_shift_note='OCSVM scores are strictly negative; a constant shift makes them positive '
                                     'before the frozen fitter. Q90 exceedances are shift-invariant and the '
                                     'recovered u is asserted against the unshifted quantile, so GPD parameters '
                                     'and the unshifted threshold are exact, not approximate.'),
        runtime_seconds=round(time.perf_counter() - t_start, 1),
        fit_seconds_per_seed={str(k): round(v, 1) for k, v in fit_seconds.items()},
        rows=int(len(df)), by_method_rule=agg,
        paired_vs_route_a_main_at_gpd1=paired,
        v1_p95_crosscheck=v1_diff, v1_p95_max_abs_diff=max(v['abs_diff'] for v in v1_diff.values()),
        route_a_main_crosscheck_vs_evt=main_diff,
        route_a_main_max_abs_diff=max(v['abs_diff'] for v in main_diff.values()),
        caution='Exploratory on the already-inspected Friday test segment; the main score was selected on this '
                'test set. Significance here is within-seed pairing on one dataset, not sealed confirmation.',
    )
    (RES / 'baseline_matrix_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf8')

    print('\n=== F1 mean+-sd (5 seeds) ===')
    for method in [MAIN] + METHODS:
        for rule in ('gpd1', 'p95'):
            if method in agg and rule in agg[method]:
                a = agg[method][rule]
                print('%-14s %-5s F1 %.4f+-%.4f  FPR %.4f+-%.4f' %
                      (method, rule, a['f1_mean'], a['f1_sd'], a['fpr_mean'], a['fpr_sd']))
    print('\n=== paired vs route A main at GPD@1% ===')
    for b in base_names:
        p = paired[b]
        print('%-14s diff %+.4f  t %+.2f  p %.2e  Holm %.2e  sig=%s' %
              (b, p['mean_diff'], p['t'], p['p'], p['p_holm'], p['significant_005']))
    print('\nv1 p95 crosscheck max |diff| = %.3e ; route A main vs evt max |diff| = %.3e' %
          (summary['v1_p95_max_abs_diff'], summary['route_a_main_max_abs_diff']))
    print('total %.1fs' % summary['runtime_seconds'])


if __name__ == '__main__':
    main()
