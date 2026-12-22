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
  results/route_a/baseline_matrix_stats.csv  mean/sd/bootstrap-CI per method x rule
  results/route_a/baseline_matrix_summary.json  aggregates, paired tests, checks
"""
from pathlib import Path
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.covariance import LedoitWolf

from data.split import prepare
from baselines import fit_all
from baselines.gnn_ae import GraphAE
from evaluate.study_metrics import detection, gpd_fit_excesses, gpd_threshold_from_fpr

ROOT = Path(__file__).resolve().parent
PREREG_SEEDS = [42, 123, 456, 789, 1024]   # the five seeds frozen in docs/preregistration.md
EXTRA_SEEDS = list(range(1, 16))            # added 2026-12-22 for tighter exploratory statistics
SEEDS = PREREG_SEEDS + EXTRA_SEEDS
METHODS = ['full', 'iforest', 'ocsvm', 'lstm_ae', 'gnn_ae', 'dmd', 'no_graph', 'latent_dmd']
MAIN = 'route_a_main'          # with-K rec, log1p, fit-only Ledoit-Wolf, squared Mahalanobis
RAW = r'E:\datasets\CIC-IDS-2017\TrafficLabelling'
OUT = ROOT / 'outputs/route_a_baselines'
RES = ROOT / 'results/route_a'
DRIFT = ROOT / 'outputs/drift_control'
TARGET, QUANTILE, EPOCHS = 0.01, 0.95, 50
BOOTSTRAP_SEED, BOOTSTRAP_B = 20261222, 10000
# Methods whose score is a deterministic function of the fit data only
# (OCSVM: convex QP; DMD: closed-form truncated SVD). Re-seeding them does not
# change their scores, so a t-test over seeds is not defined.
DETERMINISTIC = {'ocsvm', 'dmd'}
RERUN_SEED = os.environ.get('MATRIX_RERUN_SEED', '').strip()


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


def main_rec(seed, adj, X, nfit):
    """Per-node reconstruction energies for the route-A main score.

    The five original seeds reuse the frozen outputs/drift_control cache so the
    numbers stay bit-identical to the archived experiments. Additional seeds are
    trained through the SAME code path drift_control.py uses (torch seed, GraphAE
    defaults, fit-prefix only) and cached under outputs/route_a_baselines/.
    """
    frozen = DRIFT / f'states_{seed}.npz'
    if frozen.exists():
        with np.load(frozen) as z:
            rec = z['rec']
        source = 'frozen_drift_control_cache'
    else:
        torch.manual_seed(seed)
        model = GraphAE(adj, X.shape[-1], device='cuda', epochs=EPOCHS).fit(X[:nfit])
        xt = model.tensor(X)
        with torch.no_grad():
            z, _ = model(xt)
            rec = (model.decoder(z) - xt).square().mean(-1).cpu().numpy().astype(float)
        np.savez_compressed(OUT / f'states_{seed}.npz', rec=rec)
        source = 'retrained_same_code_path'
    if rec.shape != X.shape[:2] or not np.isfinite(rec).all():
        raise AssertionError('rec cache shape/domain mismatch')
    return rec, source


def bootstrap_ci(values, rng, b=BOOTSTRAP_B):
    """Percentile bootstrap 95% CI of the mean over seeds (fixed RNG seed)."""
    v = np.asarray(values, float)
    idx = rng.integers(0, v.size, size=(b, v.size))
    means = v[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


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
    rec_sources = {}
    # Optional fast path: reuse the archived per-row matrix and only recompute
    # the statistics (for verification of the deterministic-gain handling).
    stats_only = bool(RERUN_SEED)
    matrix_sha_before = None
    if stats_only:
        with open(RES / 'baseline_matrix.csv', 'rb') as fh:
            matrix_sha_before = hashlib.sha256(fh.read()).hexdigest()
        rows = pd.read_csv(RES / 'baseline_matrix.csv').to_dict('records')
        prev = json.loads((RES / 'baseline_matrix_summary.json').read_text(encoding='utf8'))
        assert prev['rows'] == len(rows) and len(rows) == len(SEEDS) * 9 * 2
        assert prev['protocol']['seeds'] == SEEDS
        listed = [int(s) for s in RERUN_SEED.split(',')]
        assert set(listed) == set(SEEDS), 'rerun seed list must equal SEEDS'
        print('statistics-only rerun from archived baseline_matrix.csv', flush=True)
    for seed in SEEDS:
        if stats_only:
            break
        t0 = time.perf_counter()
        m = fit_all(X, adj, nfit, 'cuda', seed, EPOCHS)
        fit_seconds[seed] = time.perf_counter() - t0
        rec, rec_sources[seed] = main_rec(seed, adj, X, nfit)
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
    if not stats_only:
        df.to_csv(RES / 'baseline_matrix.csv', index=False)
    else:
        for c in ('seed', 'tp', 'fp', 'fn', 'tn', 'alarms'):
            if c in df.columns:
                df[c] = df[c].astype(int)
        assert len(df) == len(SEEDS) * 9 * 2, len(df)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    metrics = ['f1', 'fpr', 'recall', 'precision', 'ap', 'auc']

    def aggregate(frame):
        out = {}
        for (method, rule), g in frame.groupby(['method', 'rule']):
            e = {}
            for k in metrics:
                v = g[k].to_numpy()
                e[f'{k}_mean'] = float(v.mean())
                e[f'{k}_sd'] = float(v.std(ddof=1))
                if k in ('f1', 'fpr'):
                    lo, hi = bootstrap_ci(v, rng)
                    e[f'{k}_ci95_lo'], e[f'{k}_ci95_hi'] = lo, hi
            out.setdefault(method, {})[rule] = e
        return out

    agg = aggregate(df)                                  # all 20 seeds
    agg5 = aggregate(df[df.seed.isin(PREREG_SEEDS)])     # preregistered five, for continuity

    # Paired comparisons: route-A main vs each baseline at each rule.
    pivot = df.pivot_table(index='seed', columns=['method', 'rule'], values='f1')

    def paired_block(rule):
        main_v = pivot[(MAIN, rule)].loc[SEEDS]
        out, names, pvals = {}, [], []
        for b in [m for m in METHODS if (m, rule) in pivot.columns]:
            base_v = pivot[(b, rule)].loc[SEEDS]
            diff = (main_v - base_v).to_numpy()
            tt = stats.ttest_rel(main_v.to_numpy(), base_v.to_numpy())
            sd = float(diff.std(ddof=1))
            lo, hi = bootstrap_ci(diff, rng)
            out[b] = dict(mean_diff=float(diff.mean()), ci95=[lo, hi],
                          t=float(tt.statistic), p=float(tt.pvalue),
                          cohen_dz=float(diff.mean() / sd) if sd > 0 else None,
                          main_f1=[float(v) for v in main_v],
                          baseline_f1=[float(v) for v in base_v])
            names.append(b); pvals.append(float(tt.pvalue))
        for b, p in zip(names, holm(pvals)):
            out[b]['p_holm'] = float(p)
            out[b]['significant_005'] = bool(p < 0.05)
        return out

    paired = paired_block('gpd1')
    paired_p95 = paired_block('p95')
    base_names = list(paired)

    # Calibration gain per method: GPD@1% minus P95 on the SAME scores (paired).
    cal_gain, cnames, cpvals = {}, [], []
    for m in [MAIN] + METHODS:
        if (m, 'gpd1') in pivot.columns and (m, 'p95') in pivot.columns:
            d = (pivot[(m, 'gpd1')].loc[SEEDS] - pivot[(m, 'p95')].loc[SEEDS]).to_numpy()
            sd = float(d.std(ddof=1))
            # Deterministic methods give the same score for every seed, so the
            # gain is one constant. Floating-point round-off alone can leave
            # sd ~ 1e-17 (observed for DMD), so the decision is made by method
            # identity, not by testing sd == 0 exactly.
            if m in DETERMINISTIC or sd == 0.0:
                assert float(np.ptp(d)) <= 1e-12, (m, float(np.ptp(d)))
                cal_gain[m] = dict(mean=float(d.mean()), ci95=[float(d.mean())] * 2,
                                   t=None, p=None, p_holm=None, significant_005=None,
                                   zero_variance=True, sd_observed=sd,
                                   note='deterministic across seeds; no sampling variance, '
                                        'no test reported')
            else:
                tt = stats.ttest_1samp(d, 0.0)
                lo, hi = bootstrap_ci(d, rng)
                cal_gain[m] = dict(mean=float(d.mean()), ci95=[lo, hi],
                                   t=float(tt.statistic), p=float(tt.pvalue),
                                   zero_variance=False)
                cnames.append(m); cpvals.append(float(tt.pvalue))
    for m, p in zip(cnames, holm(cpvals)):
        cal_gain[m]['p_holm'] = float(p)
        cal_gain[m]['significant_005'] = bool(p < 0.05)

    stat_rows = []
    for scope, table in (('all20', agg), ('prereg5', agg5)):
        for method, rules in table.items():
            for rule, e in rules.items():
                stat_rows.append(dict(scope=scope, method=method, rule=rule, **e))
    pd.DataFrame(stat_rows).to_csv(RES / 'baseline_matrix_stats.csv', index=False)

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
    for seed in PREREG_SEEDS:
        for rule, cal, par in (('gpd1', 'gpd', 0.01), ('p95', 'pctl', 0.95)):
            mine_f1 = float(df[(df.method == MAIN) & (df.rule == rule) & (df.seed == seed)].f1.iloc[0])
            ref = evt_main[(evt_main.seed == seed) & (evt_main.calibrator == cal) & np.isclose(evt_main.param, par)]
            frozen_f1 = float(ref.f1.iloc[0])
            main_diff[f'{seed}/{rule}'] = dict(mine=mine_f1, frozen=frozen_f1, abs_diff=abs(mine_f1 - frozen_f1))

    summary = dict(
        protocol=dict(calibration_windows=int(ntrain - nfit - 4), test_windows=int(len(X) - test.start),
                      test_attacks=int(y.sum()), seeds=SEEDS, prereg_seeds=PREREG_SEEDS,
                      extra_seeds=EXTRA_SEEDS, rules={'p95': QUANTILE, 'gpd1': TARGET},
                      epochs=EPOCHS, device='cuda', split_identical_to_frozen_v1=split_identical,
                      main_rec_sources=prev['protocol']['main_rec_sources'] if stats_only else
                      {'frozen_drift_control_cache': sum(1 for v in rec_sources.values() if v == 'frozen_drift_control_cache'),
                       'retrained_same_code_path': sum(1 for v in rec_sources.values() if v == 'retrained_same_code_path')},
                      statistics='mean, sample SD (ddof=1), percentile bootstrap 95% CI of the mean '
                                 f'(B={BOOTSTRAP_B}, rng seed {BOOTSTRAP_SEED}), paired t-tests with '
                                 'Holm correction, paired Cohen dz = mean(diff)/sd(diff).',
                      gpd_shift_note='OCSVM scores are strictly negative; a constant shift makes them positive '
                                     'before the frozen fitter. Q90 exceedances are shift-invariant and the '
                                     'recovered u is asserted against the unshifted quantile, so GPD parameters '
                                     'and the unshifted threshold are exact, not approximate.'),
        runtime_seconds=prev['runtime_seconds'] if stats_only else round(time.perf_counter() - t_start, 1),
        statistics_rerun_seconds=round(time.perf_counter() - t_start, 1) if stats_only else None,
        statistics_only_rerun=stats_only,
        matrix_sha256_unchanged=(hashlib.sha256((RES / 'baseline_matrix.csv').read_bytes()).hexdigest() == matrix_sha_before) if stats_only else None,
        deterministic_methods=sorted(DETERMINISTIC),
        gain_test_note='Calibration gain t-test (one-sample, H0 mean 0) is reported only for stochastic methods. '
                       'OCSVM and DMD are deterministic across seeds, so their gain is a constant with no sampling '
                       'variance; they are excluded from the Holm family and carry t=p=p_holm=significant=None, '
                       'zero_variance=True. The decision uses method identity because DMD floating-point round-off '
                       'leaves an sd of ~1e-17 even though its gain is a single value.',
        fit_seconds_per_seed=prev['fit_seconds_per_seed'] if stats_only else {str(k): round(v, 1) for k, v in fit_seconds.items()},
        rows=int(len(df)), by_method_rule=agg, by_method_rule_prereg5=agg5,
        paired_vs_route_a_main_at_gpd1=paired,
        paired_vs_route_a_main_at_p95=paired_p95,
        calibration_gain_gpd1_minus_p95=cal_gain,
        v1_p95_crosscheck=v1_diff, v1_p95_max_abs_diff=max(v['abs_diff'] for v in v1_diff.values()),
        route_a_main_crosscheck_vs_evt=main_diff,
        route_a_main_max_abs_diff=max(v['abs_diff'] for v in main_diff.values()),
        caution='Exploratory on the already-inspected Friday test segment; the main score was selected on this '
                'test set. Significance here is within-seed pairing on one dataset, not sealed confirmation.',
    )
    (RES / 'baseline_matrix_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf8')
    if stats_only:
        assert summary['matrix_sha256_unchanged'], 'matrix changed during statistics-only rerun'
        print('matrix sha256 unchanged by statistics-only rerun:', matrix_sha_before)

    print('\n=== F1 mean+-sd+-CI (20 seeds) ===')
    for method in [MAIN] + METHODS:
        for rule in ('gpd1', 'p95'):
            if method in agg and rule in agg[method]:
                a = agg[method][rule]
                print('%-14s %-5s F1 %.4f+-%.4f [%.4f,%.4f]  FPR %.4f+-%.4f' %
                      (method, rule, a['f1_mean'], a['f1_sd'], a['f1_ci95_lo'], a['f1_ci95_hi'],
                       a['fpr_mean'], a['fpr_sd']))
    print('\n=== paired vs route A main at GPD@1% (n=20, Holm) ===')
    for b in base_names:
        p = paired[b]
        print('%-14s diff %+.4f [%+.4f,%+.4f]  dz %+.2f  Holm %.2e  sig=%s' %
              (b, p['mean_diff'], p['ci95'][0], p['ci95'][1], p['cohen_dz'], p['p_holm'], p['significant_005']))
    print('\n=== calibration gain (GPD1 - P95, same scores, Holm) ===')
    for m in [MAIN] + base_names:
        g = cal_gain[m]
        if g['zero_variance']:
            print('%-14s gain %+.4f  (deterministic across seeds; no test)' % (m, g['mean']))
        else:
            print('%-14s gain %+.4f [%+.4f,%+.4f]  Holm %.2e  sig=%s' %
                  (m, g['mean'], g['ci95'][0], g['ci95'][1], g['p_holm'], g['significant_005']))
    print('\nv1 p95 crosscheck max |diff| = %.3e ; route A main vs evt max |diff| = %.3e' %
          (summary['v1_p95_max_abs_diff'], summary['route_a_main_max_abs_diff']))
    print('total %.1fs' % summary['runtime_seconds'])


if __name__ == '__main__':
    main()
