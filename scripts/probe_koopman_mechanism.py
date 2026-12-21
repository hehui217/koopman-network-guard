"""Post-hoc mechanism probe: does K training make calibration scores closer to Gaussian?

Hypothesis under test (not endorsed): the Koopman-coupled encoder makes the
log1p per-node reconstruction energy closer to Gaussian, so the Mahalanobis
score is better behaved and the GPD tail is lighter/more stable.

Scope: fit and benign calibration windows only; no test scores or labels are
read. One seed = one trained encoder, not an independent dataset. Descriptive.

Outputs: results/koopman_mechanism/probe.csv, marginal_normality.csv, summary.json
The checked quantity is the squared Mahalanobis score of log1p(rec) and its
96 per-node log-energy marginals, not a per-node Koopman evolution residual.
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import LedoitWolf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate.study_metrics import gpd_fit_excesses, gpd_threshold_from_fpr

SEEDS = [42, 123, 456, 789, 1024]
ARMS = [('with_k', 'states'), ('no_k', 'no_k_states')]
OUT = Path('results/koopman_mechanism')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv('outputs/drift_control/data/split.csv')
    a = int((split.split == 'fit').sum())
    b = int(split.split.isin(['fit', 'calibration']).sum())
    cal = np.arange(a + 4, b)
    assert not split.label.to_numpy()[cal].any()
    rows = []
    marginal = []
    for seed in SEEDS:
        for arm, prefix in ARMS:
            rec = np.load(f'outputs/drift_control/{prefix}_{seed}.npz')['rec']
            assert rec.shape == (730, 96) and np.isfinite(rec).all() and (rec >= 0).all()
            y = np.log1p(rec)
            lw = LedoitWolf().fit(y[:a])
            mu = y[:a].mean(0)
            diff = y[cal] - mu
            d2 = np.einsum('ij,jk,ik->i', diff, np.linalg.inv(lw.covariance_), diff)
            for node in range(rec.shape[1]):
                test = stats.shapiro(y[cal, node])
                marginal.append(dict(arm=arm, seed=seed, node=node, shapiro_w=float(test.statistic),
                                     shapiro_p=float(test.pvalue), skew=float(stats.skew(y[cal, node])),
                                     excess_kurtosis=float(stats.kurtosis(y[cal, node]))))
            xi, beta, u = gpd_fit_excesses(d2)
            sw = stats.shapiro(d2)
            da = stats.normaltest(d2)
            ks = stats.kstest(d2, 'chi2', args=(rec.shape[1],))
            rows.append(dict(arm=arm, seed=seed, shrinkage=float(lw.shrinkage_), xi=xi, beta=beta, u=u,
                             p_u=float((d2 > u).mean()),
                             tau_gpd_1pct=float(gpd_threshold_from_fpr(xi, beta, u, d2, 0.01)),
                             tau_gpd_5pct=float(gpd_threshold_from_fpr(xi, beta, u, d2, 0.05)),
                             skew=float(stats.skew(d2)), excess_kurtosis=float(stats.kurtosis(d2)),
                             shapiro_w=float(sw.statistic), shapiro_p=float(sw.pvalue),
                             dagostino_p=float(da.pvalue),
                             d2_mean=float(d2.mean()), d2_sd=float(d2.std(ddof=1)),
                             chi2_96_ref_mean=96.0, chi2_96_ref_sd=float(np.sqrt(192)),
                             ks_chi2_96=float(ks.statistic),
                             q50_over_chi2_median=float(np.median(d2) / stats.chi2.ppf(0.5, 96)),
                             q95_over_chi2_q95=float(np.quantile(d2, 0.95) / stats.chi2.ppf(0.95, 96)),
                             frac_gt_chi2_95=float((d2 > stats.chi2.ppf(0.95, 96)).mean()),
                             frac_gt_chi2_99=float((d2 > stats.chi2.ppf(0.99, 96)).mean())))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'probe.csv', index=False)
    marg = pd.DataFrame(marginal)
    marg.to_csv(OUT / 'marginal_normality.csv', index=False)
    for arm, g in marg.groupby('arm', sort=False):
        per_seed = g.groupby('seed').agg(median_w=('shapiro_w', 'median'), min_w=('shapiro_w', 'min'),
                                         rejected_frac=('shapiro_p', lambda p: float((p < 0.05).mean())),
                                         median_skew=('skew', 'median'), median_excess_kurtosis=('excess_kurtosis', 'median'))
        print('per-node log1p energy marginals', arm)
        print(per_seed.round(4).to_string())
    summary = {}
    for arm, g in df.groupby('arm', sort=False):
        summary[arm] = {c: dict(mean=float(g[c].mean()), sd=float(g[c].std(ddof=1)))
                        for c in ['shrinkage', 'xi', 'beta', 'u', 'tau_gpd_1pct', 'tau_gpd_5pct',
                                  'skew', 'excess_kurtosis', 'shapiro_w', 'dagostino_p', 'ks_chi2_96',
                                  'd2_mean', 'd2_sd', 'frac_gt_chi2_95', 'frac_gt_chi2_99']}
        mg = marg[marg.arm == arm]
        summary[arm]['marginal_shapiro_rejected'] = int((mg.shapiro_p < 0.05).sum())
        summary[arm]['marginal_shapiro_tests'] = int(len(mg))
        summary[arm]['marginal_max_shapiro_p'] = float(mg.shapiro_p.max())
        summary[arm]['cv_xi'] = float(g.xi.std(ddof=1) / g.xi.mean())
        summary[arm]['cv_tau_1pct'] = float(g.tau_gpd_1pct.std(ddof=1) / g.tau_gpd_1pct.mean())
        summary[arm]['cv_tau_5pct'] = float(g.tau_gpd_5pct.std(ddof=1) / g.tau_gpd_5pct.mean())
        summary[arm]['p_u_min'] = float(g.p_u.min())
        summary[arm]['p_u_max'] = float(g.p_u.max())
        summary[arm]['min_tau_gpd_1pct'] = float(g.tau_gpd_1pct.min())
        summary[arm]['max_tau_gpd_1pct'] = float(g.tau_gpd_1pct.max())
        summary[arm]['min_tau_gpd_5pct'] = float(g.tau_gpd_5pct.min())
        summary[arm]['max_tau_gpd_5pct'] = float(g.tau_gpd_5pct.max())
        summary[arm]['with_k_higher_count'] = {}
        for c in ['xi', 'tau_gpd_1pct', 'tau_gpd_5pct', 'skew', 'excess_kurtosis', 'shapiro_w', 'ks_chi2_96']:
            w = df[df.arm == 'with_k'].sort_values('seed')[c].to_numpy()
            nk = df[df.arm == 'no_k'].sort_values('seed')[c].to_numpy()
            if arm == 'with_k':
                summary[arm]['with_k_higher_count'][c] = int((w > nk).sum())
        summary[arm]['max_shapiro_p'] = float(g.shapiro_p.max())
    (OUT / 'summary.json').write_text(json.dumps(dict(scope='calibration-only descriptive, n=5 seeds one dataset', summary=summary), indent=2), encoding='utf-8')
    print(df.round(4).to_string(index=False))
    print(json.dumps(summary, indent=2))
    # Paired sign counts across seeds (descriptive only; n=5, not an independence claim).
    for c in ['xi', 'tau_gpd_1pct', 'tau_gpd_5pct', 'skew', 'excess_kurtosis', 'shapiro_w', 'ks_chi2_96']:
        w = df[df.arm == 'with_k'].sort_values('seed')[c].to_numpy()
        nk = df[df.arm == 'no_k'].sort_values('seed')[c].to_numpy()
        print(c, 'with_k higher in', int((w > nk).sum()), 'of', len(w), '; with_k lower in', int((w < nk).sum()))


if __name__ == '__main__':
    main()
