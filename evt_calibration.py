"""Exploratory EVT/GPD tail calibration on the frozen V1 split.

Uses the five cached GraphAE seeds from the drift-control exploration. Thresholds
are fitted on benign calibration scores only (labels never enter the fit); the
Friday test segment is evaluated once per pre-specified target FPR. This is an
exploratory post-hoc comparison on data already examined before, not a new
sealed test.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score, average_precision_score
from evaluate.study_metrics import gpd_fit_excesses, gpd_threshold_from_fpr, evt_threshold


SEEDS = [42, 123, 456, 789, 1024]
TARGET_FPR = [0.01, 0.05, 0.10]
QUANTILES = [0.90, 0.95]


def metrics(y, score, tau):
    flag = score > tau
    tp = int(np.sum(flag & y)); fp = int(np.sum(flag & ~y))
    fn = int(np.sum(~flag & y)); tn = int(np.sum(~flag & ~y))
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, f1=2 * tp / max(2 * tp + fp + fn, 1),
                fpr=fp / max(fp + tn, 1), recall=tp / max(tp + fn, 1),
                precision=tp / max(tp + fp, 1), alarms=tp + fp,
                auc=float(roc_auc_score(y, score)), ap=float(average_precision_score(y, score)))


def run(out=Path('results/evt_calibration'), cache=Path('outputs/drift_control')):
    out.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(cache / 'data' / 'split.csv')
    a = int((split.split == 'fit').sum())
    b = int(split.split.isin(['fit', 'calibration']).sum())
    assert (a, b, len(split)) == (389, 487, 730)
    cal = np.arange(a + 4, b)
    test = np.arange(b + 4, len(split))
    y = split.label.to_numpy()[test] > 0
    rows, fits = [], []
    for seed in SEEDS:
        state = np.load(cache / f'states_{seed}.npz')
        rec, dyn = state['rec'], state['dyn']
        assert rec.shape == (730, 96) and np.isfinite(rec).all() and (rec >= 0).all()
        assert not split.label.to_numpy()[cal].any()
        maha = LedoitWolf().fit(np.log1p(rec[:a])).mahalanobis(np.log1p(rec))
        streams = {
            'scalar_rec': rec.mean(1),                    # GNN-AE without K
            'joint_full': rec.mean(1) + 0.5 * dyn,        # full GraphAE score
            'maha_lw': maha,                               # Mahalanobis-normalised reconstruction
        }
        for name, score in streams.items():
            assert np.isfinite(score).all()
            benign_cal = score[cal]
            # Fixed empirical-quantile thresholds for comparison.
            for q in QUANTILES:
                tau = float(np.quantile(benign_cal, q))
                rows.append(dict(seed=seed, score=name, calibrator='pctl', param=q,
                                 threshold=tau, **metrics(y, score[test], tau)))
            # EVT/GPD tail calibration at pre-specified target FPRs.
            for target in TARGET_FPR:
                xi, beta, u = gpd_fit_excesses(benign_cal)
                tau = gpd_threshold_from_fpr(xi, beta, u, benign_cal, target)
                fits.append(dict(seed=seed, score=name, target_fpr=target, xi=xi, beta=beta, u=u,
                                 p_u=float(np.mean(benign_cal > u)),
                                 train_fpr=float(np.mean(benign_cal > tau))))
                rows.append(dict(seed=seed, score=name, calibrator='gpd', param=target,
                                 threshold=tau, **metrics(y, score[test], tau)))
            # Rank-based interpolation reference: threshold at the (1-target) benign empirical quantile.
            for target in TARGET_FPR:
                tau = float(np.quantile(benign_cal, 1 - target))
                rows.append(dict(seed=seed, score=name, calibrator='empirical', param=target,
                                 threshold=tau, **metrics(y, score[test], tau)))
        print(seed, 'finished', flush=True)
    pd.DataFrame(rows).to_csv(out / 'metrics.csv', index=False)
    pd.DataFrame(fits).to_csv(out / 'gpd_fits.csv', index=False)
    table = pd.DataFrame(rows)
    cols = ['f1', 'fpr', 'recall', 'precision', 'ap', 'alarms', 'threshold']
    summary = table.groupby(['score', 'calibrator', 'param'])[cols].agg(['mean', 'std']).round(4)
    summary.to_csv(out / 'summary.csv')
    print(summary.to_string())
    (out / 'meta.json').write_text(json.dumps(dict(
        seeds=SEEDS, target_fpr=TARGET_FPR, quantiles=QUANTILES,
        fit=a, calibration='fit+4..train-1 (exclusive of warm-up rows)', test='train+4..end',
        note='Exploratory post-hoc comparison on previously examined CIC-IDS-2017 subset; not a sealed test.',
    ), indent=2), encoding='utf-8')


if __name__ == '__main__':
    run()
