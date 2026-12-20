"""Route A main-line ablation on cached GraphAE reconstruction energies.

Compares the three design axes of the Mahalanobis-normalised reconstruction
residual detector plus the two threshold rules, for both the Koopman-coupled
encoder (states_*) and the dynamics-free encoder (no_k_states_*).

All thresholds are fitted on benign calibration scores only. The Friday test
segment was already inspected in earlier rounds, so this is an exploratory
ablation on a frozen split, not a sealed test.
"""
from pathlib import Path
import json
import itertools
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf, OAS, EmpiricalCovariance
from sklearn.metrics import roc_auc_score, average_precision_score
from evaluate.study_metrics import gpd_fit_excesses, gpd_threshold_from_fpr

SEEDS = [42, 123, 456, 789, 1024]
TRANSFORMS = {
    'log1p': np.log1p,
    'none': lambda x: x,
    'sqrt': np.sqrt,
}
ESTIMATORS = {
    'lw': lambda: LedoitWolf(),
    'oas': lambda: OAS(),
    'mle': lambda: EmpiricalCovariance(),
}
DISTANCES = ['mahalanobis', 'diagonal', 'euclidean']
THRESHOLDS = [('p95', None), ('gpd', 0.01), ('gpd', 0.05)]
COLS = ['f1', 'fpr', 'recall', 'precision', 'ap', 'auc']


def score_variant(rec, fit_end, transform, estimator, distance):
    """Fit on the benign fit prefix only, then score every window."""
    f = TRANSFORMS[transform]
    Y = f(np.asarray(rec, dtype=float))
    if not np.isfinite(Y).all():
        raise ValueError('nonfinite transformed residual')
    train = Y[:fit_end]
    mu = train.mean(0)
    if distance == 'euclidean':
        return np.sum((Y - mu) ** 2, axis=1)
    cov = ESTIMATORS[estimator]().fit(train)
    centered = Y - mu
    if distance == 'mahalanobis':
        prec = np.linalg.inv(cov.covariance_)
    else:  # diagonal: ignore cross-node covariance
        prec = np.diag(1.0 / np.diag(cov.covariance_))
    # Squared Mahalanobis distance, matching sklearn.covariance.mahalanobis.
    return np.einsum('ij,jk,ik->i', centered, prec, centered)


def metrics(y, score, tau):
    flag = score > tau
    tp = int(np.sum(flag & y)); fp = int(np.sum(flag & ~y))
    fn = int(np.sum(~flag & y)); tn = int(np.sum(~flag & ~y))
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, f1=2 * tp / max(2 * tp + fp + fn, 1),
                fpr=fp / max(fp + tn, 1), recall=tp / max(tp + fn, 1),
                precision=tp / max(tp + fp, 1), alarms=tp + fp,
                auc=float(roc_auc_score(y, score)), ap=float(average_precision_score(y, score)))


def run(out=Path('results/maha_ablation'), cache=Path('outputs/drift_control')):
    out.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(cache / 'data' / 'split.csv')
    a = int((split.split == 'fit').sum())
    b = int(split.split.isin(['fit', 'calibration']).sum())
    assert (a, b, len(split)) == (389, 487, 730)
    cal = np.arange(a + 4, b)
    test = np.arange(b + 4, len(split))
    y = split.label.to_numpy()[test] > 0
    assert not split.label.to_numpy()[cal].any()
    rows = []
    for arm, prefix in [('with_k', 'states'), ('no_k', 'no_k_states')]:
        for seed in SEEDS:
            rec = np.load(cache / f'{prefix}_{seed}.npz')['rec']
            assert rec.shape == (730, 96) and np.isfinite(rec).all() and (rec >= 0).all()
            for transform, est, dist, (rule, target) in itertools.product(
                    TRANSFORMS, ESTIMATORS, DISTANCES, THRESHOLDS):
                score = score_variant(rec, a, transform, est, dist)
                benign = score[cal]
                if rule == 'p95':
                    tau = float(np.quantile(benign, 0.95))
                else:
                    xi, beta, u = gpd_fit_excesses(benign)
                    tau = gpd_threshold_from_fpr(xi, beta, u, benign, target)
                rows.append(dict(arm=arm, seed=seed, transform=transform, estimator=est,
                                 distance=dist, rule=rule, target=target, threshold=tau,
                                 **metrics(y, score[test], tau)))
            print(arm, seed, 'done', flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / 'metrics.csv', index=False)
    keys = ['arm', 'transform', 'estimator', 'distance', 'rule', 'target']
    summary = table.groupby(keys)[COLS].agg(['mean', 'std']).round(4)
    summary.to_csv(out / 'summary.csv')
    # Rank by mean F1 per arm, so the reader sees the design choice, not one lucky seed.
    best = (table.groupby(keys)[['f1', 'fpr']].mean().reset_index()
            .sort_values(['arm', 'f1'], ascending=[True, False]))
    best.to_csv(out / 'ranking.csv', index=False)
    for arm in ('with_k', 'no_k'):
        print(arm)
        print(best[best.arm == arm].head(8).round(4).to_string(index=False))
    (out / 'meta.json').write_text(json.dumps(dict(
        seeds=SEEDS, fit=a, calibration='fit+4..train-1', test='train+4..end',
        transforms=list(TRANSFORMS), estimators=list(ESTIMATORS), distances=DISTANCES,
        thresholds=[[r, t] for r, t in THRESHOLDS],
        note='Exploratory ablation on the frozen V1 split; test segment previously inspected.',
    ), indent=2), encoding='utf-8')


if __name__ == '__main__':
    run()
