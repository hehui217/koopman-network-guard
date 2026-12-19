"""Post-hoc score-form controls from saved V1 residuals; no new model fit."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from drift_control import SEEDS, operating_metrics


def run():
    out = Path('outputs/drift_control')
    split = pd.read_csv(out / 'data/split.csv')
    a = int((split.split == 'fit').sum())
    b = int(split.split.isin(['fit', 'calibration']).sum())
    cal = np.arange(a + 4, b); test = np.arange(b + 4, len(split))
    y = split.label.to_numpy()[test] > 0
    rows = []
    for seed in SEEDS:
        state = np.load(out / f'states_{seed}.npz')
        rec = state['rec']
        logrec = np.log1p(rec)
        lw = LedoitWolf().fit(logrec[:a])
        loc = lw.location_
        diag = np.var(logrec[:a], axis=0)
        scalar = rec.mean(1)
        scores = {
            'V1_joint': scalar + .5 * state['dyn'],
            'maha_lw': lw.mahalanobis(logrec),
            'diag_z': ((logrec - loc) ** 2 / diag).sum(1),
            'log_mean': logrec.mean(1),
            'scalar_z': np.abs(scalar - scalar[:a].mean()) / scalar[:a].std(),
            'node_sq_z': (((rec - rec[:a].mean(0)) / rec[:a].std(0)) ** 2).mean(1),
        }
        for name, values in scores.items():
            tau = float(np.quantile(values[cal], .95))
            result = operating_metrics(y, values, values > tau, test)
            rows.append(dict(seed=seed, score=name, threshold=tau,
                             shrinkage=float(lw.shrinkage_) if name == 'maha_lw' else np.nan, **result))
    pd.DataFrame(rows).to_csv(out / 'score_controls.csv', index=False)
    print('Wrote five-seed score-form controls')


if __name__ == '__main__':
    run()
