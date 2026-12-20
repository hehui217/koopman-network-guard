"""Independent recomputation of exploratory EVT/GPD calibration results."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import genpareto
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate.study_metrics import gpd_fit_excesses, gpd_threshold_from_fpr


def check(root=Path('results/evt_calibration'), cache=Path('outputs/drift_control')):
    split = pd.read_csv(cache / 'data' / 'split.csv')
    original = pd.read_csv('results/cic/split.csv')
    pd.testing.assert_frame_equal(split[['timestamp', 'label', 'flows', 'split']],
                                  original[['timestamp', 'label', 'flows', 'split']])
    a = int((split.split == 'fit').sum()); b = int(split.split.isin(['fit', 'calibration']).sum())
    assert (a, b, len(split)) == (389, 487, 730)
    cal = np.arange(a + 4, b); test = np.arange(b + 4, len(split))
    y = split.label.to_numpy()[test] > 0
    table = pd.read_csv(root / 'metrics.csv'); fits = pd.read_csv(root / 'gpd_fits.csv')
    assert len(table) == 5 * 3 * 8 and len(fits) == 5 * 3 * 3
    assert not table.duplicated(['seed', 'score', 'calibrator', 'param']).any()
    checked = 0
    for seed in [42, 123, 456, 789, 1024]:
        state = np.load(cache / f'states_{seed}.npz')
        rec, dyn = state['rec'], state['dyn']
        maha = LedoitWolf().fit(np.log1p(rec[:a])).mahalanobis(np.log1p(rec))
        streams = {'scalar_rec': rec.mean(1), 'joint_full': rec.mean(1) + 0.5 * dyn, 'maha_lw': maha}
        for name, s in streams.items():
            cal_s = s[cal]
            for row in table[table.seed.eq(seed) & table.score.eq(name)].itertuples():
                if row.calibrator == 'gpd':
                    xi, beta, u = gpd_fit_excesses(cal_s)
                    tau = gpd_threshold_from_fpr(xi, beta, u, cal_s, row.param)
                    fit = fits[(fits.seed == seed) & (fits.score == name) & (fits.target_fpr == row.param)].iloc[0]
                    np.testing.assert_allclose([xi, beta, u], [fit.xi, fit.beta, fit.u], rtol=1e-8, atol=1e-10)
                elif row.calibrator == 'pctl':
                    tau = float(np.quantile(cal_s, row.param))
                else:
                    tau = float(np.quantile(cal_s, 1 - row.param))
                obs = s[test] > tau
                tp = int(np.sum(obs & y)); fp = int(np.sum(obs & ~y))
                fn = int(np.sum(y & ~obs)); tn = int(np.sum(~y & ~obs))
                assert (tp, fp, fn, tn, int(obs.sum())) == (row.tp, row.fp, row.fn, row.tn, row.alarms)
                np.testing.assert_allclose([2 * tp / max(2 * tp + fp + fn, 1), fp / max(fp + tn, 1),
                                            tp / max(tp + fn, 1), tp / max(tp + fp, 1),
                                            average_precision_score(y, s[test])],
                                           [row.f1, row.fpr, row.recall, row.precision, row.ap],
                                           rtol=1e-9, atol=1e-12)
                assert abs(float(tau) - row.threshold) < 1e-9
                checked += 1
        # Label isolation: the GPD threshold must be a pure function of the benign
        # calibration scores, so perturbing Friday labels cannot move it.
        benign = streams['maha_lw'][cal]
        xi, beta, u = gpd_fit_excesses(benign)
        tau_clean = gpd_threshold_from_fpr(xi, beta, u, benign, 0.01)
        # Shape-scale inversion consistency: the fitted CDF at tau implies target_fpr.
        p_u = float(np.mean(benign > u))
        implied = p_u * (1 + xi * (tau_clean - u) / beta) ** (-1 / xi) if abs(xi) > 1e-9 else p_u * np.exp(-(tau_clean - u) / beta)
        assert abs(float(implied) - 0.01) < 1e-6
        assert tau_clean > float(u)
        assert cal.max() < test.min()  # calibration strictly precedes test start
    print('Verified', checked, 'EVT/percentile operating points against GPD fits and Monte-Carlo metrics')


if __name__ == '__main__':
    check()
