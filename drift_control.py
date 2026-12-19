"""Exploratory causal drift-control tests on the frozen V1 split.

No parameters are selected using Friday labels. This is not a new sealed test.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.covariance import LedoitWolf
from sklearn.metrics import average_precision_score, roc_auc_score
from baselines.gnn_ae import GraphAE
from data.split import prepare


SEEDS = [42, 123, 456, 789, 1024]
ALPHAS = [.01, .02, .05, .1, .2]


def causal_threshold(scores, start, initial, p=.95, alpha=.05, width=60, history=None,
                     trigger=None, alpha_high=.5):
    """Threshold at t only sees scores through t-1. Returned alarms use that threshold."""
    if not 0 < p < 1 or not 0 < alpha <= 1 or width < 1:
        raise ValueError('invalid p, alpha or width')
    hist = list(np.asarray(history if history is not None else scores[:start], dtype=float)[-width:])
    if not hist or not np.isfinite(hist).all() or not np.isfinite(initial):
        raise ValueError('invalid history or initial threshold')
    tau = float(initial)
    out = np.zeros(len(scores), dtype=bool)
    taus = np.full(len(scores), np.nan)
    for t in range(start, len(scores)):
        s = float(scores[t])
        if not np.isfinite(s):
            raise ValueError('nonfinite score')
        taus[t] = tau
        out[t] = s > tau
        hist.append(s)
        hist = hist[-width:]
        a = alpha_high if trigger is not None and trigger[t] else alpha
        tau = (1 - a) * tau + a * float(np.quantile(hist, p))
    return out, taus


def operating_metrics(y, scores, alarms, test):
    scores = np.asarray(scores, float)[test]
    alarms = np.asarray(alarms, bool)[test]
    y = np.asarray(y, bool)
    tp = int(np.sum(alarms & y)); fp = int(np.sum(alarms & ~y))
    fn = int(np.sum(~alarms & y)); tn = int(np.sum(~alarms & ~y))
    def recall_at(budget):
        cut = np.quantile(scores[~y], 1 - budget, method='higher')
        return float(np.mean(scores[y] > cut))
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, f1=2*tp/max(2*tp+fp+fn, 1),
                fpr=fp/(fp+tn), recall=tp/(tp+fn), precision=tp/max(tp+fp, 1),
                alarms=tp+fp, normal_windows=tn+fp, auc=roc_auc_score(y, scores),
                ap=average_precision_score(y, scores), recall_at_5fpr=recall_at(.05),
                recall_at_10fpr=recall_at(.10))


def residuals(rec):
    """Per-node residual energies -> scalar mean and shrinkage Mahalanobis."""
    return rec.mean(1)


def fit_mahalanobis(rec):
    # Heavy-tailed squared errors are compressed before covariance estimation.
    return LedoitWolf().fit(np.log1p(rec))


def run():
    out = Path('outputs/drift_control'); out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path('configs/cic.yaml').read_text())
    # Same fixed preparation; write split metadata only to the exploratory folder.
    d = prepare(cfg['root'], 'outputs/drift_control/data', cfg['max_rows'], cfg['seconds'], cfg['nodes'])
    x, a, b = d['X'], d['nfit'], d['ntrain']
    cal = np.arange(a + 4, b)
    test = np.arange(b + 4, len(x))
    y = d['labels'][test] > 0
    rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = GraphAE(d['adj'], x.shape[-1], device='cuda', epochs=cfg['epochs']).fit(x[:a])
        xt = model.tensor(x)
        with torch.no_grad():
            z, _ = model(xt)
            dyn_raw = np.r_[0., (z[1:] - model.K(z[:-1])).square().mean((1, 2)).cpu().numpy()]
            # Per-node reconstruction energies from the same trained decoder.
            rec = (model.decoder(z) - xt).square().mean(-1).cpu().numpy().astype(float)
            z = z.cpu().numpy().astype(float)
        joint = rec.mean(1) + .5 * dyn_raw
        if seed in (42, 123, 456):
            old = pd.read_csv(Path(cfg['output']) / f'timeline_{seed}.csv')
            np.testing.assert_allclose(joint[b + 4:], old.score, rtol=1e-4, atol=1e-6)
        np.savez_compressed(out / f'states_{seed}.npz', rec=rec, z=z, dyn=dyn_raw,
                            K=model.K.weight.detach().cpu().numpy())
        scalar = residuals(rec)
        model_maha = fit_mahalanobis(rec[:a])
        maha = model_maha.mahalanobis(np.log1p(rec))
        streams = {'rec_static':scalar, 'maha_static':maha}
        for name, score in streams.items():
            tau = float(np.quantile(score[cal], .95))
            alarms = np.zeros(len(score), bool); alarms[test] = score[test] > tau
            rows.append(dict(seed=seed, score=name, alpha=0.0, p=.95, width=0, trigger='none',
                             threshold=tau, **operating_metrics(y, score, alarms, test)))
            for alpha in ALPHAS:
                alarms, taus = causal_threshold(score, test[0], float(np.quantile(score[cal], .95)), alpha=alpha)
                result = operating_metrics(y, score, alarms, test)
                # Diagnostics of control behavior rather than new selection criteria.
                normal = ~y
                result.update(q1_fpr=float(alarms[test][normal][:99].mean()),
                              q2_fpr=float(alarms[test][normal][99:].mean()),
                              q1_recall=float(alarms[test][y][:round(y.sum()/2)].mean()),
                              tau_increase=float(taus[test][-1]-taus[test][0]))
                rows.append(dict(seed=seed, score=name, alpha=alpha, p=.95, width=60,
                                 trigger='none', threshold=float(taus[test][0]), **result))
        print(seed, 'finished', flush=True)
    pd.DataFrame(rows).to_csv(out/'metrics.csv', index=False)
    cols=['f1','fpr','recall','precision','ap','recall_at_5fpr','recall_at_10fpr','alarms']
    print(pd.read_csv(out/'metrics.csv').groupby(['score','alpha'])[cols].agg(['mean','std']).round(4).to_string())


if __name__=='__main__': run()
