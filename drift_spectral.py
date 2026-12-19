"""Five-seed exploratory test of local spectral-radius trigger on V1 latents."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from baselines.gnn_ae import GraphAE
from data.split import prepare
from detect.rolling_operator import operator_spectra
from drift_control import SEEDS, causal_threshold, fit_mahalanobis, operating_metrics


def run():
    out = Path('outputs/drift_control')
    cfg = yaml.safe_load(Path('configs/cic.yaml').read_text())
    d = prepare(cfg['root'], out / 'data', cfg['max_rows'], cfg['seconds'], cfg['nodes'])
    x, a, b = d['X'], d['nfit'], d['ntrain']
    cal = np.arange(a + 4, b); test = np.arange(b + 4, len(x))
    y = d['labels'][test] > 0
    metrics, events = [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = GraphAE(d['adj'], x.shape[-1], device='cuda', epochs=cfg['epochs']).fit(x[:a])
        K = model.K.weight.detach().cpu().numpy().astype(float)
        state = np.load(out / f'states_{seed}.npz')
        if 'K' in state.files:
            np.testing.assert_allclose(state['K'], K, rtol=1e-6, atol=1e-7)
        rec, z = state['rec'], state['z']
        eig = operator_spectra(z, K, a, width=5)
        radii = np.abs(eig).max(axis=1)
        center = float(np.median(radii[cal]))
        dev = np.abs(radii - center)
        limit = float(np.quantile(dev[cal], .95))
        trig = dev > limit
        np.savez_compressed(out / f'radius_{seed}.npz', K=K, radii=radii, trigger=trig)
        events.append(dict(seed=seed, center=center, limit=limit,
                           cal_rate=trig[cal].mean(), normal_rate=trig[test][~y].mean(),
                           attack_rate=trig[test][y].mean(), normal_count=int(trig[test][~y].sum()),
                           attack_count=int(trig[test][y].sum()),
                           cal_min=radii[cal].min(), cal_max=radii[cal].max(),
                           test_normal_min=radii[test][~y].min(), test_normal_max=radii[test][~y].max(),
                           test_attack_min=radii[test][y].min(), test_attack_max=radii[test][y].max()))
        maha = fit_mahalanobis(rec[:a]).mahalanobis(np.log1p(rec))
        initial = float(np.quantile(maha[cal], .95))
        for base, high in [(.005, .02), (.01, .02), (.01, .05)]:
            alarms, taus = causal_threshold(maha, test[0], initial, alpha=base, width=60,
                                            history=maha[:test[0]], trigger=trig, alpha_high=high)
            r = operating_metrics(y, maha, alarms, test)
            r.update(seed=seed, alpha=base, alpha_high=high, trigger='radius95')
            metrics.append(r)
        print(seed, 'trigger cal/normal/attack',
              round(trig[cal].mean(),3), round(trig[test][~y].mean(),3), round(trig[test][y].mean(),3), flush=True)
    edf, mdf = pd.DataFrame(events), pd.DataFrame(metrics)
    edf.to_csv(out/'spectral_events.csv',index=False); mdf.to_csv(out/'spectral_metrics.csv',index=False)
    print(edf.round(4).to_string(index=False))
    print(mdf.groupby(['alpha','alpha_high'])[['f1','fpr','recall','precision','alarms']].agg(['mean','std']).round(4).to_string())


if __name__=='__main__': run()
