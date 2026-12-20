"""Bucket-count sensitivity for the route-A main detector.

For each hash-bucket count N in {32, 64, 96, 128, 256} the full pipeline is
re-run from the raw CIC CSVs: prepare (fit-only adjacency), train the GraphAE
encoder, extract per-node reconstruction energies, score with
log1p -> Ledoit-Wolf -> squared Mahalanobis -> GPD calibrator on benign
calibration windows. Splits and seeds are fixed; N=96 must reproduce the
cached states used by evt_calibration.py.

Exploratory: the Friday test segment was already inspected in earlier rounds.
"""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.covariance import LedoitWolf
from baselines.gnn_ae import GraphAE
from data.split import prepare
from evaluate.study_metrics import detection, gpd_fit_excesses, gpd_threshold_from_fpr

SEEDS = [42, 123, 456]
NODES = [32, 64, 96, 128, 256]
TARGET_FPR = 0.01


def maha_scores(rec, fit_end):
    y = np.log1p(np.asarray(rec, dtype=float))
    cov = LedoitWolf().fit(y[:fit_end])
    return cov.mahalanobis(y)


def run(out=Path('results/bucket_sensitivity'), seeds=SEEDS, nodes=NODES, target=TARGET_FPR):
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path('configs/cic.yaml').read_text())
    rows = []
    for n in nodes:
        cache = out / 'data' / f'nodes_{n}'
        d = prepare(cfg['root'], str(cache), cfg['max_rows'], cfg['seconds'], n)
        x, a, b = d['X'], d['nfit'], d['ntrain']
        cal = np.arange(a + 4, b)
        test = np.arange(b + 4, len(x))
        assert (a, b, len(x)) == (389, 487, 730)
        assert not d['labels'][:b].any()
        y_test = d['labels'][test] > 0
        for seed in seeds:
            t0 = time.time()
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            model = GraphAE(d['adj'], x.shape[-1], device='cuda', epochs=cfg['epochs']).fit(x[:a])
            xt = model.tensor(x)
            with torch.no_grad():
                z, _ = model(xt)
                rec = (model.decoder(z) - xt).square().mean(-1).cpu().numpy().astype(float)
            fit_seconds = time.time() - t0
            np.savez_compressed(out / f'rec_n{n}_s{seed}.npz', rec=rec)
            if n == 96:
                old = np.load(Path('outputs/drift_control') / f'states_{seed}.npz')['rec']
                max_diff = float(np.max(np.abs(old - rec)))
                if max_diff > 1e-4:
                    raise AssertionError(f'n=96 seed {seed} does not reproduce cache: {max_diff}')
            else:
                max_diff = None
            score = maha_scores(rec, a)
            benign = score[cal]
            xi, beta, u = gpd_fit_excesses(benign)
            tau_gpd = gpd_threshold_from_fpr(xi, beta, u, benign, target)
            tau_p95 = float(np.quantile(benign, 0.95))
            for rule, tau in [('gpd', tau_gpd), ('p95', tau_p95)]:
                det = detection(d['labels'][test], score[test], tau)
                rows.append(dict(nodes=n, seed=seed, rule=rule, target_fpr=target if rule == 'gpd' else None,
                                 xi=xi, beta=beta, u=u, fit_seconds=fit_seconds,
                                 cache_max_diff=max_diff, **det))
                print(f'n={n} seed={seed} rule={rule} f1={rows[-1]["f1"]:.4f} fpr={rows[-1]["fpr"]:.4f} '
                      f'xi={xi:.3f} tau={tau:.2f}', flush=True)
            pd.DataFrame(rows).to_csv(out / 'metrics.csv', index=False)
    table = pd.DataFrame(rows)
    cols = ['f1', 'fpr', 'recall', 'precision', 'ap', 'auc', 'threshold', 'xi']
    summary = table.groupby(['nodes', 'rule'])[cols].agg(['mean', 'std']).round(4)
    summary.to_csv(out / 'summary.csv')
    (out / 'meta.json').write_text(json.dumps(dict(
        seeds=seeds, nodes=nodes, target_fpr=target, epochs=cfg['epochs'], max_rows=cfg['max_rows'],
        seconds=cfg['seconds'], split='fit=389, calibration=94 benign windows (fit+4..train-1), test=239 windows (train+4..)',
        note='Exploratory: same frozen CIC-IDS-2017 subset, test segment previously inspected.',
    ), indent=2), encoding='utf-8')
    print(summary.to_string())


if __name__ == '__main__':
    run()
