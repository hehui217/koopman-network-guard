"""Reproducible offline replay. Never substitute a demo for missing real data."""
import argparse
import csv
import json
import random
import time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch
import yaml
from data.split import prepare, prepare_demo
from baselines import fit_all
from detect.spectral_warning import drift_series
from detect.modal_attribution import modal_scores
from evaluate.study_metrics import detection, warning, localization, rank, evt_threshold


def save(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def clock(ts):
    return datetime.fromtimestamp(int(ts), timezone.utc).strftime('%Y-%m-%d %H:%M')


def run(cfg):
    out = Path(cfg['output'])
    out.mkdir(exist_ok=True, parents=True)
    device = cfg['device']
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this configuration')
    torch.set_num_threads(4)
    if cfg['source']=='cic_ids':
        data = prepare(cfg['root'], out, cfg['max_rows'], cfg['seconds'], cfg['nodes'])
    elif cfg['source']=='synthetic':
        data = prepare_demo(out, seed=42)
    else:
        raise ValueError('Unsupported source')
    X, adj, fit, train = (data[k] for k in ('X','adj','nfit','ntrain'))
    assert np.isfinite(X).all() and np.isfinite(adj).all()
    assert 5 < fit < train-5 < len(X)-10 and not np.any(data['labels'][:train])
    val, test = slice(fit+4,train), slice(train+4,None)
    y = np.asarray(data['labels'])[test]
    if len(np.unique(y>0))!=2:
        raise ValueError('Need normal and attack windows')
    ts = [clock(t) for t in data['timestamps'][test]]
    tables = {k:[] for k in ['main','ablation','warning','events','localization','cost','cases']}
    meta = dict(config=cfg, torch=str(torch.__version__), device=torch.cuda.get_device_name() if device=='cuda' else device,
                fit=int(fit), calibration=train-fit-4, test=len(y), counts={str(k):int(sum(y==k)) for k in np.unique(y)}, models={})
    print(meta, flush=True)
    for seed in cfg['seeds']:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device=='cuda':
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        m = fit_all(X, adj, fit, device, seed, cfg['epochs'])
        if device=='cuda':
            torch.cuda.synchronize()
        elapsed = time.perf_counter()-t0
        meta['models'][seed] = m['info']
        tables['cost'].append(dict(seed=seed, fit_score_seconds=elapsed,
            peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None))
        def calibrate(score):
            assert score.shape==(len(X),) and np.isfinite(score).all()
            return float(np.quantile(score[val],cfg['quantile']))
        metrics = {}
        for name, raw in m['scores'].items():
            metrics[name] = dict(seed=seed, method=name, **detection(y,raw[test],calibrate(raw)))
        # Optional EVT/GPD tail calibration for comparison (benign calibration scores only).
        evt_metrics = {}
        use_evt = bool(cfg.get('evt_threshold', False))
        if use_evt:
            for name, raw in m['scores'].items():
                benign = raw[val]
                tau_evt = float(evt_threshold(benign, target_fpr=float(cfg.get('evt_fpr', 0.01))))
                evt_metrics[name] = dict(seed=seed, method=name, **detection(y,raw[test],tau_evt),
                                         threshold=tau_evt, calibrator='evt_gpd')
            metrics.update({k+':evt':v for k,v in evt_metrics.items()})
        tables['main'].extend(metrics[k] for k in ('full','iforest','ocsvm','lstm_ae','gnn_ae','dmd'))
        score = m['scores']['full'][test]
        threshold = metrics['full']['threshold']
        alarm = score>threshold
        z, K = m['z'], m['K']
        m['info']['modal_basis_condition'] = float(np.linalg.cond(np.linalg.eig(K.astype(np.float64))[1]))
        t0 = time.perf_counter()
        drift = drift_series(z,K,fit,width=5)
        tau = calibrate(drift)
        drift = drift[test]
        warn = drift>tau
        modal, energy = modal_scores(z,K)
        assert np.isfinite(modal).all() and np.isfinite(energy).all()
        tables['cost'][-1]['offline_drift_modal_ms_per_window'] = 1000*(time.perf_counter()-t0)/len(X)
        warnings, events = warning(y,warn,alarm)
        tables['warning'].extend(dict(seed=seed,threshold=tau,**r) for r in warnings)
        tables['events'].extend(dict(seed=seed,time=ts[r['start']],**r) for r in events)
        candidates, sources = data['candidates'][test], data['sources'][test]
        methods = dict(modal=modal[test], gradient=m['gradient'][test], attention=m['attention'][test])
        loc = localization(y,alarm,candidates,sources,methods)
        tables['localization'].extend(dict(seed=seed,**r) for r in loc)
        for variant, key in [('full','full'),('no_graph','no_graph'),('no_koopman','gnn_ae'),
                             ('latent_dmd','latent_dmd'),('no_warning','full'),('no_modal','full')]:
            r = metrics[key]
            # Downstream modules cannot change the detector's F1. Missing != 0.
            tables['ablation'].append(dict(seed=seed,variant=variant,f1=r['f1'],fpr=r['fpr'],
                warning_fpr=float(warn[y==0].mean()) if variant in ('full','no_modal') else None,
                top5_e2e=loc[2]['end_to_end'] if variant in ('full','no_warning') else None))
        timeline, alerts = [], []
        for i,t in enumerate(ts):
            timeline.append(dict(timestamp=t,label=int(y[i]),score=score[i],threshold=threshold,alarm=int(alarm[i]),
                                 drift=drift[i],drift_threshold=tau,triggered=int(warn[i]),
                                 **{k:raw[test][i] for k,raw in m['scores'].items() if k!='full'}))
            if alarm[i]:
                alerts.append(dict(timestamp=t, candidates=rank(methods['modal'][i],candidates[i])[:10],
                                   energy=energy[test][i].tolist()))
        save(out/f'timeline_{seed}.csv',timeline)
        (out/f'alerts_{seed}.json').write_text(json.dumps(alerts,allow_nan=False),encoding='utf-8')
        for kind in sorted(set(r['kind'] for r in events)):
            e = max((r for r in events if r['kind']==kind),key=lambda r:r['stop']-r['start'])
            a,b = e['start'],e['stop']
            i = a+(e['alarm_delay'] or 0)
            ranks = rank(methods['modal'][i],candidates[i]) if alarm[i] else []
            pos = next((j for j,(ip,_) in enumerate(ranks,1) if ip in sources[i]),None)
            tables['cases'].append(dict(seed=seed,time=ts[a],**e,length=b-a,alarms=int(alarm[a:b].sum()),
                                        pool=len(ranks) if alarm[i] else None,first_rank=pos))
        print(seed,metrics['full'],warnings,flush=True)
        for key,rows in tables.items():
            save(out/f'{key}.csv',rows)
    (out/'metrics.json').write_text(json.dumps(dict(meta=meta,**tables),indent=2,allow_nan=False),encoding='utf-8')
    from study_plots import render
    render(out)
    from scripts.replay import build
    build(out)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/cic.yaml')
    parser.add_argument('--root')
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    if args.root:
        config['root'] = args.root
    run(config)
