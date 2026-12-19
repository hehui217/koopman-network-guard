"""Check whether the Mahalanobis gain requires training the encoder with K."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from baselines.gnn_ae import GraphAE
from data.split import prepare
from drift_control import SEEDS, fit_mahalanobis, operating_metrics


def run():
    out=Path('outputs/drift_control')
    cfg=yaml.safe_load(Path('configs/cic.yaml').read_text())
    d=prepare(cfg['root'],out/'data',cfg['max_rows'],cfg['seconds'],cfg['nodes'])
    x,a,b=d['X'],d['nfit'],d['ntrain'];cal=np.arange(a+4,b);test=np.arange(b+4,len(x))
    y=d['labels'][test]>0;rows=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=GraphAE(d['adj'],x.shape[-1],dynamics=False,device='cuda',epochs=cfg['epochs']).fit(x[:a])
        xt=model.tensor(x)
        with torch.no_grad():
            z,_=model(xt);rec=(model.decoder(z)-xt).square().mean(-1).cpu().numpy().astype(float)
        if seed in [42,123,456]:
            old=pd.read_csv(f'outputs/cic/timeline_{seed}.csv')
            np.testing.assert_allclose(rec.mean(1)[b+4:],old.gnn_ae,rtol=1e-4,atol=1e-6)
        np.savez_compressed(out/f'no_k_states_{seed}.npz',rec=rec)
        for name,s in [('node_sq_z',(((rec-rec[:a].mean(0))/rec[:a].std(0))**2).mean(1)),
                       ('maha_no_k',fit_mahalanobis(rec[:a]).mahalanobis(np.log1p(rec)))]:
            tau=float(np.quantile(s[cal],.95));alarm=s>tau
            rows.append(dict(seed=seed,score=name,threshold=tau,**operating_metrics(y,s,alarm,test)))
        print(seed,'finished',flush=True)
    pd.DataFrame(rows).to_csv(out/'no_k_score_controls.csv',index=False)
    print(pd.DataFrame(rows).groupby('score')[['f1','fpr','recall','auc','ap','recall_at_5fpr']].agg(['mean','std']).round(4).to_string())


if __name__=='__main__':run()
