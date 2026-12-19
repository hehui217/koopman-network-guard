"""Follow-up fine alpha grid for the causal Mahalanobis threshold (exploratory)."""
from pathlib import Path
import numpy as np
import pandas as pd
from drift_control import SEEDS, causal_threshold, fit_mahalanobis, operating_metrics


def run():
    out = Path('outputs/drift_control')
    sp = pd.read_csv(out/'data/split.csv')
    a = int((sp.split=='fit').sum()); b = int(sp.split.isin(['fit','calibration']).sum())
    cal = np.arange(a+4,b); test = np.arange(b+4,len(sp))
    y = sp.label.to_numpy()[test]>0
    rows = []
    for seed in SEEDS:
        rec = np.load(out/f'states_{seed}.npz')['rec']
        maha = fit_mahalanobis(rec[:a]).mahalanobis(np.log1p(rec))
        initial = float(np.quantile(maha[cal],.95))
        for alpha in [.0025,.005,.0075]:
            alarms,taus = causal_threshold(maha,test[0],initial,alpha=alpha,width=60,history=maha[:test[0]])
            r = operating_metrics(y,maha,alarms,test)
            normal = ~y
            r.update(q1_fpr=float(alarms[test][normal][:99].mean()),
                     q2_fpr=float(alarms[test][normal][99:].mean()),
                     q1_recall=float(alarms[test][y][:20].mean()),
                     q2_recall=float(alarms[test][y][20:].mean()),
                     tau_end=float(taus[test][-1]))
            rows.append(dict(seed=seed,alpha=alpha,threshold=initial,**r))
    pd.DataFrame(rows).to_csv(out/'fine_alpha.csv',index=False)
    print(pd.DataFrame(rows).groupby('alpha')[['f1','fpr','recall','precision','q1_fpr','q2_fpr','q1_recall','q2_recall','tau_end']].agg(['mean','std']).round(4).to_string())


if __name__=='__main__': run()
