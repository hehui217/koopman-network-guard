"""Independent recomputation of exploratory drift-control operating metrics."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drift_control import causal_threshold
from detect.rolling_operator import operator_spectra


def check(root=Path('outputs/drift_control')):
    split = pd.read_csv(root / 'data/split.csv')
    original = pd.read_csv('results/cic/split.csv')
    pd.testing.assert_frame_equal(split[['timestamp', 'label', 'flows', 'split']],original[['timestamp', 'label', 'flows', 'split']])
    a = int((split.split == 'fit').sum())
    b = int(split.split.isin(['fit', 'calibration']).sum())
    assert (a,b,len(split)) == (389,487,730)
    cal = np.arange(a+4,b); test = np.arange(b+4,len(split))
    y = split.label.to_numpy()[test] > 0
    table = pd.read_csv(root / 'metrics.csv')
    assert len(table)==60 and not table.duplicated(['seed','score','alpha']).any()
    checked=0; maha_scores={}
    for seed in [42,123,456,789,1024]:
        state = np.load(root / f'states_{seed}.npz')
        rec, dyn = state['rec'], state['dyn']
        assert rec.shape==(730,96) and np.isfinite(rec).all()
        assert (rec >= 0).all()
        joint = rec.mean(1) + .5*dyn
        if seed in [42,123,456]:
            old = pd.read_csv(f'outputs/cic/timeline_{seed}.csv')
            np.testing.assert_allclose(joint[b+4:],old.score,rtol=1e-4,atol=1e-6)
        scalar = rec.mean(1)
        maha = LedoitWolf().fit(np.log1p(rec[:a])).mahalanobis(np.log1p(rec))
        maha_scores[seed]=maha
        for name, values in {'rec_static':scalar,'maha_static':maha}.items():
            part = table[table.seed.eq(seed)&table.score.eq(name)].set_index('alpha')
            assert set(part.index)=={0.0,.01,.02,.05,.1,.2}
            for alpha,row in part.iterrows():
                hist = list(values[:test[0]][-60:]); tau = float(values[cal][0]*0+np.quantile(values[cal],.95))
                bins = []
                for t in test:
                    bins.append(values[t] > tau)
                    hist.append(float(values[t])); hist = hist[-60:]
                    if alpha: tau = (1-alpha)*tau + alpha*float(np.quantile(hist,.95))
                bins = np.asarray(bins); s=values[test]
                tp=int(np.sum(y&bins));fp=int(np.sum(~y&bins));fn=int(np.sum(y&~bins));tn=int(np.sum(~y&~bins))
                assert (tp,fp,fn,tn,int(bins.sum()),tn+fp)==(row.tp,row.fp,row.fn,row.tn,row.alarms,row.normal_windows),(seed,name,alpha)
                np.testing.assert_allclose([2*tp/max(2*tp+fp+fn,1),fp/(fp+tn),tp/(tp+fn),average_precision_score(y,s),roc_auc_score(y,s)],
                                           [row.f1,row.fpr,row.recall,row.ap,row.auc],rtol=1e-9,atol=1e-12)
                assert np.isfinite(row.threshold)
                checked+=1
    controls=pd.read_csv(root/'score_controls.csv')
    assert len(controls)==30
    m=table[table.score.eq('maha_static')&table.alpha.eq(0)].set_index('seed')
    c=controls[controls.score.eq('maha_lw')].set_index('seed')
    for col in ['f1','fpr','recall','ap']:
        np.testing.assert_allclose(m[col].loc[c.index],c[col],rtol=1e-9)
    fine=pd.read_csv(root/'fine_alpha.csv')
    assert len(fine)==15 and not fine.duplicated(['seed','alpha']).any()
    for row in fine.itertuples():
        s=maha_scores[row.seed]; initial=float(np.quantile(s[cal],.95))
        alarms,taus=causal_threshold(s,test[0],initial,alpha=row.alpha,width=60,history=s[:test[0]])
        obs=alarms[test]; normal=~y
        tp=int(np.sum(obs&y));fp=int(np.sum(obs&~y));fn=int(np.sum(y&~obs));tn=int(np.sum(~y&~obs))
        assert (tp,fp,fn,tn,int(obs.sum()),tn+fp)==(row.tp,row.fp,row.fn,row.tn,row.alarms,row.normal_windows)
        np.testing.assert_allclose([2*tp/max(2*tp+fp+fn,1),fp/(fp+tn),tp/(tp+fn),tp/(tp+fp),
                                   obs[normal][:99].mean(),obs[normal][99:].mean(),
                                   obs[y][:20].mean(),obs[y][20:].mean(),taus[test][-1]],
                                   [row.f1,row.fpr,row.recall,row.precision,row.q1_fpr,row.q2_fpr,
                                    row.q1_recall,row.q2_recall,row.tau_end],rtol=1e-9,atol=1e-12)
        checked+=1
    radmet=pd.read_csv(root/'spectral_metrics.csv'); events=pd.read_csv(root/'spectral_events.csv').set_index('seed')
    assert len(radmet)==15 and len(events)==5
    for seed in [42,123,456,789,1024]:
        saved=np.load(root/f'radius_{seed}.npz'); K=saved['K']; z=np.load(root/f'states_{seed}.npz')['z']
        radii=np.abs(operator_spectra(z,K,a,width=5)).max(axis=1)
        np.testing.assert_allclose(radii,saved['radii'],rtol=1e-10,atol=1e-12)
        center=float(np.median(radii[cal]));limit=float(np.quantile(np.abs(radii[cal]-center),.95));trigger=np.abs(radii-center)>limit
        np.testing.assert_array_equal(trigger,saved['trigger'])
        event=events.loc[seed]
        np.testing.assert_allclose([center,limit,trigger[cal].mean(),trigger[test][~y].mean(),trigger[test][y].mean()],
                                   [event.center,event.limit,event.cal_rate,event.normal_rate,event.attack_rate])
        for row in radmet[radmet.seed.eq(seed)].itertuples():
            alarms,_=causal_threshold(maha_scores[seed],test[0],float(np.quantile(maha_scores[seed][cal],.95)),
                                      alpha=row.alpha,width=60,history=maha_scores[seed][:test[0]],
                                      trigger=trigger,alpha_high=row.alpha_high)
            obs=alarms[test];tp=int(np.sum(obs&y));fp=int(np.sum(obs&~y));fn=int(np.sum(y&~obs));tn=int(np.sum(~y&~obs))
            assert (tp,fp,fn,tn,int(obs.sum()))==(row.tp,row.fp,row.fn,row.tn,row.alarms)
            np.testing.assert_allclose([2*tp/(2*tp+fp+fn),fp/(fp+tn),tp/(tp+fn),tp/(tp+fp)],
                                       [row.f1,row.fpr,row.recall,row.precision])
            checked+=1
    nk=pd.read_csv(root/'no_k_score_controls.csv'); assert len(nk)==10
    for row in nk.itertuples():
        rec=np.load(root/f'no_k_states_{row.seed}.npz')['rec']
        if row.seed in [42,123,456]:
            old=pd.read_csv(f'outputs/cic/timeline_{row.seed}.csv')
            np.testing.assert_allclose(rec.mean(1)[b+4:],old.gnn_ae,rtol=1e-4,atol=1e-6)
        if row.score=='maha_no_k':
            s=LedoitWolf().fit(np.log1p(rec[:a])).mahalanobis(np.log1p(rec))
        else:
            s=(((rec-rec[:a].mean(0))/rec[:a].std(0))**2).mean(1)
        tau=float(np.quantile(s[cal],.95)); obs=s[test]>tau
        tp=int(np.sum(obs&y));fp=int(np.sum(obs&~y));fn=int(np.sum(y&~obs));tn=int(np.sum(~y&~obs))
        assert (tp,fp,fn,tn,int(obs.sum()),tn+fp)==(row.tp,row.fp,row.fn,row.tn,row.alarms,row.normal_windows)
        np.testing.assert_allclose([2*tp/(2*tp+fp+fn),fp/(fp+tn),tp/(tp+fn),average_precision_score(y,s[test])],
                                   [row.f1,row.fpr,row.recall,row.ap])
        checked+=1
    print('Verified',checked,'operating points; original score reproductions; 30 score-form controls; 10 no-K controls; 5 radius-trigger trajectories')


if __name__=='__main__': check()
