"""Independently reconcile exported CSV files with the split manifest."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def check(root):
    def load(key):
        return pd.read_csv(root/(key+'.csv'))
    report = json.loads((root/'metrics.json').read_text(encoding='utf-8'))
    cfg = report['meta']['config']
    split = load('split')
    assert split.dataset.unique().tolist()==['CIC-IDS-2017' if cfg['source']=='cic_ids' else 'demo']
    assert split.timestamp.is_monotonic_increasing and split.timestamp.is_unique
    assert not split[split.split!='test'].label.any()
    test = split[split.split=='test'].iloc[4:]
    main, loc, ab, warnings = map(load,['main','localization','ablation','warning'])
    for seed in cfg['seeds']:
        timeline = load(f'timeline_{seed}')
        assert list(test.wall_clock.str[:16])==list(timeline.timestamp)
        assert list(test.label)==list(timeline.label)
        y = timeline.label.to_numpy()>0
        assert len(main[main.seed==seed])==6 and len(ab[ab.seed==seed])==6
        for row in main[main.seed==seed].itertuples():
            pred = timeline['score' if row.method=='full' else row.method].to_numpy()>row.threshold
            np.testing.assert_allclose(f1_score(y,pred),row.f1)
            np.testing.assert_allclose(pred[~y].mean(),row.fpr)
            assert (row.tp,row.fp,row.fn,row.tn)==((pred&y).sum(),(pred&~y).sum(),(~pred&y).sum(),(~pred&~y).sum())
        np.testing.assert_allclose(warnings[warnings.seed==seed].fpr,timeline.triggered[~y].mean())
        assert list(timeline.triggered)==list(timeline.drift>timeline.drift_threshold)
        assert list(timeline.alarm)==list(timeline.score>timeline.threshold)
        alerts = json.loads((root/f'alerts_{seed}.json').read_text(encoding='utf-8'))
        assert [r['timestamp'] for r in alerts]==list(timeline.timestamp[timeline.alarm==1])
        groups = loc[loc.seed==seed].groupby('method')
        assert len(groups)==4
        for _,g in groups:
            assert list(g.k)==[1,3,5,10] and g.hits.is_monotonic_increasing
            assert (g.alarms==timeline.alarm[y].sum()).all() and (g.attacks==y.sum()).all()
            np.testing.assert_allclose(g.end_to_end,g.hits/y.sum())
        print(cfg['source'],seed,len(y),'test windows;',len(alerts),'alerts; verified')


if __name__=='__main__':
    check(Path(sys.argv[1]))
