"""Recompute per-seed thresholds and confusion counts from local score traces."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score


def check():
    root = Path('outputs/diagnosis')
    split = pd.read_csv(root/'V1/split.csv')
    metrics = pd.read_csv(root/'metrics.csv')
    assert len(metrics)==30 and not metrics.duplicated(['seed','model']).any()
    assert set(metrics.seed)=={42,123,456}
    c = split.index[split.split=='calibration'][4:]
    t = split.index[split.split=='test'][4:]
    assert (len(c),len(t))==(94,239)
    y = split.label.to_numpy()[t]>0
    for row in metrics.itertuples():
        trace = pd.read_csv(root/f'{row.model}_{row.seed}.csv')
        np.testing.assert_array_equal(trace['index'],split.index)
        v = trace.score.to_numpy()
        assert np.isfinite(v).all()
        tau = np.percentile(v[c],95)
        np.testing.assert_allclose(tau,row.threshold,rtol=1e-6)
        pred = v[t]>tau
        tp,fp = sum(pred & y),sum(pred & ~y)
        assert (tp,fp,41-tp,198-fp)==(row.tp,row.fp,row.fn,row.tn)
        np.testing.assert_allclose([2*tp/(41+tp+fp),fp/198,tp/41,average_precision_score(y,v[t])],
                                   [row.f1,row.fpr,row.recall,row.ap])
    print('Verified 30 score series: thresholds, TP/FP/FN/TN, F1, FPR, recall, AP')


if __name__=='__main__':
    check()
