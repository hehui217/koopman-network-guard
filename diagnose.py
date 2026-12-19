"""Fixed exploratory contrasts. Never write to the original study directory."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from baselines.gnn_ae import GraphAE
from data.split import prepare
from evaluate.study_metrics import detection


class Multi(GraphAE):
    def samples(self, X):
        return self.tensor(X).unfold(0, 4, 1).movedim(-1, 1)

    def objective(self, batch):
        z, rec = self(batch.flatten(0, 1))
        states = z.reshape(len(batch), 4, *z.shape[1:])
        pred = states[:, 0]
        err = []
        for h in range(1, 4):
            pred = self.K(pred)
            err.append((pred - states[:, h]).square().mean())
        spread = (z.flatten(0, 1).var(0, unbiased=False) + 1e-5).sqrt()
        return rec.mean() + .5 * torch.stack(err).mean() + .1 * (.2 - spread).relu().mean()


def combine(rec, dyn, cal):
    return .5 * sum(x / max(float(np.quantile(x[cal], .95)), 1e-10) for x in (rec, dyn))


def run():
    cfg = yaml.safe_load(Path('configs/cic.yaml').read_text())
    out = Path('outputs/diagnosis')
    scores, diagnostics, drift = [], [], []
    for version, nodes, extra in [('V1',96,False), ('capacity',256,False), ('V2',256,True)]:
        folder = out / version
        d = prepare(cfg['root'], folder, cfg['max_rows'], cfg['seconds'], nodes, structure=extra)
        x, a, b = d['X'], d['nfit'], d['ntrain']
        cal, test = slice(a+4,b), slice(b+4,None)
        split = pd.read_csv(folder/'split.csv')
        ref = pd.read_csv('results/cic/split.csv')
        cols = ['timestamp','label','flows','split']
        pd.testing.assert_frame_equal(split[cols],ref[cols])
        y = d['labels'][test]
        groups = {'fit':np.arange(4,a), 'cal':np.arange(a+4,b),
                  'normal':np.flatnonzero(y==0)+b+4, 'attack':np.flatnonzero(y>0)+b+4}
        for group, idx in groups.items():
            part = split.iloc[idx]
            drift.append(dict(version=version,group=group,windows=len(idx),flows_mean=part.flows.mean(),
                              collisions=part.source_collisions.sum(),active=part.active_sources.sum(),
                              **{f'x{i}_mean':v for i,v in enumerate(x[idx].mean((0,1),dtype=float))}))
        for seed in cfg['seeds']:
            variants = [version]
            if version=='V1': variants += ['shuffle']
            if extra: variants += ['no_K','V3']
            for name in variants:
                torch.manual_seed(seed)
                cls = Multi if name=='V3' else GraphAE
                model = cls(d['adj'], x.shape[-1], dynamics=name!='no_K', device=cfg['device'], epochs=cfg['epochs'])
                fit = x[:a] if name!='shuffle' else x[np.random.default_rng(seed).permutation(a)]
                model.fit(fit)
                with torch.no_grad():
                    z, r = model(model.tensor(x))
                    rec = r.cpu().numpy()
                    joint = model.score(x)
                    streams = {name:joint}
                    if model.K is not None:
                        dyn = np.r_[0., (z[1:] - model.K(z[:-1])).square().mean((1,2)).cpu().numpy()]
                        np.testing.assert_allclose(joint, rec + .5*dyn, rtol=1e-5)
                        if name=='V1':
                            streams.update(rec_only=rec, dyn_only=dyn, balanced=combine(rec,dyn,cal))
                        if name=='V3': streams['V4'] = combine(rec,dyn,cal)
                        z = z.cpu().numpy()
                        center = z[:a].mean(0)
                        for group, idx in groups.items():
                            u = z[idx].astype(float)
                            eig = np.linalg.eigvalsh(np.cov(u.reshape(-1,u.shape[-1]),rowvar=False)).clip(0)
                            p = eig / max(eig.sum(),1e-15)
                            diagnostics.append(dict(seed=seed,model=name,group=group,
                                rec=rec[idx].mean(),dyn=dyn[idx].mean(),share=.5*dyn[idx].sum()/joint[idx].sum(),
                                corr=np.corrcoef(rec[idx],dyn[idx])[0,1],rank=np.exp(-np.sum(p*np.log(p+1e-15))),
                                temporal_var=u.var(0).mean(),node_var=u.var(1).mean(),
                                persistence=np.mean((u-z[idx-1])**2),mean_pred=np.mean((u-center)**2)))
                for tag, values in streams.items():
                    tau = float(np.quantile(values[cal],cfg['quantile']))
                    if tag=='V1':
                        old = pd.read_csv(Path(cfg['output'])/f'timeline_{seed}.csv')
                        np.testing.assert_allclose(values[test],old.score,rtol=1e-4,atol=1e-6)
                        np.testing.assert_array_equal(values[test]>tau,old.alarm)
                    scores.append(dict(seed=seed,model=tag,**detection(y,values[test],tau)))
                    pd.DataFrame(dict(index=np.arange(len(x)),score=values)).to_csv(out/f'{tag}_{seed}.csv',index=False)
                print(version,seed,name,flush=True)
    for file,rows in [('metrics',scores),('diagnostics',diagnostics),('drift',drift)]:
        pd.DataFrame(rows).to_csv(out/f'{file}.csv',index=False)
    print(pd.DataFrame(scores).groupby('model')[['f1','fpr','recall','ap']].mean())


if __name__=='__main__':
    run()
