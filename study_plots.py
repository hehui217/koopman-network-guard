"""Render the primary seed and separate multi-seed summaries without tuning."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve


def render(out):
    meta = json.loads((out/'metrics.json').read_text(encoding='utf8'))['meta']
    seed = meta['config']['seeds'][0]
    df = pd.read_csv(out/f'timeline_{seed}.csv')
    y = df.label > 0
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.prop_cycle':plt.cycler(color=['#006d77','#d05a36','#475da8','#a5781a','#824884','#687b40'])})
    def finish(name):
        plt.tight_layout()
        plt.savefig(out/(name+'.png'), dpi=180, bbox_inches='tight')
        plt.close()
    fig, axes = plt.subplots(1,2,figsize=(9,4))
    for key in ('score','gnn_ae','dmd','iforest','ocsvm','lstm_ae'):
        f,t,_ = roc_curve(y,df[key]); p,r,_ = precision_recall_curve(y,df[key])
        axes[0].plot(f,t,label='full' if key=='score' else key)
        axes[1].plot(r,p)
    axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title=f'ROC  /  seed {seed}')
    axes[1].set(xlabel='Recall',ylabel='Precision',title='Precision–recall')
    axes[0].legend(fontsize=8); axes[1].axhline(y.mean(),ls=':',color='gray')
    finish('roc_pr')
    a = pd.read_csv(out/'ablation.csv').groupby('variant',sort=False)[['f1','fpr']]
    ax = a.mean().plot.bar(yerr=a.std(ddof=1).fillna(0),rot=20,figsize=(8,3.6),capsize=3)
    ax.set(xlabel='',ylabel='Mean ± SD across seeds')
    finish('ablation')
    loc = pd.read_csv(out/'localization.csv')
    fig, axes = plt.subplots(1,2,figsize=(9,3.8))
    for name,g in loc.groupby('method'):
        for ax,key in zip(axes,('conditional','end_to_end')):
            vals = g.groupby('k')[key].mean()
            ax.plot(vals.index,vals,marker='o',label=name)
            ax.set(xticks=[1,3,5,10],ylim=(-0.03,1.04),xlabel='k',ylabel='Hit rate',title=key.replace('_',' ').title())
    axes[0].legend(fontsize=8)
    finish('localization')
    cases = pd.read_csv(out/'cases.csv')
    def timeline(start,stop,title,name):
        piece = df.iloc[start:stop]
        fig,axes = plt.subplots(2,1,sharex=True,figsize=(9,4))
        for ax,key,threshold in zip(axes,['score','drift'],['threshold','drift_threshold']):
            ax.plot(piece.index,piece[key],lw=1.3)
            ax.axhline(df[threshold].iloc[0],ls='--',color='#d05a36')
            for i in piece.index[piece.label>0]:
                ax.axvspan(i-.5,i+.5,color='#e6ac45',alpha=.25,lw=0)
            ax.set_ylabel(key.title())
        ticks = np.unique(np.linspace(start,stop-1,7,dtype=int))
        axes[1].set_xticks(ticks,df.timestamp.iloc[ticks].str[-5:])
        axes[0].set_title(f'{title}  /  seed {seed}    •    shaded: attack    dashed: calibration threshold',fontsize=10)
        finish(name)
    timeline(0,len(df),'Test replay','warning')
    for row in cases[cases.seed==seed].itertuples():
        timeline(max(0,row.start-8),min(len(df),row.stop+8),{2:'DDoS',3:'PortScan'}.get(row.kind,'Demo'),f'case_{row.kind}')
