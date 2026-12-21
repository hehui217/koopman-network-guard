"""Build route-A figures from committed CSV results; never touches results/cic."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
from scipy import stats

OUT = Path('results/route_a')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 11,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 160})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches='tight')
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(12.4, 5.6))
    ax.set_xlim(0, 124); ax.set_ylim(0, 56); ax.axis('off')
    boxes = [
        (2, 42, 27, 12, 'Raw CSV audit\nrow order / timestamps / duplicates', '#e8f1fb'),
        (34, 42, 27, 12, 'Fit-only preprocessing\nlog1p counts; graph from fit prefix', '#e8f1fb'),
        (66, 42, 27, 12, 'Graph encoder + decoder\nlatent z (16-d), per-node r(t,j)', '#e8f1fb'),
        (98, 42, 24, 12, 'Two training arms\nwith-K  |  no-K', '#fff1d6'),
        (2, 22, 27, 12, 'Per-node energy\naverage squared error over 8 features', '#e8f7ee'),
        (34, 22, 27, 12, 'log1p -> Ledoit-Wolf\nfit-only mean and covariance', '#e8f7ee'),
        (66, 22, 27, 12, 'Squared Mahalanobis score\ns(t) = (y-mu)^T Sigma^-1 (y-mu)', '#e8f7ee'),
        (98, 22, 24, 12, 'Benign calibration only\nQ0.90 threshold u; GPD fit', '#ffebe5'),
        (34, 2, 27, 12, 'Target-FPR inversion\nalarm if s(t) > tau(target)', '#ffebe5'),
        (66, 2, 27, 12, 'Offline evidence tables\nTP/FP/FN/TN; AP/AUC; seed spread', '#ffebe5'),
        (98, 2, 24, 12, 'Exploratory results\nnot a sealed evaluation', '#fff1d6'),
    ]
    for x, y, w, h, text, color in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.35,rounding_size=1.2', fc=color, ec='#43556a', lw=1.0))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=9.2)
    def arrow(a, b, style='-|>', ls='-', color='#33475b', rad=0.0):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=13, lw=1.25, color=color, linestyle=ls, connectionstyle=f'arc3,rad={rad}'))
    arrow((29.5, 48), (33.5, 48)); arrow((61.5, 48), (65.5, 48)); arrow((93.5, 48), (97.5, 48))
    arrow((110, 41.5), (110, 34.6), ls='--', color='#8a6a2f')
    arrow((15.5, 41.5), (15.5, 34.6)); arrow((29.5, 28), (33.5, 28)); arrow((61.5, 28), (65.5, 28)); arrow((93.5, 28), (97.5, 28))
    arrow((110, 21.5), (110, 14.6)); arrow((97.5, 8), (93.5, 8)); arrow((65.5, 8), (61.5, 8)); arrow((33.5, 8), (29.5, 8))
    ax.text(48, 52.5, 'DETECTION PATH: PER-NODE RECONSTRUCTION ENERGY ONLY (NO EVOLUTION TERM IN THE SCORE)', ha='center', fontsize=9.2, fontweight='bold', color='#33475b')
    save(fig, 'fig5_1_route_a_architecture.png')


def main_thresholds(evt):
    m = evt[evt.score == 'maha_lw']
    specs = [('gpd', 0.01, 'GPD @ target 1%'), ('empirical', 0.01, 'Empirical 99th pct'), ('pctl', 0.95, 'Empirical 95th pct (P95)')]
    colors = ['#1b6a52', '#5c85b5', '#c47c32']
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
    for ax, col, title in [(axes[0], 'f1', 'F1-score'), (axes[1], 'fpr', 'False positive rate on benign test windows')]:
        means, sds, labels = [], [], []
        for cal, par, label in specs:
            g = m[(m.calibrator == cal) & np.isclose(m.param.fillna(-1), par)][col]
            means.append(g.mean()); sds.append(g.std(ddof=1)); labels.append(label)
        x = np.arange(3)
        ax.bar(x, means, width=0.58, color=colors, yerr=sds, capsize=5, error_kw=dict(lw=1.3))
        for xi, mu, sd in zip(x, means, sds):
            ax.text(xi, mu + sd + (0.035 if col == 'f1' else 0.006), f'{mu:.3f}' + (f' ± {sd:.3f}' if col == 'f1' else f' ({mu*100:.2f}%)'), ha='center', va='bottom', fontsize=9)
        ax.set_xticks(x, ['GPD\ntarget 1%', 'Empirical\n99th pct', 'Empirical\n95th pct'], fontsize=9)
        ax.set_title(title, pad=12)
        ax.grid(axis='y', alpha=0.2); ax.set_axisbelow(True)
        if col == 'f1':
            ax.set_ylim(0, 1.04); ax.set_ylabel('Mean ± sample SD (5 seeds)')
        else:
            ax.set_ylim(0, 0.175); ax.set_ylabel('Mean FPR (benign test)')
    fig.suptitle('maha_lw score fixed; only the benign-calibrated threshold changes', y=1.02, fontsize=11)
    save(fig, 'fig6_1_main_threshold_operating_points.png')


def design_ablation(maha):
    b = maha[(maha['rule'] == 'gpd') & np.isclose(maha['target'].fillna(-1), 0.01)]
    dists = ['mahalanobis', 'diagonal', 'euclidean']; arms = ['with_k', 'no_k']
    colors = ['#1b6a52', '#9b6fb0']; labels = ['with-K training', 'no-K training']
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), sharex=True)
    x = np.arange(3); w = 0.35
    for ax, col, title in [(axes[0], 'f1', 'Mean of seed means (9 designs each) ± SD'), (axes[1], 'fpr', 'Mean FPR ± SD across seeds')]:
        for j, (arm, color, lab) in enumerate(zip(arms, colors, labels)):
            g = b[b['arm'] == arm]
            # Each seed first averages its 9 designs; SD is then across five seeds.
            per_seed = g.groupby(['seed', 'distance'])[col].mean().unstack()
            means = per_seed[dists].mean().to_numpy(); sds = per_seed[dists].std(ddof=1).to_numpy()
            pos = x + (j - 0.5) * w
            ax.bar(pos, means, width=w, yerr=sds, capsize=4, color=color, label=lab)
            for p, mu, sd in zip(pos, means, sds):
                txt = f'{mu:.3f}' if col == 'f1' else f'{mu*100:.2f}%'
                ax.text(p, mu + sd + (0.015 if col == 'f1' else 0.003), txt, ha='center', fontsize=8)
        ax.set_xticks(x, ['Full\nMahalanobis', 'Diagonal\nMahalanobis', 'Squared\nEuclidean'])
        ax.set_title(title, fontsize=10)
        ax.grid(axis='y', alpha=0.2); ax.set_axisbelow(True)
    axes[0].set_ylim(0, 1.04); axes[0].set_ylabel('F1'); axes[1].set_ylim(0, 0.085); axes[1].set_ylabel('FPR')
    axes[0].legend(frameon=False, loc='lower left')
    fig.suptitle('Design ablation at GPD target FPR 1%: 9 designs per seed for each distance', y=1.02, fontsize=11)
    save(fig, 'fig6_2_distance_arm_ablation.png')


def buckets(b):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), sharex=True)
    ns = sorted(b.nodes.unique())
    for ax, col, title in [(axes[0], 'f1', 'Mean F1 ± sample SD (3 seeds)'), (axes[1], 'fpr', 'Mean FPR ± sample SD (3 seeds)')]:
        for rule, lab, color, marker in [('gpd', 'GPD target 1%', '#1b6a52', 'o'), ('p95', 'Empirical P95', '#c47c32', 's')]:
            g = b[b.rule == rule].groupby('nodes')[col].agg(['mean', 'std']).loc[ns]
            ax.errorbar(ns, g['mean'], yerr=g['std'], marker=marker, capsize=4, lw=1.6, color=color, label=lab)
        ax.set_xscale('log', base=2); ax.set_xticks(ns, labels=[str(n) for n in ns]); ax.set_xlabel('Hash buckets N')
        ax.set_title(title, fontsize=10); ax.grid(alpha=0.2); ax.set_axisbelow(True)
    axes[0].set_ylim(0.5, 1.0); axes[0].set_ylabel('F1'); axes[1].set_ylim(-0.005, 0.23); axes[1].set_ylabel('FPR')
    axes[0].legend(frameon=False, loc='lower left')
    fig.suptitle('Bucket-count sensitivity: each N retrained from raw CSV', y=1.02, fontsize=11)
    save(fig, 'fig6_3_bucket_sensitivity.png')


def mechanism(probe):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.15))
    ax = axes[0]
    seed = 42; n = 94; df = 96
    for arm, color, lab in [('with_k', '#1b6a52', 'with-K encoder'), ('no_k', '#9b6fb0', 'no-K encoder')]:
        # Recompute calibration-only squared distance for the QQ panel from the cached state.
        prefix = 'states' if arm == 'with_k' else 'no_k_states'
        from sklearn.covariance import LedoitWolf
        rec = np.load(f'outputs/drift_control/{prefix}_{seed}.npz')['rec']
        y = np.log1p(rec)
        f = LedoitWolf().fit(y[:389]); s = f.mahalanobis(y[393:487])
        from evaluate.study_metrics import gpd_fit_excesses, gpd_threshold_from_fpr
        row = probe[(probe.arm == arm) & (probe.seed == seed)].iloc[0]
        xi, beta, u = gpd_fit_excesses(s)
        assert np.isclose(f.shrinkage_, row['shrinkage'], atol=1e-8)
        assert row['tau_gpd_1pct'] > row['tau_gpd_5pct'] > row['u'] > 0
        assert np.isclose(u, row['u'], atol=1e-5) and np.isclose(xi, row['xi'], atol=1e-5)
        assert np.isclose(beta, row['beta'], atol=1e-5)
        assert np.isclose(gpd_threshold_from_fpr(xi, beta, u, s, 0.05), row['tau_gpd_5pct'], atol=1e-8)
        assert np.isclose(gpd_threshold_from_fpr(xi, beta, u, s, 0.01), row['tau_gpd_1pct'], atol=1e-8)
        probs = (np.arange(len(s)) + 0.5) / len(s)
        ax.plot(stats.chi2.ppf(probs, df), np.sort(s), marker='o', ms=3.5, lw=1.2, color=color, label=lab)
    lim = [55, 760]
    ax.plot(lim, lim, ls='--', lw=1.1, color='#555555', label='Chi-square(96) reference')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel('Theoretical chi-square(96) quantile'); ax.set_ylabel('Observed squared Mahalanobis score')
    ax.set_title('(a) Calibration QQ plot, seed 42 (94 benign windows)'); ax.grid(alpha=0.2, which='both'); ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    seeds = sorted(probe.seed.unique()); x = np.arange(len(seeds)); w = 0.36
    for j, (arm, color, lab) in enumerate([('with_k', '#1b6a52', 'with-K encoder'), ('no_k', '#9b6fb0', 'no-K encoder')]):
        g = probe[probe.arm == arm].set_index('seed').loc[seeds]
        vals = g.tau_gpd_1pct.to_numpy(); cv = g.tau_gpd_1pct.std(ddof=1) / g.tau_gpd_1pct.mean()
        bars = ax.bar(x + (j - 0.5) * w, vals, w, color=color, label=f'{lab} (CV {cv*100:.1f}%)')
        for xi, val in zip(x + (j - 0.5) * w, vals):
            ax.text(xi, val + 10, f'{val:.0f}', ha='center', fontsize=8)
    ax.set_xticks(x, [str(s) for s in seeds]); ax.set_xlabel('Training seed'); ax.set_ylabel('GPD threshold at target FPR 1%')
    ax.set_title('(b) Fitted threshold under benign calibration only'); ax.set_ylim(0, 650); ax.grid(axis='y', alpha=0.2); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8, loc='upper left')
    fig.suptitle('Mechanism probe: both encoders are far from Gaussian; K does not establish Gaussianity', y=1.02, fontsize=10.5)
    save(fig, 'fig4_1_mechanism_diagnostics.png')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    evt = pd.read_csv('results/evt_calibration/metrics.csv')
    maha = pd.read_csv('results/maha_ablation/metrics.csv')
    b = pd.read_csv('results/bucket_sensitivity/metrics.csv')
    probe = pd.read_csv('results/koopman_mechanism/probe.csv')
    assert len(evt) == 120 and len(maha) == 810 and len(b) == 30 and len(probe) == 10
    architecture(); main_thresholds(evt); design_ablation(maha); buckets(b); mechanism(probe)
    print('generated', sorted(p.name for p in OUT.glob('*.png')))


if __name__ == '__main__':
    main()
