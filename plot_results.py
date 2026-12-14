"""Plot ADBench comparisons and synthetic scalability results."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).resolve().parent
RESULTS_FILE = DATA_DIR / "results.csv"
SYNTHETIC_FILE = DATA_DIR / "synthetic_scalability.csv"
FIGURES_DIR = DATA_DIR / "figures"

METRICS = {'ap': 'Average Precision (AP)', 'relative_ap_pct': 'Relative AP improvement (%)', 'train_s': 'Training time (s)',
           'score_s': 'Scoring time (s)', 'total_s': 'Training + scoring time (s)',
           'memory_mb': 'Peak traced allocations (MB)'}
METHODS = {'IForest': 'Isolation Forest', 'kNN': 'kNN', 'ECOD': 'ECOD', 'AE': 'Autoencoder'}
COLORS = dict(zip(METHODS, plt.rcParams['axes.prop_cycle'].by_key()['color']))
MARKERS = dict(zip(METHODS, ['o', 's', '^', 'D']))


def load_results(path):
    df = pd.read_csv(path)
    failed = df['status'].ne('ok')
    print(f'{path.name}: {len(df)} runs, {failed.sum()} unsuccessful (excluded)')
    df = df.loc[~failed].copy()
    for col in ['ap', 'baseline', 'train_s', 'score_s', 'memory_mb']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['total_s'] = df.train_s + df.score_s
    # Random baseline is the anomaly rate in the test set.
    df['relative_ap_pct'] = 100 * (df.ap - df.baseline) / df.baseline.where(df.baseline > 0)
    return df


def mean_over_seeds(df, keys, metric):
    # Synthetic runs share a generated pool: average model seeds first,
    # then calculate variability across independent pool seeds.
    if 'pool_seed' in df:
        df = df.groupby(keys + ['pool_seed'], as_index=False)[metric].mean()
    return df.groupby(keys)[metric].agg(['mean', 'std', 'count']).reset_index()


def save_figure(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f'{name}.png', dpi=300, bbox_inches='tight')
    fig.savefig(out / f'{name}.svg', bbox_inches='tight')
    plt.close(fig)


def scale_y(ax, metric, values):
    if metric == 'ap':
        ax.set_ylim(0, 1.05)
    elif metric == 'relative_ap_pct':
        ax.axhline(0, color='gray', linestyle='--', label='Random baseline (0%)')
    elif metric.endswith('_s'):
        ax.set_yscale('log' if (values.dropna() > 0).all() else 'symlog',
                      **({} if (values.dropna() > 0).all() else {'linthresh': .01}))


def plot_scalability(df, x, xlabel, title, out, prefix, logx=True):
    for metric, ylabel in METRICS.items():
        fig, ax = plt.subplots(figsize=(8, 5))
        stats = mean_over_seeds(df, [x, 'method'], metric)
        for method, label in METHODS.items():
            s = stats[stats.method.eq(method)].sort_values(x)
            if s.empty:
                continue
            ax.errorbar(s[x], s['mean'], yerr=s['std'].fillna(0), marker=MARKERS[method],
                        color=COLORS[method], label=label, capsize=3, linewidth=1.6)
        if metric == 'ap':
            b = df.groupby(x).baseline.mean().sort_index()
            ax.plot(b.index, b.values, '--', color='gray', label='Random AP baseline')
        if logx:
            ax.set_xscale('log')
        scale_y(ax, metric, df[metric])
        ax.set(xlabel=xlabel, ylabel=ylabel, title=f'{title}: {ylabel}')
        ax.grid(True, alpha=.25)
        ax.legend()
        save_figure(fig, out, f'{prefix}_{metric}')


def plot_full_datasets(df, out):
    full = df[df.dataset.isin(['census', 'donors', 'fraud'])]
    datasets = sorted(full.dataset.unique())
    for metric, ylabel in METRICS.items():
        fig, ax = plt.subplots(figsize=(8, 5))
        stats = mean_over_seeds(full, ['dataset', 'method'], metric)
        x = np.arange(len(datasets))
        width = .19
        for i, (method, label) in enumerate(METHODS.items()):
            s = stats[stats.method.eq(method)].set_index('dataset').reindex(datasets)
            ax.bar(x + (i-1.5)*width, s['mean'], width, yerr=s['std'].fillna(0),
                   capsize=3, label=label, color=COLORS[method])
        if metric == 'ap':
            for i, dataset in enumerate(datasets):
                b = full.loc[full.dataset.eq(dataset), 'baseline'].mean()
                ax.hlines(b, i-.43, i+.43, colors='gray', linestyles='--',
                          label='Random AP baseline' if i == 0 else None)
        ax.set_xticks(x, [d.title() for d in datasets])
        ax.set_ylabel(ylabel)
        ax.set_title(f'Full datasets: {ylabel}')
        scale_y(ax, metric, full[metric])
        ax.grid(axis='y', alpha=.25)
        ax.legend()
        save_figure(fig, out, f'full_{metric}')
    for dataset, group in full.groupby('dataset'):
        for cost in ['total_s', 'memory_mb']:
            fig, ax = plt.subplots(figsize=(7, 5))
            for method, g in group.groupby('method'):
                ax.errorbar(g[cost].mean(), g.ap.mean(), xerr=g[cost].std() if g[cost].count()>1 else None,
                            yerr=g.ap.std() if g.ap.count()>1 else None, fmt=MARKERS[method],
                            color=COLORS[method], label=METHODS[method], capsize=3)
            ax.axhline(group.baseline.mean(), color='gray', linestyle='--', label='Random AP baseline')
            if cost == 'total_s' and (group[cost].dropna() > 0).all():
                ax.set_xscale('log')
            ax.set(xlabel=METRICS[cost], ylabel=METRICS['ap'], title=f'{dataset.title()}: quality–cost trade-off', ylim=(0,1.05))
            ax.grid(True, alpha=.25)
            ax.legend()
            save_figure(fig, out, f'{dataset}_tradeoff_{cost}')


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR
    real = load_results(RESULTS_FILE)
    syn = load_results(SYNTHETIC_FILE)

    # Use nominal total dataset size, not the method-specific training cap.
    full_sizes = {'census': 299285, 'donors': 619326, 'fraud': 284807}
    real['family'] = real.dataset.str.split('_').str[0]
    real['n_total'] = [int(d.split('_')[1][:-1])*1000 if '_' in d else full_sizes[d] for d in real.dataset]
    mean_over_seeds(real, ['dataset', 'method'], 'relative_ap_pct').to_csv(out / 'real_relative_ap_improvement.csv', index=False)
    mean_over_seeds(syn, ['study', 'dataset', 'method'], 'relative_ap_pct').to_csv(out / 'synthetic_relative_ap_improvement.csv', index=False)
    plot_full_datasets(real, out)
    for family, group in real.groupby('family'):
        plot_scalability(group, 'n_total', 'Total observations', family.title(), out, f'{family}_size')
    syn['prevalence_pct'] = syn.contamination * 100
    for study, x, xlabel in [('size','n_total','Total observations'),
                              ('dimensionality','n_features','Number of features'),
                              ('prevalence','prevalence_pct','Anomaly prevalence (%)')]:
        group = syn[syn.study.eq(study)]
        if not group.empty:
            plot_scalability(group, x, xlabel, f'Synthetic {study}', out, f'synthetic_{study}')
    # Explicitly document unequal training budgets alongside the figures.
    real.groupby(['dataset','method']).train_rows.agg(['min','max']).to_csv(out/'real_training_rows.csv')
    syn.groupby(['study','dataset','method'])[['train_rows_available','train_rows_used']].agg(['min','max']).to_csv(out/'synthetic_training_rows.csv')
    print(f'Figures saved to {out.resolve()} (PNG and SVG). Error bars: ±1 SD; synthetic SD across pool means.')
    print('Note: kNN training caps affect comparisons; see training-row tables. Memory is traced allocation, not process RSS.')

if __name__ == "__main__":
    main()