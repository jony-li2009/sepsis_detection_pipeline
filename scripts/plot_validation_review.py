#!/usr/bin/env python3
"""Plot completed validation diagnostics; no model or dataset arrays are read."""
import argparse
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--review-dir', default='artifacts/kaggle_stage1_validation')
    p.add_argument('--run-dir', default='runs/kgddp6h-stage1-main')
    args = p.parse_args()
    cache = Path(args.review_dir) / '.plot_cache'
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(cache.resolve()))
    os.environ.setdefault('XDG_CACHE_HOME', str(cache.resolve()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd

    output = Path(args.review_dir)
    review = json.loads((output / 'review.json').read_text())
    if review['test_accessed']:
        raise ValueError('Expected validation-only review')
    metrics = pd.read_csv(output / 'per_horizon_metrics.csv')
    metrics = metrics[metrics['split'] == 'validation']
    log = pd.read_json(Path(args.run_dir) / 'epochs.jsonl', lines=True)
    log['epoch'] += 1
    selection = json.loads((Path(args.run_dir) / 'selection.json').read_text())
    selected = selection['best_epoch'] + 1
    losses = metrics.groupby('epoch')[
        ['positive_mean_bce', 'negative_mean_bce']].mean()

    plt.rcParams.update({'font.size': 10, 'savefig.dpi': 180})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout='constrained')
    ax = axes[0, 0]
    ax.plot(log['epoch'], log['validation_balanced_bce'], 'o-', color='#245A81')
    ax.axvline(selected, linestyle='--', color='#777777', label=f'Saved best: epoch {selected}')
    ax.set(title='A. Recorded balanced validation BCE', xlabel='Epoch', ylabel='Balanced BCE')
    ax.legend(frameon=False)

    ax = axes[0, 1]
    for column, label, color in [
        ('positive_mean_bce', 'Positive targets', '#AE4935'),
        ('negative_mean_bce', 'Negative targets', '#245A81'),
    ]:
        ax.plot(losses.index, losses[column], 'o-', label=label, color=color)
    ax.set(title='B. Validation class losses (mean across horizons)', xlabel='Epoch', ylabel='Class mean BCE')
    ax.legend(frameon=False)

    for epoch, group in metrics.groupby('epoch'):
        group = group.sort_values('horizon_hours')
        axes[1, 0].plot(group['horizon_hours'], group['auprc'], 'o-', label=f'Epoch {epoch}')
        axes[1, 1].plot(group['horizon_hours'], group['stay_balanced_auprc'], 'o-', label=f'Epoch {epoch}')
    base = metrics[metrics['epoch'] == metrics['epoch'].min()].sort_values('horizon_hours')
    axes[1, 0].plot(base['horizon_hours'], base['prevalence'], '--', color='#777777', label='Window prevalence')
    axes[1, 1].plot(base['horizon_hours'], base['stay_balanced_prevalence'], '--', color='#777777', label='Stay-balanced prevalence')
    axes[1, 0].set(title='C. Window AUPRC (average precision)', xlabel='Forecast horizon (hours)', ylabel='Average precision')
    axes[1, 1].set(title='D. Stay-balanced AUPRC (average precision)', xlabel='Forecast horizon (hours)', ylabel='Average precision')
    for ax in axes.flat:
        ax.grid(alpha=.2)
    axes[1, 0].legend(frameon=False, fontsize=8)
    axes[1, 1].legend(frameon=False, fontsize=8)
    fig.suptitle('Stage 1 — six-hour history; validation diagnostics only', fontsize=13)
    for extension in ['png', 'pdf']:
        target = output / f'checkpoint_diagnostics.{extension}'
        fig.savefig(target)
        print(target)
    plt.close(fig)


if __name__ == '__main__':
    main()
