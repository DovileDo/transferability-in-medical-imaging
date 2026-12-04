#!/usr/bin/env python
# coding: utf-8
"""Paper Figure 5 (ground-truth transfer AUC vs transferability score, per metric and
target), redrawn from the ResNet-50 dataset-transfer benchmark: top-5 ground truth
(hpo_paper_tables.ground_truth('results', 'top5')['dataset']) on the x-axis.

Layout follows dataset_transferability.ipynb (cell 5): targets as rows, metrics as columns
(LogME, PARC, SFDA, NCTI, LEEP, NLEEP, Ours); sources by hue and marker from tab20b in the
order of that notebook; a black regression line with its 95% confidence interval. Ours is
the source metric: gradient rank + first-block (layer1.0) rank + LP after AdaBN, each
z-scored per target and summed. LEEP has no score for RadImageNet, which ships without a
classifier head. The x-axis gets as many decimals as its AUC range needs for the tick labels
to differ (two at least), and so does the y-axis; a metric that gives every source the same score (SFDA on some
binary targets) is drawn on a fixed 0.9-1.1 axis, as the original code did. LaTeX Computer Modern Sans text when a `latex` is found (as in
src/paper_fig_source_auc.py), matplotlib's own font otherwise.

    python src/paper_fig_source_scores.py         # -> results/fine_tune_scores_sources.{pdf,png}
"""
import glob
import math
import os
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
import pandas as pd                                                  # noqa: E402
import seaborn as sns                                                # noqa: E402
from matplotlib.ticker import FormatStrFormatter, MaxNLocator          # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hpo_hypotheses as H                                           # noqa: E402
from hpo_paper_tables import ground_truth                            # noqa: E402

TARGETS = ['bloodmnist', 'breastmnist', 'dermamnist', 'octmnist', 'organamnist',
           'organcmnist', 'organsmnist', 'pathmnist', 'pneumoniamnist', 'retinamnist',
           'tissuemnist']
ROWS = ['Blood', 'Breast', 'Derma', 'OCT', 'OrganA', 'OrganC', 'OrganS', 'Path', 'Pneumonia',
        'Retina', 'Tissue']
METRICS = [('logme', 'LogME'), ('parc', 'PARC'), ('sfda', 'SFDA'), ('ncti', 'NCTI'),
           ('leep', 'LEEP'), ('nleep', r'$\mathcal{N}$LEEP'), ('ours', 'Ours')]
SOURCES = ['imagenet', 'radimagenet', 'medmnist', 'bloodmnist', 'breastmnist', 'chestmnist',
           'dermamnist', 'octmnist', 'organamnist', 'organcmnist', 'organsmnist', 'pathmnist',
           'pneumoniamnist', 'retinamnist', 'tissuemnist']


def z(x):
    return (x - x.mean()) / x.std(ddof=0)


def ours(target):
    geo = pd.read_csv('results/metrics_geometry_dataset/metric_scores.csv')
    blk = pd.read_csv('results/transfer_hypotheses/block_rank_dataset.csv')
    ada = pd.read_csv('results/metrics_adabn_dataset/metric_scores.csv')
    parts = [geo[(geo.metric == 'erank') & (geo.target == target)].set_index('arch')['score'],
             blk[(blk.block == 0) & (blk.target == target)].set_index('model')['score'],
             ada[(ada.metric == 'lp') & (ada.target == target)].set_index('arch')['score']]
    idx = parts[0].index
    for p in parts[1:]:
        idx = idx.intersection(p.index)
    return sum(z(p[idx]) for p in parts)


def main():
    gt = ground_truth('results', 'top5')['dataset'] / 100
    scores = H.metric_scores('dataset')

    sns.set_theme(style='white')
    tex = glob.glob(os.path.expanduser('~/texlive/bin/*'))
    if tex:
        os.environ['PATH'] = tex[0] + os.pathsep + os.environ['PATH']
    plt.rcParams['font.family'] = 'sans-serif'
    if shutil.which('latex'):
        plt.rcParams['text.usetex'] = True
        plt.rcParams['font.sans-serif'] = ['Computer Modern Sans Serif']
    else:
        print('no latex found: falling back to matplotlib fonts')

    palette = dict(zip(SOURCES, sns.color_palette('tab20b', len(SOURCES))))
    fig, axes = plt.subplots(len(TARGETS), len(METRICS), figsize=(15, 20))
    plt.subplots_adjust(wspace=0.3, hspace=0.3)
    for row, target in enumerate(TARGETS):
        for col, (key, title) in enumerate(METRICS):
            ax = axes[row, col]
            s = ours(target) if key == 'ours' else \
                scores[(scores.metric == key) & (scores.target == target)].set_index('arch')['score']
            d = pd.DataFrame({'auc': gt[target], 'score': s}).dropna()
            d = d.loc[[x for x in SOURCES if x in d.index]].rename_axis('source').reset_index()
            sns.scatterplot(ax=ax, x='auc', y='score', data=d, hue='source', style='source',
                            hue_order=SOURCES, style_order=SOURCES, palette=palette, s=75)
            sns.regplot(ax=ax, x='auc', y='score', data=d, scatter=False, seed=0,
                        line_kws={'color': 'black', 'lw': 0.5})
            if row == 0:
                ax.set_title(title)
            ax.set_xlabel('')
            ax.set_ylabel(ROWS[row] if col == 0 else '')
            span = d.auc.max() - d.auc.min()
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.xaxis.set_major_formatter(FormatStrFormatter(
                f'%.{max(2, math.ceil(-math.log10(span)) + 1)}f'))
            yspan = d.score.max() - d.score.min()
            if yspan < 1e-6:
                c = d.score.mean()
                ax.set_ylim(c - 0.1, c + 0.1)
                ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
            else:
                ax.yaxis.set_major_locator(MaxNLocator(5))
                ax.yaxis.set_major_formatter(FormatStrFormatter(
                    f'%.{max(2, math.ceil(-math.log10(yspan)) + 1)}f'))
            ax.tick_params(axis='both', which='major', pad=0.0, labelsize=6)
            ax.legend().remove()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', title='Source', bbox_to_anchor=(0.5, 0.04),
               ncol=5)
    os.makedirs('results', exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'results/fine_tune_scores_sources.{ext}', bbox_inches='tight', dpi=150)
    print('-> results/fine_tune_scores_sources.{pdf,png}')


if __name__ == '__main__':
    main()
