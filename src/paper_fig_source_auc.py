#!/usr/bin/env python
# coding: utf-8
"""Paper Figure 4 (transfer AUC of each source on each target, sources sorted by size),
redrawn from the ResNet-50 dataset-transfer benchmark: top-5 ground truth
(hpo_paper_tables.ground_truth('results', 'top5')['dataset']).

Layout follows finetuned_AUCs.ipynb (cell 9): targets as columns, sorted by size; sources as
rows, sorted by size; tab20b colours; the grey line just right of the best source on each
target, 7% of the axis span past it, as in the original. Each x-axis runs from the target's
lowest AUC rounded down to 0.05 (STEP) up to 1, or to 0.01 (FINE) where the sources would
otherwise fill less than FLAT of the axis; LOW overrides that for named targets; LaTeX Computer Modern
Sans text, which is what the original PDF embeds (CMSS10/12). Without a `latex` on PATH (or in
~/texlive) the text falls back to matplotlib's own font. The source equal to the target is
empty, as before.

    python src/paper_fig_source_auc.py            # -> results/fine_tune_AUC_sources.{pdf,png}
"""
import glob
import math
import os
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
import seaborn as sns                                                # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hpo_paper_tables import ground_truth                            # noqa: E402

TARGETS = ['breast', 'retina', 'pneumonia', 'derma', 'blood', 'organc', 'organs', 'organa',
           'path', 'oct', 'tissue']
TITLES = ['Breast', 'Retina', 'Pneumonia', 'Derma', 'Blood', 'OrganC', 'OrganS', 'OrganA',
          'Path', 'OCT', 'Tissue']
SOURCES = ['breast', 'retina', 'pneumonia', 'derma', 'blood', 'organc', 'organs', 'organa',
           'chest', 'path', 'oct', 'tissue', 'medmnist', 'imagenet', 'radimagenet']
LABELS = ['Breast', 'Retina', 'Pneumonia', 'Derma', 'Blood', 'OrganC', 'OrganS', 'OrganA',
          'Chest', 'Path', 'OCT', 'Tissue', 'MedMNIST', 'ImageNet', 'RadImageNet']
STEP = 0.05                         # x-axis starts at the lowest AUC rounded down to this
FINE = 0.01                         # ... or to this, when the sources look flat at STEP
FLAT = 0.2                          # flat: the sources span less than this share of the axis
LOW = {'Breast': 0.8, 'OrganS': 0.95, 'Tissue': 0.82}     # chosen by hand
OFFSET = 0.07                       # grey line: this fraction of the axis span past the best


def mnist(name):
    return name if name in ('medmnist', 'imagenet', 'radimagenet') else name + 'mnist'


def main():
    gt = ground_truth('results', 'top5')['dataset'] / 100
    gt = gt.reindex(index=[mnist(s) for s in SOURCES], columns=[mnist(t) for t in TARGETS])

    sns.set_theme(style='whitegrid', rc={'xtick.bottom': True})
    tex = glob.glob(os.path.expanduser('~/texlive/bin/*'))
    if tex:
        os.environ['PATH'] = tex[0] + os.pathsep + os.environ['PATH']
    plt.rcParams['font.family'] = 'sans-serif'
    if shutil.which('latex'):
        plt.rcParams['text.usetex'] = True
        plt.rcParams['font.sans-serif'] = ['Computer Modern Sans Serif']
    else:
        print('no latex found: falling back to matplotlib fonts')
    colors = sns.color_palette('tab20b', len(SOURCES))
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(4 * 0.3 * len(TARGETS), 4), sharey=True)
    y = list(range(len(SOURCES)))
    for ax, t, title in zip(axes, gt.columns, TITLES):
        col = gt[t]
        for i, v in enumerate(col):
            if v == v:
                ax.scatter(v, i, s=64, color=colors[i], edgecolor='w', linewidth=1, zorder=3)
        hi = 1.0
        lo = round(math.floor(col.min() / STEP) * STEP, 2)
        if col.max() - col.min() < FLAT * (hi - lo):
            lo = round(math.floor(col.min() / FINE) * FINE, 2)
        lo = LOW.get(title, lo)
        assert lo < col.min(), title
        ax.axvline(col.max() + OFFSET * (hi - lo), color='grey', ls=':', lw=0.8)
        ax.set_xlim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
        ax.set_xticks([lo, hi])
        ax.set_xticklabels([f'{v:g}' for v in (lo, hi)], fontsize=9)
        ax.set_title(title)
        ax.xaxis.grid(False)
        ax.yaxis.grid(True)
        ax.set_ylim(len(SOURCES) - 0.5, -0.5)
        sns.despine(ax=ax)
        if title == 'OrganC':
            ax.set_xlabel('AUC')
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(LABELS)
    plt.tight_layout()
    os.makedirs('results', exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'results/fine_tune_AUC_sources.{ext}', dpi=200)
    print('-> results/fine_tune_AUC_sources.{pdf,png}')


if __name__ == '__main__':
    main()
