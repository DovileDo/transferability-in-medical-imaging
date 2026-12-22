#!/usr/bin/env python
"""Paper ablation figure: weighted tau of LP, AD and LPAD on every target, sources and architectures.

Styled after paper_fig_source_auc.py: same target order, dots, tab20b colours and fonts. LP sits just
above each target's line, AD just below it and LPAD on it, so equal values stay visible.

    python src/paper_fig_components.py      # -> results/ and paper_v2/figures/components.{pdf,png}
"""
import glob
import os
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
import pandas as pd                                                  # noqa: E402
import seaborn as sns                                                # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_v2_tables as P                                          # noqa: E402
from paper_fig_source_auc import TARGETS, TITLES                     # noqa: E402

B = sns.color_palette('tab20b', 20)
SERIES = [('lp_val', 'LP (feature suitability)', B[1], -0.3, 42), ('grad_rank', 'AD (adaptation)', B[9], 0.3, 42),
          ('ours', 'LPAD', B[13], 0, 80)]


def main():
    sns.set_theme(style='whitegrid', rc={'xtick.bottom': True})
    tex = glob.glob(os.path.expanduser('~/texlive/bin/*'))
    if tex:
        os.environ['PATH'] = tex[0] + os.pathsep + os.environ['PATH']
    plt.rcParams['font.family'] = 'sans-serif'
    if shutil.which('latex'):
        plt.rcParams['text.usetex'] = True
        plt.rcParams['font.sans-serif'] = ['Computer Modern Sans Serif']
    fig, axes = plt.subplots(1, 2, figsize=(8, 5), sharey=True, sharex=True)
    n = len(TARGETS)
    for ax, (bench, title) in zip(axes, (('dataset', 'Sources'), ('model', 'Architectures'))):
        S, gt = P.scores(bench), P.GT[bench]
        X = pd.DataFrame({c: [P.tau(S[t + 'mnist'][c], gt[t + 'mnist']) for t in TARGETS] for c, *_ in SERIES}, index=TITLES)
        X.loc['Mean'] = X.mean()
        print(title, '\n', X.round(2).to_string())
        for c, label, color, dy, size in SERIES:
            ax.scatter(X[c], [i + dy for i in range(n + 1)], s=size, color=color, edgecolor='w', linewidth=1, zorder=3, label=label)
        ax.axvline(0, color='grey', ls=':', lw=0.8)
        ax.axhspan(n - 0.5, n + 0.5, color='0.94', zorder=0, lw=0)
        ax.set_title(title)
        ax.set_xlim(-0.25, 0.85)
        ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8])
        ax.set_xticklabels(['$-$0.2', '0', '0.2', '0.4', '0.6', '0.8'], fontsize=9)
        ax.set_xlabel(r'$\tau_w$')
        ax.xaxis.grid(False)
        ax.yaxis.grid(True)
        ax.set_ylim(n + 0.5, -0.5)
        sns.despine(ax=ax)
    axes[0].set_yticks(range(n + 1))
    axes[0].set_yticklabels(TITLES + ['Mean'])
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, handletextpad=0.2)
    for d in ('results', 'paper_v2/figures'):
        for ext in ('pdf', 'png'):
            fig.savefig(f'{d}/components.{ext}', dpi=200)


if __name__ == '__main__':
    main()
