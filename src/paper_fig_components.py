#!/usr/bin/env python
"""Paper ablation figure: weighted tau of LP, AD and LPAD on every target, sources and architectures.

Horizontal bars, drawn at the size they are printed (one column, so include it at width=\\linewidth in a
figure). Target order, tab20b colours and font match paper_fig_source_auc.py. Only the means carry
numbers, because the text quotes them.

    python src/paper_fig_components.py      # -> results/ and paper_v2/figures/components.{pdf,png}
"""
import glob
import os
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                      # noqa: E402
import seaborn as sns                                                # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_v2_tables as P                                          # noqa: E402
from paper_fig_source_auc import TARGETS, TITLES                     # noqa: E402

B = sns.color_palette('tab20b', 20)
SERIES = [('lp_val', 'LP', B[0]), ('grad_rank', 'AD', B[5]), ('ours', 'LPAD', B[13])]
W, WM = 0.28, 0.4                   # bar thickness; thicker for the mean, so that its numbers fit
INK, SOFT = '0.15', '0.88'


def main():
    sns.set_theme(style='white')
    tex = glob.glob(os.path.expanduser('~/texlive/bin/*'))
    if tex:
        os.environ['PATH'] = tex[0] + os.pathsep + os.environ['PATH']
    plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 8, 'text.color': INK})
    if shutil.which('latex'):
        plt.rcParams.update({'text.usetex': True, 'font.sans-serif': ['Computer Modern Sans Serif']})
    n = len(TARGETS)
    y = list(range(n)) + [n + 0.45]                                   # the mean stands apart
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 3.7), sharex=True, sharey=True)
    for ax, (bench, title) in zip(axes, (('dataset', 'Sources'), ('model', 'Architectures'))):
        S, gt = P.scores(bench), P.GT[bench]
        for k, (c, label, color) in enumerate(SERIES):
            v = [P.tau(S[t + 'mnist'][c], gt[t + 'mnist']) for t in TARGETS]
            v.append(sum(v) / n)
            w = [W] * n + [WM]
            pos = [i + (k - 1) * wi for i, wi in zip(y, w)]
            ax.barh(pos, v, w, color=color, edgecolor='w', linewidth=0.4, label=label, zorder=2)
            ax.text(v[-1] + 0.03, pos[-1], f'{v[-1]:.2f}', ha='left', va='center_baseline', fontsize=6.3,
                    bbox=dict(fc='w', ec='none', pad=0.3), zorder=1)
        for x in (0.25, 0.5, 0.75):
            ax.axvline(x, color=SOFT, lw=0.6, zorder=0)
        ax.axvline(0, color=INK, lw=0.7, zorder=3)
        ax.set_xticks([0, 0.25, 0.5, 0.75])
        ax.set_xticklabels(['0', '0.25', '0.5', '0.75'], fontsize=7)
        ax.set_xlabel(r'$\tau_w$', fontsize=9, labelpad=2)
        ax.set_title(title, fontsize=8.5, pad=3)
        ax.tick_params(length=0, pad=2)
        sns.despine(ax=ax, left=True, bottom=True)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(TITLES + ['Mean'], fontsize=7.5)
    axes[0].get_yticklabels()[-1].set_fontweight('bold')
    axes[0].set_xlim(-0.16, 0.8)
    axes[0].set_ylim(n + 1.1, -0.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.6)
    fig.legend(h, l, loc='upper center', ncol=3, frameon=False, fontsize=8, handlelength=0.9, handleheight=0.9,
               handletextpad=0.4, columnspacing=1.6, borderaxespad=0.1)
    for d in ('results', 'paper_v2/figures'):
        for ext in ('pdf', 'png'):
            fig.savefig(f'{d}/components.{ext}', dpi=300)


if __name__ == '__main__':
    main()
