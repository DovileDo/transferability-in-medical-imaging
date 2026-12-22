#!/usr/bin/env python
"""Paper ablation figure: weighted tau of LP, AD and LPAD on every target, sources and architectures.

Bars, drawn at the size they are printed (full text width, so include it at width=\\textwidth in a
figure*). Target order, tab20b colours and font match paper_fig_source_auc.py. Only the means carry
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
SERIES = [('lp_val', 'LP (feature suitability)', B[2]), ('grad_rank', 'AD (adaptation)', B[10]), ('ours', 'LPAD (both)', B[12])]
W, WM = 0.27, 0.42                  # bar width; wider for the mean, so that its numbers fit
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
    x = list(range(n)) + [n + 0.7]                                   # the mean stands apart
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 3.5), sharex=True, sharey=True)
    for ax, (bench, title) in zip(axes, (('dataset', 'Sources'), ('model', 'Architectures'))):
        S, gt = P.scores(bench), P.GT[bench]
        for k, (c, label, color) in enumerate(SERIES):
            v = [P.tau(S[t + 'mnist'][c], gt[t + 'mnist']) for t in TARGETS]
            v.append(sum(v) / n)
            w = [W] * n + [WM]
            pos = [i + (k - 1) * wi for i, wi in zip(x, w)]
            ax.bar(pos, v, w, color=color, edgecolor='w', linewidth=0.6, label=label, zorder=2)
            ax.text(pos[-1], v[-1] + 0.02, f'{v[-1]:.2f}', ha='center', va='bottom', fontsize=6.3)
        for y in (0.25, 0.5, 0.75):
            ax.axhline(y, color=SOFT, lw=0.6, zorder=0)
        ax.axhline(0, color=INK, lw=0.7, zorder=3)
        ax.set_yticks([0, 0.25, 0.5, 0.75])
        ax.set_yticklabels(['0', '0.25', '0.5', '0.75'], fontsize=7.5)
        ax.set_ylabel(r'$\tau_w$', rotation=0, labelpad=8, va='center', fontsize=9)
        ax.set_title(title, loc='left', fontsize=9, pad=3, fontweight='bold')
        ax.tick_params(length=0, pad=2)
        sns.despine(ax=ax, left=True, bottom=True)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(TITLES + ['Mean'], fontsize=7.5)
    axes[1].get_xticklabels()[-1].set_fontweight('bold')
    axes[1].set_xlim(-0.5, n + 1.4)
    axes[1].set_ylim(-0.15, 0.8)
    fig.tight_layout(rect=(0, 0, 1, 1), h_pad=0.8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper right', ncol=3, frameon=False, fontsize=8, handlelength=0.9, handleheight=0.9,
               handletextpad=0.4, columnspacing=1.4, borderaxespad=0.1)
    for d in ('results', 'paper_v2/figures'):
        for ext in ('pdf', 'png'):
            fig.savefig(f'{d}/components.{ext}', dpi=300)


if __name__ == '__main__':
    main()
