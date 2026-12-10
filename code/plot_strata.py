#!/usr/bin/env python3
"""Variability thirds (high, medium, low) of a gene class at matched gene numbers.

    python code/plot_strata.py --gene-class non_hvgs

Output: figures/
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_manuscript_figures import LABEL, MM, DOUBLE, style, panel_letter

ORDER = ['high', 'medium', 'low', 'all']
COLOUR = {'high': '#b2182b', 'medium': '#ef8a62', 'low': '#2166ac',
          'all': '#999999'}
# classes per dataset, for the chance line (1 / number of classes)
NCLASS = {'sc_10x': 3, 'sc_10x_5cl': 5, 'sc_dropseq': 3, 'sc_celseq2': 3,
          'sc_celseq2_5cl_p3': 5, 'zheng_selected': 5, 'zheng_cd4': 4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='RF')
    ap.add_argument('--gene-class', default='non_hvgs')
    ap.add_argument('--out-dir', default='figures')
    ap.add_argument('--fig-name', default=None,
                    help='output stem; defaults to figure7_ for the non-HVGs '
                         '(the main-text panel) and figureS5_ for the HVGs')
    args = ap.parse_args()
    d = pd.read_csv(f'results/strata_high_med_low_{args.model}.csv')
    d = d[d.gene_class == args.gene_class]
    datasets = [x for x in NCLASS if x in set(d.dataset)]

    style()
    fig = plt.figure(figsize=(DOUBLE, 92 * MM))
    gs = fig.add_gridspec(2, 4, hspace=0.55, wspace=0.14)
    axes, first = [], None
    for k, ds in enumerate(datasets):
        ax = fig.add_subplot(gs[k // 4, k % 4], sharex=first, sharey=first)
        first = first or ax
        axes.append(ax)
        g = d[d.dataset == ds]
        for s in ORDER:
            h = g[g.stratum == s].sort_values('n_genes')
            if len(h):
                ax.plot(h.n_genes, h['mean'], 'o-', ms=2.6,
                        lw=1.4 if s != 'all' else 1.0,
                        ls='-' if s != 'all' else '--',
                        color=COLOUR[s], label=s if k == 0 else None)
        ax.axhline(1 / NCLASS[ds], color='#444444', ls=':', lw=0.8, zorder=1)
        ax.set_title(LABEL[ds], fontsize=6.2, pad=3)
        ax.tick_params(labelsize=5.5)
    first.set_xscale('log')
    first.set_xticks([10, 100, 1000], ['10', '100', '1,000'])
    first.minorticks_off()
    first.set_ylim(0.15, 1.04)
    for k, ax in enumerate(axes):
        if k % 4:
            ax.tick_params(labelleft=False)
        if k < len(axes) - 4:
            ax.tick_params(labelbottom=False)
    axes[0].set_ylabel(f'PR-AUC ({args.model})', fontsize=6.8)
    if len(axes) > 4:
        axes[4].set_ylabel(f'PR-AUC ({args.model})', fontsize=6.8)
    for k in range(max(0, len(axes) - 3), len(axes)):
        axes[k].set_xlabel('genes provided', fontsize=6.8)
    panel_letter(axes[0], '', dx=-0.34, dy=1.2)

    lax = fig.add_subplot(gs[1, 3]); lax.axis('off')
    h, l = axes[0].get_legend_handles_labels()
    lax.legend(h, [f'{x} third' if x != 'all' else 'whole class' for x in l],
               frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.0),
               fontsize=6.2, handlelength=1.8, labelspacing=0.4,
               title='variability within the class', title_fontsize=6.2)
    READING = {
        'non_hvgs': 'If the redundancy were really\nnear-miss HVGs, the low third\n'
                    'would fall to the dotted line.',
        'hvgs': 'Within the HVGs the high third\nranks first in 33 of 35\n'
                'dataset-budget cells, against\nonly 31 of 42 in the non-HVGs.',
    }
    lax.text(0.5, 0.42, 'dotted: chance\n(1 / number of classes)\n\n'
             + READING.get(args.gene_class, ''),
             transform=lax.transAxes, ha='center', va='top', fontsize=5.4,
             color='#555555', linespacing=1.5)

    note = (f'{args.model} · macro PR-AUC, mean of 20 random draws per budget · '
            f'7 dataset-tasks with genotype or FACS labels · gene class: '
            f'{args.gene_class}\n'
            f'each third holds an equal number of genes, ranked by normalised '
            f'dispersion recomputed within the class · fixed 80/20 split, seed 42')
    fig.text(0.0, 1.012, note, fontsize=5.2, color='#666666', va='bottom',
             ha='left', linespacing=1.6, transform=fig.transFigure)
    stem = args.fig_name or (f'figure7_strata_{args.gene_class}'
                             if args.gene_class == 'non_hvgs'
                             else f'figureS5_strata_{args.gene_class}')
    os.makedirs(args.out_dir, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(args.out_dir, f'{stem}.{ext}'))
    print(f'wrote {args.out_dir}/{stem}.pdf and .png')


if __name__ == '__main__':
    main()
