#!/usr/bin/env python3
"""Cross-protocol transfer on the three-cell-line data.

    python code/plot_cross_protocol.py

Output: figures/figure11_cross_protocol
"""
import os, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_manuscript_figures import DOUBLE, MM, style

CLS = [('union_cluster_genes', 'markers', '#009E73', 'o'),
       ('hvgs', 'HVGs', '#0072B2', 's'),
       ('hk_genes', 'housekeeping', '#E69F00', 'D'),
       ('non_hvgs', 'non-HVGs', '#D55E00', '^')]
SHORT = {'sc_10x': '10x', 'sc_dropseq': 'Drop-seq', 'sc_celseq2': 'CEL-seq2'}

d = pd.read_csv('results/cross_protocol.csv')
d = d[d.model == 'RF']
pairs = sorted(d.groupby(['train', 'test']).groups.keys())
style()
fig, axes = plt.subplots(1, len(pairs), figsize=(DOUBLE, 56 * MM), sharey=True)
for ax, (a, b) in zip(np.atleast_1d(axes), pairs):
    g = d[(d.train == a) & (d.test == b)]
    for gc, name, colour, mk in CLS:
        h = g[(g.gene_class == gc) & (g.n_genes < g['pool'])].sort_values('n_genes')
        if len(h):
            ax.plot(h.n_genes, h.pr_auc, marker=mk, ls='-', ms=3, lw=1.2,
                    color=colour, mfc='none', mew=0.8)
    ax.axhline(1/3, color='#999999', ls=':', lw=0.8)
    ax.set_xscale('log'); ax.set_xticks([50, 100, 200], ['50', '100', '200'])
    ax.minorticks_off()
    ax.set_title(f'train {SHORT[a]}\ntest {SHORT[b]}', fontsize=6.2, pad=4)
    ax.tick_params(labelsize=5.5)
    ax.set_xlabel('genes', fontsize=6.2)
np.atleast_1d(axes)[0].set_ylim(0.3, 1.04)
np.atleast_1d(axes)[0].set_ylabel('PR-AUC on the held-out protocol', fontsize=6.4)
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=c, marker=mk, ms=3, lw=1.2, mfc='none', mew=.8)
            for _, _, c, mk in CLS] + [Line2D([], [], color='#999999', ls=':', lw=.8)],
           [n for _, n, _, _ in CLS] + ['chance'], frameon=False, fontsize=6,
           loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.12))
note = ('Random Forest · macro PR-AUC · Tian cell lines: the same three '
        'genotyped lines (H1975, H2228, HCC827) profiled by three protocols\n'
        'gene lists taken from the TRAINING protocol only · no cell, batch or '
        'chemistry is shared between train and test · 10 draws per point')
fig.text(0.0, 1.03, note, fontsize=5.2, color='#666666', va='bottom', ha='left',
         linespacing=1.6, transform=fig.transFigure)
os.makedirs('figures', exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(f'figures/figure11_cross_protocol.{ext}', bbox_inches='tight')
print('wrote figures/figure11_cross_protocol.pdf and .png')
