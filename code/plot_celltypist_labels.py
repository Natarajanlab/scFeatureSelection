#!/usr/bin/env python3
"""PBMC results with raw CellTypist labels against majority-voted labels.

    python code/plot_celltypist_labels.py

Output: figures/figure14_celltypist_labels
"""
import glob, os, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_manuscript_figures import DOUBLE, MM, style
from matplotlib.lines import Line2D

CLS = [('union_cluster_genes', 'markers', '#009E73', 'o'),
       ('hvgs', 'HVGs', '#0072B2', 's'),
       ('hk_genes', 'housekeeping', '#E69F00', 'D'),
       ('non_hvgs', 'non-HVGs', '#D55E00', '^')]

d = pd.concat([pd.read_csv(f) for f in glob.glob('results/foldsafe_full_pbmc*.csv')],
              ignore_index=True)
d['raw'] = d.dataset.str.endswith('_raw')
d['ds'] = d.dataset.str.replace('_celltypist_labels', '').str.replace('_celltypist_raw', '')

style()
fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 60 * MM))
fig.subplots_adjust(wspace=0.42)

# a, b: ordering under each label definition, PBMC-10k
for ax, raw, title in ((axes[0], False, 'a   majority-voted labels\n9 classes, circular with HVG selection'),
                       (axes[1], True,  'b   raw per-cell labels\n8 classes, independent of HVG selection')):
    g = d[(d.ds == 'pbmc10k') & (d.raw == raw) & (d.arm == 'foldsafe') & (d.model == 'RF')]
    for gc, name, col, mk in CLS:
        h = g[g.gene_class == gc].groupby('n_genes').pr_auc.mean().sort_index()
        if len(h):
            ax.plot(h.index, h.values, marker=mk, ls='-', ms=4, lw=1.4,
                    color=col, mfc='none', mew=1.0)
    ax.set_xscale('log'); ax.set_xticks([50, 100, 200], ['50', '100', '200'])
    ax.minorticks_off(); ax.set_ylim(0.2, 1.03)
    ax.set_xlabel('genes provided', fontsize=7)
    ax.set_title(title, fontsize=6.8, loc='left', pad=6)
axes[0].set_ylabel('PR-AUC, fold-safe selection (RF)', fontsize=7)
axes[1].tick_params(labelleft=False)

# c: the leak under each
cx = axes[2]
q = d.pivot_table(index=['ds', 'raw', 'split', 'gene_class', 'n_genes', 'model'],
                  columns='arm', values='pr_auc').dropna()
q['leak'] = q['static'] - q['foldsafe']
q = q.reset_index()
pos, ticks = 0, []
for ds in ['pbmc3k', 'pbmc10k']:
    for raw in (False, True):
        v = q[(q.ds == ds) & (q.raw == raw)].leak
        col = '#888888' if not raw else '#0072B2'
        cx.scatter(np.full(len(v), pos) + np.random.default_rng(pos).normal(0, .07, len(v)),
                   v, s=4, color=col, alpha=.25, edgecolors='none', zorder=2)
        cx.plot([pos - .3, pos + .3], [v.mean()] * 2, color=col, lw=2.4, zorder=3)
        ticks.append(f"{ds}\n{'raw' if raw else 'majority'}")
        pos += 1
cx.axhline(0, color='#444', ls='--', lw=.9)
cx.set_xticks(range(len(ticks)), ticks, fontsize=5.8)
cx.set_ylabel('leak: static − fold-safe selection', fontsize=7)
cx.set_title('c   the leak, both definitions\nall four PBMC conditions', fontsize=6.8, loc='left', pad=6)
cx.set_ylim(-0.35, 0.35)

fig.legend([Line2D([], [], color=c, marker=mk, ms=4, lw=1.4, mfc='none', mew=1.0)
            for _, _, c, mk in CLS], [n for _, n, _, _ in CLS],
           frameon=False, fontsize=6.2, loc='lower center', ncol=4,
           bbox_to_anchor=(0.34, -0.14))
note = ('PBMC-10k shown in a and b \u00b7 CellTypist labels, two definitions · Random Forest · macro PR-AUC '
        '· 20 splits, HVGs and markers re-derived inside each training fold\n'
        'raw = majority_voting=False, per-cell predictions from an external '
        'reference model, classes under 20 cells dropped')
fig.text(0.0, 1.04, note, fontsize=5.2, color='#666666', va='bottom', ha='left',
         linespacing=1.6, transform=fig.transFigure)
os.makedirs('figures', exist_ok=True)
for e in ('pdf', 'png'):
    fig.savefig(f'figures/figure14_celltypist_labels.{e}', bbox_inches='tight')
print('wrote figures/figure14_celltypist_labels.pdf and .png')
