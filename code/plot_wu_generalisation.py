#!/usr/bin/env python3
"""Wu atlas: patient-held-out evaluation and transfer to the Qian cohort.

    python code/plot_wu_generalisation.py

Output: figures/extra_wu_patient_holdout_and_cross_cohort
"""
import os, sys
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
CHANCE = 1/7

ph = pd.read_csv('results/wu_patient_holdout.csv')
cc = pd.read_csv('results/wu_qian_crosscohort.csv')
style()
fig, (ax, bx) = plt.subplots(1, 2, figsize=(DOUBLE, 62 * MM), sharey=True)

for gc, name, col, mk in CLS:
    g = ph[(ph.model == 'RF') & (ph.gene_class == gc)]
    if len(g):
        m = g.groupby('n_genes').pr_auc.agg(['mean', 'std']).sort_index()
        ax.errorbar(m.index, m['mean'], yerr=m['std'], marker=mk, ls='-', ms=4,
                    lw=1.4, color=col, mfc='none', mew=1.0, capsize=2, elinewidth=.8)
    h = cc[(cc.model == 'RF') & (cc.gene_class == gc)].sort_values('n_genes')
    if len(h):
        bx.plot(h.n_genes, h.pr_auc, marker=mk, ls='-', ms=4, lw=1.4,
                color=col, mfc='none', mew=1.0)

for a, t, sub in ((ax, 'a   patients held out', 'Wu, 26 patients, 5-fold GroupKFold\n'
                       'selection inside training patients only'),
                  (bx, 'b   cohort held out', 'train Wu (78,569 cells) → test Qian (15,445)\n'
                       'all gene lists from Wu only')):
    a.axhline(CHANCE, color='#999', ls=':', lw=.8)
    a.set_xscale('log'); a.set_xticks([50, 100, 200], ['50', '100', '200'])
    a.minorticks_off()
    a.set_xlabel('genes provided', fontsize=7)
    a.set_title(t, fontsize=7.6, loc='left', pad=26)
    a.text(0, 1.012, sub, transform=a.transAxes, fontsize=5.5, color='#666',
           va='bottom', linespacing=1.4)
ax.set_ylim(0.1, 1.04)
ax.set_ylabel('PR-AUC (Random Forest)', fontsize=7)
ax.text(205, CHANCE + .015, 'chance', fontsize=5.4, color='#777', ha='right')
fig.legend([Line2D([], [], color=c, marker=mk, ms=4, lw=1.4, mfc='none', mew=1.0)
            for _, _, c, mk in CLS], [n for _, n, _, _ in CLS],
           frameon=False, fontsize=6.2, loc='lower center', ncol=4,
           bbox_to_anchor=(0.5, -0.10))
note = ('Wu 2021 and Qian 2020 breast-cancer atlases · 7 shared cell types '
        '· Random Forest · macro PR-AUC · chance = 0.143\n'
        'marker rows stop at 100 genes because the class holds only ~122 genes '
        '· panel a shows mean ± s.d. over the five folds')
fig.text(0.0, 1.05, note, fontsize=5.2, color='#666666', va='bottom', ha='left',
         linespacing=1.6, transform=fig.transFigure)
os.makedirs('figures', exist_ok=True)
for e in ('pdf', 'png'):
    fig.savefig(f'figures/extra_wu_patient_holdout_and_cross_cohort.{e}', bbox_inches='tight')
print('wrote figures/extra_wu_patient_holdout_and_cross_cohort.pdf and .png')
