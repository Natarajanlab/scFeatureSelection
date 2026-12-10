#!/usr/bin/env python3
"""One panel per dataset, drawn from results/.

  --figure counts      PR-AUC against gene number, four gene classes, QC-only line
  --figure confounds   advantage over abundance-matched random genes
  --figure selectors   DUBStepR, mixHVG and triku against random genes
  --figure donors      patient-held-out evaluation (Wu, Qian)
  --figure annotation  CellTypist, ACTINN and Geneformer on the added datasets
  --figure foldsafe    lists from all cells against fold-restricted lists
  --figure cross       annotation models across the two breast cancer atlases

    python code/plot_all_datasets.py --figure counts --model RF

Output: figures/
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_manuscript_figures import DOUBLE, MM, style

CLASSES = [('union_cluster_genes', 'markers', '#009E73', 'o'),
           ('hvgs', 'HVGs', '#0072B2', 's'),
           ('hk_genes', 'housekeeping', '#E69F00', 'D'),
           ('non_hvgs', 'non-HVGs', '#D55E00', '^')]
# (registry key, panel title); PBMC sets use the labels without majority voting,
# and every PBMC panel says so in its title: three other PBMC label sets exist
DATASETS = [('sc_10x', 'Tian 10x, 3 lines'), ('sc_10x_5cl', 'Tian 10x, 5 lines'),
            ('sc_dropseq', 'Tian Drop-seq'), ('sc_celseq2', 'Tian CEL-seq2, 3 lines'),
            ('sc_celseq2_5cl_p3', 'Tian CEL-seq2, 5 lines'),
            ('zheng_selected', 'Zheng, 5 lineages'), ('zheng_cd4', 'Zheng, CD4 subtypes'),
            ('pbmc3k_celltypist_raw', 'PBMC-3k\nCellTypist labels,\nno majority voting'),
            ('pbmc10k_celltypist_raw', 'PBMC-10k\nCellTypist labels,\nno majority voting'),
            ('qian_breast', 'Qian breast'), ('wu_breast_20k', 'Wu breast')]
MODES = [('matched', 'as measured', 'o'), ('depth', 'depth-equalised', 's'),
         ('pseudobulk', 'pseudobulk', '^')]


def counts_table(model):
    """dataset, gene_class, n_genes, mean, sd from the three places budgets live."""
    m = pd.read_csv('tables/T0_master_results_table.csv')
    m = m[(m.study == 'classifiers') & (m.model == model) & (m.metric == 'pr_auc')
          & m.condition.str.fullmatch(r'\d+genes')]
    parts = [m[['dataset', 'gene_class', 'n_genes', 'mean', 'sd']]]
    for f in glob.glob('results/matched_budget_extra_*.csv') + glob.glob('results/matched_budget_full_*.csv'):
        d = pd.read_csv(f)
        parts.append(d[d.model == model][['dataset', 'gene_class', 'n_genes', 'mean', 'sd']])
    return pd.concat(parts, ignore_index=True).drop_duplicates(['dataset', 'gene_class', 'n_genes'], keep='last')


def qc_table(model):
    fs = [f for f in ('results/qc_only_baseline.csv', 'results/qc_only_baseline_raw.csv',
                      'results/qc_only_baseline_new.csv') if os.path.exists(f)]
    q = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    return q[q.model == model].drop_duplicates('dataset', keep='last').set_index('dataset')


def grid(n):
    fig = plt.figure(figsize=(DOUBLE, (44 * -(-n // 4) + 14) * MM))
    return fig, fig.add_gridspec(-(-n // 4), 4, hspace=0.82, wspace=0.16)


def fig_counts(args):
    t, qc = counts_table(args.model), qc_table(args.model)
    ds = [(k, n) for k, n in DATASETS if (t.dataset == k).any()]
    fig, gs = grid(len(ds)); first = None
    for i, (key, name) in enumerate(ds):
        ax = fig.add_subplot(gs[i // 4, i % 4], sharey=first); first = first or ax
        for gc, _, colour, marker in CLASSES:
            g = t[(t.dataset == key) & (t.gene_class == gc)].sort_values('n_genes')
            if len(g):
                ax.fill_between(g.n_genes, g['mean'] - g.sd, g['mean'] + g.sd, color=colour, alpha=.13, lw=0)
                ax.plot(g.n_genes, g['mean'], marker=marker, ms=2.6, lw=1.1, color=colour, mfc='none', mew=.8)
        sub = ''
        if key in qc.index:
            ax.axhline(qc.loc[key, 'qc_only'], color='#444444', ls='--', lw=1.0, zorder=5)
            ax.axhline(qc.loc[key, 'chance'], color='#999999', ls=':', lw=.8, zorder=1)
            sub = f'QC only = {qc.loc[key, "qc_only"]:.2f}'
        ax.set_xscale('log'); ax.set_xticks([10, 100, 1000], ['10', '100', '1,000']); ax.minorticks_off()
        ax.set_title(name, fontsize=6.4, pad=10)
        ax.text(.5, 1.005, sub, transform=ax.transAxes, ha='center', va='bottom', fontsize=5, color='#444444')
        ax.tick_params(labelsize=5.5)
        if i % 4: ax.tick_params(labelleft=False)
        else: ax.set_ylabel('macro PR-AUC', fontsize=6.4)
        if i // 4 == (len(ds) - 1) // 4 or i + 4 >= len(ds): ax.set_xlabel('genes used', fontsize=6.2)
    first.set_ylim(0, 1.05)
    h = [Line2D([], [], color=c, marker=mk, ms=3.2, lw=1.1, mfc='none', label=n) for _, n, c, mk in CLASSES]
    h += [Line2D([], [], color='#444444', ls='--', lw=1.0, label='four QC covariates only'),
          Line2D([], [], color='#999999', ls=':', lw=.8, label='chance')]
    if len(ds) % 4:      # a free grid slot: put the legend there
        fig.legend(handles=h, loc='lower right', bbox_to_anchor=(.985, .06), fontsize=6, frameon=False)
    else:                # full grid: legend in a row underneath
        fig.legend(handles=h, loc='upper center', bbox_to_anchor=(.5, .0), fontsize=6, frameon=False, ncol=6)
    fig.text(0, 1.0, f'{"Random Forest" if args.model == "RF" else args.model} · same number of genes drawn from '
             'each class · band = ±1 s.d. over gene draws · markers stop at the size of the marker set',
             fontsize=5.2, color='#666666', va='bottom')
    return fig, f'figure15_feature_counts_all_datasets_{args.model}'


def fig_confounds(args):
    d = {}
    for mode, _, _ in MODES:
        fs = glob.glob(f'results/confound_{mode}_*.csv')
        x = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        d[mode] = x[x.model == args.model]
    ds = [(k, n) for k, n in DATASETS if (d['matched'].dataset == k).any()]
    fig, gs = grid(len(ds)); first = None
    for i, (key, name) in enumerate(ds):
        ax = fig.add_subplot(gs[i // 4, i % 4], sharey=first); first = first or ax
        for j, (gc, _, colour, _) in enumerate(CLASSES):
            for k, (mode, _, marker) in enumerate(MODES):
                v = d[mode][(d[mode].dataset == key) & (d[mode].gene_class == gc)].vs_matched.dropna()
                if len(v):
                    x = j + (k - 1) * .24
                    ax.plot([x, x], [v.min(), v.max()], color=colour, lw=.9, alpha=.7)
                    ax.plot(x, v.mean(), marker=marker, ms=3.4, color=colour,
                            mfc=colour if k == 0 else 'none', mew=.9)
        ax.axhline(0, color='#444444', ls='--', lw=.8, zorder=1)
        ax.set_xticks(range(4), [n for _, n, _, _ in CLASSES], fontsize=5.2, rotation=25, ha='right')
        ax.set_xlim(-.6, 3.6); ax.set_title(name, fontsize=6.4, pad=4); ax.tick_params(axis='y', labelsize=5.5)
        if i % 4: ax.tick_params(labelleft=False)
        else: ax.set_ylabel('PR-AUC advantage over\nabundance-matched random genes', fontsize=6)
    h = [Line2D([], [], color='#333333', marker=mk, ms=3.6, lw=0, mfc='#333333' if k == 0 else 'none', label=lbl)
         for k, (_, lbl, mk) in enumerate(MODES)]
    fig.legend(handles=h, loc='lower right', bbox_to_anchor=(.985, .08), fontsize=6, frameon=False)
    fig.text(0, 1.0, f'{"Random Forest" if args.model == "RF" else args.model} · point = mean over budgets of 50, 100 '
             'and 200 genes (markers: 50) · bar = range over budgets\n'
             'above the dashed line = beats random genes of the same abundance and detection rate', fontsize=5.2, color='#666666', va='bottom', linespacing=1.6)
    return fig, f'figure16_confounds_all_datasets_{args.model}'


def fig_selectors(args):
    # each selector's list comes from that dataset's own full matrix; a line stops
    # where the list runs out (DUBStepR returns 322 to 572 genes on three datasets)
    sels = [('dubstepr', 'DUBStepR', '#E69F00', '^'), ('mixhvg', 'mixHVG', '#0072B2', 's'),
            ('triku', 'triku', '#CC79A7', 'D')]
    parts = []
    for sel, *_ in sels:
        for f in glob.glob(f'results/curated_{sel}_*vs_random_{args.model}.csv'):
            if '_own_' in f: continue          # first-round single-dataset run, superseded
            parts.append(pd.read_csv(f).assign(sel=sel))
    d = pd.concat(parts, ignore_index=True)
    d = d[d['size'] <= 1000].drop_duplicates(['sel', 'dataset', 'size'], keep='last')
    ds = [(k, n) for k, n in DATASETS if (d.dataset == k).any()]
    fig, gs = grid(len(ds)); first = None
    for i, (key, name) in enumerate(ds):
        ax = fig.add_subplot(gs[i // 4, i % 4], sharey=first); first = first or ax
        g = d[d.dataset == key]
        r = g.groupby('size')[['random', 'random_sd']].mean()
        ax.fill_between(r.index, r.random - r.random_sd, r.random + r.random_sd, color='#888888', alpha=.15, lw=0)
        ax.plot(r.index, r.random, color='#888888', marker='o', ms=2.4, lw=1.0, mfc='none', mew=.8)
        for sel, _, colour, marker in sels:
            x = g[g.sel == sel].sort_values('size')
            ax.plot(x['size'], x.curated, color=colour, marker=marker, ms=2.6, lw=1.1, mfc='none', mew=.8)
        ax.set_xscale('log'); ax.set_xticks([25, 100, 1000], ['25', '100', '1,000']); ax.minorticks_off()
        ax.set_title(name, fontsize=6.4, pad=4); ax.tick_params(labelsize=5.5)
        if i % 4: ax.tick_params(labelleft=False)
        else: ax.set_ylabel('macro PR-AUC', fontsize=6.4)
        if i + 4 >= len(ds): ax.set_xlabel('genes used', fontsize=6.2)
    first.set_ylim(0, 1.05)
    h = [Line2D([], [], color=c, marker=mk, ms=3.2, lw=1.1, mfc='none', label=n) for _, n, c, mk in sels]
    h.append(Line2D([], [], color='#888888', marker='o', ms=3, lw=1.0, mfc='none', label='random genes (±1 s.d.)'))
    fig.legend(handles=h, loc='lower right', bbox_to_anchor=(.985, .08), fontsize=6, frameon=False)
    fig.text(0, 1.0, f'{"Random Forest" if args.model == "RF" else args.model} · genes drawn from each selector\'s list '
             'against the same number of genes drawn at random from the whole transcriptome',
             fontsize=5.2, color='#666666', va='bottom')
    return fig, f'figure17_selectors_all_datasets_{args.model}'


def fig_donors(args):
    w = pd.concat([pd.read_csv('results/wu_patient_holdout.csv'), pd.read_csv('results/wu_patient_holdout_extra.csv')])
    q = pd.read_csv('results/patient_holdout_qian.csv')
    panels = [(w, 'Wu 2021 · 26 patients · 5 patient-grouped folds'), (q, 'Qian 2020 · 7 samples · leave-one-sample-out')]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 70 * MM), sharey=True)
    for ax, (d, title) in zip(axes, panels):
        d = d[d.model == args.model]
        for gc, _, colour, marker in CLASSES:
            g = d[d.gene_class == gc].groupby('n_genes').pr_auc.agg(['mean', 'min', 'max'])
            ax.fill_between(g.index, g['min'], g['max'], color=colour, alpha=.13, lw=0)
            ax.plot(g.index, g['mean'], marker=marker, ms=3.2, lw=1.3, color=colour, mfc='none', mew=.9)
        ax.axhline(1 / 7, color='#999999', ls=':', lw=.8)
        ax.set_xscale('log'); ax.set_xticks([10, 100, 1000], ['10', '100', '1,000']); ax.minorticks_off()
        ax.set_title(title, fontsize=7, pad=5); ax.set_xlabel('genes used', fontsize=6.6); ax.tick_params(labelsize=6)
    axes[0].set_ylabel('macro PR-AUC on held-out donors', fontsize=6.6); axes[0].set_ylim(0, 1.05)
    h = [Line2D([], [], color=c, marker=mk, ms=3.4, lw=1.3, mfc='none', label=n) for _, n, c, mk in CLASSES]
    h.append(Line2D([], [], color='#999999', ls=':', lw=.8, label='chance'))
    axes[1].legend(handles=h, loc='lower right', fontsize=6, frameon=False)
    fig.text(0, 1.0, f'{"Random Forest" if args.model == "RF" else args.model} · no donor in both train and test · HVGs and '
             'markers re-derived inside the training donors of each fold · band = range over folds',
             fontsize=5.2, color='#666666', va='bottom')
    return fig, f'figure18_donor_heldout_wu_qian_{args.model}'


def fig_annotation(args):
    A = 'results'
    meths = [('actinn_retrained', 'actinn_retrained', 'ACTINN, retrained', 'o'),
             ('celltypist_retrained', 'celltypist_retrained', 'CellTypist, retrained', 's'),
             ('geneformer_probe', 'geneformer_probe', 'Geneformer, frozen + probe', '^')]
    conds = [('all_genes', 100, 'all genes', '#444444'), ('hvgs', 100, 'HVGs only', '#0072B2'),
             ('non_hvgs', 100, 'non-HVGs only', '#D55E00'), ('non_hvgs', 10, 'random 10%\nof non-HVGs', '#D55E00')]
    ds = [(k, n) for k, n in DATASETS if k in ('pbmc3k_celltypist_raw', 'pbmc10k_celltypist_raw', 'qian_breast', 'wu_breast_20k')]
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 66 * MM), sharey=True)
    shown = set()
    for ax, (key, name) in zip(axes, ds):
        for j, (sub, stem, lbl, marker) in enumerate(meths):
            fs = glob.glob(f'{A}/{key}/{sub}/*curves*.csv')
            if not fs:
                continue
            d = pd.read_csv(fs[0]); shown.add(j)
            for i, (gc, pct, _, colour) in enumerate(conds):
                v = d[(d.gene_class == gc) & (d.pct == pct)].f1
                if len(v):
                    x = i + (j - 1) * .24
                    ax.plot([x, x], [v.mean() - v.std(), v.mean() + v.std()], color=colour, lw=.9, alpha=.7)
                    ax.plot(x, v.mean(), marker=marker, ms=3.8, color=colour, mfc='none' if pct < 100 else colour, mew=.9)
        ax.set_xticks(range(4), [c[2] for c in conds], fontsize=5.2, rotation=25, ha='right')
        ax.set_xlim(-.6, 3.6); ax.set_title(name, fontsize=6.8, pad=4); ax.tick_params(axis='y', labelsize=5.8)
    axes[0].set_ylabel('macro-F1', fontsize=6.6); axes[0].set_ylim(0.3, 1.02)
    h = [Line2D([], [], color='#333333', marker=m[3], ms=3.8, lw=0, label=m[2]) for j, m in enumerate(meths) if j in shown]
    axes[0].legend(handles=h, loc='lower left', fontsize=5.6, frameon=False)
    fig.text(0, 1.12, 'Each method given only the genes named on the axis · bar = ±1 s.d. over splits or gene draws · '
             'PBMC: labels without majority voting; Wu: 20,000-cell subsample', fontsize=5.2, color='#666666', va='bottom')
    return fig, 'figure19_annotation_methods_new_datasets'


def foldsafe_table(stored_lists=False):
    """One row per dataset, selection, model, budget and split: fold-safe, static and their gap.

    HVGs and markers: 20 splits (results/foldsafe_full_* for 50/100/200 genes,
    results/foldsafe_whole_* for the whole class). DUBStepR, mixHVG and triku:
    5 splits (results/selector_foldsafe_*), three gene draws per split averaged.
    """
    # Qian and Wu: the stored HVG lists were made by another HVG procedure (two thirds of
    # the genes shared), so their static arm is re-derived by the fold-safe procedure on all
    # cells (results/foldsafe_samemethod_*); the gap is then leakage alone
    same = glob.glob('results/foldsafe_samemethod_*.csv')
    redone = {pd.read_csv(f, usecols=['dataset']).dataset.iloc[0] for f in same}
    parts = []
    for f in glob.glob('results/foldsafe_full_*.csv') + glob.glob('results/foldsafe_whole_*.csv') + same:
        d = pd.read_csv(f)
        if 'samemethod' not in f and d.dataset.iloc[0] in redone and not stored_lists:
            continue
        if 'samemethod' in f and stored_lists:
            continue
        d = d[d.gene_class.isin(['hvgs', 'union_cluster_genes'])]
        d['budget'] = d['budget'].astype(str) if 'budget' in d else d.n_genes.astype(str)
        if 'foldsafe_full_' in f:           # an older run may hold a whole-pool row; the dedicated run supersedes it
            d = d[d.budget.isin(['50', '100', '200'])]
        parts.append(d.rename(columns={'gene_class': 'selection'})[['dataset', 'selection', 'model', 'budget', 'split', 'arm', 'pr_auc']])
    for f in glob.glob('results/selector_foldsafe_*.csv'):
        d = pd.read_csv(f); d['budget'] = d.budget.astype(str)
        parts.append(d.rename(columns={'selector': 'selection'})[['dataset', 'selection', 'model', 'budget', 'split', 'arm', 'pr_auc']])
    d = pd.concat(parts, ignore_index=True)
    w = d.groupby(['dataset', 'selection', 'model', 'budget', 'split', 'arm']).pr_auc.mean().unstack('arm').dropna().reset_index()
    w['static_minus_foldsafe'] = w['static'] - w['foldsafe']
    return w


FS_BUDGETS = ['50', '100', '200', 'whole']
FS_SEL = [('union_cluster_genes', 'markers (uses labels)', '#009E73', 'o'), ('hvgs', 'HVGs', '#444444', 's'),
          ('dubstepr', 'DUBStepR', '#E69F00', '^'), ('mixhvg', 'mixHVG', '#0072B2', 'P'), ('triku', 'triku', '#CC79A7', 'D')]


def fig_foldsafe(args):
    w = foldsafe_table(); w = w[(w.model == args.model) & w.budget.isin(FS_BUDGETS)]
    c = w.groupby(['dataset', 'selection', 'budget']).static_minus_foldsafe.agg(['mean', 'std', 'count']).reset_index()
    # a run still in progress has too few splits to show: 20 are needed for markers and HVGs, 5 for a selector
    c = c[c['count'] >= np.where(c.selection.isin(['hvgs', 'union_cluster_genes']), 20, 5)]
    ds = [(k, n) for k, n in DATASETS if (c.dataset == k).any()]
    fig, gs = grid(len(ds)); first = None
    for i, (key, name) in enumerate(ds):
        ax = fig.add_subplot(gs[i // 4, i % 4], sharey=first); first = first or ax
        ax.axhline(0, color='#444444', ls='--', lw=.7, zorder=1)
        for j, (sel, _, colour, marker) in enumerate(FS_SEL):
            g = c[(c.dataset == key) & (c.selection == sel)].set_index('budget').reindex(FS_BUDGETS).dropna(subset=['mean'])
            x = [FS_BUDGETS.index(b) + (j - 2) * .15 for b in g.index]
            ax.errorbar(x, g['mean'], yerr=g['std'], fmt=marker, color=colour, ms=2.6, mfc='none', mew=.8, lw=.7, zorder=3)
        ax.set_xticks(range(4), ['50', '100', '200', 'whole\nlist']); ax.set_xlim(-.6, 3.6)
        ax.set_title(name, fontsize=6.4, pad=4); ax.tick_params(labelsize=5.5)
        if i % 4: ax.tick_params(labelleft=False)
        else: ax.set_ylabel('PR-AUC, static minus fold-safe', fontsize=6)
        if i + 4 >= len(ds): ax.set_xlabel('genes used', fontsize=6.2)
    lo, hi = (c['mean'] - c['std']).min(), (c['mean'] + c['std']).max()
    first.set_ylim(min(-.06, lo - .01), max(.06, hi + .01))
    h = [Line2D([], [], color=cl, marker=mk, ms=3.2, lw=0, mfc='none', label=n) for _, n, cl, mk in FS_SEL]
    fig.legend(handles=h, loc='lower right', bbox_to_anchor=(.985, .06), fontsize=6, frameon=False)
    fig.text(0, 1.0, f'{"Random Forest" if args.model == "RF" else args.model} · each selection re-derived on the training cells of every '
             'split and scored on the held-out cells, against the list derived once from all cells\n'
             'above the dashed line = the full-data list scored higher (leak) · bar = ±1 s.d. over splits '
             '(20 for markers and HVGs, 5 for the three selectors)\n'
             'Qian and Wu: full-data HVGs and markers made by the same procedure as the per-fold lists', fontsize=5.2, color='#666666', va='bottom', linespacing=1.6)
    return fig, f'figure21_foldsafe_all_selections_{args.model}'


def fig_cross(args):
    A = 'results/cross_cohort'
    meths = [('actinn', 'ACTINN, retrained', 'o'), ('celltypist', 'CellTypist, retrained', 's'),
             ('geneformer', 'Geneformer, frozen + probe', '^')]
    conds = [('all_genes', 100, 'all shared\ngenes', '#444444'), ('union_cluster_genes', 100, 'markers only', '#009E73'),
             ('hvgs', 100, 'HVGs only', '#0072B2'), ('hk_genes', 100, 'housekeeping\nonly', '#E69F00'),
             ('non_hvgs', 100, 'non-HVGs only', '#D55E00'), ('non_hvgs', 10, 'random 10%\nof non-HVGs', '#D55E00')]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 72 * MM), sharey=True)
    for ax, (tr, te, title) in zip(axes, [('wu', 'qian', 'train on Wu → test on Qian'), ('qian', 'wu', 'train on Qian → test on Wu')]):
        for j, (m, _, marker) in enumerate(meths):
            d = pd.read_csv(f'{A}/{m}_wu_qian_cross.csv'); d = d[(d.train == tr) & (d.test == te)]
            for i, (gc, pct, _, colour) in enumerate(conds):
                v = d[(d.gene_class == gc) & (d.pct == pct)].f1
                x = i + (j - 1) * .24
                if len(v) > 1: ax.plot([x, x], [v.min(), v.max()], color=colour, lw=.9, alpha=.7)
                ax.plot(x, v.mean(), marker=marker, ms=4, color=colour, mfc='none' if pct < 100 else colour, mew=.9)
        ax.set_xticks(range(len(conds)), [c[2].replace('\n', ' ') for c in conds], fontsize=5.6, rotation=25, ha='right')
        ax.set_xlim(-.6, len(conds) - .4); ax.set_title(title, fontsize=7, pad=5); ax.tick_params(axis='y', labelsize=6)
    axes[0].set_ylabel('macro-F1 on the other cohort', fontsize=6.6); axes[0].set_ylim(0.6, 1.0)
    h = [Line2D([], [], color='#333333', marker=mk, ms=4, lw=0, label=lbl) for _, lbl, mk in meths]
    axes[0].legend(handles=h, loc='lower left', fontsize=5.8, frameon=False)
    fig.text(0, 1.0, 'No cell, patient, hospital or protocol shared between train and test · gene lists from the training '
             'cohort only\n19,954 shared genes · bar = range over seeds or gene draws · Wu: 20,000-cell subsample',
             fontsize=5.2, color='#666666', va='bottom', linespacing=1.6)
    return fig, 'figure20_cross_cohort_annotation_wu_qian'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--figure', required=True, choices=['counts', 'confounds', 'selectors', 'donors', 'annotation', 'cross', 'foldsafe'])
    ap.add_argument('--model', default='RF')
    ap.add_argument('--out-dir', default='figures')
    args = ap.parse_args()
    style()
    fig, stem = {'counts': fig_counts, 'confounds': fig_confounds, 'selectors': fig_selectors,
                 'donors': fig_donors, 'annotation': fig_annotation, 'cross': fig_cross, 'foldsafe': fig_foldsafe}[args.figure](args)
    os.makedirs(args.out_dir, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{args.out_dir}/{stem}.{ext}', dpi=300, bbox_inches='tight')
    print(f'wrote {args.out_dir}/{stem}.pdf/.png')
