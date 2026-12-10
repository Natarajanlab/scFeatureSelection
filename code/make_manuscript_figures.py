#!/usr/bin/env python3
"""Figures drawn from the CSVs in results/: retention across classifiers,
matched gene numbers, genes needed, and per-class supplementary panels.

    python code/make_manuscript_figures.py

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
from build_retention_matrix import (CLASSIFIERS, DATASETS, class_size,
                                    classifier_cell)

MM = 1 / 25.4
SINGLE, DOUBLE = 89 * MM, 183 * MM

# Okabe-Ito, colour-blind safe
OI = ['#000000', '#E69F00', '#56B4E9', '#009E73',
      '#F0E442', '#0072B2', '#D55E00', '#CC79A7']
MODEL_COLOUR = dict(zip(CLASSIFIERS, OI))
# nine datasets appear together in figure 2b, more than Okabe-Ito has usable
# colours, so that panel gets its own cycle -- distinct in print and in
# grey-scale, and without the pale yellow that vanishes on white
DATASET_COLOURS = ['#E69F00', '#56B4E9', '#009E73', '#0072B2', '#D55E00',
                   '#CC79A7', '#000000', '#7F3C8D', '#8C6D31']
# short forms for axes that cannot carry the full dataset name
SHORT = {'sc_10x': 'Tian 10x, 3cl', 'sc_10x_5cl': 'Tian 10x, 5cl',
         'sc_dropseq': 'Tian Drop-seq', 'sc_celseq2': 'Tian CEL2, 3cl',
         'sc_celseq2_5cl_p3': 'Tian CEL2, 5cl', 'zheng_selected': 'Zheng, 5 lin.',
         'zheng_cd4': 'Zheng, CD4', 'pbmc3k_celltypist_labels': 'PBMC-3k',
         'pbmc10k_celltypist_labels': 'PBMC-10k'}

CLASS_LABEL = {'union_cluster_genes': 'union-cluster markers', 'hvgs': 'HVGs',
               'hk_genes': 'housekeeping', 'non_hvgs': 'non-HVGs'}
CLASS_COLOUR = {'union_cluster_genes': '#D55E00', 'hvgs': '#0072B2',
                'hk_genes': '#009E73', 'non_hvgs': '#666666'}

LABEL = {ds: label for ds, label, _ in DATASETS}
# Leiden 2.0 is a failure case, shown in figure 3 rather than the main grids
MAIN = [ds for ds, _, _ in DATASETS if ds != 'pbmc3k_1000hvgs_leiden2_0']
# labels that cannot be circular: markers were not derived from the labels
NON_CIRCULAR = ['sc_10x', 'sc_10x_5cl', 'sc_dropseq', 'sc_celseq2',
                'sc_celseq2_5cl_p3', 'zheng_selected', 'zheng_cd4']


def style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7,
        'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
        'ytick.major.width': 0.6, 'lines.linewidth': 1.0,
        'axes.spines.top': False, 'axes.spines.right': False,
        'figure.dpi': 200, 'savefig.dpi': 400, 'savefig.bbox': 'tight',
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    })


def panel_letter(ax, letter, dx=-0.13, dy=1.06):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9,
            fontweight='bold', va='top', ha='left')


def save(fig, out_dir, name, note=None):
    """Write the figure, with a one-line method strip so it stands alone.

    Every figure states its datasets, model, metric and replicate count, so it
    can be read without the caption or the surrounding text.
    """
    if note:
        # above everything: bottoms carry x-labels, legends and panel notes,
        # and tight bounding boxes expand to include text placed past the edge
        fig.text(0.0, 1.012, note, fontsize=5.2, color='#666666',
                 va='bottom', ha='left', transform=fig.transFigure)
    os.makedirs(out_dir, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out_dir, f'{name}.{ext}'))
    plt.close(fig)
    print(f'wrote {out_dir}/{name}.pdf and .png')


# ---------------------------------------------------------------- data access

SWEEP = '{ds}_{m}_(D)_random_features_{gc}_extended_results.csv'


def sweep(root, ds, model, gene_class):
    f = os.path.join(root, ds, model, gene_class,
                     SWEEP.format(ds=ds, m=model, gc=gene_class))
    return pd.read_csv(f) if os.path.exists(f) else None


def baseline(root, ds, model, gene_class, metric='PR AUC'):
    """Mean score using 100% of the gene class."""
    # most baselines are 20 runs; two XGBoost ones were redone with 5 (the runs differ only
    # by the train/test split), so the run count in the file name is not fixed
    f = sorted(glob.glob(os.path.join(root, ds, model, gene_class,
                                      f'{ds}_{model}_*runs_random_features_100pct_{gene_class}'
                                      '_extended_results.csv')))
    return pd.read_csv(f[-1])[metric].mean() if f else None


def matched(root, ds, model, gene_class, n, metric='PR AUC'):
    """Runs that used exactly n genes of the class, one row per draw."""
    f = os.path.join(root, ds, model, gene_class,
                     f'{ds}_{model}_20runs_{gene_class}_{n}_random_features'
                     '_extended_results.csv')
    return pd.read_csv(f)[metric] if os.path.exists(f) else None


# -------------------------------------------------------------------- figure 1

# the sweeps shown in figure 1b: the hardest cell-line set, both PBMC sets and
# both Zheng sets -- every dataset where the models have room to differ (the
# other Tian sets sit at ~100% for every model and would add nothing)
SWEEP_PANELS = ['sc_celseq2_5cl_p3', 'pbmc3k_celltypist_labels',
                'pbmc10k_celltypist_labels', 'zheng_selected', 'zheng_cd4']


# how each gene class reads inside a sentence, and on a short axis label
CLASS_PHRASE = {'non_hvgs': 'the non-HVGs', 'hvgs': 'the 1,000 HVGs',
                'hk_genes': 'the housekeeping genes',
                'union_cluster_genes': 'the union-cluster markers'}
CLASS_AXIS = {'non_hvgs': 'non-HVGs', 'hvgs': 'HVGs',
              'hk_genes': 'housekeeping genes',
              'union_cluster_genes': 'markers'}
# supplementary counterparts of figure 1, one per remaining gene class
SUPPLEMENTARY = {'S1': ('hvgs', 'figureS1_redundancy_hvgs'),
                 'S2': ('hk_genes', 'figureS2_redundancy_housekeeping'),
                 'S3': ('union_cluster_genes', 'figureS3_redundancy_markers')}


def retention_grid(root, gene_class, pct=10):
    """-> (datasets x classifiers retention matrix, genes used per dataset)."""
    M = np.full((len(MAIN), len(CLASSIFIERS)), np.nan)
    genes = {}
    for i, ds in enumerate(MAIN):
        for j, m in enumerate(CLASSIFIERS):
            v, n = classifier_cell(root, ds, m, gene_class, pct)
            if v is not None:
                M[i, j] = v
                genes.setdefault(ds, n)
    return M, genes


def colour_floor(root, gene_classes):
    """Lower end of the heatmap scale: the lowest cell across the given
    classes, rounded down to a multiple of 10, so figures drawn together share
    one scale and nothing saturates."""
    lowest = min(np.nanmin(retention_grid(root, gc)[0]) for gc in gene_classes)
    return int(max(0, min(70, np.floor(lowest / 10) * 10)))


def figure1(root, out_dir):
    """Main figure: the non-HVGs."""
    redundancy_figure(root, out_dir, 'non_hvgs',
                      'figure1_redundancy_across_classifiers', vmin=70)


def supplementary(root, out_dir, key):
    """Figure 1 repeated for another gene class. All three supplementary
    figures share one colour scale so they can be compared side by side."""
    gene_class, name = SUPPLEMENTARY[key]
    vmin = colour_floor(root, [gc for gc, _ in SUPPLEMENTARY.values()])
    redundancy_figure(root, out_dir, gene_class, name, vmin=vmin)


def redundancy_figure(root, out_dir, gene_class, name, vmin=70):
    """(a) retention heatmap, (b) how retention builds up with subset size,
    on each dataset where the models have room to differ."""
    fig = plt.figure(figsize=(DOUBLE, 112 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1], wspace=0.38)

    # (a) datasets x classifiers, retention at 10% of the gene class
    ax = fig.add_subplot(gs[0, 0])
    M, genes = retention_grid(root, gene_class)
    im = ax.imshow(M, cmap='YlGnBu', vmin=vmin, vmax=100, aspect='auto')
    light_above = vmin + 0.73 * (100 - vmin)   # where cells turn dark enough
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isnan(M[i, j]):
                ax.text(j, i, '·', ha='center', va='center', color='#bbbbbb')
            else:
                ax.text(j, i, f'{M[i, j]:.0f}', ha='center', va='center',
                        fontsize=5.5,
                        color='white' if M[i, j] > light_above else '#222222')
    ax.set_xticks(range(len(CLASSIFIERS)), CLASSIFIERS, rotation=45, ha='right')
    # "10%" is a different number of genes on every row -- show it
    ax.set_yticks(range(len(MAIN)),
                  [f'{LABEL[d]}  ({genes[d]:,})' if d in genes else LABEL[d]
                   for d in MAIN])
    ax.set_xlabel('classifier')
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.045,
                      pad=0.22, aspect=40)
    cb.set_label('PR-AUC retained (%)', fontsize=6)
    cb.ax.tick_params(labelsize=5.5, length=2)
    cb.outline.set_linewidth(0.4)
    ax.set_title(f'a random 10% of {CLASS_PHRASE[gene_class]}  '
                 '(genes used in brackets)', pad=6)
    panel_letter(ax, 'a', dx=-0.42)

    # (b) the full sweep, one small panel per dataset, on a shared scale so the
    # datasets can be compared with each other as well as the models
    sub = gs[0, 1].subgridspec(3, 2, hspace=0.55, wspace=0.12)
    axes, first = [], None
    # the Okabe-Ito yellow is too pale for thin lines on white
    colour = {**MODEL_COLOUR, 'kNN': '#8C6D31'}
    for k, ds in enumerate(SWEEP_PANELS):
        ax = fig.add_subplot(sub[k // 2, k % 2], sharex=first, sharey=first)
        first = first or ax
        axes.append(ax)
        n_class = class_size(ds, gene_class)
        for m in CLASSIFIERS:
            d = sweep(root, ds, m, gene_class)
            b = baseline(root, ds, m, gene_class)
            if d is None or not b or not n_class:
                continue
            ax.plot(100 * d['Random Gene Set Size'] / n_class,
                    100 * d['PR AUC Mean'] / b, color=colour[m], label=m,
                    lw=1.3 if m in ('RF', 'kNN') else 0.7,
                    zorder=3 if m in ('RF', 'kNN') else 2)
        ax.axhline(100, color='#999999', ls=':', lw=0.6, zorder=1)
        ax.set_title(LABEL[ds], pad=3, fontsize=6)
        ax.tick_params(labelsize=5.5)
    first.set_xscale('log')
    first.set_xticks([0.1, 1, 10], ['0.1', '1', '10'])
    first.minorticks_off()
    low = min(l.get_ydata().min() for a in axes for l in a.get_lines()
              if len(l.get_ydata()) > 2)
    first.set_ylim(max(0, np.floor(low / 10) * 10), 108)
    for k, ax in enumerate(axes):
        if k % 2:
            ax.tick_params(labelleft=False)
        if k < len(axes) - 2:
            ax.tick_params(labelbottom=False)
    # one label per axis for the whole grid, on the panels that carry ticks
    for k in (len(axes) - 2, len(axes) - 1):
        axes[k].set_xlabel(f'{CLASS_AXIS[gene_class]} provided\n(% of the class)',
                           fontsize=6)
    axes[2].set_ylabel('PR-AUC retained (%)', fontsize=6.5)
    panel_letter(axes[0], 'b', dx=-0.34, dy=1.2)

    # the sixth cell holds the legend, and says why XGB is absent in two panels
    lax = fig.add_subplot(sub[2, 1])
    lax.axis('off')
    lax.legend([Line2D([], [], color=colour[m], lw=1.3 if m in ('RF', 'kNN') else 0.9)
                for m in CLASSIFIERS], CLASSIFIERS, ncol=2, frameon=False,
               loc='upper center', bbox_to_anchor=(0.5, 1.05), fontsize=6,
               handlelength=1.6, columnspacing=1.0, labelspacing=0.3)
    missing = [SHORT.get(ds, LABEL[ds]) for ds in SWEEP_PANELS
               if baseline(root, ds, 'XGB', gene_class) is None]
    if missing:
        lax.text(0.5, 0.02, 'No XGB line on ' + ' or '.join(missing) + ':\n'
                 f'its run on all {CLASS_AXIS[gene_class]}, the\ndenominator, exceeded the '
                 '4-hour cap.', transform=lax.transAxes, ha='center',
                 va='bottom', fontsize=5, color='#555555')

    # baselines redone with fewer than 20 runs are named, so the denominator is not passed off as a 20-run mean
    short = sorted({SHORT.get(ds, LABEL[ds]) for ds in MAIN for m in CLASSIFIERS
                    for f in glob.glob(os.path.join(root, ds, m, gene_class, f'{ds}_{m}_*runs_random_features_100pct_*'))
                    if '_20runs_' not in f and m == 'XGB'})
    if short and not missing:
        lax.text(0.5, 0.02, 'XGB on ' + ' and '.join(short) + ':\nwhole-class score from 5 runs,\nnot 20.',
                 transform=lax.transAxes, ha='center', va='bottom', fontsize=5, color='#555555')

    save(fig, out_dir, name,
         f'{len(MAIN)} dataset-tasks \u00b7 8 classifiers \u00b7 '
         f'macro PR-AUC, mean of 20 random draws per point \u00b7 retention = '
         f'score \u00f7 the same model on 100% of that gene class \u00b7 '
         f'gene class: {CLASS_PHRASE[gene_class]}')


# -------------------------------------------------------------------- figure 2

def dataset_colour(datasets):
    """A fixed colour per dataset, so panels b and c can be read together."""
    order = [ds for ds, _, _ in DATASETS if ds in set(datasets)]
    order += [ds for ds in datasets if ds not in order]
    return {ds: DATASET_COLOURS[i % len(DATASET_COLOURS)]
            for i, ds in enumerate(order)}


def curated_frames(root, pattern, model):
    """Every curated-vs-random result file matching one pattern, concatenated."""
    frames = []
    for f in sorted(glob.glob(os.path.join(root, f'{pattern}_{model}.csv'))):
        d = pd.read_csv(f)
        d['own_list'] = '_new_' in os.path.basename(f)
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else None


def figure2(root, out_dir, model='RF'):
    """(a) equal budgets, four gene classes; (b) a curated pool vs a random
    draw; (c) the genes the selector actually chose."""
    fig = plt.figure(figsize=(DOUBLE, 76 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1, 1], wspace=0.42)

    # (a) 50 genes each, only on labels that cannot be circular
    ax = fig.add_subplot(gs[0, 0])
    order = ['union_cluster_genes', 'hvgs', 'hk_genes', 'non_hvgs']
    xs = np.arange(len(NON_CIRCULAR))
    lo = 1.0
    for k, gc in enumerate(order):
        mean, sd = [], []
        for ds in NON_CIRCULAR:
            v = matched(root, ds, model, gc, 50)
            mean.append(np.nan if v is None else v.mean())
            sd.append(0 if v is None else v.std())
        lo = min(lo, np.nanmin(np.array(mean) - np.array(sd)))
        off = (k - 1.5) * 0.18
        ax.errorbar(xs + off, mean, yerr=sd, fmt='o', ms=3.2, lw=0,
                    elinewidth=0.7, capsize=1.5, color=CLASS_COLOUR[gc],
                    label=CLASS_LABEL[gc])
    ax.set_xticks(xs, [SHORT.get(d, LABEL[d]) for d in NON_CIRCULAR],
                  rotation=40, ha='right')
    ax.set_ylabel(f'PR-AUC ({model}, 50 genes)')
    ax.set_ylim(min(lo - 0.03, 0.95), 1.03)
    ax.set_title('same budget,\ndifferent genes', pad=6)
    ax.legend(frameon=False, loc='lower left', handletextpad=0.3,
              labelspacing=0.2, fontsize=5.5, borderpad=0.1)
    panel_letter(ax, 'a', dx=-0.26)

    # (b) DUBStepR pool vs the whole transcriptome, at matched sizes.
    # The Tian arm uses the list published with those data; the rest use lists
    # we ran ourselves (code/dubstepr/), so the two are drawn differently.
    pool = curated_frames(root, 'curated_vs_random*', model)
    chosen = curated_frames(root, 'curated_optimal_vs_random*', model)
    seen = set()
    for frame in (pool, chosen):
        if frame is not None:
            seen |= set(frame.dataset)
    colour = dataset_colour(seen)

    ax = fig.add_subplot(gs[0, 1])
    if pool is not None:
        d = pool[pool['size'] < pool['pool']]        # drop the whole-pool row
        for ds, g in d.groupby('dataset'):
            g = g.sort_values('size')
            own = bool(g['own_list'].iloc[0])
            ax.plot(g['size'], g['diff'], 'o-' if not own else 'o--', ms=3,
                    color=colour[ds], label=LABEL.get(ds, ds),
                    lw=1.0 if not own else 1.4)
        ax.axhline(0, color='#999999', ls=':', lw=0.7)
        ax.set_xscale('log')
        ax.set_xticks(sorted(d['size'].unique()),
                      [str(s) for s in sorted(d['size'].unique())])
        ax.minorticks_off()
        ax.set_xlabel('genes provided')
        ax.set_ylabel('PR-AUC advantage over a random draw')
        ax.set_ylim(bottom=min(-0.02, ax.get_ylim()[0]))
    ax.set_title('drawn from a curated pool\n(solid: published list; '
                 'dashed: ours)', pad=6)
    panel_letter(ax, 'b', dx=-0.3)

    # (c) the genes DUBStepR actually selects, against the same budget drawn at
    # random. Open markers mark a dataset's complete chosen set.
    ax = fig.add_subplot(gs[0, 2])
    if chosen is not None:
        for ds, g in chosen.groupby('dataset'):
            g = g.sort_values('size')
            sub, whole = g[g['size'] < g['pool']], g[g['size'] == g['pool']]
            ax.plot(sub['size'], sub['diff'], 'o-', ms=3, color=colour[ds],
                    label=LABEL.get(ds, ds), lw=1.2)
            if len(whole):
                ax.plot(whole['size'], whole['diff'], 'o', ms=4.5, mfc='none',
                        mew=1.0, color=colour[ds])
        ax.axhline(0, color='#999999', ls=':', lw=0.7)
        ax.set_xscale('log')
        ticks = [5, 10, 25, 50, 100, 250, 600]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel('genes provided')
    ax.set_title('the genes it actually chose\n(open: the complete set)', pad=6)
    panel_letter(ax, 'c', dx=-0.14)

    # b and c measure the same quantity, so give them one scale and label it once
    lo = min(a.get_ylim()[0] for a in fig.axes[1:])
    hi = max(a.get_ylim()[1] for a in fig.axes[1:])
    for a in fig.axes[1:]:
        a.set_ylim(lo, hi)
    fig.axes[2].set_yticklabels([])

    # One legend for both line panels, since the colours are shared. The
    # handles are drawn plain: solid-vs-dashed means something in panel b only,
    # and its title says what, so repeating it here would misdescribe panel c.
    labels = sorted(seen, key=lambda ds: LABEL.get(ds, ds))
    fig.legend([Line2D([], [], color=colour[ds], marker='o', ms=3, lw=1.2)
                for ds in labels],
               [LABEL.get(ds, ds) for ds in labels],
               frameon=False, loc='upper center', bbox_to_anchor=(0.55, -0.10),
               ncol=5, fontsize=5.5, handlelength=1.8, columnspacing=1.2)

    save(fig, out_dir, 'figure2_curation_at_equal_budget',
         f'{model} \u00b7 macro PR-AUC, 20 random draws per point \u00b7 '
         'a: 7 dataset-tasks with genotype or FACS labels, 50 genes per class \u00b7 '
         'b, c: DUBStepR selections; advantage = PR-AUC(curated) \u2212 PR-AUC(random draw of equal size)')


# -------------------------------------------------------------------- figure 3

def figure3(root, out_dir):
    """(a) closely related subtypes; (b) a task that fails even with every
    non-HVG."""
    fig = plt.figure(figsize=(DOUBLE, 68 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.2], wspace=0.75)

    # (a) Zheng: five distinct lineages vs four subtypes of one lineage.
    # kNN is left out of the average: its full-class score on
    # CD4 is so low that its retention is inflated, which would shrink the gap
    # this panel exists to show (by about 3 points per gene class).
    ax = fig.add_subplot(gs[0, 0])
    pairs = [('zheng_selected', 'five lineages'), ('zheng_cd4', 'four CD4 subtypes')]
    order = ['hvgs', 'non_hvgs', 'hk_genes', 'union_cluster_genes']
    models = [m for m in CLASSIFIERS if m != 'kNN']
    w = 0.36
    for k, (ds, name) in enumerate(pairs):
        vals = [np.nanmean([v for v in
                            (classifier_cell(root, ds, m, gc, 10)[0]
                             for m in models) if v is not None] or [np.nan])
                for gc in order]
        ax.bar(np.arange(len(order)) + (k - 0.5) * w, vals, w,
               color=['#4C72B0', '#C44E52'][k], label=name, lw=0)
    ax.axhline(100, color='#999999', ls=':', lw=0.7)
    ax.set_xticks(range(len(order)), [CLASS_LABEL[g] for g in order],
                  rotation=25, ha='right')
    ax.set_ylabel(f'PR-AUC retained (%)\nmean of {len(models)} classifiers')
    ax.set_ylim(0, 125)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title('failure 1 — related subtypes', pad=6)
    ax.legend(frameon=False, loc='upper left', labelspacing=0.25,
              handlelength=1.2)
    ax.text(0.99, 0.99, 'kNN excluded:\nits low CD4 baseline\n'
            'inflates its retention', transform=ax.transAxes, ha='right',
            va='top', fontsize=5, color='#555555')
    panel_letter(ax, 'a', dx=-0.24)

    # (b) absolute scores: where every non-HVG together already fails,
    #     feature selection is not what broke
    ax = fig.add_subplot(gs[0, 1])
    ds_all = [ds for ds, _, _ in DATASETS]
    full, tenth = [], []
    for ds in ds_all:
        b = baseline(root, ds, 'RF', 'non_hvgs')
        v, _ = classifier_cell(root, ds, 'RF', 'non_hvgs', 10)
        full.append(b if b else np.nan)
        tenth.append(b * v / 100 if (b and v) else np.nan)
    ys = np.arange(len(ds_all))
    for y, a, c in zip(ys, full, tenth):
        ax.plot([c, a], [y, y], color='#cccccc', lw=1.2, zorder=1)
    ax.scatter(full, ys, s=16, color='#0072B2', zorder=3, label='all non-HVGs')
    ax.scatter(tenth, ys, s=16, color='#E69F00', zorder=3, label='a random 10%')
    ax.set_yticks(ys, [LABEL[d] for d in ds_all])
    ax.invert_yaxis()
    # macro PR-AUC scores each class against its own prevalence, and the
    # prevalences sum to 1, so a random classifier scores exactly 1 / classes
    ax.set_xlabel('PR-AUC (Random Forest)')
    ax.text(0.5, -0.25, 'chance = 1 / number of classes: 0.33 for three cell '
            'lines, 0.05 for 19 clusters', transform=ax.transAxes, ha='center',
            va='top', fontsize=5.5, color='#555555')
    ax.set_xlim(0.3, 1.02)
    ax.set_ylim(len(ds_all) + 0.4, -0.8)
    ax.set_title('failure 2 — the task itself', pad=6)
    ax.legend(frameon=False, loc='lower left', labelspacing=0.25,
              handletextpad=0.2, bbox_to_anchor=(0.0, -0.02))
    bad = ds_all.index('pbmc3k_1000hvgs_leiden2_0')
    ax.annotate('fails even with\nevery non-HVG',
                xy=(full[bad] + 0.01, bad), xytext=(0.62, bad - 1.3),
                fontsize=5.5, ha='left', va='center', color='#444444',
                arrowprops=dict(arrowstyle='-', lw=0.5, color='#888888'))
    panel_letter(ax, 'b', dx=-0.52)

    save(fig, out_dir, 'figure3_where_it_fails',
         'macro PR-AUC, 20 random draws per point \u00b7 '
         'a: Zheng FACS datasets, a random 10% of each gene class, mean of 7 classifiers (kNN excluded) \u00b7 '
         'b: Random Forest, all non-HVGs vs a random 10% of them')


# -------------------------------------------------------------------- figure 4

BUDGETS = [10, 20, 50, 100, 200, 500, 1000]


def figure4(root, out_dir, model='RF'):
    """How each gene class climbs as the budget grows, at matched counts.

    One panel per dataset whose labels cannot be circular. A curve stops where
    the budget would exceed its gene class, so the markers line is always the
    shortest -- that is the point, not a gap in the data.
    """
    fig = plt.figure(figsize=(DOUBLE, 92 * MM))
    gs = fig.add_gridspec(2, 4, hspace=0.52, wspace=0.14)
    order = ['union_cluster_genes', 'hvgs', 'hk_genes', 'non_hvgs']
    axes, first = [], None

    for k, ds in enumerate(NON_CIRCULAR):
        ax = fig.add_subplot(gs[k // 4, k % 4], sharex=first, sharey=first)
        first = first or ax
        axes.append(ax)
        for gc in order:
            xs, ys = [], []
            for n in BUDGETS:
                v = matched(root, ds, model, gc, n)
                if v is not None:
                    xs.append(n)
                    ys.append(v.mean())
            if xs:
                ax.plot(xs, ys, 'o-', ms=2.6, lw=1.1, color=CLASS_COLOUR[gc],
                        label=CLASS_LABEL[gc])
        ax.axhline(0.90, color='#aaaaaa', ls=':', lw=0.7, zorder=1)
        ax.set_title(LABEL[ds], fontsize=6.2, pad=3)
        ax.tick_params(labelsize=5.5, length=2)

    first.set_xscale('log')
    first.set_xticks([10, 100, 1000], ['10', '100', '1,000'])
    first.minorticks_off()
    first.set_ylim(0.2, 1.04)
    for k, ax in enumerate(axes):
        if k % 4:
            ax.tick_params(labelleft=False)
        if k < 3:
            ax.tick_params(labelbottom=False)
    axes[0].set_ylabel(f'PR-AUC ({model})', fontsize=6.8)
    axes[4].set_ylabel(f'PR-AUC ({model})', fontsize=6.8)
    for k in (4, 5, 6):
        axes[k].set_xlabel('genes provided', fontsize=6.8)

    lax = fig.add_subplot(gs[1, 3])
    lax.axis('off')
    lax.legend([Line2D([], [], color=CLASS_COLOUR[gc], marker='o', ms=2.6, lw=1.1)
                for gc in order], [CLASS_LABEL[gc] for gc in order],
               frameon=False, loc='upper center', bbox_to_anchor=(0.5, 0.95),
               fontsize=6.2, handlelength=1.6, labelspacing=0.4)
    lax.text(0.5, 0.30, 'dotted line: 0.90 PR-AUC\n\nA curve ends where the\n'
             'budget exceeds its gene\nclass — markers run out\nfirst because '
             'there are\nonly 57–114 of them.',
             transform=lax.transAxes, ha='center', va='top', fontsize=5.4,
             color='#555555', linespacing=1.5)

    save(fig, out_dir, 'figure4_budget_curves',
         f'{model} \u00b7 macro PR-AUC, mean of 20 random draws per budget \u00b7 '
         '7 dataset-tasks with genotype or FACS labels, so union-cluster markers cannot be circular \u00b7 '
         'equal gene counts drawn from each class')


# -------------------------------------------------------------------- figure 5

TARGET = 0.90


def genes_needed(root, ds, gene_class, model, target=TARGET):
    """-> (budget first reaching `target`, whether it needed the whole class)."""
    for n in BUDGETS:
        v = matched(root, ds, model, gene_class, n)
        if v is not None and v.mean() >= target:
            return n, False
    b = baseline(root, ds, model, gene_class)
    if b is not None and b >= target:
        return class_size(ds, gene_class), True
    return None, False


def figure5(root, out_dir, model='RF'):
    """The equal-budget result in one panel: how many genes each class needs.

    Same data as figure 4, reduced to a single number per cell -- the smallest
    tested budget that reaches 0.90 PR-AUC. Further right means the class needs
    more genes to do the same job.
    """
    order = ['union_cluster_genes', 'hvgs', 'hk_genes', 'non_hvgs']
    rows = []
    for ds in NON_CIRCULAR:
        vals = {gc: genes_needed(root, ds, gc, model) for gc in order}
        rows.append((ds, vals))
    # easiest first: by how many genes the non-HVGs need
    rows.sort(key=lambda r: (r[1]['non_hvgs'][0] or 10 ** 6))

    fig, ax = plt.subplots(figsize=(DOUBLE * 0.66, 66 * MM))
    OFF = {'union_cluster_genes': 0.21, 'hvgs': 0.07,
           'hk_genes': -0.07, 'non_hvgs': -0.21}
    EDGE = 1500          # anything needing more than the axis shows is pinned here
    for i, (ds, vals) in enumerate(rows):
        y = len(rows) - i
        xs = [min(v[0], EDGE) for v in vals.values() if v[0]]
        if xs:
            ax.plot([min(xs), max(xs)], [y, y], color='#d8dee5', lw=3,
                    solid_capstyle='round', zorder=1)
        for gc in order:
            n, whole = vals[gc]
            if n is None:
                continue
            offscale = n > max(BUDGETS)
            ax.plot([min(n, EDGE)], [y + OFF[gc]], 'o', ms=5.5,
                    color='white' if (whole or offscale) else CLASS_COLOUR[gc],
                    mec=CLASS_COLOUR[gc], mew=1.3, zorder=3,
                    label=CLASS_LABEL[gc] if i == 0 else None)
            if offscale:
                ax.text(EDGE * 1.12, y + OFF[gc], f'{n:,}', fontsize=5.4,
                        color=CLASS_COLOUR[gc], va='center', ha='left')
        if not xs:
            ax.text(2900, y, 'nothing reaches 0.90', fontsize=5.8,
                    color='#b03a2e', va='center', ha='right', style='italic')

    ax.set_yticks(range(1, len(rows) + 1),
                  [LABEL[ds] for ds, _ in rows][::-1], fontsize=6.6)
    ax.set_xscale('log')
    ticks = [10, 20, 50, 100, 200, 500, 1000]
    ax.set_xticks(ticks, [str(t) for t in ticks], fontsize=6.4)
    ax.minorticks_off()
    ax.set_xlim(7, 3200)
    ax.set_ylim(0.3, len(rows) + 0.9)
    ax.set_xlabel(f'genes needed to reach 0.90 PR-AUC ({model})', fontsize=7.2)
    ax.set_title('Same job, different number of genes', fontsize=8.6,
                 weight='bold', loc='left', pad=8)
    ax.legend(frameon=False, ncol=4, fontsize=6.2, loc='upper center',
              bbox_to_anchor=(0.5, -0.26), handletextpad=0.2, columnspacing=1.1)
    ax.text(0.0, -0.44, 'open marker: needed the whole gene class '
            '(its size is printed alongside)',
            transform=ax.transAxes, fontsize=5.6, color='#555555')
    save(fig, out_dir, 'figure5_genes_needed',
         f'{model} \u00b7 macro PR-AUC, mean of 20 random draws per budget \u00b7 '
         '7 dataset-tasks with genotype or FACS labels \u00b7 '
         f'budgets tested: {", ".join(str(b) for b in BUDGETS)} genes')


# -------------------------------------------------------------------- figure 6

def figure6(root, out_dir, model='RF'):
    """The companion to figure 5: what PR-AUC each class actually reaches.

    Figure 5 asks how many genes are needed to clear a bar; this asks what
    score each gene class reaches at each budget. One row per budget, one
    marker per gene class: the median over the seven datasets whose labels
    cannot make markers circular, with a line spanning their range.
    """
    order = ['union_cluster_genes', 'hvgs', 'hk_genes', 'non_hvgs']
    OFF = {'union_cluster_genes': 0.26, 'hvgs': 0.09,
           'hk_genes': -0.09, 'non_hvgs': -0.26}

    fig, ax = plt.subplots(figsize=(DOUBLE * 0.66, 76 * MM))
    for row, n in enumerate(BUDGETS):
        y = len(BUDGETS) - row
        for gc in order:
            vals = [matched(root, ds, model, gc, n) for ds in NON_CIRCULAR]
            vals = [v.mean() for v in vals if v is not None]
            if not vals:
                continue
            lo, mid, hi = np.min(vals), np.median(vals), np.max(vals)
            ax.plot([lo, hi], [y + OFF[gc]] * 2, color=CLASS_COLOUR[gc],
                    lw=1.4, alpha=0.35, solid_capstyle='round', zorder=2)
            ax.plot([mid], [y + OFF[gc]], 'o', ms=5, color=CLASS_COLOUR[gc],
                    zorder=3, label=CLASS_LABEL[gc] if row == 0 else None)
            if len(vals) < len(NON_CIRCULAR):      # class ran out of genes
                ax.text(hi + 0.012, y + OFF[gc], f'{len(vals)}/7', fontsize=4.8,
                        color=CLASS_COLOUR[gc], va='center')

    ax.set_yticks(range(1, len(BUDGETS) + 1),
                  [f'{b:,}' for b in BUDGETS][::-1], fontsize=6.6)
    ax.set_ylabel('genes provided', fontsize=7.2)
    ax.set_xlim(0.2, 1.06)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0], ['0.2', '0.4', '0.6', '0.8', '1.0'],
                  fontsize=6.4)
    ax.set_xlabel(f'PR-AUC ({model})', fontsize=7.2)
    ax.set_title('What each gene class actually scores, budget by budget',
                 fontsize=8.6, weight='bold', loc='left', pad=8)
    ax.legend(frameon=False, ncol=4, fontsize=6.2, loc='upper center',
              bbox_to_anchor=(0.5, -0.20), handletextpad=0.2, columnspacing=1.1)
    ax.text(0.0, -0.34, 'dot: median of 7 datasets  \u00b7  bar: their range  '
            '\u00b7  "n/7": class too small on some datasets',
            transform=ax.transAxes, fontsize=5.6, color='#555555')
    save(fig, out_dir, 'figure6_prauc_by_budget',
         f'{model} \u00b7 macro PR-AUC, mean of 20 random draws per budget \u00b7 '
         '7 dataset-tasks with genotype or FACS labels \u00b7 '
         'equal gene counts drawn at random from each class')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='results')
    ap.add_argument('--out-dir', default='figures')
    main_figures = {'1': figure1, '2': figure2, '3': figure3,
                    '4': figure4, '5': figure5,
                    '6': figure6}
    choices = list(main_figures) + list(SUPPLEMENTARY)
    ap.add_argument('--figures', nargs='+', default=choices, choices=choices,
                    help='main figures 1-3 and supplementary S1-S3 '
                         '(figure 1 for HVGs, housekeeping genes, markers)')
    args = ap.parse_args()
    style()
    for n in args.figures:
        if n in main_figures:
            main_figures[n](args.root, args.out_dir)
        else:
            supplementary(args.root, args.out_dir, n)


if __name__ == '__main__':
    main()
