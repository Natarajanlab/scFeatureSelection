#!/usr/bin/env python3
"""Retention matrix: PR-AUC of a random gene subset as a percentage of the
PR-AUC of the whole gene class, per dataset and classifier.

    python code/build_retention_matrix.py --gene-class non_hvgs --pct 10
"""
import argparse
import glob
import json
import os

import pandas as pd

from scfs_data import REGISTRY, class_genes, load

# gene-class sizes are derived from the matrices, which are slow to load, so
# they are stored in gene_class_sizes.json (shipped with the repository)
CACHE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          'gene_class_sizes.json')
try:
    with open(CACHE_FILE) as _fh:
        _SIZE_CACHE = json.load(_fh)
except (OSError, ValueError):
    _SIZE_CACHE = {}

DATASETS = [
    ('sc_10x', 'Tian 10x, 3 lines', 'genotype'),
    ('sc_10x_5cl', 'Tian 10x, 5 lines', 'genotype'),
    ('sc_dropseq', 'Tian Drop-seq', 'genotype'),
    ('sc_celseq2', 'Tian CEL-seq2, 3 lines', 'genotype'),
    ('sc_celseq2_5cl_p3', 'Tian CEL-seq2, 5 lines', 'genotype'),
    ('zheng_selected', 'Zheng, 5 lineages', 'FACS'),
    ('zheng_cd4', 'Zheng, 4 CD4 subtypes', 'FACS'),
    ('pbmc3k_1000hvgs_leiden0_02', 'PBMC-3k, Leiden 0.02', 'clustering'),
    ('pbmc3k_1000hvgs_leiden0_5', 'PBMC-3k, Leiden 0.5', 'clustering'),
    ('pbmc3k_celltypist_labels', 'PBMC-3k, CellTypist', 'ML labels'),
    ('pbmc3k_1000hvgs_leiden2_0', 'PBMC-3k, Leiden 2.0', 'clustering'),
    ('pbmc10k_celltypist_labels', 'PBMC-10k, CellTypist', 'ML labels'),
]
# kNN replaced the single decision tree in the revision (results/<ds>/kNN/ from knn_sweep.py);
# the decision-tree results stay on disk under results/<ds>/DT/
CLASSIFIERS = ['RF', 'Ridge', 'LR', 'SVM', 'kNN', 'ET', 'MLP', 'XGB']
# annotation models are plotted by plot_all_datasets.py
METHODS = []


SWEEP_METRIC = {'pr_auc': 'PR AUC', 'acc': 'Accuracy', 'roc_auc': 'AUC'}


def class_size(ds, gene_class):
    """Number of genes in a gene class, read from the data itself.

    Deriving it from the sweep instead (max subset size x 10) silently breaks
    if feature_ticks_perc_ranges is ever changed, so take it from the source.
    Sizes are cached on disk (delete CACHE_FILE to recompute) because loading
    the larger matrices costs far more than reading the results.
    """
    if ds not in _SIZE_CACHE:
        cfg = REGISTRY.get(ds)
        sizes = None
        if cfg is not None:
            try:
                cols = load(cfg)[0].columns
                sizes = {k: len(v) for k, v in class_genes(cfg, cols).items()}
            except (OSError, KeyError, ValueError):
                sizes = None
        _SIZE_CACHE[ds] = sizes
        try:
            with open(CACHE_FILE, 'w') as fh:
                json.dump(_SIZE_CACHE, fh, indent=1)
        except OSError:
            pass
    sizes = _SIZE_CACHE.get(ds)
    return sizes.get(gene_class) if sizes else None


def classifier_cell(root, ds, model, gene_class, pct, metric='pr_auc'):
    """Retention from the percentage sweep + its 100%-of-class baseline."""
    sweep = os.path.join(root, ds, model, gene_class,
                         f'{ds}_{model}_(D)_random_features_{gene_class}_extended_results.csv')
    base = glob.glob(os.path.join(root, ds, model, gene_class,
                                  f'*100pct_{gene_class}_extended_results.csv'))
    if not os.path.exists(sweep) or not base:
        return None, None
    d = pd.read_csv(sweep)
    col = SWEEP_METRIC.get(metric)
    if col is None:            # e.g. macro-F1 is not stored by the sweeps
        return None, None
    b = pd.read_csv(base[0])[col].mean()
    if not b:
        return None, None
    n_full = class_size(ds, gene_class)
    if n_full is None:
        return None, None
    target = int(pct * n_full / 100)
    row = d.iloc[(d['Random Gene Set Size'] - target).abs().argmin()]
    got = int(row['Random Gene Set Size'])
    # the sweep may not contain exactly `target`; refuse rather than silently
    # reporting a different subset size than the one asked for
    if target and abs(got - target) / target > 0.15:
        return None, None
    return 100 * row[f'{col} Mean'] / b, got


def method_cell(root, ds, sub, suffix, gene_class, pct, metric='pr_auc'):
    """Retention from an annotation-method curves file, same metric as the
    classifiers so the columns are directly comparable."""
    f = os.path.join(root, ds, sub, f'{ds}_{suffix}.csv')
    if not os.path.exists(f):
        return None, None
    d = pd.read_csv(f)
    allg = d[(d.gene_class == 'all_genes') & (d.pct == 100)][metric].mean()
    sel = d[(d.gene_class == gene_class) & (d.pct == pct)]
    if not len(sel) or not allg or allg != allg:
        return None, None
    return 100 * sel[metric].mean() / allg, int(sel.n_genes.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='results')
    ap.add_argument('--gene-class', default='non_hvgs',
                    choices=['hvgs', 'non_hvgs', 'hk_genes', 'union_cluster_genes'])
    ap.add_argument('--pct', type=int, default=10)
    ap.add_argument('--metric', default='pr_auc', choices=['pr_auc', 'f1', 'acc', 'roc_auc'],
                    help='metric used for BOTH classifiers and annotation methods')
    ap.add_argument('--format', default='text', choices=['text', 'html', 'json'])
    args = ap.parse_args()

    cols = CLASSIFIERS + [m[0] for m in METHODS]
    table, genes_used = {}, {}
    for ds, label, truth in DATASETS:
        row = {}
        for m in CLASSIFIERS:
            v, n = classifier_cell(args.root, ds, m, args.gene_class, args.pct, args.metric)
            row[m] = v
            if n:
                genes_used[ds] = n
        for name, sub, suffix in METHODS:
            v, n = method_cell(args.root, ds, sub, suffix, args.gene_class,
                               args.pct, args.metric)
            row[name] = v
            if n:
                genes_used.setdefault(ds, n)
        table[label] = (row, truth, genes_used.pop(ds, None))

    if args.format == 'json':
        print(json.dumps({k: {'truth': v[1], 'genes': v[2], **v[0]}
                          for k, v in table.items()}, indent=1, default=lambda x: round(x, 1)))
        return
    if args.format == 'html':
        def band(v):
            if v is None: return 'na'
            return 'r5' if v >= 95 else 'r4' if v >= 88 else 'r3' if v >= 80 else 'r2' if v >= 72 else 'r1'
        print(f'<tr><th class="name">Dataset</th><th>genes</th>'
              + ''.join(f'<th>{c}</th>' for c in cols) + '</tr>')
        for label, (row, truth, n_genes) in table.items():
            cells = ''.join(
                f'<td class="v {band(row[c])}">{row[c]:.0f}%</td>' if row[c] is not None
                else '<td class="v na">·</td>' for c in cols)
            print(f'<tr><td class="name">{label} <small>{truth}</small></td>'
                  f'<td class="v">{n_genes or "-"}</td>{cells}</tr>')
        return

    print(f'Retention of full-gene-class performance · {args.pct}% of {args.gene_class}')
    print(f'metric: {args.metric} for every column, vs that model\'s own 100%-of-class score\n')
    print(f"{'dataset':24s} {'genes':>6s} " + " ".join(f'{c:>10s}' for c in cols))
    for label, (row, _, n_genes) in table.items():
        print(f"{label:24s} {str(n_genes or '-'):>6s} "
              + " ".join(f'{row[c]:9.0f}%' if row[c] is not None else '         ·' for c in cols))


if __name__ == '__main__':
    main()
