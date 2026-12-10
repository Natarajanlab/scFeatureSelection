#!/usr/bin/env python3
"""Collect every result under results/ into one long table
(dataset, model, gene class, condition, metric).

    python code/build_results_table.py --wide

Output: results/summary_table.csv and summary_table_<metric>_wide.csv
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_retention_matrix import DATASETS, class_size

# metric name in this table -> column in the sweep file / the per-run file
SWEEP_COL = {'pr_auc': 'PR AUC', 'roc_auc': 'AUC', 'acc': 'Accuracy',
             'f1': 'Macro F1 Score'}
RUN_COL = {'pr_auc': 'PR AUC', 'roc_auc': 'AUC', 'acc': 'Accuracy',
           'f1': 'Macro F1 Score'}
# paired-split runs (PBMC-10k) name the same quantities differently
SPLIT_COL = {'pr_auc': 'PR AUC', 'roc_auc': 'ROC AUC OVR', 'acc': 'Accuracy',
             'f1': 'F1 Score'}
# and in an annotation-method curves file
CURVE_COL = {'pr_auc': 'pr_auc', 'roc_auc': 'roc_auc', 'acc': 'acc', 'f1': 'f1'}
# frozen CellTypist cannot be scored the same way: it emits its own label
# vocabulary, so accuracy is measured after mapping names onto the dataset's
FROZEN_COL = {'acc': 'mapped_acc'}

METRICS = ['pr_auc', 'roc_auc', 'acc', 'f1']
GENE_CLASSES = ['hvgs', 'non_hvgs', 'hk_genes', 'union_cluster_genes']
PCTS = [1, 5, 10]
MATCHED = [10, 20, 50, 100, 150, 200, 250, 300, 400, 500, 1000]

LABEL = {ds: label for ds, label, _ in DATASETS}
TRUTH = {ds: truth for ds, _, truth in DATASETS}


def _rows(**kw):
    return {'mean': np.nan, 'sd': np.nan, 'n_runs': 0, 'n_genes': None,
            'retention_pct': np.nan, 'retention_basis': None, **kw}


# ------------------------------------------------------------ classifier side

def classifier_rows(root, ds, model):
    out = []
    for gc in GENE_CLASSES:
        d = os.path.join(root, ds, model, gc)
        if not os.path.isdir(d):
            continue
        base = {}

        # 100% of the gene class: bootstrapped runs where they exist, otherwise
        # the paired train/test splits (the only form PBMC-10k has for most
        # models)
        f = os.path.join(d, f'{ds}_{model}_20runs_random_features_100pct_{gc}'
                            '_extended_results.csv')
        cols = RUN_COL
        if not os.path.exists(f):
            f = os.path.join(d, f'random_train_test_split_results_{ds}.csv')
            cols = SPLIT_COL
        if os.path.exists(f):
            r = pd.read_csv(f)
            n = class_size(ds, gc)
            for m in METRICS:
                col = cols[m]
                if col not in r.columns:
                    continue
                base[m] = r[col].mean()
                out.append(_rows(dataset=ds, model=model, gene_class=gc,
                                 condition='100pct', metric=m, n_genes=n,
                                 mean=r[col].mean(), sd=r[col].std(),
                                 n_runs=len(r)))

        f = os.path.join(d, f'{ds}_{model}_(D)_random_features_{gc}'
                            '_extended_results.csv')
        n_full = class_size(ds, gc)
        if os.path.exists(f) and n_full:
            s = pd.read_csv(f)
            for pct in PCTS:
                target = int(pct * n_full / 100)
                if not target:
                    continue
                row = s.iloc[(s['Random Gene Set Size'] - target).abs().argmin()]
                got = int(row['Random Gene Set Size'])
                # refuse a point that is not really the requested size
                if abs(got - target) / target > 0.15:
                    continue
                for m in METRICS:
                    col = SWEEP_COL[m]
                    if f'{col} Mean' not in s.columns:
                        continue
                    out.append(_rows(dataset=ds, model=model, gene_class=gc,
                                     condition=f'{pct}pct', metric=m,
                                     n_genes=got, mean=row[f'{col} Mean'],
                                     sd=row.get(f'{col} STD', np.nan),
                                     n_runs=20,
                                     retention_basis='100% of the gene class',
                                 retention_pct=(100 * row[f'{col} Mean'] / base[m]
                                                    if base.get(m) else np.nan)))

        for n in MATCHED:
            f = os.path.join(d, f'{ds}_{model}_20runs_{gc}_{n}_random_features'
                                '_extended_results.csv')
            if not os.path.exists(f):
                continue
            r = pd.read_csv(f)
            for m in METRICS:
                col = RUN_COL[m]
                if col not in r.columns:
                    continue
                out.append(_rows(dataset=ds, model=model, gene_class=gc,
                                 condition=f'{n}genes', metric=m, n_genes=n,
                                 mean=r[col].mean(), sd=r[col].std(),
                                 n_runs=len(r),
                                 retention_basis='100% of the gene class',
                                 retention_pct=(100 * r[col].mean() / base[m]
                                                if base.get(m) else np.nan)))
    return out


# ---------------------------------------------------- annotation-method side

def curve_rows(root, ds, method_dir, display):
    f = glob.glob(os.path.join(root, ds, method_dir, '*_curves.csv'))
    if not f:
        return []
    d = pd.read_csv(f[0])
    frozen = method_dir == 'frozen_celltypist'
    out, base = [], {}

    ref = d[d.gene_class == 'all_genes']
    # the reference these methods publish against: every gene in the matrix
    all_genes = {}
    for m in METRICS:
        col = FROZEN_COL.get(m) if frozen else CURVE_COL[m]
        if not col or col not in d.columns or not len(ref):
            continue
        all_genes[m] = ref[col].mean()
        out.append(_rows(dataset=ds, model=display, gene_class='all_genes',
                         condition='all_genes', metric=m,
                         n_genes=int(ref.n_genes.mean()), mean=ref[col].mean(),
                         sd=ref[col].std(), n_runs=len(ref)))

    for gc in GENE_CLASSES:
        for pct in [100] + PCTS:
            sel = d[(d.gene_class == gc) & (d.pct == pct)]
            if not len(sel):
                continue
            for m in METRICS:
                col = FROZEN_COL.get(m) if frozen else CURVE_COL[m]
                if not col or col not in d.columns:
                    continue
                key = (gc, m)
                if pct == 100:
                    base[key] = sel[col].mean()
                # prefer the all-genes reference; fall back to the whole class
                # where a method has no all-genes run
                ref_val = all_genes.get(m) or base.get(key)
                basis = ('every gene' if all_genes.get(m)
                         else '100% of the gene class')
                out.append(_rows(
                    dataset=ds, model=display, gene_class=gc,
                    condition='100pct' if pct == 100 else f'{pct}pct',
                    metric=m, n_genes=int(sel.n_genes.mean()),
                    mean=sel[col].mean(), sd=sel[col].std(), n_runs=len(sel),
                    retention_basis=basis if ref_val else None,
                    retention_pct=(100 * sel[col].mean() / ref_val
                                   if ref_val else np.nan)))
    return out


def discover(root, ds):
    """-> (classifier model dirs, [(curve dir, display name)])."""
    d = os.path.join(root, ds)
    if not os.path.isdir(d):
        return [], []
    models, curves = [], []
    for name in sorted(os.listdir(d)):
        p = os.path.join(d, name)
        if not os.path.isdir(p):
            continue
        if glob.glob(os.path.join(p, '*_curves.csv')):
            curves.append((name, name))
        elif any(os.path.isdir(os.path.join(p, gc)) for gc in GENE_CLASSES):
            models.append(name)
    return models, curves


# GBM, HistGB and SGD were dropped part-way (GBM for cost, the other two as
# duplicates of models already covered), so their results are incomplete and
# are left out unless asked for
DROPPED = ['GBM', 'HistGB', 'SGD']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='results')
    ap.add_argument('--out', default='results/summary_table.csv')
    ap.add_argument('--wide', action='store_true',
                    help='also write one readable table per metric')
    ap.add_argument('--include-dropped', action='store_true',
                    help=f'also include {", ".join(DROPPED)}, whose runs were '
                         'stopped part-way and cover only some datasets')
    args = ap.parse_args()

    rows = []
    for ds, _, _ in DATASETS:
        models, curves = discover(args.root, ds)
        if not args.include_dropped:
            models = [m for m in models if m not in DROPPED]
        for m in models:
            rows += classifier_rows(args.root, ds, m)
        for sub, display in curves:
            rows += curve_rows(args.root, ds, sub, display)

    d = pd.DataFrame(rows)
    if d.empty:
        raise SystemExit(f'no results found under {args.root}')
    d['dataset_label'] = d.dataset.map(LABEL)
    d['label_source'] = d.dataset.map(TRUTH)
    if 'retention_pct' not in d.columns:
        d['retention_pct'] = np.nan
    d = d[['dataset', 'dataset_label', 'label_source', 'model', 'gene_class',
           'condition', 'n_genes', 'metric', 'mean', 'sd', 'n_runs',
           'retention_pct', 'retention_basis']]
    d = d.sort_values(['dataset', 'model', 'gene_class', 'condition', 'metric'])
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    d.to_csv(args.out, index=False, float_format='%.5g')
    print(f'wrote {args.out}: {len(d)} rows, '
          f'{d.dataset.nunique()} datasets, {d.model.nunique()} models')

    if args.wide:
        stem = args.out.rsplit('.', 1)[0]
        for m in METRICS:
            sub = d[(d.metric == m) & d.condition.isin(['100pct', '10pct'])]
            if sub.empty:
                continue
            w = sub.pivot_table(index=['dataset_label', 'gene_class', 'condition'],
                                columns='model', values='mean')
            f = f'{stem}_{m}_wide.csv'
            w.to_csv(f, float_format='%.4f')
            print(f'wrote {f}: {w.shape[0]} rows x {w.shape[1]} models')


if __name__ == '__main__':
    main()
