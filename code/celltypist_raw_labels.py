#!/usr/bin/env python3
"""Annotate PBMC-3k or PBMC-10k with CellTypist without majority voting, so
that the labels do not depend on a clustering of the same data.

    python code/celltypist_raw_labels.py --dataset pbmc3k_celltypist_labels

Output: label file read by the *_celltypist_raw entries of datasets.yaml
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd, anndata as ad, scanpy as sc
import celltypist
from celltypist import models

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scfs_data import REGISTRY, load
warnings.filterwarnings('ignore')

OUT = {'pbmc3k_celltypist_labels': 'Data/pbmc3k_processed/pbmc3k_labels_celltypist_raw.csv',
       'pbmc10k_celltypist_labels': 'Data/pbmc10k_processed/pbmc10k_labels_celltypist_raw.csv'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(OUT))
    ap.add_argument('--model', default='Immune_All_High.pkl')
    args = ap.parse_args()

    cfg = REGISTRY[args.dataset]
    X, y_old = load(cfg)
    A = ad.AnnData(X=np.array(X.to_numpy(), dtype=np.float32, copy=True))
    A.var_names = X.columns.astype(str)
    A.obs_names = X.index.astype(str)

    # CellTypist expects log1p of counts-per-10,000. PBMC-3k is already stored
    # that way; PBMC-10k is raw counts.
    if float(A.X.max()) > 20:
        print(f'{args.dataset}: raw counts (max {A.X.max():.0f}) -> normalising', flush=True)
        sc.pp.normalize_total(A, target_sum=1e4); sc.pp.log1p(A)
    else:
        print(f'{args.dataset}: already log-normalised (max {A.X.max():.2f})', flush=True)

    mdl = models.Model.load(model=args.model)
    pred = celltypist.annotate(A, model=mdl, majority_voting=False)
    raw = pred.predicted_labels['predicted_labels'].astype(str)

    old = pd.Series([str(v) for v in y_old], index=X.index.astype(str))
    agree = (raw.reindex(old.index).values == old.values).mean()
    print(f'  raw classes      : {raw.nunique()}  ({sorted(raw.unique())[:6]} ...)')
    print(f'  majority classes : {old.nunique()}')
    print(f'  cells unchanged  : {agree:.1%}')

    out = OUT[args.dataset]
    df = pd.DataFrame({'celltypist_cell_label_raw': raw.reindex(old.index).values},
                      index=old.index)
    df.index.name = X.index.name or 'cell_name'
    df.to_csv(out)
    print(f'wrote {out} ({len(df)} cells)')


if __name__ == '__main__':
    main()
