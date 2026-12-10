#!/usr/bin/env python3
"""Run triku (Ascension et al.) on a registry dataset and write its gene list.

triku selects features from the k-nearest-neighbour graph rather than from a
mean-variance fit, so it is methodologically independent of both DUBStepR
(gene-gene correlation) and mixHVG (a mixture of variance-based baselines).

    python code/selectors/run_triku.py \
        --dataset sc_10x --out inputs/selectors/sc_10x_triku_genes.csv
"""
import argparse
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import triku as tk

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from scfs_data import REGISTRY, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(REGISTRY))
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-features', type=int, default=None,
                    help='leave unset to let triku choose its own cut')
    ap.add_argument('--cells-file', default=None,
                    help='text file of row indices; triku then sees only those cells '
                         '(used to confine the selection to a training fold)')
    args = ap.parse_args()

    X, _ = load(REGISTRY[args.dataset])
    if args.cells_file:
        X = X.iloc[np.loadtxt(args.cells_file, dtype=int)]
    a = ad.AnnData(np.array(X.to_numpy(), dtype=np.float32, copy=True))
    a.var_names = X.columns.astype(str)
    # triku wants log-normalised input and a neighbour graph; matrices that
    # arrive already normalised (PBMC-3k) must not be normalised twice
    if a.X.max() >= 50 or np.allclose(a.X[:50].ravel()[:1000],
                                      np.round(a.X[:50].ravel()[:1000])):
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
    sc.pp.filter_genes(a, min_cells=5)
    sc.pp.pca(a, n_comps=30)
    sc.pp.neighbors(a, n_neighbors=int(round(0.5 * a.n_obs ** 0.5)))
    tk.tl.triku(a, n_features=args.n_features)

    genes = a.var_names[a.var['highly_variable']].tolist()
    print(f'{args.dataset}: triku selected {len(genes)} genes', flush=True)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    pd.DataFrame({'DUBStepR': genes}).to_csv(args.out)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
