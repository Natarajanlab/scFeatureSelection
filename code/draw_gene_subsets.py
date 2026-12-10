#!/usr/bin/env python3
"""Draw the random 1%, 5% and 10% gene subsets of a dataset and store them in
inputs/gene_subsets/, so that every annotation model sees the same genes.

    python code/draw_gene_subsets.py --dataset wu_breast_20k
"""
import argparse, os, zlib
import numpy as np, pandas as pd
from scfs_data import REGISTRY, GENE_CLASSES, class_genes, load, subset_file

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', required=True, choices=list(REGISTRY))
ap.add_argument('--pcts', nargs='+', type=int, default=[1, 5, 10])
ap.add_argument('--runs', type=int, default=20)
a = ap.parse_args()
X, _ = load(REGISTRY[a.dataset])
classes = class_genes(REGISTRY[a.dataset], X.columns)
for gc in GENE_CLASSES:
    genes = np.array(sorted(classes[gc]))
    for pct in a.pcts:
        size = int(pct * len(genes) / 100)
        if size == 0:
            continue
        rng = np.random.default_rng(zlib.crc32(f'{a.dataset}|{gc}|{size}'.encode()))
        f = subset_file(a.dataset, gc, size)
        os.makedirs(os.path.dirname(f), exist_ok=True)
        pd.DataFrame([rng.choice(genes, size, replace=False) for _ in range(a.runs)]).to_csv(f, index=False)
        print(f'{a.dataset} {gc} {pct}% -> {size} genes x {a.runs} draws', flush=True)
