#!/usr/bin/env python3
"""kNN on the stored random 1%, 5% and 10% gene subsets used by the other
classifiers.

    python code/knn_pct_subsets.py --dataset sc_10x

Output: results/knn_pct_<dataset>.csv
"""
import argparse, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import label_binarize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scfs_data import REGISTRY, class_genes, load
from scfs_data import norm_log

ROOT = 'inputs/gene_subsets'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--pcts', nargs='+', type=int, default=[1, 5, 10])
    ap.add_argument('--k', type=int, default=15)
    ap.add_argument('--out', default='results/knn_pct')
    a = ap.parse_args()
    cfg = REGISTRY[a.dataset]
    Xdf, y = load(cfg); Xdf.columns = Xdf.columns.astype(str)
    X = Xdf.to_numpy(dtype=np.float32); col = {g: i for i, g in enumerate(Xdf.columns)}
    cls = class_genes(cfg, Xdf.columns)
    tr, te = train_test_split(np.arange(len(y)), stratify=y, test_size=0.2, random_state=42)
    rows = []

    def fit(gc, pct, run, take):
        A = norm_log(X[:, take])
        clf = KNeighborsClassifier(n_neighbors=min(a.k, len(tr) - 1), n_jobs=-1).fit(A[tr], y[tr])
        p = clf.predict_proba(A[te]); yb = label_binarize(y[te], classes=clf.classes_)
        if yb.shape[1] == 1: yb = np.hstack([1 - yb, yb])
        rows.append(dict(dataset=a.dataset, model='kNN', gene_class=gc, pct=pct, run=run, n_genes=len(take),
                         pr_auc=average_precision_score(yb, p, average='macro'),
                         f1=f1_score(y[te], clf.classes_[p.argmax(1)], average='macro')))

    fit('all_genes', 100, 0, np.arange(X.shape[1]))
    for gc in ('hvgs', 'non_hvgs', 'hk_genes', 'union_cluster_genes'):
        pool = [col[g] for g in cls[gc] if g in col]
        fit(gc, 100, 0, np.array(pool))
        for pct in a.pcts:
            size = int(pct * len(cls[gc]) / 100)
            f = f'{ROOT}/{a.dataset}/{gc}/{a.dataset}_Ridge_20runs_size{size}_random_subset_selected_features.csv'
            if size == 0 or not os.path.exists(f):
                print(f'{a.dataset} {gc} {pct}%: no subset file', flush=True); continue
            S = pd.read_csv(f)
            for r in range(len(S)):
                fit(gc, pct, r, np.array([col[g] for g in S.iloc[r].dropna().astype(str) if g in col]))
            v = [x['pr_auc'] for x in rows if x['gene_class'] == gc and x['pct'] == pct]
            print(f'{a.dataset:26s} {gc:20s} {pct:3d}% (n={size}): pr_auc={np.mean(v):.3f} ± {np.std(v):.3f}', flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    pd.DataFrame(rows).to_csv(f'{a.out}_{a.dataset}.csv', index=False)
    print(f'wrote {a.out}_{a.dataset}.csv', flush=True)


if __name__ == '__main__':
    main()
