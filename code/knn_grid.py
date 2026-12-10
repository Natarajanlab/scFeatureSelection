#!/usr/bin/env python3
"""kNN at matched gene numbers for the four gene classes.

    python code/knn_grid.py --dataset sc_10x

Output: results/knn_grid_<dataset>.csv
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scfs_data import REGISTRY, class_genes, load
warnings.filterwarnings('ignore')


def norm_log(M):
    M = np.asarray(M, dtype=np.float32)
    s = M.sum(axis=1, keepdims=True); s[s == 0] = 1
    return np.log1p(M / s * 1e4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--budgets', nargs='+', type=int, default=[50, 100, 200])
    ap.add_argument('--draws', type=int, default=10)
    ap.add_argument('--k', type=int, default=15)
    ap.add_argument('--out', default='results/knn_grid')
    args = ap.parse_args()

    cfg = REGISTRY[args.dataset]
    Xdf, y = load(cfg); X = Xdf.to_numpy(dtype=np.float32)
    col = {g: i for i, g in enumerate(Xdf.columns)}
    cls = {k: np.array([col[g] for g in v if g in col])
           for k, v in class_genes(cfg, Xdf.columns).items()
           if k in ('hvgs', 'non_hvgs', 'hk_genes', 'union_cluster_genes')}
    tr, te = train_test_split(np.arange(len(y)), stratify=y, test_size=0.2,
                              random_state=42)
    rows = []
    for gc, pool in cls.items():
        if len(pool) == 0: continue
        for b in args.budgets + [len(pool)]:
            if b > len(pool): continue
            vals = []
            for d in range(1 if b == len(pool) else args.draws):
                r = np.random.default_rng(200 + d)
                take = pool if b == len(pool) else r.choice(pool, b, replace=False)
                A = norm_log(X[:, take])
                clf = KNeighborsClassifier(n_neighbors=min(args.k, len(tr) - 1),
                                           n_jobs=-1).fit(A[tr], y[tr])
                p = clf.predict_proba(A[te])
                yb = label_binarize(y[te], classes=clf.classes_)
                if yb.shape[1] == 1: yb = np.hstack([1 - yb, yb])
                vals.append(average_precision_score(yb, p, average='macro'))
            rows.append(dict(dataset=args.dataset, model='kNN', gene_class=gc,
                             n_genes=b, pool=len(pool), pr_auc=np.mean(vals)))
            print(f"{args.dataset:24s} {gc:20s} {b:5d} kNN pr_auc={np.mean(vals):.3f}",
                  flush=True)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    pd.DataFrame(rows).to_csv(f'{args.out}_{args.dataset}.csv', index=False)
    print(f'wrote {args.out}_{args.dataset}.csv')


if __name__ == '__main__':
    main()
