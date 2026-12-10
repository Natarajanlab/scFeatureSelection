#!/usr/bin/env python3
"""Matched gene-number analysis: the same number of genes drawn at random from
each gene class, Random Forest (500 trees) and Ridge, fixed stratified 80/20 split.

    python code/matched_budgets.py --dataset sc_10x --budgets 50 100 250

Output: results/matched_budget_extra_<dataset>.csv
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, label_binarize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scfs_data import REGISTRY, class_genes, load
warnings.filterwarnings('ignore')
CLASSES = ['union_cluster_genes', 'hvgs', 'hk_genes', 'non_hvgs']


def norm_log(M):
    M = np.asarray(M, dtype=np.float32)
    s = M.sum(axis=1, keepdims=True); s[s == 0] = 1
    return np.log1p(M / s * 1e4)


def score(X, y, cols, tr, te, model, seed=42):
    A = norm_log(X[:, cols]); Xtr, Xte = A[tr], A[te]
    if model == 'Ridge':
        s = RobustScaler().fit(Xtr); Xtr, Xte = s.transform(Xtr), s.transform(Xte)
        clf = RidgeClassifier(class_weight='balanced', random_state=seed)
    else:
        clf = RandomForestClassifier(n_estimators=500, class_weight='balanced',
                                     random_state=seed, n_jobs=-1)
    clf.fit(Xtr, y[tr])
    if hasattr(clf, 'predict_proba'):
        p = clf.predict_proba(Xte)
    else:
        d = clf.decision_function(Xte)
        if d.ndim == 1: d = np.column_stack([-d, d])
        e = np.exp(d - d.max(axis=1, keepdims=True)); p = e / e.sum(axis=1, keepdims=True)
    yb = label_binarize(y[te], classes=clf.classes_)
    if yb.shape[1] == 1: yb = np.hstack([1 - yb, yb])
    return average_precision_score(yb, p, average='macro')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--budgets', nargs='+', type=int, default=[250])
    ap.add_argument('--runs', type=int, default=20)
    ap.add_argument('--out', default='results/matched_budget_extra')
    args = ap.parse_args()
    cfg = REGISTRY[args.dataset]
    Xdf, y = load(cfg); X = Xdf.to_numpy(dtype=np.float32)
    col = {g: i for i, g in enumerate(Xdf.columns)}
    cls = {k: np.array([col[g] for g in v if g in col])
           for k, v in class_genes(cfg, Xdf.columns).items() if k in CLASSES}
    tr, te = train_test_split(np.arange(len(y)), stratify=y, test_size=0.2,
                              random_state=42)
    rows = []
    for gc in CLASSES:
        pool = cls.get(gc)
        if pool is None or len(pool) == 0: continue
        for b in args.budgets:
            if b > len(pool):
                print(f'{args.dataset} {gc}: pool {len(pool)} < {b}, skipped', flush=True)
                continue
            for mdl in ('RF', 'Ridge'):
                v = [score(X, y, np.random.default_rng(1000 + i).choice(pool, b, replace=False),
                           tr, te, mdl) for i in range(args.runs)]
                rows.append(dict(dataset=args.dataset, gene_class=gc, n_genes=b,
                                 pool=len(pool), model=mdl, mean=np.mean(v), sd=np.std(v),
                                 n_runs=args.runs))
                print(f"{args.dataset:22s} {gc:20s} {b:5d} {mdl:5s} {np.mean(v):.3f}", flush=True)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    pd.DataFrame(rows).to_csv(f'{args.out}_{args.dataset}.csv', index=False)
    print(f'wrote {args.out}_{args.dataset}.csv')


if __name__ == '__main__':
    main()
