#!/usr/bin/env python3
"""Train on one protocol of the three-cell-line data (10x, Drop-seq, CEL-seq2)
and test on another; no cell is shared between training and test.

    python code/cross_protocol.py

Output: results/cross_protocol.csv
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import RobustScaler, label_binarize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scfs_data import REGISTRY, class_genes, load
warnings.filterwarnings('ignore')

PAIRS = [('sc_10x', 'sc_dropseq'), ('sc_10x', 'sc_celseq2'),
         ('sc_dropseq', 'sc_10x'), ('sc_dropseq', 'sc_celseq2'),
         ('sc_celseq2', 'sc_10x'), ('sc_celseq2', 'sc_dropseq')]
CLASSES = ['union_cluster_genes', 'hvgs', 'hk_genes', 'non_hvgs']


def norm_log(M):
    M = np.asarray(M, dtype=np.float32)
    s = M.sum(axis=1, keepdims=True); s[s == 0] = 1
    return np.log1p(M / s * 1e4)


def score(Xtr, ytr, Xte, yte, model, seed=42):
    Xtr, Xte = norm_log(Xtr), norm_log(Xte)
    if model == 'Ridge':
        s = RobustScaler().fit(Xtr); Xtr, Xte = s.transform(Xtr), s.transform(Xte)
        clf = RidgeClassifier(class_weight='balanced', random_state=seed)
    else:
        clf = RandomForestClassifier(n_estimators=300, class_weight='balanced',
                                     random_state=seed, n_jobs=-1)
    clf.fit(Xtr, ytr)
    if hasattr(clf, 'predict_proba'):
        p = clf.predict_proba(Xte)
    else:
        d = clf.decision_function(Xte)
        if d.ndim == 1: d = np.column_stack([-d, d])
        e = np.exp(d - d.max(axis=1, keepdims=True)); p = e / e.sum(axis=1, keepdims=True)
    yb = label_binarize(yte, classes=clf.classes_)
    if yb.shape[1] == 1: yb = np.hstack([1 - yb, yb])
    return average_precision_score(yb, p, average='macro')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budgets', nargs='+', type=int, default=[50, 100, 200])
    ap.add_argument('--draws', type=int, default=10)
    ap.add_argument('--out', default='results/cross_protocol.csv')
    args = ap.parse_args()

    cache = {}
    def get(ds):
        if ds not in cache:
            X, y = load(REGISTRY[ds])
            X.columns = X.columns.astype(str)
            cache[ds] = (X, y, class_genes(REGISTRY[ds], X.columns))
        return cache[ds]

    rows = []
    for a, b in PAIRS:
        Xa, ya, cls_a = get(a); Xb, yb, _ = get(b)
        shared = [g for g in Xa.columns if g in set(Xb.columns)]
        Ma = Xa[shared].to_numpy(dtype=np.float32)
        Mb = Xb[shared].to_numpy(dtype=np.float32)
        pos = {g: i for i, g in enumerate(shared)}
        for gc in CLASSES:
            # gene lists come from the TRAINING protocol only
            pool = np.array([pos[g] for g in cls_a.get(gc, []) if g in pos])
            if len(pool) == 0: continue
            for n in args.budgets + [len(pool)]:
                if n > len(pool): continue
                for mdl in ('RF', 'Ridge'):
                    vals = []
                    for d in range(1 if n == len(pool) else args.draws):
                        r = np.random.default_rng(300 + d)
                        take = pool if n == len(pool) else r.choice(pool, n, replace=False)
                        vals.append(score(Ma[:, take], ya, Mb[:, take], yb, mdl))
                    rows.append(dict(train=a, test=b, gene_class=gc, n_genes=n,
                                     pool=len(pool), model=mdl, shared_genes=len(shared),
                                     pr_auc=np.mean(vals), sd=np.std(vals)))
                    print(f"{a:12s}->{b:12s} {gc:20s} {n:5d} {mdl:5s} "
                          f"pr_auc={np.mean(vals):.3f}", flush=True)
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f'wrote {args.out} ({len(rows)} rows)')


if __name__ == '__main__':
    main()
