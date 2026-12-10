#!/usr/bin/env python3
"""kNN (k = 15) on the percentage sweep (0.1% to 10% of each gene class) and on
the whole class, in the file format of the other classifiers.

    python code/knn_sweep.py --dataset sc_10x

Output: results/<dataset>/kNN/<gene_class>/
"""
import argparse, os, sys, zlib
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import label_binarize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scfs_data import REGISTRY, class_genes, load
from scfs_data import norm_log

CLASSES = ('non_hvgs', 'hvgs', 'hk_genes', 'union_cluster_genes')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--draws', type=int, default=20)
    ap.add_argument('--k', type=int, default=15)
    ap.add_argument('--root', default='results')
    a = ap.parse_args()
    ds = a.dataset; cfg = REGISTRY[ds]
    Xdf, y = load(cfg); Xdf.columns = Xdf.columns.astype(str)
    X = Xdf.to_numpy(dtype=np.float32); col = {g: i for i, g in enumerate(Xdf.columns)}
    cls = class_genes(cfg, Xdf.columns)
    tr, te = train_test_split(np.arange(len(y)), stratify=y, test_size=0.2, random_state=42)
    done = pd.read_csv(f'{a.root}/knn_pct_{ds}.csv')

    def fit(take):
        A = norm_log(X[:, take])
        clf = KNeighborsClassifier(n_neighbors=min(a.k, len(tr) - 1), n_jobs=-1).fit(A[tr], y[tr])
        p = clf.predict_proba(A[te]); yb = label_binarize(y[te], classes=clf.classes_)
        if yb.shape[1] == 1: yb = np.hstack([1 - yb, yb])
        pred = clf.classes_[p.argmax(1)]
        return (average_precision_score(yb, p, average='macro'), f1_score(y[te], pred, average='macro'),
                accuracy_score(y[te], pred))

    for gc in CLASSES:
        pool = np.array([col[g] for g in cls[gc] if g in col])
        ref = f'{a.root}/{ds}/RF/{gc}/{ds}_RF_(D)_random_features_{gc}_extended_results.csv'
        sizes = sorted({int(s) for s in pd.read_csv(ref)['Random Gene Set Size'] if 0 < s <= len(pool)})
        reuse = {int(p * len(cls[gc]) / 100): p for p in (1, 5, 10)}
        rows = []
        for n in sizes:
            prev = done[(done.gene_class == gc) & (done.pct == reuse.get(n, -1)) & (done.n_genes == n)]
            if len(prev) >= a.draws:
                v = prev[['pr_auc', 'f1']].to_numpy(); acc = np.full(len(v), np.nan)
            else:
                rng = np.random.default_rng(zlib.crc32(f'{ds}|{gc}|{n}'.encode()))
                r = np.array([fit(rng.choice(pool, n, replace=False)) for _ in range(a.draws)])
                v, acc = r[:, :2], r[:, 2]
            rows.append({'Random Gene Set Size': n, 'PR AUC Mean': v[:, 0].mean(), 'PR AUC Median': np.median(v[:, 0]),
                         'PR AUC STD': v[:, 0].std(), 'Macro F1 Score Mean': v[:, 1].mean(),
                         'Macro F1 Score STD': v[:, 1].std(), 'Accuracy Mean': np.nanmean(acc) if len(prev) < a.draws else np.nan,
                         'reused_from_knn_pct': len(prev) >= a.draws})
            print(f'{ds:26s} {gc:20s} n={n:5d} pr_auc={v[:, 0].mean():.3f}', flush=True)
        out = f'{a.root}/{ds}/kNN/{gc}'; os.makedirs(out, exist_ok=True)
        pd.DataFrame(rows).to_csv(f'{out}/{ds}_kNN_(D)_random_features_{gc}_extended_results.csv', index=False)
        b = done[(done.gene_class == gc) & (done.pct == 100)]
        pd.DataFrame({'Batch Number': range(len(b)), 'PR AUC': b.pr_auc.to_numpy(), 'Macro F1 Score': b.f1.to_numpy()}).to_csv(
            f'{out}/{ds}_kNN_20runs_random_features_100pct_{gc}_extended_results.csv', index=False)
    print(f'wrote {a.root}/{ds}/kNN/', flush=True)


if __name__ == '__main__':
    main()
