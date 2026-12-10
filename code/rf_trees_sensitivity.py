#!/usr/bin/env python3
"""Effect of the number of Random Forest trees (100, 200, 300, 500) on PR-AUC,
on the same gene draws of the matched gene-number analysis.

    python code/rf_trees_sensitivity.py --dataset sc_10x

Output: results/rf_trees_sensitivity_<dataset>.csv
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scfs_data import REGISTRY, class_genes, load
from scfs_data import norm_log
warnings.filterwarnings('ignore')
TREES = [100, 200, 300, 500]

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', required=True)
ap.add_argument('--classes', nargs='+', default=['hvgs', 'non_hvgs', 'union_cluster_genes', 'hk_genes'])
ap.add_argument('--budgets', nargs='+', type=int, default=[50, 200, 1000])
ap.add_argument('--draws', type=int, default=5)
a = ap.parse_args()
cfg = REGISTRY[a.dataset]; Xdf, y = load(cfg); X = Xdf.to_numpy(dtype=np.float32); y = np.asarray(y)
col = {g: i for i, g in enumerate(Xdf.columns)}
cls = {k: np.array([col[g] for g in v if g in col]) for k, v in class_genes(cfg, Xdf.columns).items()}
tr, te = train_test_split(np.arange(len(y)), stratify=y, test_size=0.2, random_state=42)
rows = []
for gc in a.classes:
    pool = cls.get(gc)
    if pool is None or len(pool) == 0: continue
    for b in a.budgets:
        if b > len(pool): continue
        for d in range(a.draws):
            take = np.random.default_rng(1000 + d).choice(pool, b, replace=False)
            A = norm_log(X[:, take])
            clf = RandomForestClassifier(n_estimators=TREES[0], class_weight='balanced', random_state=42,
                                         n_jobs=-1, warm_start=True)
            for n in TREES:
                clf.set_params(n_estimators=n); clf.fit(A[tr], y[tr])
                yb = label_binarize(y[te], classes=clf.classes_)
                if yb.shape[1] == 1: yb = np.hstack([1 - yb, yb])
                rows.append(dict(dataset=a.dataset, gene_class=gc, n_genes=b, draw=d, trees=n,
                                 pr_auc=average_precision_score(yb, clf.predict_proba(A[te]), average='macro')))
        pd.DataFrame(rows).to_csv(f'results/rf_trees_sensitivity_{a.dataset}.csv', index=False)
        print(a.dataset, gc, b, 'done', flush=True)
print('ALL DONE', a.dataset, len(rows))
