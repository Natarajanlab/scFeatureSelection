#!/usr/bin/env python3
"""Genes chosen by a feature-selection method against the same number of genes
drawn at random from the whole transcriptome. --pool names the gene list in
datasets.yaml (fs_list = DUBStepR, fs_list_mixhvg, fs_list_triku).

    python code/curated_vs_random.py --all --pool fs_list_triku --out results/curated_triku_all_vs_random.csv

Output: <out>_<MODEL>.csv
"""
import argparse
import sys
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, label_binarize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scfs_data import REGISTRY, class_genes, load


def make_model(name, seed):
    if name == 'RF':
        return RandomForestClassifier(n_estimators=500, class_weight='balanced',
                                      random_state=seed, n_jobs=-1), False
    if name == 'Ridge':
        return RidgeClassifier(class_weight='balanced', random_state=seed), True
    raise SystemExit(f'unknown model {name}')


def norm_log(M):
    M = M.astype(np.float32)
    s = M.sum(axis=1, keepdims=True); s[s == 0] = 1
    return np.log1p(M / s * 1e4)


def pr_auc(X, y, cols, tr, te, model, seed):
    A = norm_log(X[:, cols])
    Xtr, Xte = A[tr], A[te]
    clf, scale = make_model(model, seed)
    if scale:
        sc = RobustScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    clf.fit(Xtr, y[tr])
    if hasattr(clf, 'predict_proba'):
        p = clf.predict_proba(Xte)
    else:
        d = clf.decision_function(Xte)
        e = np.exp(d - d.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
    yb = label_binarize(y[te], classes=clf.classes_)
    if yb.shape[1] == 1:
        yb = np.hstack([1 - yb, yb])
    return average_precision_score(yb, p, average='macro')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--model', default='RF', choices=['RF', 'Ridge'])
    ap.add_argument('--draws', type=int, default=20)
    ap.add_argument('--sizes', nargs='+', type=int, default=[50, 100, 200],
                    help='gene budgets to compare at; the full curated set is '
                         'also reported. Small budgets are where the two arms '
                         'can differ — larger ones saturate on easy datasets.')
    ap.add_argument('--pool', default='fs_list',
                    help="registry key of the curated set to draw from: "
                         "'fs_list' is DUBStepR's ranked pool, "
                         "'fs_list_optimal' the set it settles on, and other "
                         "selectors add their own (fs_list_mixhvg, "
                         "fs_list_triku)")
    ap.add_argument('--out', default='results/curated_vs_random.csv')
    args = ap.parse_args()

    names = ([d for d, c in REGISTRY.items() if c.get(args.pool)] if args.all
             else args.datasets or [])
    if not names:
        ap.error(f'give --datasets ... or --all (datasets need an {args.pool} entry)')

    rows = []
    for ds in names:
        cfg = REGISTRY[ds]
        if not cfg.get(args.pool):
            print(f'{ds}: no {args.pool} in the registry — skipped'); continue
        Xdf, y = load(cfg)
        X = Xdf.to_numpy(dtype=np.float32)
        col = {g: i for i, g in enumerate(Xdf.columns)}
        curated = [col[g] for g in class_genes(cfg, Xdf.columns)[args.pool]]
        n = len(curated)
        idx = np.arange(len(y))
        tr, te = train_test_split(idx, stratify=y, test_size=0.2, random_state=42)

        for size in list(args.sizes) + [n]:
            if size > n:
                continue
            rng = np.random.default_rng(42)
            if size == n:            # the whole curated set: one fixed draw
                cur = [pr_auc(X, y, curated, tr, te, args.model, 42 + i) for i in range(3)]
            else:                    # random genes from within the curated pool
                cur = [pr_auc(X, y, rng.choice(curated, size, replace=False), tr, te,
                              args.model, 42) for _ in range(args.draws)]
            rng = np.random.default_rng(1042)
            ran = [pr_auc(X, y, rng.choice(X.shape[1], size, replace=False), tr, te,
                          args.model, 42) for _ in range(args.draws)]
            rows.append(dict(dataset=ds, model=args.model, size=size,
                             pool=n, curated=np.mean(cur), curated_sd=np.std(cur),
                             random=np.mean(ran), random_sd=np.std(ran),
                             diff=np.mean(cur) - np.mean(ran)))
            r = rows[-1]
            tag = 'whole set' if size == n else 'from pool'
            print(f"{ds:22s} {size:5d} genes ({tag:9s})  curated={r['curated']:.3f}"
                  f"  random={r['random']:.3f}  diff={r['diff']:+.3f}", flush=True)

        # written after every dataset, not only at the end, so a long run that
        # is interrupted still leaves the datasets it finished
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        out = args.out.replace('.csv', f'_{args.model}.csv')
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f'wrote {out} ({len(rows)} rows so far)', flush=True)


if __name__ == '__main__':
    main()
