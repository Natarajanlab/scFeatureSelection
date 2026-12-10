#!/usr/bin/env python3
"""Split each gene class into thirds by variability (high, medium, low) and
score random draws of each third at matched gene numbers.

    python code/strata_high_med_low.py --all

Output: results/strata_high_med_low.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, label_binarize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scfs_data import REGISTRY, class_genes, load

# the seven datasets whose labels cannot make union-cluster markers circular
NON_CIRCULAR = ['sc_10x', 'sc_10x_5cl', 'sc_dropseq', 'sc_celseq2',
                'sc_celseq2_5cl_p3', 'zheng_selected', 'zheng_cd4']
CLASSES = ['hvgs', 'non_hvgs']
BUDGETS = [10, 20, 50, 100, 200, 500]
STRATA = ['high', 'medium', 'low', 'all']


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


def looks_log_normalised(M):
    """Log-normalised matrices are small-valued and fractional; counts are not."""
    sample = M[:200].ravel()
    sample = sample[sample > 0][:100_000]
    return M.max() < 50 and not np.allclose(sample, np.round(sample))


def variability(X, genes):
    """-> Series of normalised dispersion per gene (scanpy's default flavour).

    This is the same statistic the preprocessing notebooks used to pick the top
    1,000; it is recomputed here only to order genes inside a class.
    """
    import anndata as ad
    import scanpy as sc
    a = ad.AnnData(np.array(X, dtype=np.float32, copy=True))
    a.var_names = list(genes)
    if not looks_log_normalised(X):
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=min(2000, a.shape[1] - 1))
    return a.var['dispersions_norm']


def thirds(ranked):
    """Split an ordered gene list into high / medium / low thirds."""
    n = len(ranked) // 3
    return {'high': ranked[:n], 'medium': ranked[n:2 * n], 'low': ranked[2 * n:],
            'all': ranked}


def score(X, y, pool_cols, n, model, runs=20):
    """Mean macro PR-AUC over `runs` gene draws on one fixed split.

    Protocol is `curated_vs_random.py`'s, so the two standalone experiments are
    directly comparable: stratified 80/20 split at seed 42, one draw per run,
    RobustScaler for non-tree models, macro PR-AUC.

    It is NOT identical to the harness that produced the matched-budget table
    in RESULTS.md section 4b -- that one scores a little lower (0.643 against
    0.68-0.70 here for 50 non-HVGs on Tian CEL-seq2 5-line). Read the strata
    against the `all` row from this same script, not against section 4b.
    """
    out = []
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, stratify=y, test_size=0.2, random_state=42)
    for i in range(runs):
        rng = np.random.default_rng(1000 + i)
        take = rng.choice(pool_cols, size=n, replace=False)
        A = norm_log(X[:, take])
        Xtr, Xte = A[tr], A[te]
        clf, scale = make_model(model, 42 + i)   # draw-specific seed
        if scale:
            sc_ = RobustScaler().fit(Xtr)
            Xtr, Xte = sc_.transform(Xtr), sc_.transform(Xte)
        clf.fit(Xtr, y[tr])
        if hasattr(clf, 'predict_proba'):
            p = clf.predict_proba(Xte)
        else:
            dfun = clf.decision_function(Xte)
            e = np.exp(dfun - dfun.max(axis=1, keepdims=True))
            p = e / e.sum(axis=1, keepdims=True)
        yb = label_binarize(y[te], classes=clf.classes_)
        if yb.shape[1] == 1:
            yb = np.hstack([1 - yb, yb])
        out.append(average_precision_score(yb, p, average='macro'))
    return float(np.mean(out)), float(np.std(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--model', default='RF', choices=['RF', 'Ridge'])
    ap.add_argument('--runs', type=int, default=20)
    ap.add_argument('--budgets', nargs='+', type=int, default=BUDGETS)
    ap.add_argument('--out', default='results/strata_high_med_low.csv')
    args = ap.parse_args()

    names = NON_CIRCULAR if args.all else (args.datasets or [])
    if not names:
        ap.error('give --datasets ... or --all')

    rows = []
    for ds in names:
        cfg = REGISTRY[ds]
        Xdf, y = load(cfg)
        X = Xdf.to_numpy(dtype=np.float32)
        col = {g: i for i, g in enumerate(Xdf.columns)}
        disp = variability(X, Xdf.columns.astype(str))
        classes = class_genes(cfg, Xdf.columns)

        for gc in CLASSES:
            members = [g for g in classes[gc] if g in disp.index]
            ranked = list(disp.loc[members].sort_values(ascending=False).index)
            parts = thirds(ranked)
            for stratum in STRATA:
                pool = parts[stratum]
                for n in args.budgets:
                    if n > len(pool):
                        continue
                    pool_cols = np.array([col[g] for g in pool])
                    mean, sd = score(X, y, pool_cols, n, args.model, args.runs)
                    rows.append(dict(dataset=ds, model=args.model, gene_class=gc,
                                     stratum=stratum, stratum_size=len(pool),
                                     n_genes=n, mean=mean, sd=sd,
                                     n_runs=args.runs))
                    r = rows[-1]
                    print(f"{ds:20s} {gc:9s} {stratum:7s} n={n:5d}  "
                          f"PR-AUC {mean:.3f} +- {sd:.3f}", flush=True)
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        out = args.out.replace('.csv', f'_{args.model}.csv')
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f'wrote {out} ({len(rows)} rows so far)', flush=True)


if __name__ == '__main__':
    main()
