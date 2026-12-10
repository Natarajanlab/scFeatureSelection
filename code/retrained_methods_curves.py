#!/usr/bin/env python3
"""CellTypist and ACTINN retrained on each feature condition (whole gene class
or a stored random subset) and scored on held-out cells.

    python code/retrained_methods_curves.py --dataset sc_10x --method celltypist

Output: results/<dataset>/<method>_retrained/
"""
import argparse
import os
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

# dataset registry, loading and gene-class construction are shared so every
# harness scores identical conditions; add datasets in datasets.yaml
from scfs_data import (REGISTRY as DATASETS, GENE_CLASSES as GROUPS, class_genes,
                       load, load_subsets)


def norm_log(M):
    M = M.astype(np.float32)
    s = M.sum(axis=1, keepdims=True); s[s == 0] = 1
    return np.log1p(M / s * 1e4)


def fit_predict(method, Xtr, ytr, Xte, genes, seed):
    Xtr, Xte = norm_log(Xtr), norm_log(Xte)
    if method == 'actinn':
        from sklearn.neural_network import MLPClassifier
        clf = MLPClassifier(hidden_layer_sizes=(100, 50, 25), solver='adam',
                            learning_rate_init=1e-4, batch_size=128,
                            max_iter=50, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            clf.fit(Xtr, ytr)
        return clf.classes_, clf.predict_proba(Xte)
    import celltypist
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = celltypist.train(Xtr, labels=ytr, genes=genes, use_SGD=True,
                                 mini_batch=(len(ytr) > 5000), check_expression=False)
        te = ad.AnnData(X=Xte, var=pd.DataFrame(index=genes))
        pred = celltypist.annotate(te, model=model, majority_voting=False)
    prob = pred.probability_matrix
    return prob.columns.to_numpy(), prob.to_numpy()


def score(classes, prob, yte):
    # celltypist emits per-class OvR sigmoids (float32 on the mini-batch
    # path); renormalize rows in float64 so multiclass ROC-AUC accepts them
    # (argmax and ranking metrics are unaffected); NaN rows become uniform
    prob = np.array(prob, dtype=np.float64)  # copy: pandas can hand back read-only views
    # NaN rows and all-zero rows (every OvR sigmoid underflows) become uniform
    bad = np.isnan(prob).any(axis=1) | (prob.sum(axis=1) <= 0)
    prob[bad] = 1.0 / prob.shape[1]
    prob = prob / prob.sum(axis=1, keepdims=True)
    pred = classes[np.argmax(prob, axis=1)]
    yb = label_binarize(yte, classes=classes)
    if yb.shape[1] == 1:  # binary edge case
        yb = np.hstack([1 - yb, yb])
    return dict(acc=accuracy_score(yte, pred),
                f1=f1_score(yte, pred, average='macro'),
                pr_auc=average_precision_score(yb, prob, average='macro'),
                roc_auc=roc_auc_score(yte, prob, multi_class='ovr', average='macro',
                                      labels=classes))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(DATASETS))
    ap.add_argument('--method', required=True, choices=['celltypist', 'actinn'])
    ap.add_argument('--pcts', nargs='+', type=int, default=[1, 5, 10])
    ap.add_argument('--runs', type=int, default=20)
    ap.add_argument('--splits', type=int, default=20)
    ap.add_argument('--root', default='results',
                    help='where result curves are written')
    ap.add_argument('--only-all-genes', action='store_true',
                    help='compute just the all-genes reference (20 splits) and '
                         'append it to the existing curves CSV')
    args = ap.parse_args()
    dsc = DATASETS[args.dataset]

    X, y = load(dsc)
    classes = class_genes(dsc, X.columns)

    if args.only_all_genes:
        out = os.path.join(args.root, args.dataset, f'{args.method}_retrained',
                           f'{args.dataset}_{args.method}_retrained_curves.csv')
        idx = np.arange(len(y))
        genes = X.columns
        M = X.to_numpy()
        rows = []
        for i in range(args.splits):
            tr, te = train_test_split(idx, test_size=0.2, random_state=42 + i)
            cl, prob = fit_predict(args.method, M[tr], y[tr], M[te], genes.tolist(), 42 + i)
            rows.append(dict(gene_class='all_genes', pct=100, run=i,
                             n_genes=len(genes), **score(cl, prob, y[te])))
            print(f'all_genes split {i + 1}/{args.splits}: f1={rows[-1]["f1"]:.3f}', flush=True)
        old = pd.read_csv(out)
        old = old[old.gene_class != 'all_genes']
        pd.concat([old, pd.DataFrame(rows)]).to_csv(out, index=False)
        print(f'appended all_genes reference to {out}', flush=True)
        return
    print(f'{args.dataset}/{args.method}: {X.shape[0]} cells x {X.shape[1]} genes; '
          + ', '.join(f'{k}={len(v)}' for k, v in classes.items()), flush=True)

    rows = []
    idx = np.arange(len(y))
    for gc in GROUPS:
        genes = classes[gc]
        M = X[genes].to_numpy()
        # 100% of class: 20 unstratified splits, seeds 42..(42+splits-1)
        for i in range(args.splits):
            tr, te = train_test_split(idx, test_size=0.2, random_state=42 + i)
            cl, prob = fit_predict(args.method, M[tr], y[tr], M[te], genes.tolist(), 42 + i)
            rows.append(dict(gene_class=gc, pct=100, run=i, n_genes=len(genes),
                             **score(cl, prob, y[te])))
        s = [r for r in rows if r['gene_class'] == gc and r['pct'] == 100]
        print(f'{gc} 100% (n={len(genes)}): f1={np.mean([r["f1"] for r in s]):.3f}'
              f'±{np.std([r["f1"] for r in s]):.3f}', flush=True)
        # random p%: harness's fixed stratified split, one model per draw
        tr, te = train_test_split(idx, stratify=y, test_size=0.2, random_state=42)
        for pct in args.pcts:
            size = int(pct * len(genes) / 100)
            subs = load_subsets(args.dataset, gc, size)
            if size == 0 or subs is None:
                print(f'  {gc} {pct}% (size {size}): no subset file — skipped', flush=True)
                continue
            for run in range(min(args.runs, len(subs))):
                g = pd.Index(subs.iloc[run].dropna().tolist())
                Ms = X[g].to_numpy()
                cl, prob = fit_predict(args.method, Ms[tr], y[tr], Ms[te], g.tolist(), 42)
                rows.append(dict(gene_class=gc, pct=pct, run=run, n_genes=len(g),
                                 **score(cl, prob, y[te])))
            s = [r for r in rows if r['gene_class'] == gc and r['pct'] == pct]
            print(f'  {gc} {pct}% (n={size}): f1={np.mean([r["f1"] for r in s]):.3f}'
                  f'±{np.std([r["f1"] for r in s]):.3f} '
                  f'pr_auc={np.mean([r["pr_auc"] for r in s]):.3f}', flush=True)

    out_dir = os.path.join(args.root, args.dataset, f'{args.method}_retrained')
    os.makedirs(out_dir, exist_ok=True)
    out = f'{out_dir}/{args.dataset}_{args.method}_retrained_curves.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'wrote {out}', flush=True)


if __name__ == '__main__':
    main()
