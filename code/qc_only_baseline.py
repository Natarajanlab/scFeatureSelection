#!/usr/bin/env python3
"""Cell-type prediction from four QC covariates only (library size, genes
detected, mitochondrial and ribosomal fraction), with no expression features.

    python code/qc_only_baseline.py

Output: results/qc_only_baseline.csv
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, label_binarize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scfs_data import REGISTRY, load

_HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = ['sc_10x', 'sc_10x_5cl', 'sc_dropseq', 'sc_celseq2',
            'sc_celseq2_5cl_p3', 'zheng_selected', 'zheng_cd4',
            'pbmc3k_celltypist_labels', 'pbmc10k_celltypist_labels']


def symbols_for(genes):
    """Gene symbols for a matrix keyed by either symbols or Ensembl IDs."""
    genes = pd.Index(genes.astype(str))
    if not str(genes[0]).startswith('ENS'):
        return genes.str.upper()
    meta = pd.read_parquet(os.path.join(_HERE, 'gene_metadata.parquet'))
    ens2sym = dict(zip(meta.ensembl_id, meta.gene_symbol))
    return pd.Index([str(ens2sym.get(g, '')).upper() for g in genes])


def qc_features(X):
    """-> (n_cells, 4) technical covariates, and which ones are meaningful.

    Computed from the matrix itself so every dataset is treated identically.
    A matrix that was already library-size normalised has had that information
    removed, which is reported rather than hidden.
    """
    A = X.to_numpy(dtype=np.float32)
    sym = symbols_for(X.columns)
    mt = np.array([s.startswith('MT-') for s in sym])
    rb = np.array([s.startswith(('RPS', 'RPL')) for s in sym])

    total = A.sum(axis=1)
    ngene = (A > 0).sum(axis=1).astype(np.float32)
    safe = np.where(total == 0, 1, total)
    pct_mt = A[:, mt].sum(axis=1) / safe * 100 if mt.any() else np.zeros(len(A))
    pct_rb = A[:, rb].sum(axis=1) / safe * 100 if rb.any() else np.zeros(len(A))

    F = np.column_stack([np.log1p(total), ngene, pct_mt, pct_rb]).astype(np.float32)
    notes = []
    if not mt.any():
        notes.append('no MT genes in matrix')
    if not rb.any():
        notes.append('no ribosomal genes in matrix')
    # a near-constant library size means the matrix was pre-normalised
    if np.std(total) / max(np.mean(total), 1e-9) < 0.05:
        notes.append('library size already normalised away')
    return F, '; '.join(notes)


def pr_auc(F, y, tr, te, model, seed):
    Xtr, Xte = F[tr], F[te]
    if model == 'RF':
        clf = RandomForestClassifier(n_estimators=500, class_weight='balanced',
                                     random_state=seed, n_jobs=-1)
    else:
        sc = RobustScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        clf = RidgeClassifier(class_weight='balanced', random_state=seed)
    clf.fit(Xtr, y[tr])
    if hasattr(clf, 'predict_proba'):
        p = clf.predict_proba(Xte)
    else:
        d = clf.decision_function(Xte)
        if d.ndim == 1:
            d = np.column_stack([-d, d])
        e = np.exp(d - d.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
    yb = label_binarize(y[te], classes=clf.classes_)
    if yb.shape[1] == 1:
        yb = np.hstack([1 - yb, yb])
    return average_precision_score(yb, p, average='macro')


def main():
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=DATASETS)
    ap.add_argument('--splits', type=int, default=20)
    ap.add_argument('--out', default='results/qc_only_baseline.csv')
    args = ap.parse_args()

    rows = []
    for ds in args.datasets:
        X, y = load(REGISTRY[ds])
        if REGISTRY[ds].get('counts_path'):      # library size needs raw counts
            X = pd.read_csv(REGISTRY[ds]['counts_path'], index_col=0).reindex(
                index=X.index, columns=X.columns)
        F, note = qc_features(X)
        chance = 1.0 / len(set(y))
        idx = np.arange(len(y))
        for model in ('RF', 'Ridge'):
            vals = []
            for s in range(args.splits):
                tr, te = train_test_split(idx, stratify=y, test_size=0.2,
                                          random_state=42 + s)
                vals.append(pr_auc(F, y, tr, te, model, 42 + s))
            rows.append(dict(dataset=ds, model=model, n_classes=len(set(y)),
                             chance=chance, qc_only=np.mean(vals),
                             qc_only_sd=np.std(vals),
                             over_chance=np.mean(vals) / chance, note=note))
            r = rows[-1]
            print(f"{ds:26s} {model:5s} qc_only={r['qc_only']:.3f} "
                  f"chance={chance:.3f} ratio={r['over_chance']:.2f}x"
                  f"{'  [' + note + ']' if note else ''}", flush=True)
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f'\nwrote {args.out} ({len(rows)} rows)')


if __name__ == '__main__':
    main()
