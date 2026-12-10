#!/usr/bin/env python3
"""Fold-restricted cluster markers on PBMC-10k: markers are re-derived from the
training cells of each of 20 paired splits and compared with the stored list.

    python code/foldsafe_uc.py

Output: results/foldsafe_uc_pbmc10k.csv
"""
import argparse
import os
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import stats
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, label_binarize

DATA = 'Data/pbmc10k_processed/pbmc10k_celltypist_labels.parquet'
HVG_FILE = 'Data/pbmc10k_after_clustering/HVG1000_genes.csv'
UC_FILE = 'Data/pbmc10k_after_clustering/pbmc10k_celltypist_top20_genes.csv'
TARGET = 'celltypist_cell_label_coarse'


def pr_auc_of(df, genes, tr, te, y):
    sub = df[genes]
    Xtr, Xte = sub.iloc[tr].to_numpy(), sub.iloc[te].to_numpy()
    sc_ = RobustScaler().fit(Xtr)
    m = RidgeClassifier(class_weight='balanced').fit(sc_.transform(Xtr), y.iloc[tr])
    d = m.decision_function(sc_.transform(Xte))
    e = np.exp(d - d.max(axis=1, keepdims=True))
    p = e / e.sum(axis=1, keepdims=True)
    yb = label_binarize(y.iloc[te], classes=m.classes_)
    return average_precision_score(yb, p, average='macro')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-splits', type=int, default=20)
    ap.add_argument('--seed0', type=int, default=42)
    ap.add_argument('--csv-out', default='results/foldsafe_uc_pbmc10k.csv',
                    help='per-split results, the file the figure is drawn from')
    args = ap.parse_args()

    df = pd.read_parquet(DATA)
    y = df[TARGET]
    genes = [c for c in df.columns if c not in (TARGET, 'cell_name')]
    X = df[genes].to_numpy(dtype=np.float32)

    hvg = sorted(set(pd.read_csv(HVG_FILE).iloc[:, 0]) & set(genes))
    uc_static = sorted(set(pd.read_csv(UC_FILE).to_numpy().ravel()) & set(genes))
    res = {'HVG': [], 'UC_static': [], 'UC_foldsafe': []}
    sizes = []
    for i in range(args.n_splits):
        seed = args.seed0 + i
        tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=seed)

        adata = ad.AnnData(X=X[tr].copy(),
                           obs=pd.DataFrame({TARGET: y.iloc[tr].to_numpy()}),
                           var=pd.DataFrame(index=genes))
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            sc.tl.rank_genes_groups(adata, groupby=TARGET, method='wilcoxon')
        names = adata.uns['rank_genes_groups']['names']
        uc_fold = sorted({g for grp in names.dtype.names for g in names[grp][:20]})
        sizes.append(len(uc_fold))

        res['HVG'].append(pr_auc_of(df, hvg, tr, te, y))
        res['UC_static'].append(pr_auc_of(df, uc_static, tr, te, y))
        res['UC_foldsafe'].append(pr_auc_of(df, uc_fold, tr, te, y))
        print(f'split {i + 1:2d}/{args.n_splits} (seed {seed}) '
              f'UC_fold n={len(uc_fold)}  PR-AUC: '
              + ', '.join(f'{k} {v[-1]:.3f}' for k, v in res.items()), flush=True)

    if args.csv_out:
        out = pd.DataFrame({
            'split': np.arange(1, args.n_splits + 1),
            'seed': args.seed0 + np.arange(args.n_splits),
            'n_uc_foldsafe': sizes,
            'hvg_1000': res['HVG'],
            'uc_static': res['UC_static'],
            'uc_foldsafe': res['UC_foldsafe'],
        })
        out['foldsafe_minus_hvg'] = out.uc_foldsafe - out.hvg_1000
        out['static_minus_foldsafe'] = out.uc_static - out.uc_foldsafe
        os.makedirs(os.path.dirname(args.csv_out) or '.', exist_ok=True)
        out.to_csv(args.csv_out, index=False, float_format='%.5g')
        print(f'wrote {args.csv_out}')

    print(f'\n=== Ridge over {args.n_splits} paired splits '
          f'(fold-safe UC size {np.mean(sizes):.0f} ± {np.std(sizes):.1f}) ===')
    arr = {k: np.array(v) for k, v in res.items()}
    for k, v in arr.items():
        print(f'{k:12s} PR-AUC {v.mean():.4f} ± {v.std():.4f}')
    for k in ['UC_static', 'UC_foldsafe']:
        d = arr[k] - arr['HVG']
        w = stats.wilcoxon(arr[k], arr['HVG'])
        print(f'{k} - HVG: mean {d.mean():+.4f}, wins {int((d > 0).sum())}/{len(d)}, '
              f'Wilcoxon p = {w.pvalue:.2e}')
    d = arr['UC_foldsafe'] - arr['UC_static']
    print(f'UC_foldsafe - UC_static: mean {d.mean():+.4f} '
          f'(≈0 means the circularity caveat did not inflate the UC result)')


if __name__ == '__main__':
    main()
