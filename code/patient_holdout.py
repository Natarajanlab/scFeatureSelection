#!/usr/bin/env python3
"""Patient-held-out evaluation on the breast cancer atlases. Wu: 5-fold
GroupKFold by patient; Qian: leave-one-sample-out. HVGs and cluster markers
are re-derived from the training patients of each fold.

    python code/patient_holdout.py --cohort qian

Output: results/patient_holdout_<cohort>.csv
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd, scanpy as sc, anndata as ad
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler, label_binarize
warnings.filterwarnings('ignore')

COHORTS = {
    'wu':   dict(mtx='Data/Wu_2021_HVG1000/Data_Wu2021_Breast_annotated_with_HVG1000_leiden0_02_cluster_numbers.parquet',
                 meta='Data/Wu_2021_HVG1000/Wu_cells_metadata.csv', group='patient', folds=5),
    'qian': dict(mtx='Data/Qian2020_processed/Data_Qian2020_Breast_annotated_with_HVG1000_leiden_0_02_cluster_numbers.parquet',
                 meta='Data/Data_Qian2020_Breast/Cells.csv', group='sample', folds=7),
}
HK   = 'Data/Housekeeping_GenesHuman.csv'
SHARED = ['B_cell','Dendritic','Endothelial','Fibroblast','Macrophage','Malignant','T_cell']


def norm_log(M):
    M = np.asarray(M, dtype=np.float32)
    s = M.sum(axis=1, keepdims=True); s[s == 0] = 1
    return np.log1p(M / s * 1e4)


def fit_score(X, y, cols, tr, te, model, seed=42):
    A = norm_log(X[:, cols]); Xtr, Xte = A[tr], A[te]
    if model == 'Ridge':
        s = RobustScaler().fit(Xtr); Xtr, Xte = s.transform(Xtr), s.transform(Xte)
        clf = RidgeClassifier(class_weight='balanced', random_state=seed)
    else:
        clf = RandomForestClassifier(n_estimators=200, class_weight='balanced',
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
    present = yb.sum(axis=0) > 0          # classes with at least one held-out cell
    ap = average_precision_score(yb[:, present], p[:, present], average=None)
    return float(np.mean(ap))


def derive(X, y, tr, genes, n_hvg=1000, top=20):
    """HVGs and markers from the TRAINING patients only."""
    A = ad.AnnData(X=sparse.csr_matrix(np.asarray(X[tr], dtype=np.float32)))
    A.var_names = [str(i) for i in range(X.shape[1])]
    A.obs['lab'] = [str(v) for v in y[tr]]
    if np.asarray(X[tr]).max() > 20:
        sc.pp.normalize_total(A, target_sum=1e4); sc.pp.log1p(A)
    sc.pp.highly_variable_genes(A, n_top_genes=n_hvg)
    hv = np.where(A.var['highly_variable'].to_numpy())[0]
    sc.tl.rank_genes_groups(A, 'lab', method='wilcoxon', n_genes=top)
    mk = sorted({int(g) for grp in A.uns['rank_genes_groups']['names'].dtype.names
                 for g in A.uns['rank_genes_groups']['names'][grp]})
    return hv, np.setdiff1d(np.arange(X.shape[1]), hv), np.array(mk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort', required=True, choices=list(COHORTS))
    ap.add_argument('--folds', type=int, default=None,
                    help='donor-grouped folds; default 5 for Wu (26 patients) and '
                         '7 for Qian, i.e. leave-one-sample-out')
    ap.add_argument('--budgets', nargs='+', type=int,
                    default=[10, 20, 50, 100, 200, 250, 500, 1000])
    ap.add_argument('--models', nargs='+', default=['RF', 'Ridge'])
    ap.add_argument('--seed-base', type=int, default=500)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    C = COHORTS[args.cohort]
    args.folds = args.folds or C['folds']
    args.out = args.out or f'results/patient_holdout_{args.cohort}.csv'
    df = pd.read_parquet(C['mtx'])
    df = df.drop(columns=[c for c in df.columns if c.startswith('leiden') or c == 'cell_name'],
                 errors='ignore')
    meta = pd.read_csv(C['meta'], usecols=['cell_name', C['group'], 'cell_type']).set_index('cell_name')
    meta = meta.rename(columns={C['group']: 'patient'})
    meta = meta.reindex(df.index.astype(str))
    keep = meta.cell_type.isin(SHARED).values
    df, meta = df[keep], meta[keep]
    X = df.to_numpy(dtype=np.float32); genes = df.columns.astype(str)
    y = meta.cell_type.values; grp = meta.patient.values
    print(f'{X.shape[0]:,} cells x {X.shape[1]:,} genes, {len(set(grp))} patients, '
          f'{len(set(y))} classes', flush=True)

    hk = pd.read_csv(HK, sep=None, engine='python')
    hk = set((hk['Gene.name'] if 'Gene.name' in hk.columns else hk.iloc[:,0]).dropna().astype(str))
    hk_idx = np.array([i for i,g in enumerate(genes) if g.upper() in hk])

    rows = []
    gkf = GroupKFold(n_splits=args.folds)
    for k, (tr, te) in enumerate(gkf.split(X, y, groups=grp)):
        held = sorted(set(grp[te]))
        hv, nh, mk = derive(X, y, tr, genes)
        pools = {'hvgs': hv, 'non_hvgs': nh, 'union_cluster_genes': mk, 'hk_genes': hk_idx}
        rng = np.random.default_rng(args.seed_base + k)
        for gc, pool in pools.items():
            if len(pool) == 0: continue
            for b in args.budgets:
                if b > len(pool): continue
                take = rng.choice(pool, b, replace=False)
                for mdl in args.models:
                    rows.append(dict(cohort=args.cohort, fold=k, n_test_patients=len(held),
                                     n_test_classes=len(set(y[te])),
                                     n_train=len(tr), n_test=len(te),
                                     gene_class=gc, n_genes=b, pool=len(pool),
                                     model=mdl,
                                     pr_auc=fit_score(X, y, take, tr, te, mdl)))
        print(f'fold {k+1}/{args.folds}: held out {len(held)} patients, '
              f'{len(te):,} cells (hvg={len(hv)} markers={len(mk)})', flush=True)
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f'wrote {args.out} ({len(rows)} rows)')


if __name__ == '__main__':
    main()
