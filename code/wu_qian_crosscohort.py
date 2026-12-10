#!/usr/bin/env python3
"""Train on the Wu breast cancer atlas and test on the Qian atlas (seven shared
cell types). Gene lists are derived from Wu only.

    python code/wu_qian_crosscohort.py

Output: results/wu_qian_crosscohort.csv
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd, scanpy as sc, anndata as ad
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import RobustScaler, label_binarize
warnings.filterwarnings('ignore')

WU_MTX  = 'Data/Wu_2021_HVG1000/Data_Wu2021_Breast_annotated_with_HVG1000_leiden0_02_cluster_numbers.parquet'
WU_META = 'Data/Wu_2021_HVG1000/Wu_cells_metadata.csv'
Q_MTX   = 'Data/Qian2020_processed/Data_Qian2020_Breast_annotated_with_HVG1000_leiden_0_02_cluster_numbers.parquet'
Q_META  = 'Data/Data_Qian2020_Breast/Cells.csv'
HK      = 'Data/Housekeeping_GenesHuman.csv'
SHARED  = ['B_cell','Dendritic','Endothelial','Fibroblast','Macrophage','Malignant','T_cell']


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
        clf = RandomForestClassifier(n_estimators=200, class_weight='balanced',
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


def load(mtx, meta_f, name_col='cell_name'):
    d = pd.read_parquet(mtx)
    d = d.drop(columns=[c for c in d.columns if c.startswith('leiden')], errors='ignore')
    m = pd.read_csv(meta_f, usecols=lambda c: c in (name_col, 'cell_type')).set_index(name_col)
    m = m.reindex(d.index.astype(str))
    k = m.cell_type.isin(SHARED).values
    return d[k], m[k].cell_type.values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budgets', nargs='+', type=int, default=[50, 100, 200])
    ap.add_argument('--draws', type=int, default=5)
    ap.add_argument('--out', default='results/wu_qian_crosscohort.csv')
    args = ap.parse_args()

    Wd, wy = load(WU_MTX, WU_META)
    Qd, qy = load(Q_MTX, Q_META)
    shared = [g for g in Wd.columns.astype(str) if g in set(Qd.columns.astype(str))]
    print(f'Wu {Wd.shape[0]:,} cells / Qian {Qd.shape[0]:,} cells / '
          f'{len(shared):,} shared genes / classes {sorted(set(wy) & set(qy))}', flush=True)
    W = Wd[shared].to_numpy(dtype=np.float32); Q = Qd[shared].to_numpy(dtype=np.float32)

    # every gene list comes from Wu, the training cohort, only
    A = ad.AnnData(X=sparse.csr_matrix(W)); A.var_names = [str(i) for i in range(W.shape[1])]
    A.obs['lab'] = [str(v) for v in wy]
    if W.max() > 20: sc.pp.normalize_total(A, target_sum=1e4); sc.pp.log1p(A)
    sc.pp.highly_variable_genes(A, n_top_genes=1000)
    hv = np.where(A.var['highly_variable'].to_numpy())[0]
    sc.tl.rank_genes_groups(A, 'lab', method='wilcoxon', n_genes=20)
    mk = np.array(sorted({int(g) for grp in A.uns['rank_genes_groups']['names'].dtype.names
                          for g in A.uns['rank_genes_groups']['names'][grp]}))
    hk = pd.read_csv(HK, sep=None, engine='python')
    hk = set((hk['Gene.name'] if 'Gene.name' in hk.columns else hk.iloc[:,0]).dropna().astype(str))
    hk_idx = np.array([i for i, g in enumerate(shared) if g.upper() in hk])
    pools = {'union_cluster_genes': mk, 'hvgs': hv,
             'hk_genes': hk_idx, 'non_hvgs': np.setdiff1d(np.arange(W.shape[1]), hv)}
    print({k: len(v) for k, v in pools.items()}, flush=True)

    rows = []
    for gc, pool in pools.items():
        if len(pool) == 0: continue
        for b in args.budgets:
            if b > len(pool): continue
            for mdl in ('RF', 'Ridge'):
                v = [score(W[:, t], wy, Q[:, t], qy, mdl)
                     for t in (np.random.default_rng(600 + i).choice(pool, b, replace=False)
                               for i in range(args.draws))]
                rows.append(dict(train='Wu', test='Qian', gene_class=gc, n_genes=b,
                                 pool=len(pool), model=mdl,
                                 pr_auc=np.mean(v), sd=np.std(v), draws=args.draws))
                print(f'  {gc:20s} {b:4d} {mdl:5s} pr_auc={np.mean(v):.3f}', flush=True)
            os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f'wrote {args.out} ({len(rows)} rows)')


if __name__ == '__main__':
    main()
