#!/usr/bin/env python3
"""Fold-restricted feature selection: HVGs and cluster markers are re-derived
from the training cells of each split; non-HVGs are the complement of that
fold's HVGs. Compared with the lists derived from all cells.

    python code/foldsafe_full.py --dataset sc_10x

Output: results/foldsafe_full_<dataset>.csv
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd, scanpy as sc, anndata as ad
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, label_binarize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scfs_data import REGISTRY, class_genes, load

warnings.filterwarnings('ignore')


def norm_log(M):
    M = np.asarray(M, dtype=np.float32)
    s = M.sum(axis=1, keepdims=True); s[s == 0] = 1
    return np.log1p(M / s * 1e4)


def fit_score(X, y, cols, tr, te, model, seed):
    A = norm_log(X[:, cols])
    Xtr, Xte = A[tr], A[te]
    if model == 'Ridge':
        s = RobustScaler().fit(Xtr); Xtr, Xte = s.transform(Xtr), s.transform(Xte)
        clf = RidgeClassifier(class_weight='balanced', random_state=seed)
    else:
        clf = RandomForestClassifier(n_estimators=300, class_weight='balanced',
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
    return average_precision_score(yb, p, average='macro')


def derive_in_fold(X, y, tr, n_hvg=1000, top=20):
    """-> (hvg_idx, nonhvg_idx, marker_idx) from TRAINING cells only."""
    M = sparse.csr_matrix(np.asarray(X[tr], dtype=np.float32))
    A = ad.AnnData(X=M)
    A.var_names = [str(i) for i in range(X.shape[1])]
    A.obs['lab'] = [str(v) for v in y[tr]]
    if np.asarray(X[tr]).max() > 20:          # raw counts -> normalise in-fold
        sc.pp.normalize_total(A, target_sum=1e4); sc.pp.log1p(A)
    sc.pp.highly_variable_genes(A, n_top_genes=n_hvg)
    hv = np.where(A.var['highly_variable'].to_numpy())[0]
    sc.tl.rank_genes_groups(A, 'lab', method='wilcoxon', n_genes=top)
    mk = sorted({int(g) for grp in A.uns['rank_genes_groups']['names'].dtype.names
                 for g in A.uns['rank_genes_groups']['names'][grp]})
    nh = np.setdiff1d(np.arange(X.shape[1]), hv)
    return hv, nh, np.array(mk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--splits', type=int, default=20)
    ap.add_argument('--budgets', nargs='*', type=int, default=[50, 100, 200])
    ap.add_argument('--classes', nargs='+', default=['hvgs', 'non_hvgs', 'hk_genes', 'union_cluster_genes'])
    ap.add_argument('--whole-class', action='store_true',
                    help='also score each class in full (all 1,000 HVGs, the whole marker set); '
                         'recorded with budget = "whole" and n_genes = the size of that arm\'s set')
    ap.add_argument('--models', nargs='+', default=['RF', 'Ridge'])
    ap.add_argument('--static-from-data', action='store_true',
                    help='derive the static HVG and marker lists here, by the same procedure as the fold-safe arm but on '
                         'ALL cells, instead of reading the stored lists. The gap is then leakage alone; with a stored '
                         'list made by a different HVG procedure (Qian, Wu) it also contains the method difference')
    ap.add_argument('--out', default='results/foldsafe_full')
    args = ap.parse_args()

    cfg = REGISTRY[args.dataset]
    Xdf, y = load(cfg)
    X = Xdf.to_numpy(dtype=np.float32)
    col = {g: i for i, g in enumerate(Xdf.columns)}
    static = {k: np.array([col[g] for g in v if g in col])
              for k, v in class_genes(cfg, Xdf.columns).items()
              if k in ('hvgs', 'non_hvgs', 'hk_genes', 'union_cluster_genes')}

    if args.static_from_data:
        hv_all, nh_all, mk_all = derive_in_fold(X, y, np.arange(len(y)))
        static.update(hvgs=hv_all, non_hvgs=nh_all, union_cluster_genes=mk_all)

    rows = []
    for i in range(args.splits):
        seed = 42 + i
        tr, te = train_test_split(np.arange(len(y)), stratify=y, test_size=0.2,
                                  random_state=seed)
        hv, nh, mk = derive_in_fold(X, y, tr)
        fold = {'hvgs': hv, 'non_hvgs': nh, 'union_cluster_genes': mk,
                'hk_genes': static.get('hk_genes', np.array([]))}
        rng = np.random.default_rng(1000 + i)
        for gc in args.classes:
            for arm, pool in (('foldsafe', fold.get(gc)), ('static', static.get(gc))):
                if pool is None or len(pool) == 0:
                    continue
                # housekeeping is external: its two arms are identical by construction
                if gc == 'hk_genes' and arm == 'static':
                    continue
                for b in list(args.budgets) + (['whole'] if args.whole_class else []):
                    if b != 'whole' and b > len(pool):
                        continue
                    take = pool if b == 'whole' else rng.choice(pool, b, replace=False)
                    for mdl in args.models:
                        rows.append(dict(dataset=args.dataset, split=i, seed=seed,
                                         gene_class=gc, arm=arm, budget=b, n_genes=len(take),
                                         pool=len(pool), model=mdl,
                                         pr_auc=fit_score(X, y, take, tr, te, mdl, seed)))
        print(f'{args.dataset} split {i+1}/{args.splits} done '
              f'(hvg={len(hv)} markers={len(mk)})', flush=True)
        os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
        pd.DataFrame(rows).to_csv(f'{args.out}_{args.dataset}.csv', index=False)
    print(f'wrote {args.out}_{args.dataset}.csv ({len(rows)} rows)')


if __name__ == '__main__':
    main()
