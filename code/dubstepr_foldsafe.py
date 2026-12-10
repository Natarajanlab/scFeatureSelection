#!/usr/bin/env python3
"""DUBStepR re-run on the training cells of each split and compared with the
list derived from all cells. Needs R with DUBStepR (set RSCRIPT if not on PATH).

    python code/dubstepr_foldsafe.py --dataset sc_10x

Output: results/dubstepr_foldsafe_<dataset>.csv
"""
import argparse, gzip, os, subprocess, sys, tempfile, time, warnings
import numpy as np, pandas as pd, scipy.io, scipy.sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, label_binarize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scfs_data import REGISTRY, class_genes, load
warnings.filterwarnings('ignore')

RSCRIPT = os.environ.get('RSCRIPT', 'Rscript')   # R with DUBStepR / mixhvg installed
RDRIVER = 'code/dubstepr/dubstepr.R'


def norm_log(M):
    M = np.asarray(M, dtype=np.float32)
    s = M.sum(axis=1, keepdims=True); s[s == 0] = 1
    return np.log1p(M / s * 1e4)


def score(X, y, cols, tr, te, model, seed=42):
    A = norm_log(X[:, cols]); Xtr, Xte = A[tr], A[te]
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


def dubstepr_on(M, genes, tmp, tag):
    """Run the R selector on a genes x cells block; -> list of gene names."""
    stem = os.path.join(tmp, tag)
    with gzip.open(f'{stem}_counts.mtx.gz', 'wb') as fh:
        scipy.io.mmwrite(fh, scipy.sparse.csc_matrix(M))
    with open(f'{stem}_genes.txt', 'w') as fh:
        fh.write('\n'.join(genes) + '\n')
    sample = M.data[:100_000] if hasattr(M, 'data') else M.ravel()[:100_000]
    norm = int(M.max() < 50 and not np.allclose(sample, np.round(sample)))
    with open(f'{stem}_meta.txt', 'w') as fh:
        fh.write(f'normalised={norm}\n')
    out = f'{stem}_sel.csv'
    r = subprocess.run([RSCRIPT, RDRIVER, tmp, tag, out],
                       capture_output=True, text=True)
    if not os.path.exists(out):
        print(r.stdout[-600:], r.stderr[-600:], flush=True)
        return None
    d = pd.read_csv(out)
    return d[d.columns[-1]].dropna().astype(str).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--splits', type=int, default=5)
    ap.add_argument('--budgets', nargs='+', type=int, default=[50, 100])
    ap.add_argument('--static-key', default='fs_list',
                    help='registry key of the list derived once from the full matrix; '
                         'fs_list_dubstepr_own is the dataset\'s own run on every dataset')
    ap.add_argument('--out', default='results/dubstepr_foldsafe')
    args = ap.parse_args()

    cfg = REGISTRY[args.dataset]
    Xdf, y = load(cfg); Xdf.columns = Xdf.columns.astype(str)
    X = Xdf.to_numpy(dtype=np.float32)
    pos = {g: i for i, g in enumerate(Xdf.columns)}
    stat = [pos[g] for g in class_genes(cfg, Xdf.columns).get(args.static_key, []) if g in pos]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(args.splits):
            seed = 42 + i
            tr, te = train_test_split(np.arange(len(y)), stratify=y,
                                      test_size=0.2, random_state=seed)
            t0 = time.time()
            sel = dubstepr_on(X[tr].T, list(Xdf.columns), tmp, f'f{i}')
            if sel is None:
                print(f'{args.dataset} split {i}: DUBStepR failed', flush=True); continue
            fold = [pos[g] for g in sel if g in pos]
            print(f'{args.dataset} split {i+1}/{args.splits}: fold-safe n={len(fold)} '
                  f'static n={len(stat)} ({time.time()-t0:.0f}s)', flush=True)
            rng = np.random.default_rng(400 + i)
            for arm, pool in (('foldsafe', fold), ('static', stat)):
                if not pool: continue
                for b in args.budgets + [len(pool)]:
                    if b > len(pool): continue
                    take = pool if b == len(pool) else rng.choice(pool, b, replace=False)
                    for mdl in ('RF', 'Ridge'):
                        rows.append(dict(dataset=args.dataset, split=i, arm=arm,
                                         n_genes=b, pool=len(pool), model=mdl,
                                         pr_auc=score(X, y, take, tr, te, mdl)))
            os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
            pd.DataFrame(rows).to_csv(f'{args.out}_{args.dataset}.csv', index=False)
    print(f'wrote {args.out}_{args.dataset}.csv ({len(rows)} rows)')


if __name__ == '__main__':
    main()
