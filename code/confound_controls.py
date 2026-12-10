#!/usr/bin/env python3
"""Technical-covariate controls for each gene class.

  --mode matched     random genes matched to the class by mean expression and
                     detection frequency (10 x 10 decile strata)
  --mode depth       the same after downsampling every cell to equal depth
  --mode pseudobulk  the same on pseudobulk profiles of 10 cells

    python code/confound_controls.py --mode matched --dataset sc_10x

Output: results/confound_<mode>_<dataset>.csv
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, label_binarize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scfs_data import REGISTRY, class_genes, load

warnings.filterwarnings('ignore')
CLASSES = ['union_cluster_genes', 'hvgs', 'hk_genes', 'non_hvgs']


def norm_log(M):
    M = np.asarray(M, dtype=np.float32)
    s = M.sum(axis=1, keepdims=True); s[s == 0] = 1
    return np.log1p(M / s * 1e4)


def fit_score(X, y, cols, tr, te, model, seed):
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


def strata(X, nbins=10):
    """Joint (mean-expression, detection-frequency) bin for every gene."""
    A = np.asarray(X, dtype=np.float32)
    mean = A.mean(axis=0)
    det = (A > 0).mean(axis=0)
    def binit(v):
        r = pd.Series(v).rank(method='first')
        return np.minimum((r / (len(v) + 1) * nbins).astype(int), nbins - 1)
    return binit(mean) * nbins + binit(det)


def matched_draw(target, bins, rng, exclude):
    """Random genes with the SAME joint abundance/detection profile as `target`."""
    want = pd.Series(bins[target]).value_counts()
    pool_by_bin = {b: np.setdiff1d(np.where(bins == b)[0], exclude) for b in want.index}
    out = []
    for b, n in want.items():
        avail = pool_by_bin[b]
        if len(avail) == 0:
            continue
        out.append(rng.choice(avail, min(n, len(avail)), replace=False))
    return np.concatenate(out) if out else np.array([], dtype=int)


def downsample(X, rng, target=None):
    """Multinomial downsampling of every cell to a common library size."""
    A = np.asarray(X, dtype=np.float64)
    tot = A.sum(axis=1)
    t = target or int(np.percentile(tot[tot > 0], 10))
    out = np.zeros_like(A, dtype=np.float32)
    for i in range(A.shape[0]):
        if tot[i] <= 0:
            continue
        if tot[i] <= t:
            out[i] = A[i]; continue
        p = A[i] / tot[i]
        out[i] = rng.multinomial(t, p / p.sum())
    return out, t


def pseudobulk(X, y, rng, per=10):
    """Pool cells into random same-class groups of `per`."""
    Xs, ys = [], []
    for lab in np.unique(y):
        idx = np.where(y == lab)[0]; rng.shuffle(idx)
        for k in range(0, len(idx) - per + 1, per):
            Xs.append(np.asarray(X[idx[k:k + per]], dtype=np.float32).sum(axis=0))
            ys.append(lab)
    return np.array(Xs, dtype=np.float32), np.array(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['matched', 'depth', 'pseudobulk'])
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--budgets', nargs='+', type=int, default=[50, 100, 200])
    ap.add_argument('--draws', type=int, default=10)
    ap.add_argument('--models', nargs='+', default=['RF', 'Ridge'])
    ap.add_argument('--out', default='results/confound')
    args = ap.parse_args()

    cfg = REGISTRY[args.dataset]
    Xdf, y = load(cfg)
    X = Xdf.to_numpy(dtype=np.float32)
    col = {g: i for i, g in enumerate(Xdf.columns)}
    cls = {k: np.array([col[g] for g in v if g in col])
           for k, v in class_genes(cfg, Xdf.columns).items() if k in CLASSES}

    # depth equalisation and pseudobulk only mean something on counts. Where the
    # registry matrix is stored log-normalised (PBMC-3k), use the raw counts
    # for the same cells and genes instead of treating log values as counts.
    note = ''
    if args.mode in ('depth', 'pseudobulk') and cfg.get('counts_path'):
        C = pd.read_csv(cfg['counts_path'], index_col=0).reindex(index=Xdf.index, columns=Xdf.columns)
        assert not C.isna().any().any(), 'counts_path does not cover the registry matrix'
        X = C.to_numpy(dtype=np.float32); note = 'from raw counts; '
    rng = np.random.default_rng(7)
    if args.mode == 'depth':
        X, t = downsample(X, rng); note += f'all cells downsampled to {t} counts'
    elif args.mode == 'pseudobulk':
        X, y = pseudobulk(X, y, rng); note += f'pseudobulk pools of 10, n={len(y)}'
    bins = strata(X)

    tr, te = train_test_split(np.arange(len(y)), stratify=y, test_size=0.2,
                              random_state=42)
    rows = []
    for gc in CLASSES:
        pool = cls.get(gc)
        if pool is None or len(pool) == 0:
            continue
        for b in args.budgets:
            if b > len(pool):
                continue
            for mdl in args.models:
                real, unif, matc = [], [], []
                for d in range(args.draws):
                    r = np.random.default_rng(100 + d)
                    take = r.choice(pool, b, replace=False)
                    real.append(fit_score(X, y, take, tr, te, mdl, 42))
                    unif.append(fit_score(X, y, r.choice(X.shape[1], b, replace=False),
                                          tr, te, mdl, 42))
                    # matched to the drawn genes' abundance/detection profile,
                    # drawn from the whole transcriptome minus those genes.
                    # Excluding the whole class would, for non-HVGs, leave only
                    # the HVG set and stop being a random comparison at all.
                    mt = matched_draw(take, bins, r, exclude=take)
                    if len(mt):
                        matc.append(fit_score(X, y, mt, tr, te, mdl, 42))
                rows.append(dict(dataset=args.dataset, mode=args.mode, gene_class=gc,
                                 n_genes=b, model=mdl, note=note,
                                 real=np.mean(real), random_uniform=np.mean(unif),
                                 random_matched=np.mean(matc) if matc else np.nan,
                                 vs_uniform=np.mean(real) - np.mean(unif),
                                 vs_matched=(np.mean(real) - np.mean(matc)) if matc else np.nan))
                r_ = rows[-1]
                print(f"{args.dataset:24s} {args.mode:10s} {gc:20s} {b:4d} {mdl:5s} "
                      f"real={r_['real']:.3f} unif={r_['random_uniform']:.3f} "
                      f"matched={r_['random_matched']:.3f}", flush=True)
            os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
            pd.DataFrame(rows).to_csv(f'{args.out}_{args.mode}_{args.dataset}.csv', index=False)
    print(f'wrote {args.out}_{args.mode}_{args.dataset}.csv ({len(rows)} rows)')


if __name__ == '__main__':
    main()
