#!/usr/bin/env python3
"""DUBStepR, mixHVG or triku re-run on the training cells of each split and
compared with the list derived from all cells. Needs R (RSCRIPT) for
DUBStepR and mixHVG, and a Python with triku (TRIKU_PYTHON).

    python code/selector_foldsafe.py --selector triku --dataset sc_10x

Output: results/selector_foldsafe_<selector>_<dataset>.csv
"""
import argparse, gzip, os, subprocess, sys, tempfile, time, warnings
import numpy as np, pandas as pd, scipy.io, scipy.sparse
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scfs_data import REGISTRY, class_genes, load
from dubstepr_foldsafe import score
warnings.filterwarnings('ignore')

RSCRIPT = os.environ.get('RSCRIPT', 'Rscript')   # R with DUBStepR / mixhvg installed
TRIKU_PY = os.environ.get('TRIKU_PYTHON', sys.executable)   # Python with triku installed
STATIC = {'dubstepr': 'fs_list_dubstepr_own', 'mixhvg': 'fs_list_mixhvg', 'triku': 'fs_list_triku'}


def run_r(driver, M, genes, tmp, tag, extra=()):
    stem = os.path.join(tmp, tag)
    with gzip.open(f'{stem}_counts.mtx.gz', 'wb') as fh:
        scipy.io.mmwrite(fh, scipy.sparse.csc_matrix(M))
    open(f'{stem}_genes.txt', 'w').write('\n'.join(genes) + '\n')
    sample = M.ravel()[:100_000]
    norm = int(M.max() < 50 and not np.allclose(sample, np.round(sample)))
    open(f'{stem}_meta.txt', 'w').write(f'normalised={norm}\n')
    out = f'{stem}_sel.csv'
    r = subprocess.run([RSCRIPT, driver, tmp, tag, out, *extra], capture_output=True, text=True)
    os.remove(f'{stem}_counts.mtx.gz')
    return out if os.path.exists(out) else print(r.stdout[-500:], r.stderr[-500:], flush=True)


def derive(selector, dataset, X, genes, tr, tmp, tag):
    if selector == 'dubstepr':
        out = run_r('code/dubstepr/dubstepr.R', X[tr].T, genes, tmp, tag)
    elif selector == 'mixhvg':
        out = run_r('code/selectors/mixhvg.R', X[tr].T, genes, tmp, tag)
    else:
        cf, out = os.path.join(tmp, f'{tag}_cells.txt'), os.path.join(tmp, f'{tag}_sel.csv')
        np.savetxt(cf, tr, fmt='%d')
        r = subprocess.run([TRIKU_PY, 'code/selectors/run_triku.py', '--dataset', dataset,
                            '--out', out, '--cells-file', cf], capture_output=True, text=True)
        if not os.path.exists(out):
            print(r.stdout[-500:], r.stderr[-500:], flush=True); out = None
    if out is None:
        return None
    d = pd.read_csv(out)
    return d[d.columns[-1]].dropna().astype(str).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selector', required=True, choices=list(STATIC))
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--splits', type=int, default=5)
    ap.add_argument('--budgets', nargs='+', type=int, default=[25, 50, 100, 200, 500, 1000])
    ap.add_argument('--draws', type=int, default=3, help='random draws from the list per budget and split')
    ap.add_argument('--out', default='results/selector_foldsafe')
    ap.add_argument('--lists', default='results/foldsafe_lists')
    a = ap.parse_args()

    cfg = REGISTRY[a.dataset]
    Xdf, y = load(cfg); Xdf.columns = Xdf.columns.astype(str)
    X = Xdf.to_numpy(dtype=np.float32); genes = list(Xdf.columns)
    pos = {g: i for i, g in enumerate(genes)}
    stat = [pos[g] for g in class_genes(cfg, Xdf.columns).get(STATIC[a.selector], []) if g in pos]
    assert stat, f'no static list ({STATIC[a.selector]}) registered for {a.dataset}'
    os.makedirs(f'{a.lists}/{a.selector}', exist_ok=True)
    rows = []; out = f'{a.out}_{a.selector}_{a.dataset}.csv'
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(a.splits):
            tr, te = train_test_split(np.arange(len(y)), stratify=y, test_size=0.2, random_state=42 + i)
            lf = f'{a.lists}/{a.selector}/{a.dataset}_split{i}.csv'; t0 = time.time()
            if os.path.exists(lf):
                sel = pd.read_csv(lf).gene.astype(str).tolist()
            else:
                sel = derive(a.selector, a.dataset, X, genes, tr, tmp, f'f{i}')
                if sel is None:
                    print(f'{a.dataset} split {i}: {a.selector} failed', flush=True); continue
                pd.DataFrame({'gene': sel}).to_csv(lf, index=False)
            fold = [pos[g] for g in sel if g in pos]
            print(f'{a.dataset} {a.selector} split {i+1}/{a.splits}: fold-safe n={len(fold)} static n={len(stat)} '
                  f'overlap={len(set(fold) & set(stat))} ({time.time()-t0:.0f}s)', flush=True)
            rng = np.random.default_rng(400 + i)
            for arm, pool in (('foldsafe', fold), ('static', stat)):
                for b in list(a.budgets) + ['whole']:
                    if b != 'whole' and b > len(pool):
                        continue
                    for d in range(1 if b == 'whole' else a.draws):
                        take = pool if b == 'whole' else rng.choice(pool, b, replace=False)
                        for mdl in ('RF', 'Ridge'):
                            rows.append(dict(dataset=a.dataset, selector=a.selector, split=i, arm=arm, budget=b,
                                             n_genes=len(take), pool=len(pool), draw=d, model=mdl,
                                             pr_auc=score(X, y, take, tr, te, mdl)))
            pd.DataFrame(rows).to_csv(out, index=False)
    print(f'wrote {out} ({len(rows)} rows)', flush=True)


if __name__ == '__main__':
    main()
