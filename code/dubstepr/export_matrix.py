#!/usr/bin/env python3
"""Export a registry dataset as a sparse matrix DUBStepR's R code can read.

Writes a gzipped MatrixMarket file (genes x cells, the orientation DUBStepR
expects), the gene names, and a small sidecar describing the matrix. Run from
the repository root:

    python code/dubstepr/export_matrix.py --dataset zheng_selected \
        --out-dir /tmp/dubstepr

Counts are exported untransformed and `dubstepr.R` log-normalises them, except
for matrices that arrive already normalised (PBMC-3k). Those are detected here
and flagged in the sidecar so the R side does not normalise twice.
"""
import argparse
import gzip
import os
import sys

import numpy as np
import scipy.io
import scipy.sparse

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from scfs_data import REGISTRY, load


def looks_log_normalised(M):
    """Log-normalised matrices are small-valued and fractional; counts are not."""
    sample = M.data[:100_000]
    return M.max() < 50 and not np.allclose(sample, np.round(sample))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(REGISTRY))
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()

    X, _ = load(REGISTRY[args.dataset])
    genes = X.columns.astype(str).tolist()
    M = scipy.sparse.csc_matrix(X.to_numpy(dtype=np.float64).T)   # genes x cells
    del X
    normalised = looks_log_normalised(M)

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, args.dataset)
    with gzip.open(f'{stem}_counts.mtx.gz', 'wb') as fh:
        scipy.io.mmwrite(fh, M)
    with open(f'{stem}_genes.txt', 'w') as fh:
        fh.write('\n'.join(genes) + '\n')
    with open(f'{stem}_meta.txt', 'w') as fh:
        fh.write(f'normalised={int(normalised)}\n')
    print(f'{args.dataset}: {M.shape[0]} genes x {M.shape[1]} cells, '
          f'{M.nnz} non-zero, already_normalised={normalised}', flush=True)


if __name__ == '__main__':
    main()
