#!/usr/bin/env python3
"""Pretrained CellTypist (no retraining) applied to matrices restricted to each
feature condition; genes outside the condition are set to zero.

    python code/frozen_celltypist_curves.py --dataset zheng_selected

Output: results/<dataset>/celltypist_frozen/
"""
import argparse
import os
import warnings

import anndata as ad
import celltypist
import numpy as np
import pandas as pd
import scanpy as sc
from celltypist import models
from sklearn.metrics import accuracy_score, adjusted_rand_score, f1_score

# dataset wiring and gene-class construction are shared with the retrained
# harness so both score the identical conditions
from scfs_data import REGISTRY as DATASETS, class_genes, load, load_subsets

GROUPS = ['hvgs', 'non_hvgs', 'hk_genes', 'union_cluster_genes']

# Ground-truth label -> predicates on the CellTypist label (substring match).
# mapped_acc is computed only over cells whose label matches a rule, so it is
# NaN for datasets with no applicable rule (Leiden cluster ids, cell lines) —
# there self_acc and ARI are the meaningful metrics. Extend for new label sets.
MAP_RULES = {
    # Group II lineages (clear 1:1 concepts in the CellTypist label space)
    'CD19+ B': ['B cells'],
    'CD34+': ['HSC/MPP', 'progenitor', 'Pro-B', 'pre-B'],
    'CD56+ NK': ['NK'],
    'CD4+/CD45RA+/CD25- Naive T': ['Naive helper T'],
    'CD8+/CD45RA+ Naive Cytotoxic': ['Naive cytotoxic T'],
    # Group I (approximate; Th2/Memory have no exact CellTypist counterpart)
    'CD4+/CD25 T Reg': ['Regulatory'],
    # pbmc3k coarse CellTypist labels (self_acc/ARI are the primary metrics
    # there; these rules only make mapped_acc interpretable)
    'Megakaryocytes/platelets': ['Megakaryocyte', 'platelet'],
    'Monocytes': ['Monocytes', 'monocyte', 'Classical', 'Non-classical'],
    'B cells': ['B cells'],
    'T cells': ['T cells', 'helper T', 'cytotoxic T', 'MAIT', 'Tcm', 'Tem'],
    'ILC': ['ILC', 'NK'],
    'DC': ['DC', 'endritic'],
}


def annotate(X, gene_idx, model):
    sub = ad.AnnData(X=np.array(X[gene_idx].to_numpy(), dtype=np.float32, copy=True),  # copy: scanpy normalises in place and a pandas-backed array is read-only
                     var=pd.DataFrame(index=list(gene_idx)))
    sc.pp.normalize_total(sub, target_sum=1e4)
    sc.pp.log1p(sub)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        pred = celltypist.annotate(sub, model=model, majority_voting=False)
    return pred.predicted_labels['predicted_labels'].to_numpy()


def mapped_acc(pred, truth):
    ok = total = 0
    for t, p in zip(truth, pred):
        rules = next((v for k, v in MAP_RULES.items() if k in t), None)
        if rules is None:
            continue
        total += 1
        ok += any(r in p for r in rules)
    return ok / total if total else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(DATASETS))
    ap.add_argument('--model', default='Immune_All_Low.pkl')
    ap.add_argument('--pcts', nargs='+', type=int, default=[1, 5, 10])
    ap.add_argument('--runs', type=int, default=20)
    ap.add_argument('--root', default='results',
                    help='where result curves are written')
    args = ap.parse_args()
    dsc = DATASETS[args.dataset]

    X, truth = load(dsc)
    model = models.Model.load(args.model)
    classes = class_genes(dsc, X.columns)
    print(f'{args.dataset}: {X.shape[0]} cells x {X.shape[1]} genes; '
          + ', '.join(f'{k}={len(v)}' for k, v in classes.items()), flush=True)

    full_pred = annotate(X, pd.Index(X.columns), model)
    rows = [dict(gene_class='all_genes', pct=100, run=0, n_genes=X.shape[1],
                 self_acc=1.0, self_f1=1.0,
                 ari_facs=adjusted_rand_score(truth, full_pred),
                 mapped_acc=mapped_acc(full_pred, truth))]
    print(f"all-genes reference: ARI={rows[0]['ari_facs']:.3f} "
          f"mapped_acc={rows[0]['mapped_acc']:.3f}", flush=True)

    def record(gc, pct, run, gene_idx):
        try:
            pred = annotate(X, gene_idx, model)
        except ValueError as e:
            # e.g. no subset gene overlaps the model vocabulary — a real
            # property of tiny panels; score it as complete failure
            print(f'  {gc} {pct}% run {run}: annotation failed ({e}); scored 0', flush=True)
            rows.append(dict(gene_class=gc, pct=pct, run=run, n_genes=len(gene_idx),
                             self_acc=0.0, self_f1=0.0, ari_facs=0.0,
                             mapped_acc=float('nan')))
            return
        rows.append(dict(
            gene_class=gc, pct=pct, run=run, n_genes=len(gene_idx),
            self_acc=accuracy_score(full_pred, pred),
            self_f1=f1_score(full_pred, pred, average='macro'),
            ari_facs=adjusted_rand_score(truth, pred),
            mapped_acc=mapped_acc(pred, truth)))

    for gc in GROUPS:
        record(gc, 100, 0, classes[gc])
        r = rows[-1]
        print(f'{gc} 100% (n={r["n_genes"]}): self_acc={r["self_acc"]:.3f} '
              f'ari={r["ari_facs"]:.3f}', flush=True)
        for pct in args.pcts:
            size = int(pct * len(classes[gc]) / 100)
            subs = load_subsets(args.dataset, gc, size)
            if subs is None:
                print(f'  !! missing subset file for {gc} {pct}% (size {size}) — skipped', flush=True)
                continue
            for run in range(min(args.runs, len(subs))):
                genes = pd.Index(subs.iloc[run].dropna().tolist())
                record(gc, pct, run, genes)
            got = [r for r in rows if r['gene_class'] == gc and r['pct'] == pct]
            print(f'  {gc} {pct}% (n={size}, {len(got)} runs): '
                  f'self_acc={np.mean([r["self_acc"] for r in got]):.3f}'
                  f'±{np.std([r["self_acc"] for r in got]):.3f} '
                  f'ari={np.mean([r["ari_facs"] for r in got]):.3f}', flush=True)

    out_dir = os.path.join(args.root, args.dataset, 'frozen_celltypist')
    os.makedirs(out_dir, exist_ok=True)
    out = f'{out_dir}/{args.dataset}_frozen_celltypist_{args.model.replace(".pkl", "")}_curves.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'wrote {out}', flush=True)


if __name__ == '__main__':
    main()
