#!/usr/bin/env python3
"""Cross-cohort annotation between the Wu and Qian breast cancer atlases, in
both directions, for retrained CellTypist, retrained ACTINN and frozen
Geneformer with a logistic probe.

    python code/cross_cohort_annotation.py --method celltypist

Output: results/cross_cohort/<method>_wu_qian_cross.csv
"""
import argparse, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scfs_data import REGISTRY, class_genes, load

COHORTS = {'wu': 'wu_breast_20k', 'qian': 'qian_breast'}
CLASSES = ['hvgs', 'non_hvgs', 'hk_genes', 'union_cluster_genes']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['celltypist', 'actinn', 'geneformer'])
    ap.add_argument('--seeds', type=int, default=3, help='fits per whole-class condition (CPU methods)')
    ap.add_argument('--draws', type=int, default=3, help='random 10% non-HVG draws')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--out-dir', default='results/cross_cohort')
    a = ap.parse_args()

    data = {}
    for k, key in COHORTS.items():
        X, y = load(REGISTRY[key]); data[k] = (X, np.asarray(y))
        print(f'{k}: {X.shape[0]:,} cells x {X.shape[1]:,} genes', flush=True)
    shared = [g for g in data['wu'][0].columns if g in set(data['qian'][0].columns)]
    M = {k: data[k][0][shared].to_numpy(dtype=np.float32) for k in data}
    Y = {k: data[k][1] for k in data}
    col = {g: i for i, g in enumerate(shared)}
    print(f'shared genes: {len(shared):,}', flush=True)

    if a.method == 'geneformer':
        import torch
        from transformers import AutoModel
        from sklearn.linear_model import LogisticRegression
        import geneformer_probe as gp
        from retrained_methods_curves import score
        model = AutoModel.from_pretrained(gp.MODEL_NAME).to('cuda').eval()
        max_len = model.config.max_position_embeddings
        tok, med, name2id = gp.gf_resources()
        cls_id, eos_id, pad_id = tok.get('<cls>'), tok.get('<eos>'), tok.get('<pad>', 0)
        g2e = gp.to_ensembl(shared, name2id)
        vocab = {g for g in shared if g in g2e and g2e[g] in tok and g2e[g] in med}
        print(f'{len(vocab):,} shared genes in the Geneformer vocabulary', flush=True)
        cache = {}

        def embed(k, genes):
            use = [g for g in genes if g in vocab]
            key = (k, hash(tuple(use)))
            if key not in cache:
                sub = M[k][:, [col[g] for g in use]]; ens = [g2e[g] for g in use]
                toks = [gp.tokenize(sub[i], ens, tok, med, max_len, cls_id, eos_id) for i in range(sub.shape[0])]
                cache.clear() if len(cache) > 6 else None
                cache[key] = (gp.embed(model, 'cuda', toks, pad_id, a.batch_size), len(use))
            return cache[key]

        def evaluate(tr, te, genes, seed):
            Etr, nv = embed(tr, genes); Ete, _ = embed(te, genes)
            clf = LogisticRegression(max_iter=2000, class_weight='balanced', n_jobs=4).fit(Etr, Y[tr])
            return dict(n_vocab=nv, **score(clf.classes_, clf.predict_proba(Ete), Y[te]))
        seeds = 1
    else:
        from retrained_methods_curves import fit_predict, score

        def evaluate(tr, te, genes, seed):
            c = [col[g] for g in genes]
            cl, prob = fit_predict(a.method, M[tr][:, c], Y[tr], M[te][:, c], list(genes), seed)
            return score(cl, prob, Y[te])
        seeds = a.seeds

    os.makedirs(a.out_dir, exist_ok=True)
    out = f'{a.out_dir}/{a.method}_wu_qian_cross.csv'
    rows = []

    def record(tr, te, gc, pct, run, genes, seed):
        r = dict(train=tr, test=te, method=a.method, gene_class=gc, pct=pct, run=run,
                 n_genes=len(genes), **evaluate(tr, te, genes, seed))
        rows.append(r); pd.DataFrame(rows).to_csv(out, index=False)
        print(f'{tr}->{te} {gc} {pct}% run {run} (n={len(genes)}): f1={r["f1"]:.3f} pr_auc={r["pr_auc"]:.3f}', flush=True)

    for tr, te in (('wu', 'qian'), ('qian', 'wu')):
        classes = class_genes(REGISTRY[COHORTS[tr]], pd.Index(shared))   # lists from the training cohort
        for s in range(seeds):
            record(tr, te, 'all_genes', 100, s, shared, 42 + s)
        for gc in CLASSES:
            genes = classes[gc].tolist()
            for s in range(seeds):
                record(tr, te, gc, 100, s, genes, 42 + s)
        non = np.array(sorted(classes['non_hvgs']))
        rng = np.random.default_rng(2026)
        for d in range(a.draws):
            record(tr, te, 'non_hvgs', 10, d, rng.choice(non, len(non) // 10, replace=False).tolist(), 42)
    print(f'wrote {out}', flush=True)


if __name__ == '__main__':
    main()
