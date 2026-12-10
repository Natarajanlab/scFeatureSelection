#!/usr/bin/env python3
"""Frozen Geneformer with a logistic-regression probe. Cells are tokenised from
the genes of one feature condition only, embedded (mean-pooled) and classified.
Needs a GPU and the Geneformer package (see README).

    python code/geneformer_probe.py --dataset sc_10x --pcts 10

Output: results/<dataset>/geneformer_probe/
"""
import argparse
import os
import pickle

import anndata as ad
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

from scfs_data import REGISTRY as DATASETS, class_genes, load, load_subsets

MODEL_NAME = 'ctheodoris/Geneformer'


def gf_resources():
    import geneformer
    d = os.path.dirname(geneformer.__file__)
    tok = pickle.load(open(f'{d}/token_dictionary_gc104M.pkl', 'rb'))
    med = pickle.load(open(f'{d}/gene_median_dictionary_gc104M.pkl', 'rb'))
    name2id = pickle.load(open(f'{d}/gene_name_id_dict_gc104M.pkl', 'rb'))
    return tok, med, name2id


def to_ensembl(genes, name2id):
    """Map dataset gene identifiers to Ensembl IDs (Tian already is)."""
    if str(genes[0]).startswith('ENS'):
        return {g: g for g in genes}
    return {g: name2id[g] for g in genes if g in name2id}


def tokenize(counts, ens_ids, tok, med, max_len, cls_id, eos_id):
    """Rank-value encode one cell: genes ranked by median-scaled expression."""
    total = counts.sum()
    if total == 0:
        return [cls_id] if cls_id is not None else []
    norm = counts / total * 10_000
    scaled = norm / np.array([med[e] for e in ens_ids])
    order = np.argsort(-scaled)
    order = order[scaled[order] > 0]
    ids = [tok[ens_ids[i]] for i in order]
    body = max_len - (cls_id is not None) - (eos_id is not None)
    ids = ids[:body]
    if cls_id is not None:
        ids = [cls_id] + ids
    if eos_id is not None:
        ids = ids + [eos_id]
    return ids


@torch.no_grad()
def embed(model, device, token_lists, pad_id, batch_size=64):
    out = []
    for i in range(0, len(token_lists), batch_size):
        batch = token_lists[i:i + batch_size]
        L = max(len(t) for t in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for j, t in enumerate(batch):
            ids[j, :len(t)] = torch.tensor(t)
            att[j, :len(t)] = 1
        h = model(input_ids=ids.to(device), attention_mask=att.to(device)
                  ).last_hidden_state
        mask = att.to(device).unsqueeze(-1)
        out.append(((h * mask).sum(1) / mask.sum(1)).float().cpu().numpy())
    return np.vstack(out)


def probe_scores(E, y, tr, te):
    clf = LogisticRegression(max_iter=2000, class_weight='balanced', n_jobs=4)
    clf.fit(E[tr], y[tr])
    prob = clf.predict_proba(E[te])
    pred = clf.classes_[np.argmax(prob, axis=1)]
    yb = label_binarize(y[te], classes=clf.classes_)
    if yb.shape[1] == 1:
        yb = np.hstack([1 - yb, yb])
    return dict(acc=accuracy_score(y[te], pred),
                f1=f1_score(y[te], pred, average='macro'),
                pr_auc=average_precision_score(yb, prob, average='macro'),
                roc_auc=roc_auc_score(y[te], prob, multi_class='ovr',
                                      average='macro', labels=clf.classes_))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(DATASETS))
    ap.add_argument('--pcts', nargs='+', type=int, default=[10])
    ap.add_argument('--runs', type=int, default=10)
    ap.add_argument('--splits', type=int, default=20)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--root', default='results',
                    help='where result curves are written')
    args = ap.parse_args()
    dsc = DATASETS[args.dataset]

    from transformers import AutoModel
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()
    max_len = model.config.max_position_embeddings
    tok, med, name2id = gf_resources()
    cls_id = tok.get('<cls>'); eos_id = tok.get('<eos>'); pad_id = tok.get('<pad>', 0)
    print(f'model on {device}, max_len={max_len}, cls={cls_id}, eos={eos_id}', flush=True)

    X, y = load(dsc)
    classes = class_genes(dsc, X.columns)
    g2e_all = to_ensembl(X.columns.tolist(), name2id)
    usable = [g for g in X.columns if g in g2e_all and g2e_all[g] in tok and g2e_all[g] in med]
    print(f'{args.dataset}: {X.shape[0]} cells; {len(usable)}/{X.shape[1]} genes in '
          f'Geneformer vocabulary', flush=True)

    Xu = X[usable].to_numpy(dtype=np.float32)
    col_of = {g: i for i, g in enumerate(usable)}
    rows = []
    idx = np.arange(len(y))

    def run_condition(gc, pct, run, genes):
        cols = [col_of[g] for g in genes if g in col_of]
        if not cols:
            rows.append(dict(gene_class=gc, pct=pct, run=run, n_genes=0, n_vocab=0,
                             acc=0.0, f1=0.0, pr_auc=0.0, roc_auc=0.5))
            return
        sub = Xu[:, cols]
        ens = [g2e_all[usable[c]] for c in cols]
        toks = [tokenize(sub[i], ens, tok, med, max_len, cls_id, eos_id)
                for i in range(sub.shape[0])]
        E = embed(model, device, toks, pad_id, args.batch_size)
        if pct == 100 and run == 'splits':
            for i in range(args.splits):
                tr, te = train_test_split(idx, test_size=0.2, random_state=42 + i)
                rows.append(dict(gene_class=gc, pct=100, run=i, n_genes=len(genes),
                                 n_vocab=len(cols), **probe_scores(E, y, tr, te)))
        else:
            tr, te = train_test_split(idx, stratify=y, test_size=0.2, random_state=42)
            rows.append(dict(gene_class=gc, pct=pct, run=run, n_genes=len(genes),
                             n_vocab=len(cols), **probe_scores(E, y, tr, te)))

    run_condition('all_genes', 100, 'splits', usable)
    s = [r for r in rows if r['gene_class'] == 'all_genes']
    print(f'all_genes: f1={np.mean([r["f1"] for r in s]):.3f}', flush=True)

    for gc in ['hvgs', 'non_hvgs', 'hk_genes', 'union_cluster_genes']:
        genes = classes[gc]
        run_condition(gc, 100, 'splits', genes.tolist())
        s = [r for r in rows if r['gene_class'] == gc and r['pct'] == 100]
        print(f'{gc} 100%: f1={np.mean([r["f1"] for r in s]):.3f}', flush=True)
        for pct in args.pcts:
            size = int(pct * len(genes) / 100)
            subs = load_subsets(args.dataset, gc, size)
            if size == 0 or subs is None:
                print(f'  {gc} {pct}%: no subset file — skipped', flush=True)
                continue
            for run in range(min(args.runs, len(subs))):
                run_condition(gc, pct, run, subs.iloc[run].dropna().tolist())
            s = [r for r in rows if r['gene_class'] == gc and r['pct'] == pct]
            print(f'  {gc} {pct}% (n={size}): f1={np.mean([r["f1"] for r in s]):.3f}'
                  f'±{np.std([r["f1"] for r in s]):.3f}', flush=True)

    out_dir = os.path.join(args.root, args.dataset, 'geneformer_probe')
    os.makedirs(out_dir, exist_ok=True)
    out = f'{out_dir}/{args.dataset}_geneformer_probe_curves.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'wrote {out}', flush=True)


if __name__ == '__main__':
    main()
