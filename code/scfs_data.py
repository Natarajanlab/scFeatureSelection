#!/usr/bin/env python3
"""Shared data access: dataset registry (datasets.yaml), matrix and label loading,
gene-class lists (HVGs, non-HVGs, housekeeping, cluster markers) and stored
random gene subsets. Imported by every analysis script.
"""
import os

import numpy as np
import pandas as pd
import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))

HK_SYMBOL_FILE = 'Data/Housekeeping_GenesHuman.csv'
HK_ENSEMBL_FILE = 'Data/Housekeeping_GenesHuman_ENSTIDs.csv'
GENE_CLASSES = ['hvgs', 'non_hvgs', 'hk_genes', 'union_cluster_genes']
# 'fs_list' (a curated selection, e.g. DUBStepR) is added per dataset when the
# registry names an fs_list file; it is not part of the default four.


def load_registry(path=None):
    path = path or os.environ.get('SCFS_DATASETS') or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'datasets.yaml')
    with open(path) as fh:
        return yaml.safe_load(fh)


REGISTRY = load_registry()


def load(cfg):
    """-> (X: DataFrame cells x genes, y: np.ndarray of labels)."""
    kind = cfg['kind']
    if kind == 'h5ad':
        import anndata as ad
        a = ad.read_h5ad(cfg['path'])
        X = pd.DataFrame(
            np.asarray(a.X.todense()) if hasattr(a.X, 'todense') else np.asarray(a.X),
            columns=a.var_names.tolist())
        y = a.obs[cfg.get('label', 'cell_type')].to_numpy()
    elif kind in ('csv_cells_x_genes', 'parquet'):
        df = (pd.read_parquet(cfg['path']) if kind == 'parquet'
              else pd.read_csv(cfg['path'], index_col=0))
        df = df.drop(columns=cfg.get('drop_cols', []), errors='ignore')
        label = cfg.get('label')
        if cfg.get('label_file'):
            # labels live in a separate file, so one matrix can serve several
            # label sets instead of being duplicated once per set
            lab = pd.read_csv(cfg['label_file'], index_col=0)
            col = label or lab.columns[-1]
            lab = lab.reindex(df.index)
            if lab[col].isna().any():
                # an incomplete label file is an error unless the dataset
                # deliberately drops cells and opts in with subset_to_labelled
                if not cfg.get('subset_to_labelled'):
                    raise ValueError(f"label_file does not cover every cell in {cfg['path']}")
                keep = lab[col].notna().to_numpy()
                df, lab = df[keep], lab[keep]
            y = lab[col].astype(str).to_numpy()
            X = df
        else:
            y = (df[label] if label else df.iloc[:, -1]).astype(str).to_numpy()
            X = df.drop(columns=[label]) if label else df.iloc[:, :-1]
    elif kind == 'csv_genes_x_cells':
        X = pd.read_csv(cfg['path'], index_col=0).T
        meta = cfg.get('label_file') or cfg['path'].replace('.count', '.metadata')
        y = pd.read_csv(meta, index_col=0)[cfg['label_col']].astype(str).to_numpy()
    else:
        raise ValueError(f'unknown dataset kind: {kind}')
    # duplicate gene columns are dropped (keep first), matching the runner
    X = X.loc[:, ~X.columns.duplicated(keep='first')]
    return X, y


def class_genes(cfg, genes):
    """-> {gene_class: pd.Index of genes present in the matrix}."""
    genes = pd.Index(genes)
    hvg = pd.read_csv(cfg['hvg'])
    hvg = hvg['gene'].tolist() if 'gene' in hvg.columns else hvg.iloc[:, 0].tolist()
    out = {'hvgs': genes.intersection(hvg), 'non_hvgs': genes.difference(hvg)}

    hk_file = cfg.get('hk')
    if hk_file is None:
        hk_file = (HK_ENSEMBL_FILE if str(genes[0]).startswith('ENS')
                   else HK_SYMBOL_FILE)
    hk = pd.read_csv(hk_file, sep=None, engine='python')
    hk = (hk['Gene.name'] if 'Gene.name' in hk.columns else hk.iloc[:, 0]).dropna().unique()
    out['hk_genes'] = pd.Index(sorted(set(genes.str.upper()) & set(hk)))

    uc = set(pd.read_csv(cfg['uc']).to_numpy().ravel().tolist())
    out['union_cluster_genes'] = genes.intersection(uc)

    # optional extra classes: any curated feature selection named in the
    # registry by a key starting with 'fs_list'. DUBStepR supplies 'fs_list'
    # (its ranked pool) and 'fs_list_optimal' (the set it settles on); other
    # selectors add their own, e.g. 'fs_list_mixhvg', 'fs_list_triku'.
    for key in sorted(k for k in cfg if k.startswith('fs_list')):
        if cfg.get(key):
            out[key] = _read_gene_list(cfg[key], genes)
    return out


def _read_gene_list(path, genes):
    """Genes of a curated list that are present in the matrix.

    Published lists use gene symbols, so they are mapped to Ensembl IDs when
    the matrix is ENSG-keyed; lists already in Ensembl form are left alone.
    """
    d = pd.read_csv(path)
    col = 'DUBStepR' if 'DUBStepR' in d.columns else d.columns[-1]
    sel = set(d[col].dropna().astype(str))
    if str(genes[0]).startswith('ENS') and not next(iter(sel)).startswith('ENS'):
        meta = pd.read_parquet(os.path.join(_HERE, 'gene_metadata.parquet'))
        sym2ens = dict(zip(meta.gene_symbol, meta.ensembl_id))
        sel = {sym2ens[g] for g in sel if g in sym2ens}
    return genes.intersection(sel)


SUBSET_ROOT = 'inputs/gene_subsets'


def subset_file(dataset, gene_class, size, root=SUBSET_ROOT, model='Ridge', runs=20):
    """Path of the gene subsets defining one experimental condition.

    These are shipped with this repository (inputs/gene_subsets/) so the study
    can be reproduced without running the classifier benchmark that drew them.
    """
    return os.path.join(root, dataset, gene_class,
                        f'{dataset}_{model}_{runs}runs_size{size}'
                        '_random_subset_selected_features.csv')


def load_subsets(dataset, gene_class, size, **kw):
    """-> DataFrame (one row per run) of gene names, or None when absent."""
    f = subset_file(dataset, gene_class, size, **kw)
    return pd.read_csv(f) if os.path.exists(f) else None


def norm_log(M):
    """Library-size normalise each cell to 10,000 counts, then log1p."""
    M = np.asarray(M, dtype=np.float32)
    s = M.sum(axis=1, keepdims=True); s[s == 0] = 1
    return np.log1p(M / s * 1e4)
