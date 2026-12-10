#!/usr/bin/env python3
"""Build the all-dataset tables (matched gene numbers, patient hold-out,
technical-covariate controls, QC-only, feature-selection methods) from results/.

    python code/build_tables.py --out-dir tables
"""
import argparse, glob, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_all_datasets import DATASETS, counts_table

KEYS = [k for k, _ in DATASETS]; NAME = dict(DATASETS)
ap = argparse.ArgumentParser(); ap.add_argument('--out-dir', required=True); a = ap.parse_args()
def save(df, name):
    df.to_csv(f'{a.out_dir}/{name}', index=False); print(f'{name}: {len(df)} rows, {df.dataset.nunique() if "dataset" in df else "-"} datasets')

# T18 same feature count across the four gene classes, eleven datasets
t = pd.concat([counts_table(m).assign(model=m) for m in ('RF', 'Ridge')])
t = t[t.dataset.isin(KEYS)].assign(dataset_label=lambda d: d.dataset.map(NAME))
save(t.sort_values(['dataset', 'model', 'gene_class', 'n_genes'])[['dataset', 'dataset_label', 'model', 'gene_class', 'n_genes', 'mean', 'sd']],
     'T18_feature_counts_all_datasets.csv')
# T19 donor-held-out, both cohorts, every fold
w = pd.concat([pd.read_csv('results/wu_patient_holdout.csv'), pd.read_csv('results/wu_patient_holdout_extra.csv')]).assign(cohort='wu')
q = pd.read_csv('results/patient_holdout_qian.csv')
d = pd.concat([w, q], ignore_index=True)
d.to_csv(f'{a.out_dir}/T19_donor_heldout_wu_qian.csv', index=False); print(f'T19_donor_heldout_wu_qian.csv: {len(d)} rows')
# T20 abundance-matched, depth-equalised and pseudobulk controls
c = pd.concat([pd.read_csv(f) for f in glob.glob('results/confound_*_*.csv')], ignore_index=True)
save(c[c.dataset.isin(KEYS)].sort_values(['dataset', 'mode', 'model', 'gene_class', 'n_genes']), 'T20_confound_controls_all_datasets.csv')
# T21 QC-only ceiling
qc = pd.concat([pd.read_csv(f) for f in ('results/qc_only_baseline.csv', 'results/qc_only_baseline_raw.csv', 'results/qc_only_baseline_new.csv')])
save(qc[qc.dataset.isin(KEYS)].drop_duplicates(['dataset', 'model'], keep='last'), 'T21_qc_only_all_datasets.csv')
# T22 DUBStepR, mixHVG and triku against random genes, each list from the dataset's own full matrix
s = pd.concat([pd.read_csv(f).assign(selector=sel) for sel in ('dubstepr', 'mixhvg', 'triku')
               for f in glob.glob(f'results/curated_{sel}_*vs_random_*.csv') if '_own_' not in f], ignore_index=True)
s = s[s.dataset.isin(KEYS)].drop_duplicates(['selector', 'dataset', 'model', 'size'], keep='last')
save(s.sort_values(['selector', 'dataset', 'model', 'size']), 'T22_selectors_all_datasets.csv')
