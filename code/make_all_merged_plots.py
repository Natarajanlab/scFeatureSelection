#!/usr/bin/env python3
"""Run plot_merged_line_all.py for every PBMC-3k label set, classifier and metric.

    python code/make_all_merged_plots.py
"""
import os
import subprocess
import sys

import pandas as pd

TASKS = {
    'pbmc3k_1000hvgs_leiden0_02': 'Data/pbmc3k_after_clustering/HVG1000_leiden0.02_top20_genes.csv',
    'pbmc3k_1000hvgs_leiden0_5': 'Data/pbmc3k_after_clustering/HVG1000_leiden0.5_top20_genes.csv',
    'pbmc3k_1000hvgs_leiden2_0': 'Data/pbmc3k_after_clustering/HVG1000_leiden2.0_top20_genes.csv',
    'pbmc3k_celltypist_labels': 'Data/pbmc3k_after_clustering/pbmc3k_celltypist_top20_genes.csv',
}
MODELS = ['Ridge', 'LR', 'SVM', 'DT', 'XGB', 'ET', 'MLP']
METRICS = ['PR AUC', 'AUC', 'Accuracy']
NUM_HVGS, NUM_NONHVGS, NUM_HK = 1000, 12714, 2057  # same 13,714-gene matrix for all tasks

matrix_genes = set(pd.read_csv('Data/pbmc3k_processed/pbmc3k_celltypist_labels.csv',
                               index_col=0, nrows=0).columns)

done, skipped = [], []
for ds, uc_file in TASKS.items():
    num_ucs = len(set(pd.read_csv(uc_file).to_numpy().ravel()) & matrix_genes)
    dist = None
    for m in MODELS:
        f = f'Plots/{ds}/{m}/hvgs/{ds}_class_wise_dist.csv'
        if os.path.exists(f):
            dist = pd.read_csv(f)
            break
    if dist is None:
        skipped.append((ds, 'ALL', 'no class_wise_dist.csv'))
        continue
    num_samples, num_classes = int(dist['count'].sum()), len(dist)

    for m in MODELS:
        needed = [f'Plots/{ds}/{m}/{g}/{ds}_{m}_(D)_random_features_{g}_extended_results.csv'
                  for g in ['hvgs', 'non_hvgs', 'hk_genes', 'union_cluster_genes']]
        needed += [f'Plots/{ds}/{m}/{g}/{ds}_{m}_20runs_random_features_100pct_{g}_extended_results.csv'
                   for g in ['hvgs', 'non_hvgs', 'hk_genes', 'union_cluster_genes']]
        missing = [f for f in needed if not os.path.exists(f)]
        if missing:
            skipped.append((ds, m, f'{len(missing)} files missing e.g. {os.path.basename(missing[0])}'))
            continue
        for metric in METRICS:
            env = dict(os.environ,
                       PLOT_NONINTERACTIVE='1', PLOT_DATASET=ds, PLOT_MODEL=m,
                       PLOT_METRIC=metric, PLOT_NUM_SAMPLES=str(num_samples),
                       PLOT_NUM_CLASSES=str(num_classes), PLOT_NUM_HVGS=str(NUM_HVGS),
                       PLOT_NUM_NONHVGS=str(NUM_NONHVGS), PLOT_NUM_HK=str(NUM_HK),
                       PLOT_NUM_UCS=str(num_ucs))
            r = subprocess.run([sys.executable, 'plot_merged_line_all.py'],
                               env=env, capture_output=True, text=True)
            if r.returncode == 0:
                done.append((ds, m, metric))
            else:
                skipped.append((ds, m, f'{metric}: {r.stderr.strip().splitlines()[-1][:120] if r.stderr else "?"}'))
        print(f'{ds} / {m}: done', flush=True)

print(f'\n{len(done)} plots written.')
if skipped:
    print(f'{len(skipped)} skipped:')
    for s in skipped:
        print('  -', *s)
