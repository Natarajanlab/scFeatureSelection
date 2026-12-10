#!/usr/bin/env python3
"""Write out the exact random gene subsets drawn by a percentage sweep.
The draws depend only on the seed and the gene class, so they are identical
for every classifier.

    python code/export_subsets.py --all

Output: *_random_subset_selected_features.csv under Plots/
"""
import argparse
import os
import subprocess
import sys

from scfs_data import REGISTRY

SWEEP_FLAGS = ('run_random_train_test_split=0 '
               'run_random_subsets_selected_features=1 '
               'use_feature_ticks_perc_ranges=1 '
               'save_random_subset_selected_features=1')


def overrides_for(name, cfg, extra=''):
    o = [f'dataset={name}', f'filepath={cfg["path"]}',
         f'hvg_file_path={cfg["hvg"]}',
         f'union_cluster_genes_file_path={cfg["uc"]}']
    if cfg.get('hk'):
        o.append(f'hk_genes_file_path={cfg["hk"]}')
    if cfg.get('label_file'):
        o.append(f'metadata_filepath={cfg["label_file"]}')
    return ' '.join(o + [SWEEP_FLAGS] + ([extra] if extra else []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--model', default='Ridge',
                    help='cheap model used purely to drive the draws')
    ap.add_argument('--gene-groups', default='hvgs non_hvgs hk uc')
    ap.add_argument('--extra-overrides', default='')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    names = list(REGISTRY) if args.all else (args.datasets or [])
    if not names:
        ap.error('give --datasets ... or --all')

    for name in names:
        cfg = REGISTRY.get(name)
        if cfg is None:
            print(f'{name}: not in datasets.yaml — skipped', file=sys.stderr)
            continue
        env = dict(os.environ,
                   EXTRA_OVERRIDES=overrides_for(name, cfg, args.extra_overrides),
                   GENE_GROUPS=args.gene_groups)
        print(f'### exporting subsets for {name}', flush=True)
        if args.dry_run:
            print(f'    EXTRA_OVERRIDES="{env["EXTRA_OVERRIDES"]}"')
            continue
        r = subprocess.run(['./code/run_all_models.sh', args.model], env=env)
        if r.returncode:
            print(f'{name}: exporter returned {r.returncode}', file=sys.stderr)


if __name__ == '__main__':
    main()
