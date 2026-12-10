#!/usr/bin/env python3
"""Run a sweep configuration across datasets of the registry.
Fills in each dataset's matrix, label and gene-list paths from datasets.yaml
and calls run_all_models.sh.

    python code/run_experiment.py --all --models RF Ridge --flags "..."

Output: Plots/<dataset>/<MODEL>/<gene_class>/
"""
import argparse
import os
import subprocess
import sys

from scfs_data import REGISTRY


def overrides_for(name, cfg, flags):
    o = [f'dataset={name}', f'filepath={cfg["path"]}',
         f'hvg_file_path={cfg["hvg"]}',
         f'union_cluster_genes_file_path={cfg["uc"]}']
    if cfg.get('hk'):
        o.append(f'hk_genes_file_path={cfg["hk"]}')
    if cfg.get('label_file'):
        o.append(f'metadata_filepath={cfg["label_file"]}')
    return ' '.join(o) + ' ' + ' '.join(flags.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--models', nargs='+', default=['Ridge'])
    ap.add_argument('--gene-groups', default='hvgs non_hvgs hk uc')
    ap.add_argument('--flags', required=True,
                    help='CONFIG_OVERRIDES for the experiment (quoted)')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    names = list(REGISTRY) if args.all else (args.datasets or [])
    if not names:
        ap.error('give --datasets ... or --all')

    failed = []
    for name in names:
        cfg = REGISTRY.get(name)
        if cfg is None:
            print(f'{name}: not in datasets.yaml — skipped', file=sys.stderr)
            continue
        env = dict(os.environ,
                   EXTRA_OVERRIDES=overrides_for(name, cfg, args.flags),
                   GENE_GROUPS=args.gene_groups)
        print(f'### {name} · models: {" ".join(args.models)} · groups: {args.gene_groups}',
              flush=True)
        if args.dry_run:
            print(f'    {env["EXTRA_OVERRIDES"]}')
            continue
        r = subprocess.run(['./code/run_all_models.sh'] + args.models, env=env)
        if r.returncode:
            failed.append(name)
    if failed:
        print('non-zero exit for: ' + ', '.join(failed), file=sys.stderr)


if __name__ == '__main__':
    main()
