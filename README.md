# scFeatureSelection

Code, results and figures for the study of gene-level redundancy in single-cell
cell-type classification. Four gene classes are compared: highly variable genes
(HVGs, top 1,000), non-HVGs, housekeeping genes and cluster markers (top 20 per
cell type). The main metric is macro PR-AUC.

## Contents

| Folder | Content |
|---|---|
| `code/` | all analysis and plotting scripts |
| `code/preprocessing/` | notebooks and R scripts that build the processed data |
| `inputs/` | random gene subsets and gene lists of DUBStepR, mixHVG and triku |
| `results/` | outputs of the analysis scripts (CSV) |
| `tables/` | summary tables built from `results/` |
| `figures/` | figures (PDF and PNG) |

## 1. Install

```bash
git clone https://github.com/Natarajanlab/scFeatureSelection.git
cd scFeatureSelection
python3 -m venv fs_env && source fs_env/bin/activate
pip install -r requirements.txt
```

Python 3.13 was used. All commands below are run from the repository root.

## 2. Redraw the figures and tables (no data needed)

These read only `results/` and take a few minutes.

```bash
python code/make_manuscript_figures.py                    # retention across classifiers, matched gene numbers
for f in counts confounds selectors donors annotation cross foldsafe; do
    python code/plot_all_datasets.py --figure $f --model RF
done
python code/plot_sergio.py
python code/plot_celltypist_labels.py
python code/plot_cross_protocol.py
python code/plot_wu_generalisation.py
python code/plot_strata.py
python code/build_tables.py --out-dir tables              # Table S8 and four supporting tables
python code/build_retention_matrix.py --gene-class non_hvgs --pct 10
```

### File names

Files in `figures/` and `tables/` carry the manuscript number. Files starting
with `extra_` are supporting analyses that are not a numbered item of the
manuscript. `_RF` and `_Ridge` give the classifier; the manuscript panels use RF.

| File | Manuscript item | Script |
|---|---|---|
| `Fig3B-C_cross_cohort_annotation` | Fig. 3B, C | `plot_all_datasets.py --figure cross` |
| `Fig3D-E_retention_non_hvgs` | Fig. 3D, E | `make_manuscript_figures.py` |
| `Fig3F_selectors_vs_random_RF` | Fig. 3F | `plot_all_datasets.py --figure selectors` |
| `Fig4A_matched_gene_numbers_RF` | Fig. 4A | `plot_all_datasets.py --figure counts` |
| `Fig4B_abundance_matched_controls_RF` | Fig. 4B | `plot_all_datasets.py --figure confounds` |
| `Fig5D-E_sergio` | Fig. 5D, E | `plot_sergio.py` |
| `FigS4E-F_celltypist_labels` | Fig. S4E, F | `plot_celltypist_labels.py` |
| `FigS6D-E_patient_holdout_RF` | Fig. S6D, E | `plot_all_datasets.py --figure donors` |
| `FigS10A_retention_hvgs`, `FigS10B_retention_markers`, `FigS10C_retention_housekeeping` | Fig. S10A to C | `make_manuscript_figures.py` |
| `FigS11_fold_restricted_selection_RF` | Fig. S11 | `plot_all_datasets.py --figure foldsafe` |
| `TableS8_matched_gene_numbers.csv` | Table S8 | `build_tables.py` |
| `TableS9_classifier_comparison.csv` | Table S9 | from `results/` (10% subsets, nine classifiers) |

Panels of the original submission (Fig. 1, 2, 5A to C and the remaining
supplementary panels) are drawn by `plot_merged_line_all.py` and the notebooks
in `code/preprocessing/`.

## 3. Rerun the analyses

### Data

Raw data are public and are not stored here.

| Dataset | Source |
|---|---|
| PBMC-3k, PBMC-10k | 10x Genomics datasets |
| Cell-line mixtures (10x, Drop-seq, CEL-seq2) | Tian et al. 2019 |
| FACS-sorted PBMCs (Group I, Group II) | Zheng et al. 2017 |
| Breast cancer atlases | Wu et al. 2021; Qian et al. 2020 |
| Housekeeping genes | HRT Atlas v1.0 |

Build the processed files with the notebooks in `code/preprocessing/` (see the
README there) and place them in a folder named `Data/` in the repository root
(a symbolic link also works):

```
Data/
├── Tian/  Zheng_Data/
├── pbmc3k_processed/  pbmc3k_after_clustering/
├── pbmc10k_processed/  pbmc10k_after_clustering/
├── Wu_2021_HVG1000/  Wu_Qian/  Qian2020_processed/  Data_Qian2020_Breast/
├── Sergio/
└── Housekeeping_GenesHuman.csv  Housekeeping_GenesHuman_ENSTIDs.csv
```

File paths per dataset are listed in `code/datasets.yaml`. Check that every
dataset loads:

```bash
python -c "
import sys; sys.path.insert(0, 'code')
import scfs_data as s
for name, cfg in s.REGISTRY.items():
    X, y = s.load(cfg)
    print(name, X.shape, len(set(y)), 'classes')
"
```

### Dataset names

`sc_10x`, `sc_dropseq`, `sc_celseq2` (three cell lines); `sc_10x_5cl`,
`sc_celseq2_5cl_p3` (five cell lines); `zheng_cd4` (Group I), `zheng_selected`
(Group II); `pbmc3k_celltypist_raw`, `pbmc10k_celltypist_raw` (CellTypist
labels without majority voting; `_labels` = majority-voted);
`pbmc3k_1000hvgs_leiden0_02`, `_leiden0_5`, `_leiden2_0`; `wu_breast_20k`,
`qian_breast`.

### Analyses

Replace `sc_10x` by any dataset name. Each script prints its options with `--help`.

| Analysis | Command | Output in `results/` |
|---|---|---|
| Percentage sweep (0.1% to 10% of a gene class), 8 classifiers | `python code/run_experiment.py --datasets sc_10x --models RF Ridge LR SVM ET MLP XGB --flags "run_random_subsets_selected_features=1 use_feature_ticks_perc_ranges=1"` then `./code/collect_summary_results.sh` | `<dataset>/<MODEL>/<gene_class>/` |
| Whole-class baseline | same, with `--flags "run_perc_random_subset_selected_features=1 perc_random_subset_selected_features_subsets=[100]"` | `<dataset>/<MODEL>/<gene_class>/` |
| kNN sweep | `python code/knn_sweep.py --dataset sc_10x` | `<dataset>/kNN/` |
| kNN on the stored 1%, 5%, 10% subsets | `python code/knn_pct_subsets.py --dataset sc_10x` | `knn_pct_*.csv` |
| Matched gene numbers | `python code/matched_budgets.py --dataset sc_10x --budgets 10 20 50 100 200 250 500 1000` | `matched_budget_*.csv` |
| kNN at matched gene numbers | `python code/knn_grid.py --dataset sc_10x` | `knn_grid_*.csv` |
| Number of RF trees | `python code/rf_trees_sensitivity.py --dataset sc_10x` | `rf_trees_sensitivity_*.csv` |
| Variability thirds | `python code/strata_high_med_low.py --all` | `strata_high_med_low*.csv` |
| QC covariates only | `python code/qc_only_baseline.py` | `qc_only_baseline*.csv` |
| Abundance-matched, depth-equalised, pseudobulk controls | `python code/confound_controls.py --mode matched --dataset sc_10x` (also `depth`, `pseudobulk`) | `confound_<mode>_*.csv` |
| Fold-restricted HVGs and markers | `python code/foldsafe_full.py --dataset sc_10x` | `foldsafe_full_*.csv` |
| Fold-restricted markers, PBMC-10k | `python code/foldsafe_uc.py` | `foldsafe_uc_pbmc10k.csv` |
| DUBStepR, mixHVG, triku vs random genes | `python code/curated_vs_random.py --all --pool fs_list_triku --out results/curated_triku_all_vs_random.csv` | `curated_*_vs_random_*.csv` |
| Fold-restricted DUBStepR, mixHVG, triku | `python code/selector_foldsafe.py --selector triku --dataset sc_10x` | `selector_foldsafe_*.csv` |
| CellTypist labels without majority voting | `python code/celltypist_raw_labels.py --dataset pbmc3k_celltypist_labels` | label file in `Data/` |
| Cross-protocol transfer | `python code/cross_protocol.py` | `cross_protocol.csv` |
| Patient hold-out (Wu, Qian) | `python code/patient_holdout.py --cohort wu` | `patient_holdout_*.csv` |
| Cross-cohort (Wu to Qian) | `python code/wu_qian_crosscohort.py` | `wu_qian_crosscohort.csv` |
| Retrained CellTypist and ACTINN | `python code/retrained_methods_curves.py --dataset sc_10x --method celltypist` | `<dataset>/<method>_retrained/` |
| Pretrained CellTypist | `python code/frozen_celltypist_curves.py --dataset zheng_selected` | `<dataset>/celltypist_frozen/` |
| Geneformer with logistic probe (GPU) | `python code/geneformer_probe.py --dataset sc_10x --pcts 10` | `<dataset>/geneformer_probe/` |
| Annotation models across cohorts | `python code/cross_cohort_annotation.py --method celltypist` | `cross_cohort/` |

The percentage sweeps write to `Plots/`; `collect_summary_results.sh` copies the
summary files into `results/`. SERGIO data are generated and prepared with
`code/preprocessing/synthetic_data_generation.ipynb` and
`synthetic_data_prep.ipynb`, then run through the percentage sweep.

Full sweeps over all datasets and classifiers take several days on a
multi-core machine. Add small values (for example `--budgets 50 --draws 2`)
for a quick test.

### Feature-selection methods (R and triku)

DUBStepR 1.2.0 and mixhvg 1.0.1 need R 4.5; triku 2.2.0 needs its own Python
environment (scanpy 1.11.5). Gene lists already computed are in `inputs/`.
To recompute them see `code/dubstepr/README.md` and `code/selectors/`. For the
fold-restricted runs, point to the interpreters:

```bash
export RSCRIPT=/path/to/Rscript          # R with DUBStepR and mixhvg
export TRIKU_PYTHON=/path/to/python      # Python with triku
```

### Geneformer

Use a separate environment with a GPU:

```bash
python3 -m venv gpu_env && source gpu_env/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-geneformer.txt
```

The pip install leaves Git-LFS pointer files in place of the Geneformer
dictionaries (`*_gc104M.pkl`). Download the real files from
`ctheodoris/Geneformer` on Hugging Face into the installed `geneformer/`
folder before the first run.

## Settings

- Classifiers are defined in `get_model` (`code/fs_utils.py`): Random Forest,
  Extra Trees, logistic regression, linear SVM, Ridge, MLP, XGBoost; kNN (k = 15)
  in the `knn_*` scripts. Class weights are balanced where supported.
- Random Forest: 100 trees in the percentage sweeps and whole-class baselines;
  500 in the matched gene-number, feature-selection and QC-only analyses; 300 in
  the fold-restricted, technical-covariate and cross-protocol analyses; 200 in
  the patient-held-out and cross-cohort analyses. No depth limit.
- Sweep settings are in `code/config.yaml`; any key can be overridden per run
  through `--flags` (`run_experiment.py`) or `EXTRA_OVERRIDES` (`run_all_models.sh`).

## License

See `LICENSE`.
