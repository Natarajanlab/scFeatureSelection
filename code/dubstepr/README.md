# Running DUBStepR ourselves

The Tian datasets ship with a published DUBStepR gene list. No other dataset in
this study does, so the "does curation beat a random draw?" question could only
be asked on cell lines — and on a list derived from those very cell lines. This
directory removes both limits by running DUBStepR on the other matrices.

## What is here

| File | Purpose |
|---|---|
| `export_matrix.py` | write a registry dataset as a gzipped MatrixMarket file (genes × cells) that R can read |
| `dubstepr.R` | run DUBStepR on that file and write the selected genes |

## The two outputs

DUBStepR produces two different things, and the study uses both:

| File | What it is | Typical size |
|---|---|---|
| `<dataset>_dubstepr_genes.csv` | the ranked pool of correlated feature genes | 300–3,400 |
| `<dataset>_dubstepr_genes_optimal.csv` | the set it settles on via its density index | 13–572 |

The published Tian list is a **pool**, not an optimal set — which is why the
two are kept apart. Comparisons against the Tian result must use the pool; the
optimal set answers the sharper question of whether DUBStepR's own choice of
*n* genes beats *n* random ones.

Both are committed under `inputs/dubstepr/`, together with the full DUBStepR
return value as `_full.rds`. **Reproducing the downstream results therefore
needs no R** — only regenerating the lists does.

## Regenerating a list

Needs R with DUBStepR installed:

```r
install.packages("remotes")
remotes::install_github("prabhakarlab/DUBStepR")
```

Then, from the repository root:

```bash
python code/dubstepr/export_matrix.py \
    --dataset zheng_selected --out-dir /tmp/dubstepr
Rscript code/dubstepr/dubstepr.R /tmp/dubstepr zheng_selected \
    inputs/dubstepr/zheng_selected_dubstepr_genes.csv
```

Two compatibility notes, both handled inside `dubstepr.R`. DUBStepR 1.2.0
predates Seurat v5 and calls `ScaleData` on an object built from counts alone,
which v5 has no `data` layer for; setting
`options(Seurat.object.assay.version = "v3")` restores the assumed behaviour.
Seurat also refuses a matrix without column names, so cell names are assigned
before the call.

## Using a list

Name it in `code/datasets.yaml` and it becomes an extra gene class:

```yaml
zheng_selected:
  fs_list: inputs/dubstepr/zheng_selected_dubstepr_genes.csv
  fs_list_optimal: inputs/dubstepr/zheng_selected_dubstepr_genes_optimal.csv
```

```bash
python code/curated_vs_random.py --datasets zheng_selected --model RF
python code/curated_vs_random.py --datasets zheng_selected --model RF \
    --pool fs_list_optimal --sizes 10 20
```

## How faithful is this to the published list?

On Tian 10x (3 lines), where a published list exists to compare against, our
pool holds 3,395 genes and the published one 2,381 (2,206 of which map to the
Ensembl IDs that matrix uses). They share 1,425 genes — 65% of the published
list. The published list is a single file shared by all five Tian datasets, so
it was derived from one of them under an older DUBStepR and Seurat; agreement
at that level says the pipeline behaves like DUBStepR without claiming to
reproduce that particular list gene for gene. The Tian results in
`analysis/RESULTS.md` §6 continue to use the published list.
