# Results

Outputs of the analysis scripts, stored so that figures and tables can be
rebuilt without rerunning the experiments.

| Path | Content |
|---|---|
| `<dataset>/<MODEL>/<gene_class>/` | percentage sweeps and whole-class baselines per classifier |
| `<dataset>/<method>_retrained/`, `celltypist_frozen/`, `geneformer_probe/` | annotation models |
| `cross_cohort/` | annotation models across the two breast cancer atlases |
| `sergio/` | SERGIO simulations |
| `*.csv` in this folder | one file per analysis and dataset; the name starts with the script that wrote it (see the main README) |

`<gene_class>` is `hvgs`, `non_hvgs`, `hk_genes` or `union_cluster_genes`.
