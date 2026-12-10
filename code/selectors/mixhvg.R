#!/usr/bin/env Rscript
# Run mixHVG (Zhao et al., Genome Biology 2025) on a matrix exported by
# code/dubstepr/export_matrix.py, and write the selected genes in the same
# one-column form the other selectors use.
#
#   Rscript code/selectors/mixhvg.R <in-dir> <dataset> <out-csv> [n_genes]
#
# mixHVG mixes several baseline HVG methods; the paper reports that hybrids
# beat any single baseline. Needs R with the CRAN package `mixhvg`; readers do
# not, because the gene lists are committed under inputs/selectors/.

suppressPackageStartupMessages({ library(Matrix); library(mixhvg) })

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop("usage: mixhvg.R <in-dir> <dataset> <out-csv> [n]")
in.dir <- args[[1]]; dataset <- args[[2]]; out.csv <- args[[3]]
n.genes <- if (length(args) >= 4) as.integer(args[[4]]) else 2000L

stem <- file.path(in.dir, dataset)
m <- readMM(gzfile(paste0(stem, "_counts.mtx.gz")))
rownames(m) <- readLines(paste0(stem, "_genes.txt"))
colnames(m) <- paste0("cell", seq_len(ncol(m)))
m <- as(m, "CsparseMatrix")
message(sprintf("%s: %d genes x %d cells", dataset, nrow(m), ncol(m)))

# mixHVG takes raw counts; the sidecar records whether this matrix is already
# log-normalised, in which case there is nothing to undo and we pass it through
meta <- readLines(paste0(stem, "_meta.txt"))
if (grepl("normalised=1", meta[[1]]))
    message("note: matrix is already log-normalised")

set.seed(42)
genes <- FindVariableFeaturesMix(m, nfeatures = n.genes)
if (is.list(genes)) genes <- genes$genes
genes <- as.character(genes)
message(sprintf("%s: mixHVG selected %d genes", dataset, length(genes)))

dir.create(dirname(out.csv), showWarnings = FALSE, recursive = TRUE)
write.csv(data.frame(DUBStepR = genes), out.csv, row.names = TRUE)
message(sprintf("wrote %s", out.csv))
