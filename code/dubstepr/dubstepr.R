#!/usr/bin/env Rscript
# Run the published DUBStepR selector on a matrix exported by export_matrix.py.
#
#   Rscript code/dubstepr/dubstepr.R <in-dir> <dataset> <out-csv>
#
# Reads <in-dir>/<dataset>_counts.mtx.gz (genes x cells), log-normalises it the
# way Seurat's NormalizeData does unless the sidecar says it is already
# normalised, and writes the optimal feature set as a one-column CSV named
# "DUBStepR" -- the same shape as the published Tian list, so scfs_data reads
# either without special-casing.
#
# Needs R with DUBStepR installed; readers do not, because the resulting gene
# lists are committed under inputs/dubstepr/.

# DUBStepR 1.2.0 predates Seurat v5: it calls ScaleData on an object built with
# CreateSeuratObject(counts = ...), which under v5 has no "data" layer and
# fails. Asking Seurat for v3-style assays restores the assumed behaviour.
options(Seurat.object.assay.version = "v3")

suppressPackageStartupMessages({
    library(Matrix)
    library(Seurat)
    library(DUBStepR)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) stop("usage: dubstepr.R <in-dir> <dataset> <out-csv>")
in.dir <- args[[1]]; dataset <- args[[2]]; out.csv <- args[[3]]

stem <- file.path(in.dir, dataset)
m <- readMM(gzfile(paste0(stem, "_counts.mtx.gz")))
rownames(m) <- readLines(paste0(stem, "_genes.txt"))
# Seurat refuses a matrix without cell names; the identifiers themselves are
# irrelevant here, only the gene names are carried through to the output
colnames(m) <- paste0("cell", seq_len(ncol(m)))
meta <- readLines(paste0(stem, "_meta.txt"))
normalised <- grepl("normalised=1", meta[[1]])

m <- as(m, "CsparseMatrix")
if (!normalised) {
    # Seurat NormalizeData: counts per 10,000, then log1p
    m <- log1p(t(t(m) / Matrix::colSums(m)) * 1e4)
}
message(sprintf("%s: %d genes x %d cells (already normalised: %s)",
                dataset, nrow(m), ncol(m), normalised))

set.seed(42)
out <- DUBStepR(input.data = m, optimise.features = TRUE, k = 10, num.pcs = 20)

# Two outputs, because DUBStepR produces two different things and the study
# uses both:
#   <out.csv>          the ordered pool of correlated feature genes, which is
#                      what the published Tian list contains -- the pool that
#                      random subsets are drawn from
#   <out>_optimal.csv  the much smaller set DUBStepR settles on via its density
#                      index, compared against a random draw of equal size
pool <- as.character(out$corr.info$feature.genes)
optimal <- as.character(out$optimal.feature.genes)
message(sprintf("%s: pool of %d correlated genes, optimal set of %d (elbow %d)",
                dataset, length(pool), length(optimal), out$elbow.pt))

dir.create(dirname(out.csv), showWarnings = FALSE, recursive = TRUE)
write.csv(data.frame(DUBStepR = pool), out.csv, row.names = TRUE)
opt.csv <- sub("\\.csv$", "_optimal.csv", out.csv)
write.csv(data.frame(DUBStepR = optimal), opt.csv, row.names = TRUE)
saveRDS(out, sub("\\.csv$", "_full.rds", out.csv))
message(sprintf("wrote %s and %s", out.csv, opt.csv))
