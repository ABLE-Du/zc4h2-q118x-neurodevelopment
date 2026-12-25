# Stage-2C: Run scDblFinder independently on each sample's CellBender-filtered MTX.

suppressPackageStartupMessages({
  library(Matrix)
  library(SingleCellExperiment)
  library(scDblFinder)
})

sample_sheet <- read.csv("F:/ZC4H2项目/analysis/metadata/sample_sheet.csv", stringsAsFactors = FALSE)
cb_dir <- "D:/ZC4H2_Analysis/cellbender"

summary_list <- list()

for (i in seq_len(nrow(sample_sheet))) {
  sid <- sample_sheet$sample_id[i]
  mtx_dir <- file.path(cb_dir, sid, "filtered_mtx")
  out_csv <- file.path(cb_dir, sid, "scdblfinder_results.csv")
  if (!dir.exists(mtx_dir)) {
    stop("Missing MTX directory for ", sid, ": ", mtx_dir)
  }

  cat(sprintf("\n=== [%d/%d] Running scDblFinder on %s ===\n", i, nrow(sample_sheet), sid))
  t0 <- proc.time()[["elapsed"]]
  mat <- Matrix::readMM(file.path(mtx_dir, "matrix.mtx"))
  mat <- as(mat, "CsparseMatrix")
  barcodes <- readLines(file.path(mtx_dir, "barcodes.tsv"))
  features <- read.delim(file.path(mtx_dir, "features.tsv"), header = FALSE, stringsAsFactors = FALSE)
  rownames(mat) <- make.unique(features$V1)
  colnames(mat) <- barcodes

  sce <- SingleCellExperiment::SingleCellExperiment(assays = list(counts = mat))
  set.seed(42)
  sce <- scDblFinder::scDblFinder(sce)

  df <- data.frame(
    barcode = colnames(sce),
    scDblFinder.class = as.character(sce$scDblFinder.class),
    scDblFinder.score = as.numeric(sce$scDblFinder.score),
    scDblFinder.weighted = as.numeric(sce$scDblFinder.weighted),
    scDblFinder.cxds_score = as.numeric(sce$scDblFinder.cxds_score),
    stringsAsFactors = FALSE
  )
  write.csv(df, out_csv, row.names = FALSE, quote = FALSE)

  n_tot <- nrow(df)
  n_dbl <- sum(df$scDblFinder.class == "doublet")
  dt <- proc.time()[["elapsed"]] - t0
  cat(sprintf("  %s: n=%d, doublets=%d (%.2f%%), elapsed=%.1fs\n", sid, n_tot, n_dbl, 100 * n_dbl / n_tot, dt))
  summary_list[[sid]] <- data.frame(
    sample_id = sid,
    n_input = n_tot,
    n_doublet = n_dbl,
    n_singlet = n_tot - n_dbl,
    doublet_rate_pct = round(100 * n_dbl / n_tot, 2),
    stringsAsFactors = FALSE
  )
}

sum_df <- do.call(rbind, summary_list)
sum_out <- "F:/ZC4H2项目/analysis/results/qc/02_scdblfinder_summary.csv"
write.csv(sum_df, sum_out, row.names = FALSE, quote = FALSE)
cat("\nSaved scDblFinder summary:", sum_out, "\n")
print(sum_df, row.names = FALSE)
