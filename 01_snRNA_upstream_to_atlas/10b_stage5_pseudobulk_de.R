# Stage 5B: Pseudobulk Differential Expression (edgeR-QLF + DESeq2 concordance),
# Control Sensitivity (WT_1 vs ZC4H2_WT_1 vs ZC4H2_WT_2), and Hete_F Autosomal Dosage Module.

suppressPackageStartupMessages({
  library(edgeR)
  library(DESeq2)
  library(limma)
  library(dplyr)
})

base_dir <- "F:/ZC4H2项目/analysis/results/stage5_de_enrichment"
pb_dir   <- file.path(base_dir, "pseudobulk_inputs")

l1_order <- c(
  "Cortical_ExN", "Subcortical_ExN_Mod", "Subcortical_Maturing_N",
  "Telencephalic_GABA", "Striatal_MSN", "Subcortical_GABA",
  "Cerebellar_Lineage", "Radial_Glia_Astro", "OPC_Oligo",
  "Choroid_Ependymal", "Microglia_Immune", "Vascular_Meningeal"
)
male_samples <- c("ZC4H2_WT_1", "WT_1", "ZC4H2_WT_2", "ZC4H2_hemi_2", "ZC4H2_hemi_3")
ctrl_samples <- c("ZC4H2_WT_1", "WT_1", "ZC4H2_WT_2")
hemi_samples <- c("ZC4H2_hemi_2", "ZC4H2_hemi_3")
hete_samples <- c("ZC4H2_hete_1", "ZC4H2_hete_2")
all_samples  <- c(male_samples, hete_samples)
sex_check_genes <- c("Xist", "Tsix", "Eif2s3y", "Uty", "Kdm5d", "Ddx3y")

cat("[1/5] Loading pseudobulk count matrices & metadata...\n")
gene_meta <- read.csv(file.path(pb_dir, "gene_metadata.csv"), stringsAsFactors = FALSE, check.names = FALSE)
gene_meta$is_sex_chr  <- tolower(as.character(gene_meta$is_sex_chr)) == "true"
gene_meta$is_autosome <- tolower(as.character(gene_meta$is_autosome)) == "true"
gene_meta$is_mt       <- tolower(as.character(gene_meta$is_mt)) == "true"
gene_meta$is_icre     <- tolower(as.character(gene_meta$is_icre)) == "true"
gene_meta$is_ribo     <- tolower(as.character(gene_meta$is_ribo)) == "true"
rownames(gene_meta) <- gene_meta$gene

pb_meta <- read.csv(file.path(pb_dir, "pb_sample_meta.csv"), stringsAsFactors = FALSE, check.names = FALSE)

read_pb_mat <- function(fname) {
  df <- read.csv(file.path(pb_dir, fname), row.names = 1, check.names = FALSE, stringsAsFactors = FALSE)
  mat <- as.matrix(df)
  storage.mode(mat) <- "integer"
  # Exclude exogenous iCre from all DE count matrices
  keep_endog <- rownames(mat) != "iCre"
  mat[keep_endog, , drop = FALSE]
}

wb_mat <- read_pb_mat("pb_counts_wholebrain.csv")
l1_mat <- read_pb_mat("pb_counts_L1.csv")
l2_mat <- read_pb_mat("pb_counts_L2.csv")
cat(sprintf("  Loaded (excluding iCre): WB=%dx%d, L1=%dx%d, L2=%dx%d\n",
            nrow(wb_mat), ncol(wb_mat), nrow(l1_mat), ncol(l1_mat), nrow(l2_mat), ncol(l2_mat)))

# Helper: run edgeR QLF on a counts matrix with a 2-level factor (ref first, test second)
run_edger_qlf <- function(counts_mat, grp_factor, ct_label, ref_lvl = "Control_M", test_lvl = "Hemi_M") {
  grp_factor <- factor(as.character(grp_factor), levels = c(ref_lvl, test_lvl))
  y <- DGEList(counts = counts_mat, group = grp_factor)
  keep <- filterByExpr(y, group = grp_factor, min.count = 10, min.total.count = 15)
  if (sum(keep) < 50) {
    keep <- filterByExpr(y, group = grp_factor, min.count = 5, min.total.count = 10)
  }
  y <- y[keep, , keep.lib.sizes = FALSE]
  y <- calcNormFactors(y, method = "TMM")
  design <- model.matrix(~ grp_factor)
  y <- estimateDisp(y, design, robust = TRUE)
  fit <- glmQLFit(y, design, robust = TRUE)
  qlf <- glmQLFTest(fit, coef = 2)
  tab <- topTags(qlf, n = Inf, sort.by = "none")$table

  # Normalized CPM matrix
  cpm_mat <- cpm(y, normalized.lib.sizes = TRUE)
  ref_idx <- which(grp_factor == ref_lvl)
  tst_idx <- which(grp_factor == test_lvl)

  gm <- gene_meta[rownames(tab), , drop = FALSE]
  out <- data.frame(
    celltype    = ct_label,
    gene        = rownames(tab),
    gene_id     = gm$gene_id,
    chrom       = gm$chrom,
    is_sex_chr  = gm$is_sex_chr,
    is_autosome = gm$is_autosome,
    is_mt       = gm$is_mt,
    logFC       = tab$logFC,
    logCPM      = tab$logCPM,
    F           = tab$F,
    PValue      = tab$PValue,
    FDR         = tab$FDR,
    signed_stat = sign(tab$logFC) * (-log10(pmax(tab$PValue, 1e-300))),
    stringsAsFactors = FALSE
  )
  out[[paste0("mean_cpm_", ref_lvl)]]  <- round(rowMeans(cpm_mat[, ref_idx, drop = FALSE]), 4)
  out[[paste0("mean_cpm_", test_lvl)]] <- round(rowMeans(cpm_mat[, tst_idx, drop = FALSE]), 4)
  for (cn in colnames(cpm_mat)) {
    out[[paste0("cpm_", cn)]] <- round(cpm_mat[, cn], 4)
  }
  out <- out[order(out$PValue), ]
  list(table = out, kept_genes = rownames(tab), y = y, cpm_mat = cpm_mat)
}

# Helper: DESeq2 concordance on exact same kept genes
run_deseq2_conc <- function(counts_mat, kept_genes, grp_factor, ct_label) {
  sub_mat <- counts_mat[kept_genes, , drop = FALSE]
  coldata <- data.frame(
    row.names = colnames(sub_mat),
    group_clean = factor(as.character(grp_factor), levels = c("Control_M", "Hemi_M"))
  )
  dds <- DESeqDataSetFromMatrix(countData = sub_mat, colData = coldata, design = ~ group_clean)
  fit_used <- "parametric"
  dds_fit <- tryCatch(
    DESeq(dds, fitType = "parametric", quiet = TRUE),
    error = function(e) {
      fit_used <<- "local"
      tryCatch(
        DESeq(dds, fitType = "local", quiet = TRUE),
        error = function(e2) {
          fit_used <<- "mean"
          DESeq(dds, fitType = "mean", quiet = TRUE)
        }
      )
    }
  )
  res <- results(dds_fit, contrast = c("group_clean", "Hemi_M", "Control_M"))
  df <- as.data.frame(res)
  df$celltype <- ct_label
  df$gene <- rownames(df)
  df$fitType <- fit_used
  df <- df[, c("celltype", "gene", "baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj", "fitType")]
  df <- df[order(df$pvalue), ]
  df
}

# ==============================================================================
# Step 2A: Primary Same-Sex Pseudobulk DE (Hemi_M 2M vs Control_M 3M)
# ==============================================================================
cat("[2/5] Running primary same-sex edgeR-QLF & DESeq2 (Hemi_M vs Control_M)...\n")

# Whole brain
wb_m_mat <- wb_mat[, male_samples, drop = FALSE]
wb_m_grp <- pb_meta$group_clean[match(male_samples, pb_meta$pb_id)]
wb_res <- run_edger_qlf(wb_m_mat, wb_m_grp, "WholeBrain", "Control_M", "Hemi_M")
write.csv(wb_res$table, file.path(base_dir, "05_pseudobulk_edgeR_wholebrain_hemi_vs_ctrl.csv"),
          row.names = FALSE, fileEncoding = "UTF-8")
cat(sprintf("  WholeBrain: tested=%d, FDR<0.05=%d (up=%d, down=%d)\n",
            nrow(wb_res$table), sum(wb_res$table$FDR < 0.05),
            sum(wb_res$table$FDR < 0.05 & wb_res$table$logFC > 0),
            sum(wb_res$table$FDR < 0.05 & wb_res$table$logFC < 0)))

# Level-1 (12 lineages)
edger_l1_list <- list()
deseq_l1_list <- list()
sum_l1_rows <- list()

for (ct in l1_order) {
  cols_m <- paste0(male_samples, "__", ct)
  mat_m <- l1_mat[, cols_m, drop = FALSE]
  colnames(mat_m) <- male_samples
  grp_m <- pb_meta$group_clean[match(cols_m, pb_meta$pb_id)]

  er <- run_edger_qlf(mat_m, grp_m, ct, "Control_M", "Hemi_M")
  edger_l1_list[[ct]] <- er$table

  dr <- run_deseq2_conc(mat_m, er$kept_genes, grp_m, ct)
  deseq_l1_list[[ct]] <- dr

  mrg <- merge(er$table[, c("gene", "logFC", "PValue", "FDR", "is_sex_chr")],
               dr[, c("gene", "log2FoldChange", "pvalue", "padj")], by = "gene")
  sp_r <- suppressWarnings(cor(mrg$logFC, mrg$log2FoldChange, method = "spearman", use = "complete.obs"))

  e_fdr05 <- er$table$gene[er$table$FDR < 0.05]
  d_fdr05 <- dr$gene[!is.na(dr$padj) & dr$padj < 0.05]
  cons_05 <- length(intersect(e_fdr05, d_fdr05))

  zc_row <- er$table[er$table$gene == "Zc4h2", , drop = FALSE]
  zc_lfc <- if (nrow(zc_row) > 0) round(zc_row$logFC[1], 4) else NA_real_
  zc_p   <- if (nrow(zc_row) > 0) zc_row$PValue[1] else NA_real_
  zc_fdr <- if (nrow(zc_row) > 0) zc_row$FDR[1] else NA_real_

  sex_fp <- er$table[er$table$is_sex_chr & er$table$FDR < 0.05, , drop = FALSE]
  sex_canon_fp <- er$table[er$table$gene %in% sex_check_genes & er$table$FDR < 0.05, , drop = FALSE]

  sum_l1_rows[[ct]] <- data.frame(
    celltype = ct,
    n_tested = nrow(er$table),
    edgeR_FDR05_up   = sum(er$table$FDR < 0.05 & er$table$logFC > 0),
    edgeR_FDR05_down = sum(er$table$FDR < 0.05 & er$table$logFC < 0),
    edgeR_FDR10_up   = sum(er$table$FDR < 0.10 & er$table$logFC > 0),
    edgeR_FDR10_down = sum(er$table$FDR < 0.10 & er$table$logFC < 0),
    edgeR_P01_LFC05_up   = sum(er$table$PValue < 0.01 & er$table$logFC > 0.5),
    edgeR_P01_LFC05_down = sum(er$table$PValue < 0.01 & er$table$logFC < -0.5),
    DESeq2_FDR05_up   = sum(!is.na(dr$padj) & dr$padj < 0.05 & dr$log2FoldChange > 0),
    DESeq2_FDR05_down = sum(!is.na(dr$padj) & dr$padj < 0.05 & dr$log2FoldChange < 0),
    DESeq2_fitType    = dr$fitType[1],
    consensus_FDR05   = cons_05,
    spearman_r_logFC_edgeR_vs_DESeq2 = round(sp_r, 4),
    Zc4h2_logFC  = zc_lfc,
    Zc4h2_PValue = zc_p,
    Zc4h2_FDR    = zc_fdr,
    n_sex_chr_FDR05 = nrow(sex_fp),
    n_canon_XY_FDR05 = nrow(sex_canon_fp),
    canon_XY_FDR05_genes = paste(sex_canon_fp$gene, collapse = ","),
    stringsAsFactors = FALSE
  )
  cat(sprintf("  L1 %-23s: n=%5d | edgeR_05=%3d(+%d/-%d) | DESeq2_05=%3d | cons=%2d | r=%.3f | Zc4h2=%.2f(p=%.3g) | canonXY_05=%d\n",
              ct, nrow(er$table),
              sum(er$table$FDR < 0.05),
              sum(er$table$FDR < 0.05 & er$table$logFC > 0),
              sum(er$table$FDR < 0.05 & er$table$logFC < 0),
              length(d_fdr05), cons_05, sp_r,
              ifelse(is.na(zc_lfc), 0, zc_lfc), ifelse(is.na(zc_p), 1, zc_p), nrow(sex_canon_fp)))
}

edger_l1_df <- do.call(rbind, edger_l1_list)
deseq_l1_df <- do.call(rbind, deseq_l1_list)
sum_l1_df   <- do.call(rbind, sum_l1_rows)
write.csv(edger_l1_df, file.path(base_dir, "05_pseudobulk_edgeR_L1_hemi_vs_ctrl.csv"), row.names = FALSE, fileEncoding = "UTF-8")
write.csv(deseq_l1_df, file.path(base_dir, "05_pseudobulk_DESeq2_L1_hemi_vs_ctrl.csv"), row.names = FALSE, fileEncoding = "UTF-8")
write.csv(sum_l1_df,   file.path(base_dir, "05_de_summary_and_concordance_L1.csv"), row.names = FALSE, fileEncoding = "UTF-8")

# Level-2 (31 subtypes)
cat("[3/5] Running same-sex edgeR-QLF on 31 Level-2 subtypes...\n")
l2_cts <- unique(pb_meta$celltype[pb_meta$level == "L2"])
edger_l2_list <- list()
sum_l2_rows <- list()

for (ct in l2_cts) {
  cols_m <- paste0(male_samples, "__", ct)
  mat_m <- l2_mat[, cols_m, drop = FALSE]
  colnames(mat_m) <- male_samples
  grp_m <- pb_meta$group_clean[match(cols_m, pb_meta$pb_id)]

  er <- run_edger_qlf(mat_m, grp_m, ct, "Control_M", "Hemi_M")
  edger_l2_list[[ct]] <- er$table

  zc_row <- er$table[er$table$gene == "Zc4h2", , drop = FALSE]
  sum_l2_rows[[ct]] <- data.frame(
    celltype = ct,
    n_tested = nrow(er$table),
    edgeR_FDR05_up   = sum(er$table$FDR < 0.05 & er$table$logFC > 0),
    edgeR_FDR05_down = sum(er$table$FDR < 0.05 & er$table$logFC < 0),
    edgeR_FDR10_up   = sum(er$table$FDR < 0.10 & er$table$logFC > 0),
    edgeR_FDR10_down = sum(er$table$FDR < 0.10 & er$table$logFC < 0),
    edgeR_P01_LFC05_up   = sum(er$table$PValue < 0.01 & er$table$logFC > 0.5),
    edgeR_P01_LFC05_down = sum(er$table$PValue < 0.01 & er$table$logFC < -0.5),
    Zc4h2_logFC  = if (nrow(zc_row) > 0) round(zc_row$logFC[1], 4) else NA_real_,
    Zc4h2_PValue = if (nrow(zc_row) > 0) zc_row$PValue[1] else NA_real_,
    Zc4h2_FDR    = if (nrow(zc_row) > 0) zc_row$FDR[1] else NA_real_,
    top_gene     = er$table$gene[1],
    top_logFC    = round(er$table$logFC[1], 4),
    top_FDR      = er$table$FDR[1],
    stringsAsFactors = FALSE
  )
}
edger_l2_df <- do.call(rbind, edger_l2_list)
sum_l2_df   <- do.call(rbind, sum_l2_rows)
sum_l2_df   <- sum_l2_df[order(-(sum_l2_df$edgeR_FDR05_up + sum_l2_df$edgeR_FDR05_down),
                                -(sum_l2_df$edgeR_P01_LFC05_up + sum_l2_df$edgeR_P01_LFC05_down)), ]
write.csv(edger_l2_df, file.path(base_dir, "05_pseudobulk_edgeR_L2_hemi_vs_ctrl.csv"), row.names = FALSE, fileEncoding = "UTF-8")
write.csv(sum_l2_df,   file.path(base_dir, "05_de_summary_L2.csv"), row.names = FALSE, fileEncoding = "UTF-8")
cat(sprintf("  L2 complete: %d subtypes | total FDR<0.05 = %d\n",
            nrow(sum_l2_df), sum(sum_l2_df$edgeR_FDR05_up + sum_l2_df$edgeR_FDR05_down)))

# ==============================================================================
# Step 2B: Control Sensitivity (WT_1 vs ZC4H2_WT_1 vs ZC4H2_WT_2) & Autosomal PCA
# ==============================================================================
cat("[4/5] Running PCA & leave-one-control-out sensitivity checks...\n")

run_pb_pca <- function(mat_7, label, autosomal_only = TRUE) {
  if (autosomal_only) {
    keep_chr <- rownames(mat_7) %in% gene_meta$gene[gene_meta$is_autosome]
    mat_7 <- mat_7[keep_chr, , drop = FALSE]
  }
  y <- DGEList(counts = mat_7)
  keep <- filterByExpr(y, min.count = 10, min.total.count = 20)
  y <- y[keep, , keep.lib.sizes = FALSE]
  y <- calcNormFactors(y, method = "TMM")
  lcpm <- cpm(y, log = TRUE, prior.count = 2)
  vars <- apply(lcpm, 1, var)
  n_top <- min(1500, sum(vars > 0))
  top_g <- names(sort(vars, decreasing = TRUE))[seq_len(n_top)]
  pca <- prcomp(t(lcpm[top_g, , drop = FALSE]), center = TRUE, scale. = TRUE)
  pvar <- round(100 * (pca$sdev^2) / sum(pca$sdev^2), 2)

  smeta <- pb_meta[pb_meta$level == "WholeBrain", ]
  smeta <- smeta[match(colnames(mat_7), smeta$sample_id), ]
  data.frame(
    panel = label,
    gene_set = ifelse(autosomal_only, "Autosomal_top1500", "AllEndog_top1500"),
    sample_id = colnames(mat_7),
    group_clean = smeta$group_clean,
    control_sub = smeta$control_sub,
    sex = smeta$sex,
    genotype = smeta$genotype,
    lane_batch = smeta$lane_batch,
    PC1 = round(pca$x[, 1], 4),
    PC2 = round(pca$x[, 2], 4),
    PC3 = round(pca$x[, 3], 4),
    PC1_var_pct = pvar[1],
    PC2_var_pct = pvar[2],
    PC3_var_pct = pvar[3],
    n_genes_used = n_top,
    stringsAsFactors = FALSE
  )
}

pca_list <- list()
pca_list[["WB_auto"]] <- run_pb_pca(wb_mat[, all_samples, drop = FALSE], "WholeBrain", TRUE)
pca_list[["WB_all"]]  <- run_pb_pca(wb_mat[, all_samples, drop = FALSE], "WholeBrain_AllGenes", FALSE)
for (ct in c("Cortical_ExN", "Subcortical_Maturing_N", "Telencephalic_GABA", "Striatal_MSN")) {
  cols7 <- paste0(all_samples, "__", ct)
  m7 <- l1_mat[, cols7, drop = FALSE]
  colnames(m7) <- all_samples
  pca_list[[ct]] <- run_pb_pca(m7, ct, TRUE)
}
pca_df <- do.call(rbind, pca_list)
write.csv(pca_df, file.path(base_dir, "05_pseudobulk_pca_coords.csv"), row.names = FALSE, fileEncoding = "UTF-8")

# Leave-one-control-out sensitivity per L1
sens_rows <- list()
no_wt1_s  <- c("ZC4H2_WT_1", "ZC4H2_WT_2", "ZC4H2_hemi_2", "ZC4H2_hemi_3")
fl_only_s <- c("WT_1", "ZC4H2_WT_2", "ZC4H2_hemi_2", "ZC4H2_hemi_3")

for (ct in l1_order) {
  full_df <- edger_l1_list[[ct]]

  # Subset 1: no_WT1
  c1 <- paste0(no_wt1_s, "__", ct)
  m1 <- l1_mat[, c1, drop = FALSE]; colnames(m1) <- no_wt1_s
  g1 <- c("Control_M", "Control_M", "Hemi_M", "Hemi_M")
  e1 <- run_edger_qlf(m1, g1, ct, "Control_M", "Hemi_M")$table

  # Subset 2: fl_only
  c2 <- paste0(fl_only_s, "__", ct)
  m2 <- l1_mat[, c2, drop = FALSE]; colnames(m2) <- fl_only_s
  g2 <- c("Control_M", "Control_M", "Hemi_M", "Hemi_M")
  e2 <- run_edger_qlf(m2, g2, ct, "Control_M", "Hemi_M")$table

  # Direct WT_1 vs other controls logCPM difference (using full male TMM logCPM)
  cm <- paste0(ctrl_samples, "__", ct)
  mc <- l1_mat[, cm, drop = FALSE]; colnames(mc) <- ctrl_samples
  yc <- DGEList(counts = mc)
  kc <- filterByExpr(yc, min.count = 10, min.total.count = 15)
  yc <- yc[kc, , keep.lib.sizes = FALSE]
  yc <- calcNormFactors(yc, method = "TMM")
  lc_ctrl <- cpm(yc, log = TRUE, prior.count = 2)
  wt1_diff <- lc_ctrl[, "WT_1"] - rowMeans(lc_ctrl[, c("ZC4H2_WT_1", "ZC4H2_WT_2"), drop = FALSE])
  wt1_top_df <- sort(abs(wt1_diff), decreasing = TRUE)
  top_disc_genes <- paste(names(wt1_top_df)[seq_len(min(5, length(wt1_top_df)))], collapse = ",")

  # Merge correlations
  m_n1 <- merge(full_df[, c("gene", "logFC", "PValue")], e1[, c("gene", "logFC")], by = "gene", suffixes = c("_full", "_noWT1"))
  m_fl <- merge(full_df[, c("gene", "logFC", "PValue")], e2[, c("gene", "logFC")], by = "gene", suffixes = c("_full", "_flOnly"))

  r_n1_all <- suppressWarnings(cor(m_n1$logFC_full, m_n1$logFC_noWT1, method = "spearman"))
  r_fl_all <- suppressWarnings(cor(m_fl$logFC_full, m_fl$logFC_flOnly, method = "spearman"))

  sub_n1 <- m_n1[m_n1$PValue < 0.05, , drop = FALSE]
  sub_fl <- m_fl[m_fl$PValue < 0.05, , drop = FALSE]
  r_n1_p05 <- if (nrow(sub_n1) >= 10) suppressWarnings(cor(sub_n1$logFC_full, sub_n1$logFC_noWT1, method = "spearman")) else NA_real_
  r_fl_p05 <- if (nrow(sub_fl) >= 10) suppressWarnings(cor(sub_fl$logFC_full, sub_fl$logFC_flOnly, method = "spearman")) else NA_real_

  zc_wt1_lfc <- if ("Zc4h2" %in% names(wt1_diff)) round(unname(wt1_diff["Zc4h2"]), 4) else NA_real_
  sens_rows[[ct]] <- data.frame(
    celltype = ct,
    r_all_noWT1_vs_full  = round(r_n1_all, 4),
    r_p05_noWT1_vs_full  = round(r_n1_p05, 4),
    r_all_flOnly_vs_full = round(r_fl_all, 4),
    r_p05_flOnly_vs_full = round(r_fl_p05, 4),
    n_p05_full = nrow(sub_n1),
    noWT1_FDR05 = sum(e1$FDR < 0.05),
    flOnly_FDR05 = sum(e2$FDR < 0.05),
    max_abs_log2FC_WT1_vs_otherCtrl = round(max(abs(wt1_diff)), 3),
    median_abs_log2FC_WT1_vs_otherCtrl = round(median(abs(wt1_diff)), 4),
    Zc4h2_log2FC_WT1_vs_otherCtrl = zc_wt1_lfc,
    top5_WT1_discordant_genes = top_disc_genes,
    stringsAsFactors = FALSE
  )
  cat(sprintf("  Sens %-23s: r_noWT1=%.3f (p05=%.3f) | r_flOnly=%.3f (p05=%.3f) | med|WT1|=%.3f | Zc4h2_WT1=%.2f\n",
              ct, r_n1_all, ifelse(is.na(r_n1_p05), 0, r_n1_p05),
              r_fl_all, ifelse(is.na(r_fl_p05), 0, r_fl_p05),
              median(abs(wt1_diff)), ifelse(is.na(zc_wt1_lfc), 0, zc_wt1_lfc)))
}
sens_df <- do.call(rbind, sens_rows)
write.csv(sens_df, file.path(base_dir, "05_control_sensitivity_summary.csv"), row.names = FALSE, fileEncoding = "UTF-8")

# ==============================================================================
# Step 2C: Hete_F (2F) Autosomal Dosage Module (strictly autosomes before TMM!)
# ==============================================================================
cat("[5/5] Running Hete_F vs Control_M autosomal dosage module...\n")
auto_genes <- gene_meta$gene[gene_meta$is_autosome]
hf_samples <- c(ctrl_samples, hete_samples)
hf_de_list <- list()
hf_sum_rows <- list()

for (ct in l1_order) {
  # Subset to AUTOSOMES ONLY before TMM and edgeR
  cols_hf <- paste0(hf_samples, "__", ct)
  mat_hf <- l1_mat[rownames(l1_mat) %in% auto_genes, cols_hf, drop = FALSE]
  colnames(mat_hf) <- hf_samples
  grp_hf <- c("Control_M", "Control_M", "Control_M", "Hete_F", "Hete_F")
  ehf <- run_edger_qlf(mat_hf, grp_hf, ct, "Control_M", "Hete_F")$table
  hf_de_list[[ct]] <- ehf

  # Also run autosomal Hemi_M vs Control_M for apples-to-apples dosage comparison
  cols_hm <- paste0(male_samples, "__", ct)
  mat_hm <- l1_mat[rownames(l1_mat) %in% auto_genes, cols_hm, drop = FALSE]
  colnames(mat_hm) <- male_samples
  grp_hm <- c("Control_M", "Control_M", "Control_M", "Hemi_M", "Hemi_M")
  ehm <- run_edger_qlf(mat_hm, grp_hm, ct, "Control_M", "Hemi_M")$table

  mrg <- merge(
    ehm[, c("gene", "logFC", "PValue", "FDR")],
    ehf[, c("gene", "logFC", "PValue", "FDR")],
    by = "gene", suffixes = c("_HemiM", "_HeteF")
  )
  r_all <- suppressWarnings(cor(mrg$logFC_HemiM, mrg$logFC_HeteF, method = "spearman"))
  sub_p <- mrg[mrg$PValue_HemiM < 0.05, , drop = FALSE]
  if (nrow(sub_p) >= 10) {
    r_p05 <- suppressWarnings(cor(sub_p$logFC_HemiM, sub_p$logFC_HeteF, method = "spearman"))
    fit_lm <- lm(logFC_HeteF ~ logFC_HemiM, data = sub_p)
    slope <- unname(coef(fit_lm)[2])
    dir_conc <- 100.0 * mean(sign(sub_p$logFC_HemiM) == sign(sub_p$logFC_HeteF))
  } else {
    r_p05 <- NA_real_; slope <- NA_real_; dir_conc <- NA_real_
  }

  hf_sum_rows[[ct]] <- data.frame(
    celltype = ct,
    n_autosomal_tested = nrow(mrg),
    HeteF_FDR05_up   = sum(ehf$FDR < 0.05 & ehf$logFC > 0),
    HeteF_FDR05_down = sum(ehf$FDR < 0.05 & ehf$logFC < 0),
    HemiM_auto_P05_n = nrow(sub_p),
    spearman_r_all   = round(r_all, 4),
    spearman_r_HemiP05 = round(r_p05, 4),
    ols_slope_HeteF_on_HemiM = round(slope, 4),
    pct_direction_concordant_HemiP05 = round(dir_conc, 2),
    stringsAsFactors = FALSE
  )
  cat(sprintf("  HeteF %-22s: n_auto=%5d | HeteF_05=%3d | r_all=%.3f | r_p05=%.3f | slope=%.3f | conc=%.1f%%\n",
              ct, nrow(mrg), sum(ehf$FDR < 0.05), r_all,
              ifelse(is.na(r_p05), 0, r_p05),
              ifelse(is.na(slope), 0, slope),
              ifelse(is.na(dir_conc), 0, dir_conc)))
}

hf_de_df  <- do.call(rbind, hf_de_list)
hf_sum_df <- do.call(rbind, hf_sum_rows)
write.csv(hf_de_df,  file.path(base_dir, "05_pseudobulk_edgeR_L1_heteF_vs_ctrlM_autosomal.csv"), row.names = FALSE, fileEncoding = "UTF-8")
write.csv(hf_sum_df, file.path(base_dir, "05_heteF_dosage_concordance_L1.csv"), row.names = FALSE, fileEncoding = "UTF-8")

cat("DONE Stage 5B R Pseudobulk DE.\n")
