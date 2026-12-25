# Stage 5 Supplement: lane_batch-adjusted Pseudobulk DE sensitivity analysis
# Model A (primary male n=5): ~ lane_batch + group_clean  (Control_M ref, Hemi_M coef)
# Model B (7-sample autosomal n=7): ~ lane_batch + group_clean (uses hete_1/hete_2 as extra batch bridge!)

suppressPackageStartupMessages({
  library(edgeR)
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
all_samples  <- c(male_samples, "ZC4H2_hete_1", "ZC4H2_hete_2")
key_flags <- c(
  "Zkscan3", "Atp6v0c", "Bsg", "Igfbpl1", "Elfn1", "Actb", "Actg1", "Tubb5",
  "Rnf220", "Gria1", "Hs6st2", "Pbx3", "Unc5d", "Slit2", "Lef1", "Sox5",
  "Kcnq5", "Grik3", "Fstl4", "Dlgap2", "Ryr2", "Pecam1", "Zc4h2"
)

cat("[1/4] Loading pseudobulk count matrices & unadjusted Stage 5 tables...\n")
gene_meta <- read.csv(file.path(pb_dir, "gene_metadata.csv"), stringsAsFactors = FALSE)
gene_meta$is_autosome <- tolower(as.character(gene_meta$is_autosome)) == "true"
gene_meta$is_sex_chr  <- tolower(as.character(gene_meta$is_sex_chr)) == "true"
rownames(gene_meta) <- gene_meta$gene

pb_meta <- read.csv(file.path(pb_dir, "pb_sample_meta.csv"), stringsAsFactors = FALSE)
unadj_l1 <- read.csv(file.path(base_dir, "05_pseudobulk_edgeR_L1_hemi_vs_ctrl.csv"), stringsAsFactors = FALSE)
unadj_l2 <- read.csv(file.path(base_dir, "05_pseudobulk_edgeR_L2_hemi_vs_ctrl.csv"), stringsAsFactors = FALSE)

read_pb_mat <- function(fname) {
  df <- read.csv(file.path(pb_dir, fname), row.names = 1, check.names = FALSE, stringsAsFactors = FALSE)
  mat <- as.matrix(df)
  storage.mode(mat) <- "integer"
  mat[rownames(mat) != "iCre", , drop = FALSE]
}
l1_mat <- read_pb_mat("pb_counts_L1.csv")
l2_mat <- read_pb_mat("pb_counts_L2.csv")
auto_genes <- gene_meta$gene[gene_meta$is_autosome]

run_batch_edger <- function(counts_mat, meta_sub, ct_label, autosomes_only = FALSE) {
  if (autosomes_only) {
    counts_mat <- counts_mat[rownames(counts_mat) %in% auto_genes, , drop = FALSE]
  }
  grp <- factor(meta_sub$group_clean, levels = unique(c("Control_M", "Hemi_M", intersect("Hete_F", meta_sub$group_clean))))
  bat <- factor(meta_sub$lane_batch, levels = c("L003-L005", "L002-L004"))
  y <- DGEList(counts = counts_mat, group = grp)
  keep <- filterByExpr(y, group = grp, min.count = 10, min.total.count = 15)
  if (sum(keep) < 50) {
    keep <- filterByExpr(y, group = grp, min.count = 5, min.total.count = 10)
  }
  y <- y[keep, , keep.lib.sizes = FALSE]
  y <- calcNormFactors(y, method = "TMM")
  design <- model.matrix(~ bat + grp)
  coef_name <- grep("^grpHemi_M$", colnames(design), value = TRUE)
  stopifnot(length(coef_name) == 1)
  y <- estimateDisp(y, design, robust = TRUE)
  fit <- glmQLFit(y, design, robust = TRUE)
  qlf <- glmQLFTest(fit, coef = coef_name)
  tab <- topTags(qlf, n = Inf, sort.by = "none")$table
  gm <- gene_meta[rownames(tab), , drop = FALSE]
  out <- data.frame(
    celltype    = ct_label,
    gene        = rownames(tab),
    chrom       = gm$chrom,
    is_autosome = gm$is_autosome,
    is_sex_chr  = gm$is_sex_chr,
    logFC       = tab$logFC,
    logCPM      = tab$logCPM,
    F           = tab$F,
    PValue      = tab$PValue,
    FDR         = tab$FDR,
    stringsAsFactors = FALSE
  )
  out[order(out$PValue), ]
}

cat("[2/4] Running Model A (male n=5) & Model B (7-sample autosomal) on 12 L1 lineages...\n")
wb_meta_all <- pb_meta[pb_meta$level == "WholeBrain", ]
meta_5 <- wb_meta_all[match(male_samples, wb_meta_all$sample_id), ]
meta_7 <- wb_meta_all[match(all_samples,  wb_meta_all$sample_id), ]

b5_l1_list <- list()
b7_l1_list <- list()
sum_rows   <- list()
robust_list <- list()

for (ct in l1_order) {
  c5 <- paste0(male_samples, "__", ct)
  m5 <- l1_mat[, c5, drop = FALSE]; colnames(m5) <- male_samples
  r5 <- run_batch_edger(m5, meta_5, ct, autosomes_only = FALSE)
  b5_l1_list[[ct]] <- r5

  c7 <- paste0(all_samples, "__", ct)
  m7 <- l1_mat[, c7, drop = FALSE]; colnames(m7) <- all_samples
  r7 <- run_batch_edger(m7, meta_7, ct, autosomes_only = TRUE)
  b7_l1_list[[ct]] <- r7

  u_sub <- unadj_l1[unadj_l1$celltype == ct, c("gene", "chrom", "is_autosome", "logFC", "PValue", "FDR")]
  colnames(u_sub)[4:6] <- c("unadj_logFC", "unadj_PValue", "unadj_FDR")
  r5_sub <- r5[, c("gene", "logFC", "PValue", "FDR")]; colnames(r5_sub)[2:4] <- c("batch5_logFC", "batch5_PValue", "batch5_FDR")
  r7_sub <- r7[, c("gene", "logFC", "PValue", "FDR")]; colnames(r7_sub)[2:4] <- c("batch7_auto_logFC", "batch7_auto_PValue", "batch7_auto_FDR")

  mrg <- u_sub %>% inner_join(r5_sub, by = "gene") %>% left_join(r7_sub, by = "gene")
  sp5 <- suppressWarnings(cor(mrg$unadj_logFC, mrg$batch5_logFC, method = "spearman"))
  sp7 <- suppressWarnings(cor(mrg$unadj_logFC, mrg$batch7_auto_logFC, method = "spearman", use = "complete.obs"))

  rob_mk <- (mrg$unadj_PValue < 0.05) & (mrg$batch5_PValue < 0.05) & (sign(mrg$unadj_logFC) == sign(mrg$batch5_logFC))
  rob7_mk <- rob_mk & !is.na(mrg$batch7_auto_PValue) & (mrg$batch7_auto_PValue < 0.05) & (sign(mrg$unadj_logFC) == sign(mrg$batch7_auto_logFC))

  sum_rows[[ct]] <- data.frame(
    level = "L1",
    celltype = ct,
    n_tested_batch5 = nrow(r5),
    unadj_FDR05 = sum(u_sub$unadj_FDR < 0.05),
    batch5_FDR05 = sum(r5$FDR < 0.05),
    batch7_auto_FDR05 = sum(r7$FDR < 0.05),
    unadj_P05_LFC05 = sum(u_sub$unadj_PValue < 0.05 & abs(u_sub$unadj_logFC) > 0.5),
    batch5_P05_LFC05 = sum(r5$PValue < 0.05 & abs(r5$logFC) > 0.5),
    batch7_P05_LFC05 = sum(r7$PValue < 0.05 & abs(r7$logFC) > 0.5),
    spearman_unadj_vs_batch5 = round(sp5, 4),
    spearman_unadj_vs_batch7 = round(sp7, 4),
    n_robust_both_P05 = sum(rob_mk),
    n_robust_all3_P05 = sum(rob7_mk),
    stringsAsFactors = FALSE
  )

  # Collect robust genes (keep all batch-robust passing either key flag or |unadj_logFC|>0.3 & batch5_P<0.05)
  rob_df <- mrg[rob_mk, , drop = FALSE]
  if (nrow(rob_df) > 0) {
    rob_df <- cbind(level = "L1", celltype = ct, rob_df, stringsAsFactors = FALSE)
    rob_df$is_key_thesis_or_mech <- rob_df$gene %in% key_flags
    rob_df$concordant_batch7_P05 <- (!is.na(rob_df$batch7_auto_PValue)) & (rob_df$batch7_auto_PValue < 0.05) & (sign(rob_df$unadj_logFC) == sign(rob_df$batch7_auto_logFC))
    robust_list[[paste0("L1_", ct)]] <- rob_df
  }
  cat(sprintf("  L1 %-23s: FDR05 unadj=%3d | b5=%3d | b7=%3d | r_b5=%.3f | r_b7=%.3f | rob_P05=%4d | rob3=%4d\n",
              ct, sum(u_sub$unadj_FDR < 0.05), sum(r5$FDR < 0.05), sum(r7$FDR < 0.05),
              sp5, sp7, sum(rob_mk), sum(rob7_mk)))
}

cat("[3/4] Running Model A on all 31 L2 subtypes (+ Model B on key L2 subtypes)...\n")
l2_cts <- unique(pb_meta$celltype[pb_meta$level == "L2"])
key_l2_b7 <- c("Thal_Relay_Rnf220", "Endothelial_Pericyte", "ExN_L2_4_IT_Mef2c", "ExN_L2_3_IT", "Astrocyte_Glioblast")
b5_l2_list <- list()

for (ct in l2_cts) {
  c5 <- paste0(male_samples, "__", ct)
  m5 <- l2_mat[, c5, drop = FALSE]; colnames(m5) <- male_samples
  r5 <- run_batch_edger(m5, meta_5, ct, autosomes_only = FALSE)
  b5_l2_list[[ct]] <- r5

  if (ct %in% key_l2_b7) {
    c7 <- paste0(all_samples, "__", ct)
    m7 <- l2_mat[, c7, drop = FALSE]; colnames(m7) <- all_samples
    r7 <- run_batch_edger(m7, meta_7, ct, autosomes_only = TRUE)
    u_sub <- unadj_l2[unadj_l2$celltype == ct, c("gene", "chrom", "is_autosome", "logFC", "PValue", "FDR")]
    colnames(u_sub)[4:6] <- c("unadj_logFC", "unadj_PValue", "unadj_FDR")
    r5_sub <- r5[, c("gene", "logFC", "PValue", "FDR")]; colnames(r5_sub)[2:4] <- c("batch5_logFC", "batch5_PValue", "batch5_FDR")
    r7_sub <- r7[, c("gene", "logFC", "PValue", "FDR")]; colnames(r7_sub)[2:4] <- c("batch7_auto_logFC", "batch7_auto_PValue", "batch7_auto_FDR")
    mrg <- u_sub %>% inner_join(r5_sub, by = "gene") %>% left_join(r7_sub, by = "gene")
    sp5 <- suppressWarnings(cor(mrg$unadj_logFC, mrg$batch5_logFC, method = "spearman"))
    sp7 <- suppressWarnings(cor(mrg$unadj_logFC, mrg$batch7_auto_logFC, method = "spearman", use = "complete.obs"))
    rob_mk <- (mrg$unadj_PValue < 0.05) & (mrg$batch5_PValue < 0.05) & (sign(mrg$unadj_logFC) == sign(mrg$batch5_logFC))
    rob7_mk <- rob_mk & !is.na(mrg$batch7_auto_PValue) & (mrg$batch7_auto_PValue < 0.05) & (sign(mrg$unadj_logFC) == sign(mrg$batch7_auto_logFC))
    sum_rows[[paste0("L2_", ct)]] <- data.frame(
      level = "L2",
      celltype = ct,
      n_tested_batch5 = nrow(r5),
      unadj_FDR05 = sum(u_sub$unadj_FDR < 0.05),
      batch5_FDR05 = sum(r5$FDR < 0.05),
      batch7_auto_FDR05 = sum(r7$FDR < 0.05),
      unadj_P05_LFC05 = sum(u_sub$unadj_PValue < 0.05 & abs(u_sub$unadj_logFC) > 0.5),
      batch5_P05_LFC05 = sum(r5$PValue < 0.05 & abs(r5$logFC) > 0.5),
      batch7_P05_LFC05 = sum(r7$PValue < 0.05 & abs(r7$logFC) > 0.5),
      spearman_unadj_vs_batch5 = round(sp5, 4),
      spearman_unadj_vs_batch7 = round(sp7, 4),
      n_robust_both_P05 = sum(rob_mk),
      n_robust_all3_P05 = sum(rob7_mk),
      stringsAsFactors = FALSE
    )
    if (ct == "Thal_Relay_Rnf220") {
      rob_df <- mrg[rob_mk, , drop = FALSE]
      rob_df <- cbind(level = "L2", celltype = ct, rob_df, stringsAsFactors = FALSE)
      rob_df$is_key_thesis_or_mech <- rob_df$gene %in% key_flags
      rob_df$concordant_batch7_P05 <- (!is.na(rob_df$batch7_auto_PValue)) & (rob_df$batch7_auto_PValue < 0.05) & (sign(rob_df$unadj_logFC) == sign(rob_df$batch7_auto_logFC))
      robust_list[[paste0("L2_", ct)]] <- rob_df
    }
    cat(sprintf("  L2 %-23s: FDR05 unadj=%3d | b5=%3d | b7=%3d | r_b5=%.3f | r_b7=%.3f | rob_P05=%4d | rob3=%4d\n",
                ct, sum(u_sub$unadj_FDR < 0.05), sum(r5$FDR < 0.05), sum(r7$FDR < 0.05),
                sp5, sp7, sum(rob_mk), sum(rob7_mk)))
  }
}

cat("[4/4] Saving lane_batch sensitivity outputs...\n")
write.csv(do.call(rbind, b5_l1_list), file.path(base_dir, "05_lane_batch_adjusted_L1_hemi_vs_ctrl.csv"), row.names = FALSE, fileEncoding = "UTF-8")
write.csv(do.call(rbind, b5_l2_list), file.path(base_dir, "05_lane_batch_adjusted_L2_hemi_vs_ctrl.csv"), row.names = FALSE, fileEncoding = "UTF-8")
write.csv(do.call(rbind, sum_rows),   file.path(base_dir, "05_lane_batch_sensitivity_summary.csv"),      row.names = FALSE, fileEncoding = "UTF-8")

rob_all <- do.call(rbind, robust_list)
rob_all <- rob_all[order(-as.integer(rob_all$is_key_thesis_or_mech),
                         -as.integer(rob_all$concordant_batch7_P05),
                         rob_all$batch5_PValue), ]
write.csv(rob_all, file.path(base_dir, "05_high_confidence_batch_robust_DEGs.csv"), row.names = FALSE, fileEncoding = "UTF-8")
cat(sprintf("  Saved 05_high_confidence_batch_robust_DEGs.csv (%d rows; %d key thesis/mech hits)\n",
            nrow(rob_all), sum(rob_all$is_key_thesis_or_mech)))
cat("DONE Stage 5 lane_batch sensitivity.\n")
