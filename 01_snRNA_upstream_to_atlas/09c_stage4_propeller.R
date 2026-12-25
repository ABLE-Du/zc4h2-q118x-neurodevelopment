# Stage 4C: Sample-level cell-type proportion testing via speckle::propeller
# Primary same-sex comparison: Hemi_M (n=2 males) vs Control_M (n=3 males)
# Secondary exploratory 3-group test: Control_M, Hemi_M, Hete_F (n=7)

suppressPackageStartupMessages({
  library(speckle)
  library(limma)
  library(ggplot2)
  library(dplyr)
  library(tidyr)
})

in_csv  <- "F:/ZC4H2项目/analysis/results/stage4_annotation/cell_metadata_annotated.csv"
out_dir <- "F:/ZC4H2项目/analysis/results/stage4_annotation"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

cat("[1/4] Reading annotated metadata:", in_csv, "\n")
meta <- read.csv(in_csv, stringsAsFactors = FALSE, check.names = FALSE)
cat("  Total nuclei:", nrow(meta), "\n")

l1_order <- c(
  "Cortical_ExN",
  "Subcortical_ExN_Mod",
  "Subcortical_Maturing_N",
  "Telencephalic_GABA",
  "Striatal_MSN",
  "Subcortical_GABA",
  "Cerebellar_Lineage",
  "Radial_Glia_Astro",
  "OPC_Oligo",
  "Choroid_Ependymal",
  "Microglia_Immune",
  "Vascular_Meningeal"
)

l1_palette <- c(
  "Cortical_ExN"           = "#1f77b4",
  "Subcortical_ExN_Mod"    = "#17becf",
  "Subcortical_Maturing_N" = "#98c1d9",
  "Telencephalic_GABA"     = "#d62728",
  "Striatal_MSN"           = "#ff7f0e",
  "Subcortical_GABA"       = "#e377c2",
  "Cerebellar_Lineage"     = "#9467bd",
  "Radial_Glia_Astro"      = "#2ca02c",
  "OPC_Oligo"              = "#bcbd22",
  "Choroid_Ependymal"      = "#8c564b",
  "Microglia_Immune"       = "#ff1493",
  "Vascular_Meningeal"     = "#4d4d4d"
)

sample_order <- c(
  "ZC4H2_WT_1", "WT_1", "ZC4H2_WT_2",
  "ZC4H2_hemi_2", "ZC4H2_hemi_3",
  "ZC4H2_hete_1", "ZC4H2_hete_2"
)

# Helper to compute sample-level percent table and enrich propeller output
calc_sample_pct <- function(df_sub, cl_col) {
  tab <- table(df_sub$sample_id, df_sub[[cl_col]])
  pct <- 100.0 * sweep(as.matrix(tab), 1, rowSums(tab), "/")
  as.data.frame.matrix(pct)
}

run_2group_propeller <- function(df_sub, cl_col, out_csv, label_str) {
  cat(sprintf("  Running propeller (%s: Hemi_M n=2 vs Control_M n=3, transform=logit)...\n", label_str))
  # Check clusters present across samples
  tab <- table(df_sub[[cl_col]], df_sub$sample_id)
  n_pos_ctrl <- rowSums(tab[, c("ZC4H2_WT_1", "WT_1", "ZC4H2_WT_2"), drop = FALSE] > 0)
  n_pos_hemi <- rowSums(tab[, c("ZC4H2_hemi_2", "ZC4H2_hemi_3"), drop = FALSE] > 0)
  kept_cl <- names(which((n_pos_ctrl + n_pos_hemi) >= 2))
  dropped_cl <- setdiff(rownames(tab), kept_cl)
  if (length(dropped_cl) > 0) {
    cat(sprintf("    Note: %d rare clusters with <2 positive samples excluded from test: %s\n",
                length(dropped_cl), paste(dropped_cl, collapse = ", ")))
  }

  # Use full sample totals for proportions by passing full df_sub and using getTransformedProps + lmFit
  # If no clusters dropped, run propeller() directly; else run propeller.ttest() on kept clusters
  # so total cell denominators remain exact across all nuclei!
  if (length(dropped_cl) == 0) {
    res <- propeller(
      clusters = df_sub[[cl_col]],
      sample = df_sub$sample_id,
      group = df_sub$group_clean,
      transform = "logit"
    )
  } else {
    props <- getTransformedProps(
      clusters = df_sub[[cl_col]],
      sample = df_sub$sample_id,
      transform = "logit"
    )
    sample_grp <- df_sub %>%
      distinct(sample_id, group_clean) %>%
      arrange(match(sample_id, colnames(props$Proportions)))
    grp <- factor(sample_grp$group_clean, levels = c("Control_M", "Hemi_M"))
    design <- model.matrix(~ 0 + grp)
    colnames(design) <- levels(grp)
    contrast <- makeContrasts(Hemi_M - Control_M, levels = design)
    props_kept <- list(
      Counts = props$Counts[kept_cl, , drop = FALSE],
      TransformedProps = props$TransformedProps[kept_cl, , drop = FALSE],
      Proportions = props$Proportions[kept_cl, , drop = FALSE]
    )
    res <- propeller.ttest(
      prop.list = props_kept,
      design = design,
      contrasts = contrast,
      robust = TRUE,
      trend = FALSE,
      sort = TRUE
    )
  }

  res <- as.data.frame(res)
  res$celltype <- rownames(res)
  # Attach exact per-sample % and log2(Hemi/Control) with small pseudocount
  pct_mat <- calc_sample_pct(df_sub, cl_col)
  ctrl_s <- c("ZC4H2_WT_1", "WT_1", "ZC4H2_WT_2")
  hemi_s <- c("ZC4H2_hemi_2", "ZC4H2_hemi_3")
  for (s in c(ctrl_s, hemi_s)) {
    res[[paste0("pct_", s)]] <- round(as.numeric(pct_mat[s, res$celltype]), 4)
  }
  res$mean_Control_M_pct <- round(rowMeans(res[, paste0("pct_", ctrl_s), drop = FALSE]), 4)
  res$mean_Hemi_M_pct    <- round(rowMeans(res[, paste0("pct_", hemi_s), drop = FALSE]), 4)
  res$diff_Hemi_minus_Ctrl_pct <- round(res$mean_Hemi_M_pct - res$mean_Control_M_pct, 4)
  res$log2FC_Hemi_vs_Ctrl <- round(log2((res$mean_Hemi_M_pct + 0.01) / (res$mean_Control_M_pct + 0.01)), 4)

  # Reorder columns nicely
  front <- c("celltype", "mean_Control_M_pct", "mean_Hemi_M_pct", "diff_Hemi_minus_Ctrl_pct", "log2FC_Hemi_vs_Ctrl")
  rest <- setdiff(colnames(res), front)
  res <- res[, c(front, rest)]

  # Re-sort by P.Value ascending
  if ("P.Value" %in% colnames(res)) {
    res <- res[order(res$P.Value), ]
  }
  write.csv(res, out_csv, row.names = FALSE, fileEncoding = "UTF-8")
  cat(sprintf("    Saved %s (%d tested clusters)\n", out_csv, nrow(res)))
  return(res)
}

cat("[2/4] Running primary same-sex propeller tests (Hemi_M vs Control_M)...\n")
meta_m <- meta %>% filter(group_clean %in% c("Control_M", "Hemi_M"))
meta_m$group_clean <- factor(meta_m$group_clean, levels = c("Control_M", "Hemi_M"))

res_l1 <- run_2group_propeller(
  meta_m, "celltype_L1",
  file.path(out_dir, "04_propeller_L1_hemi_vs_ctrl.csv"),
  "L1"
)
res_l2 <- run_2group_propeller(
  meta_m, "celltype_L2",
  file.path(out_dir, "04_propeller_L2_hemi_vs_ctrl.csv"),
  "L2"
)

cat("[3/4] Running exploratory 3-group propeller test (Control_M, Hemi_M, Hete_F)...\n")
meta$group_clean <- factor(meta$group_clean, levels = c("Control_M", "Hemi_M", "Hete_F"))
res_3g <- propeller(
  clusters = meta$celltype_L1,
  sample = meta$sample_id,
  group = meta$group_clean,
  transform = "logit"
)
res_3g <- as.data.frame(res_3g)
res_3g$celltype <- rownames(res_3g)
pct_all <- calc_sample_pct(meta, "celltype_L1")
for (s in sample_order) {
  res_3g[[paste0("pct_", s)]] <- round(as.numeric(pct_all[s, res_3g$celltype]), 4)
}
res_3g$mean_Control_M_pct <- round(rowMeans(res_3g[, paste0("pct_", c("ZC4H2_WT_1", "WT_1", "ZC4H2_WT_2"))]), 4)
res_3g$mean_Hemi_M_pct    <- round(rowMeans(res_3g[, paste0("pct_", c("ZC4H2_hemi_2", "ZC4H2_hemi_3"))]), 4)
res_3g$mean_Hete_F_pct    <- round(rowMeans(res_3g[, paste0("pct_", c("ZC4H2_hete_1", "ZC4H2_hete_2"))]), 4)
front3 <- c("celltype", "mean_Control_M_pct", "mean_Hemi_M_pct", "mean_Hete_F_pct")
res_3g <- res_3g[, c(front3, setdiff(colnames(res_3g), front3))]
if ("P.Value" %in% colnames(res_3g)) {
  res_3g <- res_3g[order(res_3g$P.Value), ]
}
out_3g <- file.path(out_dir, "04_propeller_L1_3group.csv")
write.csv(res_3g, out_3g, row.names = FALSE, fileEncoding = "UTF-8")
cat("  Saved", out_3g, "\n")

cat("[4/4] Plotting 04_propeller_effect_sizes.png/.pdf...\n")
# Build long sample-level proportion dataframe for Panel A
samp_df <- meta %>%
  count(sample_id, group_clean, genotype, celltype_L1, name = "n_cells") %>%
  group_by(sample_id) %>%
  mutate(pct = 100.0 * n_cells / sum(n_cells)) %>%
  ungroup() %>%
  mutate(
    celltype_L1 = factor(celltype_L1, levels = rev(l1_order)),
    group_clean = factor(group_clean, levels = c("Control_M", "Hemi_M", "Hete_F")),
    ctrl_sub = case_when(
      sample_id == "ZC4H2_WT_1" ~ "Control_M (wt/y)",
      sample_id %in% c("WT_1", "ZC4H2_WT_2") ~ "Control_M (fl/y)",
      group_clean == "Hemi_M" ~ "Hemi_M (fl/y;Cre+)",
      TRUE ~ "Hete_F (fl/wt;Cre+)"
    )
  )

mean_df <- samp_df %>%
  group_by(celltype_L1, group_clean) %>%
  summarise(mean_pct = mean(pct), .groups = "drop")

p_dots <- ggplot(samp_df, aes(x = pct, y = celltype_L1)) +
  geom_col(data = mean_df, aes(x = mean_pct, y = celltype_L1, fill = group_clean),
           position = position_dodge(width = 0.72), width = 0.62, alpha = 0.30, inherit.aes = FALSE) +
  geom_point(aes(color = group_clean, shape = ctrl_sub, group = group_clean),
             position = position_dodge(width = 0.72), size = 2.6, stroke = 0.9, alpha = 0.95) +
  scale_fill_manual(values = c("Control_M" = "#2563eb", "Hemi_M" = "#dc2626", "Hete_F" = "#7c3aed"), name = "Group mean") +
  scale_color_manual(values = c("Control_M" = "#1d4ed8", "Hemi_M" = "#b91c1c", "Hete_F" = "#6d28d9"), guide = "none") +
  scale_shape_manual(
    values = c(
      "Control_M (wt/y)" = 17,
      "Control_M (fl/y)" = 16,
      "Hemi_M (fl/y;Cre+)" = 15,
      "Hete_F (fl/wt;Cre+)" = 18
    ),
    name = "Sample genotype"
  ) +
  labs(
    title = "A. Per-Sample Level-1 Proportions (n = 7)",
    subtitle = "Triangles = wt/y control (ZC4H2_WT_1); Circles = fl/y controls (WT_1, ZC4H2_WT_2)",
    x = "Proportion of sample nuclei (%)",
    y = NULL
  ) +
  theme_bw(base_size = 11) +
  theme(
    plot.title = element_text(face = "bold", size = 12),
    plot.subtitle = element_text(size = 8.8, color = "#4b5563"),
    legend.position = "bottom",
    legend.box = "vertical",
    legend.title = element_text(size = 8.5, face = "bold"),
    legend.text = element_text(size = 8.0),
    panel.grid.minor = element_blank()
  )

# Panel B: log2(PropRatio Hemi_M / Control_M) lollipop plot
lol_df <- res_l1 %>%
  mutate(
    celltype_L1 = factor(celltype, levels = rev(l1_order)),
    direction = case_when(
      P.Value < 0.05 & log2FC_Hemi_vs_Ctrl > 0 ~ "Up (p<0.05)",
      P.Value < 0.05 & log2FC_Hemi_vs_Ctrl < 0 ~ "Down (p<0.05)",
      log2FC_Hemi_vs_Ctrl > 0 ~ "Up (ns)",
      TRUE ~ "Down (ns)"
    ),
    stat_lbl = sprintf("p=%.3f, FDR=%.2f", P.Value, FDR)
  )

max_abs <- max(c(abs(lol_df$log2FC_Hemi_vs_Ctrl), 0.6)) * 1.48

p_lol <- ggplot(lol_df, aes(x = log2FC_Hemi_vs_Ctrl, y = celltype_L1)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "#374151", linewidth = 0.7) +
  geom_segment(aes(x = 0, xend = log2FC_Hemi_vs_Ctrl, y = celltype_L1, yend = celltype_L1, color = direction),
               linewidth = 1.6) +
  geom_point(aes(color = direction), size = 4.2) +
  geom_text(aes(
    x = ifelse(log2FC_Hemi_vs_Ctrl >= 0, log2FC_Hemi_vs_Ctrl + max_abs * 0.04, log2FC_Hemi_vs_Ctrl - max_abs * 0.04),
    label = stat_lbl,
    hjust = ifelse(log2FC_Hemi_vs_Ctrl >= 0, 0, 1)
  ), size = 2.7, color = "#1f2937") +
  scale_color_manual(values = c(
    "Up (p<0.05)"   = "#dc2626",
    "Down (p<0.05)" = "#2563eb",
    "Up (ns)"       = "#f87171",
    "Down (ns)"     = "#93c5fd"
  ), name = "Hemi_M vs Control_M") +
  coord_cartesian(xlim = c(-max_abs, max_abs)) +
  labs(
    title = "B. propeller Logit Test: Hemi_M vs Control_M",
    subtitle = "Same-sex primary comparison (2 male vs 3 male); underpowered for FDR<0.05",
    x = "log2((Hemi_M% + 0.01) / (Control_M% + 0.01))",
    y = NULL
  ) +
  theme_bw(base_size = 11) +
  theme(
    plot.title = element_text(face = "bold", size = 12),
    plot.subtitle = element_text(size = 8.8, color = "#4b5563"),
    legend.position = "bottom",
    legend.title = element_text(size = 8.5, face = "bold"),
    legend.text = element_text(size = 8.0),
    axis.text.y = element_blank(),
    axis.ticks.y = element_blank(),
    panel.grid.minor = element_blank()
  )

# Combine using gridExtra or patchwork-free grid viewports
suppressPackageStartupMessages(library(grid))
out_png <- file.path(out_dir, "04_propeller_effect_sizes.png")
out_pdf <- file.path(out_dir, "04_propeller_effect_sizes.pdf")

draw_combined <- function() {
  grid.newpage()
  pushViewport(viewport(layout = grid.layout(2, 2, heights = unit(c(0.08, 0.92), "npc"),
                                             widths = unit(c(0.54, 0.46), "npc"))))
  grid.text("Sample-Level Cell-Type Proportion Analysis (speckle::propeller)",
            vp = viewport(layout.pos.row = 1, layout.pos.col = 1:2),
            gp = gpar(fontsize = 15, fontface = "bold"))
  print(p_dots, vp = viewport(layout.pos.row = 2, layout.pos.col = 1))
  print(p_lol,  vp = viewport(layout.pos.row = 2, layout.pos.col = 2))
}

png(out_png, width = 15.5, height = 7.8, units = "in", res = 260, bg = "white")
draw_combined()
dev.off()

pdf(out_pdf, width = 15.5, height = 7.8, bg = "white")
draw_combined()
dev.off()

cat("Saved propeller figures:", out_png, "and", out_pdf, "\n")
cat("DONE Stage 4C R propeller analysis.\n")
