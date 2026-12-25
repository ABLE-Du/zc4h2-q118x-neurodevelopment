# Stage 5C: Preranked GSEA (GO BP + KEGG) across 12 L1 lineages & 12 key L2 subtypes,
# plus ORA (GO ALL + KEGG) across 12 L1 lineages (clusterProfiler v4.22.1 + org.Mm.eg.db).

suppressPackageStartupMessages({
  library(clusterProfiler)
  library(org.Mm.eg.db)
  library(AnnotationDbi)
  library(dplyr)
})

base_dir <- "F:/ZC4H2项目/analysis/results/stage5_de_enrichment"

l1_order <- c(
  "Cortical_ExN", "Subcortical_ExN_Mod", "Subcortical_Maturing_N",
  "Telencephalic_GABA", "Striatal_MSN", "Subcortical_GABA",
  "Cerebellar_Lineage", "Radial_Glia_Astro", "OPC_Oligo",
  "Choroid_Ependymal", "Microglia_Immune", "Vascular_Meningeal"
)

key_l2 <- c(
  "ExN_L2_4_IT_Mef2c", "Thal_Relay_Rnf220", "ExN_L2_3_IT", "ExN_L6_CT",
  "ExN_IPC_Migrating", "MSN_Striatal_D1", "MSN_Striatal_D2", "IN_MGE_Lhx6_Sst",
  "Radial_Glia_NSC", "Astrocyte_Glioblast", "OPC", "Endothelial_Pericyte"
)

cat("[1/5] Loading edgeR L1 & L2 results and mapping symbols/Ensembl -> ENTREZID...\n")
de_l1 <- read.csv(file.path(base_dir, "05_pseudobulk_edgeR_L1_hemi_vs_ctrl.csv"), stringsAsFactors = FALSE)
de_l2 <- read.csv(file.path(base_dir, "05_pseudobulk_edgeR_L2_hemi_vs_ctrl.csv"), stringsAsFactors = FALSE)

# Build robust SYMBOL + ENSEMBL -> ENTREZID lookup map
all_syms <- unique(c(de_l1$gene, de_l2$gene))
all_ens  <- unique(sub("\\..*$", "", c(de_l1$gene_id, de_l2$gene_id)))

map_sym <- suppressMessages(
  AnnotationDbi::select(org.Mm.eg.db, keys = all_syms, keytype = "SYMBOL", columns = c("ENTREZID"))
)
map_sym <- map_sym[!is.na(map_sym$ENTREZID) & !duplicated(map_sym$SYMBOL), , drop = FALSE]
sym_to_ent <- setNames(map_sym$ENTREZID, map_sym$SYMBOL)

map_ens <- suppressMessages(
  AnnotationDbi::select(org.Mm.eg.db, keys = all_ens, keytype = "ENSEMBL", columns = c("ENTREZID"))
)
map_ens <- map_ens[!is.na(map_ens$ENTREZID) & !duplicated(map_ens$ENSEMBL), , drop = FALSE]
ens_to_ent <- setNames(map_ens$ENTREZID, map_ens$ENSEMBL)

attach_entrez <- function(df) {
  df$is_mt <- tolower(as.character(df$is_mt)) == "true"
  df <- df[df$gene != "iCre" & !df$is_mt, , drop = FALSE]
  ent1 <- unname(sym_to_ent[df$gene])
  ens_clean <- sub("\\..*$", "", df$gene_id)
  ent2 <- unname(ens_to_ent[ens_clean])
  df$ENTREZID <- ifelse(!is.na(ent1), ent1, ent2)
  df
}

de_l1 <- attach_entrez(de_l1)
de_l2 <- attach_entrez(de_l2)
cat(sprintf("  L1 ENTREZID mapping rate: %.1f%% (%d / %d rows)\n",
            100 * mean(!is.na(de_l1$ENTREZID)), sum(!is.na(de_l1$ENTREZID)), nrow(de_l1)))
cat(sprintf("  L2 ENTREZID mapping rate: %.1f%% (%d / %d rows)\n",
            100 * mean(!is.na(de_l2$ENTREZID)), sum(!is.na(de_l2$ENTREZID)), nrow(de_l2)))

# Build strictly decreasing, tie-free, deduplicated ranked vector per celltype
build_rank_vec <- function(df_sub) {
  d <- df_sub[!is.na(df_sub$ENTREZID) & is.finite(df_sub$signed_stat) & is.finite(df_sub$logFC), , drop = FALSE]
  # Deduplicate by max |signed_stat|
  d$abs_s <- abs(d$signed_stat)
  d <- d[order(-d$abs_s, -abs(d$logFC)), , drop = FALSE]
  d <- d[!duplicated(d$ENTREZID), , drop = FALSE]
  # Break exact ties deterministically
  stat <- d$signed_stat + 1e-8 * d$logFC + seq(from = 1e-11, to = -1e-11, length.out = nrow(d))
  names(stat) <- as.character(d$ENTREZID)
  sort(stat, decreasing = TRUE)
}

run_gsea_pair <- function(df_all, ct_vec, tag) {
  go_res_list   <- list()
  kegg_res_list <- list()
  kegg_failed   <- 0L

  for (ct in ct_vec) {
    sub <- df_all[df_all$celltype == ct, , drop = FALSE]
    if (nrow(sub) < 100) next
    gl <- build_rank_vec(sub)
    if (length(gl) < 100) next

    # gseGO (BP)
    g_go <- tryCatch(
      suppressWarnings(gseGO(
        geneList = gl,
        OrgDb = org.Mm.eg.db,
        ont = "BP",
        minGSSize = 15,
        maxGSSize = 500,
        pvalueCutoff = 0.25,
        pAdjustMethod = "BH",
        seed = TRUE,
        verbose = FALSE
      )),
      error = function(e) {
        cat(sprintf("    [%s] gseGO error for %s: %s\n", tag, ct, conditionMessage(e)))
        NULL
      }
    )
    n_go_sig <- 0L
    if (!is.null(g_go) && nrow(as.data.frame(g_go)) > 0) {
      g_go_r <- tryCatch(setReadable(g_go, OrgDb = org.Mm.eg.db, keyType = "ENTREZID"), error = function(e) g_go)
      df_go <- as.data.frame(g_go_r)
      df_go <- cbind(celltype = ct, df_go, stringsAsFactors = FALSE)
      go_res_list[[ct]] <- df_go
      n_go_sig <- sum(df_go$p.adjust < 0.05)
    }

    # gseKEGG (mmu) - wrapped safely in tryCatch
    g_kegg <- tryCatch(
      suppressWarnings(gseKEGG(
        geneList = gl,
        organism = "mmu",
        minGSSize = 15,
        maxGSSize = 500,
        pvalueCutoff = 0.25,
        pAdjustMethod = "BH",
        seed = TRUE,
        verbose = FALSE
      )),
      error = function(e) {
        kegg_failed <<- kegg_failed + 1L
        cat(sprintf("    [%s] gseKEGG error for %s: %s\n", tag, ct, conditionMessage(e)))
        NULL
      }
    )
    n_kegg_sig <- 0L
    if (!is.null(g_kegg) && nrow(as.data.frame(g_kegg)) > 0) {
      g_kegg_r <- tryCatch(setReadable(g_kegg, OrgDb = org.Mm.eg.db, keyType = "ENTREZID"), error = function(e) g_kegg)
      df_kg <- as.data.frame(g_kegg_r)
      df_kg <- cbind(celltype = ct, df_kg, stringsAsFactors = FALSE)
      kegg_res_list[[ct]] <- df_kg
      n_kegg_sig <- sum(df_kg$p.adjust < 0.05)
    }
    cat(sprintf("  [%s] %-23s: ranked=%5d | GO_BP_0.25=%4d (adj<0.05=%3d) | KEGG_0.25=%3d (adj<0.05=%2d)\n",
                tag, ct, length(gl),
                ifelse(is.null(go_res_list[[ct]]), 0L, nrow(go_res_list[[ct]])), n_go_sig,
                ifelse(is.null(kegg_res_list[[ct]]), 0L, nrow(kegg_res_list[[ct]])), n_kegg_sig))
  }

  go_df   <- if (length(go_res_list) > 0) do.call(rbind, go_res_list) else data.frame()
  kegg_df <- if (length(kegg_res_list) > 0) do.call(rbind, kegg_res_list) else data.frame()
  list(go = go_df, kegg = kegg_df, kegg_failed = kegg_failed)
}

cat("[2/5] Running preranked GSEA (GO BP + KEGG) across 12 L1 lineages...\n")
set.seed(42)
res_l1 <- run_gsea_pair(de_l1, l1_order, "L1")
write.csv(res_l1$go,   file.path(base_dir, "05_gsea_GO_BP_L1.csv"), row.names = FALSE, fileEncoding = "UTF-8")
write.csv(res_l1$kegg, file.path(base_dir, "05_gsea_KEGG_L1.csv"),  row.names = FALSE, fileEncoding = "UTF-8")

cat("[3/5] Running preranked GSEA (GO BP + KEGG) across 12 key L2 subtypes...\n")
key_l2_present <- key_l2[key_l2 %in% unique(de_l2$celltype)]
cat(sprintf("  Key L2 subtypes found: %d / %d\n", length(key_l2_present), length(key_l2)))
res_l2 <- run_gsea_pair(de_l2, key_l2_present, "L2")
write.csv(res_l2$go,   file.path(base_dir, "05_gsea_GO_BP_L2_key.csv"), row.names = FALSE, fileEncoding = "UTF-8")
write.csv(res_l2$kegg, file.path(base_dir, "05_gsea_KEGG_L2_key.csv"),  row.names = FALSE, fileEncoding = "UTF-8")

cat("[4/5] Running ORA (GO ALL + KEGG) across 12 L1 lineages...\n")
ora_go_list   <- list()
ora_kegg_list <- list()

for (ct in l1_order) {
  sub <- de_l1[de_l1$celltype == ct & !is.na(de_l1$ENTREZID), , drop = FALSE]
  univ <- unique(as.character(sub$ENTREZID))

  for (dir_name in c("Up", "Down")) {
    if (dir_name == "Up") {
      g_fdr <- unique(as.character(sub$ENTREZID[sub$FDR < 0.05 & sub$logFC > 0.5]))
      g_nom <- unique(as.character(sub$ENTREZID[sub$PValue < 0.01 & sub$logFC > 0.5]))
    } else {
      g_fdr <- unique(as.character(sub$ENTREZID[sub$FDR < 0.05 & sub$logFC < -0.5]))
      g_nom <- unique(as.character(sub$ENTREZID[sub$PValue < 0.01 & sub$logFC < -0.5]))
    }
    if (length(g_fdr) >= 15) {
      g_use <- g_fdr; tier <- "FDR<0.05"
    } else if (length(g_nom) >= 5) {
      g_use <- g_nom; tier <- "Nominal_P<0.01"
    } else {
      cat(sprintf("  [ORA] %-23s %-4s: skipped (<5 genes)\n", ct, dir_name))
      next
    }

    e_go <- tryCatch(
      enrichGO(
        gene = g_use, universe = univ, OrgDb = org.Mm.eg.db, ont = "ALL",
        pAdjustMethod = "BH", pvalueCutoff = 0.05, qvalueCutoff = 0.2, readable = TRUE
      ),
      error = function(e) NULL
    )
    n_eg <- 0L
    if (!is.null(e_go) && nrow(as.data.frame(e_go)) > 0) {
      df_eg <- as.data.frame(e_go)
      df_eg <- cbind(celltype = ct, direction = dir_name, deg_tier = tier, n_input_genes = length(g_use), df_eg, stringsAsFactors = FALSE)
      ora_go_list[[paste(ct, dir_name, sep = "_")]] <- df_eg
      n_eg <- nrow(df_eg)
    }

    e_kg <- tryCatch(
      enrichKEGG(
        gene = g_use, universe = univ, organism = "mmu",
        pAdjustMethod = "BH", pvalueCutoff = 0.1, qvalueCutoff = 0.25
      ),
      error = function(e) NULL
    )
    n_ek <- 0L
    if (!is.null(e_kg) && nrow(as.data.frame(e_kg)) > 0) {
      e_kg_r <- tryCatch(setReadable(e_kg, OrgDb = org.Mm.eg.db, keyType = "ENTREZID"), error = function(e) e_kg)
      df_ek <- as.data.frame(e_kg_r)
      df_ek <- cbind(celltype = ct, direction = dir_name, deg_tier = tier, n_input_genes = length(g_use), df_ek, stringsAsFactors = FALSE)
      ora_kegg_list[[paste(ct, dir_name, sep = "_")]] <- df_ek
      n_ek <- nrow(df_ek)
    }
    cat(sprintf("  [ORA] %-23s %-4s (%s, n=%3d): GO=%3d | KEGG=%2d\n",
                ct, dir_name, tier, length(g_use), n_eg, n_ek))
  }
}

ora_go_df   <- if (length(ora_go_list) > 0)   do.call(rbind, ora_go_list)   else data.frame()
ora_kegg_df <- if (length(ora_kegg_list) > 0) do.call(rbind, ora_kegg_list) else data.frame()
write.csv(ora_go_df,   file.path(base_dir, "05_ora_GO_L1.csv"),   row.names = FALSE, fileEncoding = "UTF-8")
write.csv(ora_kegg_df, file.path(base_dir, "05_ora_KEGG_L1.csv"), row.names = FALSE, fileEncoding = "UTF-8")

cat(sprintf("[5/5] DONE Stage 5C enrichment | L1 GO=%d, L1 KEGG=%d, L2 GO=%d, L2 KEGG=%d | ORA GO=%d, ORA KEGG=%d | KEGG errs=%d/%d\n",
            nrow(res_l1$go), nrow(res_l1$kegg), nrow(res_l2$go), nrow(res_l2$kegg),
            nrow(ora_go_df), nrow(ora_kegg_df), res_l1$kegg_failed, res_l2$kegg_failed))
