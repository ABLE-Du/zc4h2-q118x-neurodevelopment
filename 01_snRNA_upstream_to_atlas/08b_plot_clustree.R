# Stage 3B: Plot multi-resolution Leiden clustering tree with clustree

suppressPackageStartupMessages({
  library(clustree)
  library(ggplot2)
})

in_csv <- "F:/ZC4H2项目/analysis/results/stage3_integration/03_leiden_clusters_for_clustree.csv"
out_png <- "F:/ZC4H2项目/analysis/results/stage3_integration/03_clustree.png"
out_pdf <- "F:/ZC4H2项目/analysis/results/stage3_integration/03_clustree.pdf"

df <- read.csv(in_csv, row.names = 1, check.names = FALSE, stringsAsFactors = FALSE)
# Convert all leiden_* columns to character/factor for clustree
for (cn in grep("^leiden_", colnames(df), value = TRUE)) {
  df[[cn]] <- as.factor(df[[cn]])
}

p <- clustree(df, prefix = "leiden_") +
  ggtitle("Leiden Multi-Resolution Clustering Tree (res 0.1 - 1.5)") +
  theme(plot.title = element_text(hjust = 0.5, face = "bold", size = 14))

ggsave(out_png, plot = p, width = 14, height = 10, dpi = 200, bg = "white")
ggsave(out_pdf, plot = p, width = 14, height = 10, bg = "white")
cat("Saved clustree figures:", out_png, "and", out_pdf, "\n")
