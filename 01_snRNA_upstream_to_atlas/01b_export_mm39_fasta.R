# Export canonical mouse GRCm39 chromosomes from BSgenome.Mmusculus.UCSC.mm39 (.2bit)
# and append custom iCre sequence.

args <- commandArgs(trailingOnly = TRUE)
twobit_path <- if (length(args) >= 1) args[1] else "D:/ZC4H2_Analysis/tmp/single_sequences.2bit"
icre_fa     <- if (length(args) >= 2) args[2] else "D:/ZC4H2_Analysis/ref/iCre.fa"
out_fa      <- if (length(args) >= 3) args[3] else "D:/ZC4H2_Analysis/ref/GRCm39_iCre_merged/genome_iCre.fa"

suppressPackageStartupMessages({
  library(rtracklayer)
  library(Biostrings)
})

dir.create(dirname(out_fa), recursive = TRUE, showWarnings = FALSE)
cat("Importing 2bit genome:", twobit_path, "\n")
dna <- rtracklayer::import.2bit(twobit_path)

keep_seqs <- c(paste0("chr", 1:19), "chrX", "chrY", "chrM")
missing <- setdiff(keep_seqs, names(dna))
if (length(missing) > 0) {
  stop("Missing chromosomes in 2bit: ", paste(missing, collapse = ", "))
}

dna_sub <- dna[keep_seqs]
icre <- Biostrings::readDNAStringSet(icre_fa)
names(icre) <- "iCre"

dna_all <- c(dna_sub, icre)
cat("Writing", length(dna_all), "contigs to", out_fa, "...\n")
Biostrings::writeXStringSet(dna_all, filepath = out_fa, format = "fasta", width = 80)
cat("Done. Contig sizes:\n")
print(data.frame(contig = names(dna_all), length = Biostrings::width(dna_all)))
