# Processed Multi-Omics Data & AlphaFold 3 Models for ZC4H2 c.352C>T (p.Gln118*) Study

Companion open-data deposition for the manuscript:

> *ZC4H2 c.352C>T Disrupts Thalamic Relay Neurons Through Dual NMD and Zinc-Finger Loss, Coupling Splicing and Metabolic Collapse to Excitatory Remodeling* (submitted to *Molecular Neurobiology*).

## Contents of `ZC4H2_Q118X_Core_Processed_Data_v1.0.zip` (60.84 MB; 175 files)

1. **`01_Expression_Matrices_and_Metadata/`** — Compact gzipped processed matrices (no FASTQ/BAM files):
   - E18.5 mouse brain snRNA-seq annotated cell metadata (72,794 nuclei), gene metadata, L1/L2/whole-brain pseudobulk count matrices, and lane-batch-adjusted L2 differential expression table.
   - E18.5 F0 CRISPR mouse brain bulk RNA-seq raw counts and TPM (`n = 9`).
   - Human SH-SY5Y knockout/rescue RNA-seq raw counts and TPM (`n = 15`).
2. **`02_Stage1_to_11_Result_Tables/`** — Complete processed statistical tables across Stages 1–11:
   - QC metadata, `Zc4h2`/`Rnf220` decoupling & `Augur` scoring, `Hete_F` dosage & XCI bimodality, PTM/epigenetic audits, `scVelo`, LFO domino pseudotime, allelic-series gradients, cross-species conserved alternative splicing, four-model reproducibility matrix, GO/KEGG/Meta-GSEA, STRING v12.5 PPI network (`.graphml` + node/edge CSVs), human fetal thalamus summary (`n = 163,428` cells), and recomputed mouse Ch. 4 qPCR/WB/morphology statistics.
3. **`03_AlphaFold3_Models_and_Scripts/`** — Optimal Model 0 atomic coordinate files (`*_model_0.cif`), ChimeraX/PyMOL rendering scripts (`.cxc`, `.pml`), confidence/PAE summaries, `Zn²⁺` coordination QC, Kabsch RMSD comparisons, and 6-control `SIN3B PAH1` SID validation tables.

## Privacy & Scope Notice

- Contains **only non-sensitive processed matrices, statistical tables, and computational structural models**.
- Contains **zero** raw sequencing reads (FASTQ/BAM), **zero** patient-identifiable data, and **zero** clinical photographs.
- Human cell-line RNA-seq derives from the commercial SH-SY5Y cell line (`SCSP-5014`).
- Full integrity checksums for every file are recorded in `MANIFEST_SHA256.csv`.
