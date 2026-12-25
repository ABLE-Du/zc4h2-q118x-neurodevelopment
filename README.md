# ZC4H2 c.352C>T (p.Gln118*) Multi-Omics and Structural Analysis Code

Reproducible bioinformatics pipeline accompanying the manuscript:

> *ZC4H2 c.352C>T Disrupts Thalamic Relay Neurons Through Dual NMD and Zinc-Finger Loss, Coupling Splicing and Metabolic Collapse to Excitatory Remodeling* (submitted to *Molecular Neurobiology*).

## Overview

This repository contains the complete analysis scripts spanning four cross-species *ZC4H2* loss-of-function models, human fetal thalamic atlas verification, and exact-stoichiometry AlphaFold 3 structural modeling:

- **`01_snRNA_upstream_to_atlas/`** — 10x Chromium E18.5 mouse brain snRNA-seq alignment (`STARsolo`), ambient RNA removal (`CellBender`), doublet detection (`scDblFinder`), `Harmony` integration, annotation, `propeller` proportions, lane-batch-adjusted pseudobulk DE, `scVelo`, `Palantir`, regulons, and thalamocortical circuit synthesis.
- **`02_deep_mechanism_stages1_to_9/`** — *Zc4h2*/*Rnf220* co-expression decoupling, `Augur` perturbation scoring, `decoupleR` activity inference & expression-rate auditing, heterozygous female (`Hete_F`) dosage gradient & XCI bimodality (`ΔBIC`), leave-feature-out (LFO) domino pseudotime, ENCODE cis-regulatory anchoring, and CZ CELLxGENE Census (`2025-11-08`) human fetal thalamus query (`n = 163,428` cells).
- **`03_af3_structural_modeling/`** — AlphaFold Server batch builders, exact-`Zn²⁺` coordination QC (`≤ 2.8 Å`), Kabsch Cα RMSD comparisons, 3D rendering scripts, and the 6-control `SIN3B PAH1` SID negative-control validation (`EE_01`–`EE_06`).
- **`04_bulk_and_shsy5y_stages8_10/`** — F0 CRISPR E18.5 mouse brain bulk RNA-seq (`STAR`, `PyDESeq2`, BAM allele forensics, NMD `I/E5` ratio, scale-balanced deconvolution, conserved splicing) and 15-sample human SH-SY5Y knockout/rescue RNA-seq (`STAR 2.7.3a` on `GRCh38-2024-A`, `PyDESeq2`, `rMATS-turbo 4.4.0`).
- **`05_four_model_reproducibility_stage11/`** — Cross-species 1:1 autosomal ortholog replication (`13,394` orthologs), custom-background GO/KEGG/Reactome enrichment, Stouffer four-model Meta-GSEA, and STRING v12.5 PPI network + Louvain module hub ranking.
- **`06_thesis_wetlab_reanalysis/`** — Re-analysis and publication panel scripts for E18.5 *Zc4h2* c.352C>T mouse genotyping/Sanger `.ab1`, calibrated embryo/brain morphology, RT-qPCR (`2^-ΔΔCt`), and unsaturated Western blot densitometry.

## Processed Data Deposition

Non-sensitive processed count matrices, result tables, Cytoscape networks, and AlphaFold 3 atomic structures (`.cif`) are deposited in Zenodo (`[DOI: to be updated upon Zenodo draft publication]`).

## Citation & Prior Clinical Study

This study builds upon the clinical characterization of the *de novo* *ZC4H2* c.352C>T (p.Gln118*) proband in:

- Sun JJ et al. (2022) Loss of protein function causing severe phenotypes of female-restricted Wieacker Wolff syndrome due to a novel nonsense mutation in the *ZC4H2* gene. *Genes*. https://doi.org/10.3390/genes13091558

No raw sequencing reads (FASTQ/BAM) or clinical patient identifiers are stored in this repository.

## License

Released under the [MIT License](LICENSE).
