"""Stage 8 Tasks 1 & 2 (Gate 1 Allele-Verified Edition):
Unified PyDESeq2 DE analysis for Embryonic Mouse Brain Bulk RNA-seq
(Primary: True p.Q118X Z1-Z3 vs WT N1-N4; + 3 sensitivity contrasts:
 LoF4 Z1-Z3,Z5 vs N1-N4, AllZ5 Z1-Z5 vs N1-N4, and Q118X Z1-Z3 vs N1-N3 excl. Hoxb5+ N4)
and Human iPSC-derived NSC RNAi RNA-seq,
Path A (NMD) & allelic series audit (including Z4 p.Leu117del & Z5 c.351delG NMD-escape),
1:1 Human-Mouse ortholog mapping, Embryonic Brain GSEA replication of snRNA-seq signatures,
and sparse snRNA-referenced Bulk deconvolution (NNLS + NuSVR) across all 9 samples.

Always run with: D:\\ZC4H2_Analysis\\venv_sc\\Scripts\\python.exe
All outputs go strictly to:
  F:/ZC4H2项目/analysis/results_zc4h2_deep/stage8_bulk_triangulation/
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import anndata as ad
import decoupler as dc
import gseapy as gp
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.optimize import nnls
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import NuSVR

warnings.filterwarnings("ignore", category=FutureWarning)

OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage8_bulk_triangulation")
EMB_UP = OUT_DIR / "upstream_embryonic_brain"
NSC_BASE = Path(r"F:\ZC4H2项目\ZC4H2 RNAi 神经干细胞RNA-seq\Result_X101SC22011714-Z01-J001-B1-16")
H5AD_PATH = Path(r"D:\ZC4H2_Analysis\downstream\04_annotated_all7.h5ad")
BATCH5_CSV = Path(r"F:\ZC4H2项目\analysis\results\stage5_de_enrichment\05_lane_batch_adjusted_L2_hemi_vs_ctrl.csv")
S2C_EPI_CSV = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage2_ptm_epigenetic\Stage2C_Epigenetic_Module_Scores.csv")

# Verified Gate 1 allelic architecture (from pure-Python BAM decoding + GTF/FASTA translation)
ALLELE_MAP = {
    "N1": ("WT", "WT", "c.352C (WT, 100%)"),
    "N2": ("WT", "WT", "c.352C (WT, 100%)"),
    "N3": ("WT", "WT", "c.352C (WT, 99.6%)"),
    "N4": ("WT_N4_outlier", "WT", "c.352C (WT, 100%; Hoxb5=103.4 hindbrain carryover)"),
    "Z1": ("Q118X_NMD", "Q118X", "c.352C>T (p.Gln118*, PTC 210nt pre-EJ, Q20 VAF=75.0%)"),
    "Z2": ("Q118X_NMD", "Q118X", "c.352C>T (p.Gln118*, PTC 210nt pre-EJ, Q20 VAF=94.4%)"),
    "Z3": ("Q118X_NMD", "Q118X", "c.352C>T (p.Gln118*, PTC 210nt pre-EJ, Q20 VAF=100.0%)"),
    "Z4": ("InFrame_Z4", "InFrame_Del", "c.350_352del (p.Leu117del, 98.7%, C-ZnF intact, no NMD)"),
    "Z5": ("NMDEscape_Z5", "FS_NMDEscape", "c.351delG (p.Gln118Lysfs*68, 57.3%, PTC 6nt pre-EJ, NMD escape, C-ZnF lost)"),
}

NMD_GENES_MM = ["Upf1", "Upf2", "Upf3b", "Smg1", "Smg5", "Smg6", "Smg7", "Eif4a3", "Magoh", "Rbm8a"]
CORE_AXIS_MM = [
    "Slit2", "Sox5", "Gria1", "Fstl5", "Epha4", "Camk2a", "Pbx3", "Unc5d",
    "Zc4h2", "Rnf220", "Hdac5", "Sp4", "Srsf2", "Myc", "Trp53", "Rest",
    "Dot1l", "Ar", "Sin3b", "Marchf1", "Insyn2b", "Ptpre", "Ctnna2",
]
OXPHOS_PREFIXES_MM = (
    "Ndufa", "Ndufb", "Ndufs", "Ndufv", "Cox4i", "Cox5", "Cox6", "Cox7", "Cox8",
    "Uqcr", "Atp5", "Sdha", "Sdhb", "Sdhc", "Sdhd", "mt-Nd", "mt-Co", "mt-Cy", "mt-Atp",
)
SPLICING_GENES_MM = [
    "Srsf1", "Srsf2", "Srsf3", "Srsf4", "Srsf5", "Srsf6", "Srsf7", "Srsf9", "Srsf10", "Srsf11",
    "Sfpq", "Nono", "Ptbp1", "Ptbp2", "Rbfox1", "Rbfox2", "Rbfox3", "Nova1", "Nova2",
    "Hnrnpa1", "Hnrnpa2b1", "Hnrnpc", "Hnrnpf", "Hnrnph1", "Hnrnpk", "Hnrnpl", "Hnrnpm", "Hnrnpu",
    "Sf3b1", "Sf3b2", "Sf3b3", "Sf3a1", "U2af1", "U2af2", "Snrnp70", "Snrpa", "Snrpb", "Snrpd1",
    "Snrpd2", "Snrpd3", "Prpf3", "Prpf4", "Prpf6", "Prpf8", "Prpf19", "Prpf31", "Prpf40a",
    "Tra2a", "Tra2b", "Clk1", "Clk2", "Clk3", "Clk4", "Srpk1", "Srpk2", "Rbm5", "Rbm10", "Rbm25", "Rbm39",
    "Ddx5", "Ddx17", "Ddx23", "Ddx46", "Dhx9", "Dhx15", "Dhx38", "Eftud2", "Cdc5l",
]
AUTOSOMES_MM = {f"chr{i}" for i in range(1, 20)}


def build_1to1_ortholog_map(human_symbols: list[str], mouse_symbols: list[str]) -> pd.DataFrame:
    """Strictly 1:1 Human<->Mouse ortholog map via decoupler.op.translate + unambiguous exact case match."""
    hs_set = set(s for s in human_symbols if isinstance(s, str) and s and s != "-")
    mm_set = set(s for s in mouse_symbols if isinstance(s, str) and s and s != "-")
    mm_upper_to_sym: dict[str, list[str]] = {}
    for m in mm_set:
        mm_upper_to_sym.setdefault(m.upper(), []).append(m)

    pairs: dict[tuple[str, str], str] = {}
    try:
        dummy = pd.DataFrame({"source": sorted(hs_set), "target": sorted(hs_set), "weight": 1.0})
        tr = dc.op.translate(dummy, columns="source", target_organism="mouse", min_evidence=3, one_to_many=1)
        if tr is not None and len(tr) > 0:
            for r in tr.itertuples(index=False):
                h, m = str(r.target), str(r.source)
                if h in hs_set and m in mm_set:
                    pairs[(h, m)] = "decoupler_translate"
    except Exception as e:
        print(f"  [WARN] decoupler.op.translate fallback: {e}", flush=True)

    mapped_hs = {h for h, _ in pairs}
    mapped_mm = {m for _, m in pairs}
    for h in sorted(hs_set - mapped_hs):
        cands = mm_upper_to_sym.get(h.upper(), [])
        if len(cands) == 1 and cands[0] not in mapped_mm:
            pairs[(h, cands[0])] = "exact_symbol_case"

    df = pd.DataFrame([(h, m, src) for (h, m), src in pairs.items()], columns=["human_symbol", "mouse_symbol", "source"])
    hc = df["human_symbol"].value_counts()
    mc = df["mouse_symbol"].value_counts()
    keep = df["human_symbol"].isin(hc[hc == 1].index) & df["mouse_symbol"].isin(mc[mc == 1].index)
    return df.loc[keep].sort_values("mouse_symbol").reset_index(drop=True)


def run_pydeseq2(
    counts_mat: pd.DataFrame,
    meta_df: pd.DataFrame,
    design: str,
    contrast: list[str],
    min_count: int = 10,
    min_samples: int = 3,
    n_cpus: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    keep = (counts_mat >= min_count).sum(axis=1) >= min_samples
    sub = counts_mat.loc[keep].round().astype(int)
    print(f"  PyDESeq2: {sub.shape[0]:,}/{counts_mat.shape[0]:,} genes (>= {min_count} in >= {min_samples} samples); design={design}; contrast={contrast}", flush=True)
    dds = DeseqDataSet(
        counts=sub.T,
        metadata=meta_df.loc[sub.columns].copy(),
        design=design,
        refit_cooks=True,
        n_cpus=n_cpus,
        quiet=True,
    )
    dds.deseq2()
    ds = DeseqStats(dds, contrast=contrast, n_cpus=n_cpus, quiet=True)
    ds.summary()
    res = ds.results_df.copy()
    res.index.name = "gene_id"
    norm_counts = pd.DataFrame(dds.layers["normed_counts"].T, index=sub.index, columns=sub.columns)
    return res, np.log2(norm_counts + 1.0)


def compute_pca_and_corr(norm_log2: pd.DataFrame, meta_df: pd.DataFrame, dataset_name: str, gene_chrom: pd.Series | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if gene_chrom is not None:
        auto_idx = gene_chrom.reindex(norm_log2.index).isin(AUTOSOMES_MM)
        mat = norm_log2.loc[auto_idx]
    else:
        mat = norm_log2
    vars_g = mat.var(axis=1)
    top_g = vars_g.nlargest(min(2000, len(vars_g))).index
    X = mat.loc[top_g].T.values
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(n_components=min(4, Xs.shape[0], Xs.shape[1]))
    coords = pca.fit_transform(Xs)
    pca_df = pd.DataFrame({
        "dataset": dataset_name,
        "sample_id": mat.columns,
        "group": meta_df.loc[mat.columns, "group"].values if "group" in meta_df.columns else "NA",
        "allele_group": meta_df.loc[mat.columns, "allele_group"].values if "allele_group" in meta_df.columns else meta_df.loc[mat.columns, "group"].values,
        "sex": meta_df.loc[mat.columns, "sex"].values if "sex" in meta_df.columns else "NA",
        "PC1": coords[:, 0],
        "PC2": coords[:, 1],
        "PC1_var_pct": round(float(pca.explained_variance_ratio_[0] * 100), 2),
        "PC2_var_pct": round(float(pca.explained_variance_ratio_[1] * 100), 2),
    })
    corr_df = mat.loc[top_g].corr(method="pearson")
    corr_df.insert(0, "dataset", dataset_name)
    corr_df.index.name = "sample_id"
    return pca_df, corr_df


def add_pct_rank(series: pd.Series) -> pd.Series:
    return (series.rank(pct=True) * 100.0).round(2)


def annotate_and_save_emb(res: pd.DataFrame, cnt_full: pd.DataFrame, tpm_full: pd.DataFrame, wt_s: list[str], mut_s: list[str], out_path: Path) -> pd.DataFrame:
    df = res.copy()
    df["gene"] = cnt_full.loc[df.index, "gene_name"].values
    df["chrom"] = cnt_full.loc[df.index, "chrom"].values
    df["biotype"] = cnt_full.loc[df.index, "biotype"].values
    df["WT_mean_TPM"] = tpm_full.loc[df.index, wt_s].mean(axis=1).round(4)
    df["Mut_mean_TPM"] = tpm_full.loc[df.index, mut_s].mean(axis=1).round(4)
    df["WT_TPM_percentile"] = add_pct_rank(df["WT_mean_TPM"])
    df = df.reset_index()
    cols = ["gene_id", "gene", "chrom", "biotype", "baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj", "WT_mean_TPM", "Mut_mean_TPM", "WT_TPM_percentile"]
    df = df[[c for c in cols if c in df.columns]].sort_values("padj", na_position="last")
    df.to_csv(out_path, index=False)
    return df


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Load Embryonic Mouse Brain Bulk & Verified Allele Metadata ────────
    print("[1/6] Loading Embryonic Brain Bulk + verified Gate 1 allelic metadata...", flush=True)
    emb_cnt_full = pd.read_csv(EMB_UP / "embryonic_brain_gene_counts.csv", index_col="gene_id")
    emb_tpm_full = pd.read_csv(EMB_UP / "embryonic_brain_gene_tpm.csv", index_col="gene_id")
    emb_qc = pd.read_csv(EMB_UP / "embryonic_brain_locus_genotype_qc.csv")
    emb_samples = ["N1", "N2", "N3", "N4", "Z1", "Z2", "Z3", "Z4", "Z5"]

    emb_meta_all = emb_qc.set_index("sample_id").loc[emb_samples].copy()
    emb_meta_all["sex"] = emb_meta_all["inferred_sex"].astype(str)
    emb_meta_all["allele_group"] = [ALLELE_MAP[s][0] for s in emb_samples]
    emb_meta_all["allele_class"] = [ALLELE_MAP[s][1] for s in emb_samples]
    emb_meta_all["allele_detail"] = [ALLELE_MAP[s][2] for s in emb_samples]
    emb_meta_all["group"] = ["Ctrl" if s.startswith("N") else ALLELE_MAP[s][1] for s in emb_samples]
    emb_meta_all["intron_to_exon5_ratio"] = (
        emb_meta_all["Zc4h2_intron_only_reads"] / np.maximum(emb_meta_all["Zc4h2_exon5_reads"], 1)
    ).round(4)
    emb_meta_all.reset_index().to_csv(OUT_DIR / "01a_EmbryonicBrain_Verified_Allele_Metadata.csv", index=False)

    # Compute library-size-normalized log2 counts across ALL 9 samples for transparent PCA & Correlation
    lib_sizes = emb_cnt_full[emb_samples].sum(axis=0).values
    sf = lib_sizes / np.exp(np.mean(np.log(lib_sizes)))
    all9_keep = (emb_cnt_full[emb_samples] >= 10).sum(axis=1) >= 3
    all9_log2 = np.log2(emb_cnt_full.loc[all9_keep, emb_samples].div(sf, axis=1) + 1.0)
    pca_emb, corr_emb = compute_pca_and_corr(all9_log2, emb_meta_all, "EmbryonicBrain_Bulk", emb_cnt_full["chrom"])

    # PRIMARY CONTRAST: True p.Q118X (Z1, Z2, Z3; 2M+1F) vs All WT (N1, N2, N3, N4; 2M+2F), ~sex + group
    prim_wt = ["N1", "N2", "N3", "N4"]
    prim_mut = ["Z1", "Z2", "Z3"]
    prim_s = prim_wt + prim_mut
    prim_meta = emb_meta_all.loc[prim_s].copy()
    prim_meta["group"] = ["Ctrl" if s in prim_wt else "Q118X" for s in prim_s]
    print("\n  [PRIMARY] True p.Q118X (Z1-Z3) vs All WT (N1-N4), ~sex + group", flush=True)
    emb_res_raw, _ = run_pydeseq2(
        emb_cnt_full[prim_s], prim_meta, design="~sex + group",
        contrast=["group", "Q118X", "Ctrl"], min_count=10, min_samples=3, n_cpus=6,
    )
    emb_res = annotate_and_save_emb(emb_res_raw, emb_cnt_full, emb_tpm_full, prim_wt, prim_mut, OUT_DIR / "01b_EmbryonicBrain_Bulk_DEGs.csv")
    print(f"    PRIMARY DEGs (padj<0.05): {(emb_res['padj']<0.05).sum():,} (Up={((emb_res['padj']<0.05)&(emb_res['log2FoldChange']>0)).sum():,}, Down={((emb_res['padj']<0.05)&(emb_res['log2FoldChange']<0)).sum():,})", flush=True)

    # SENSITIVITY 1: LoF4 (Z1, Z2, Z3, Z5; 2M+2F, all losing C-ZnF) vs WT4 (N1-N4; 2M+2F)
    s1_s = ["N1", "N2", "N3", "N4", "Z1", "Z2", "Z3", "Z5"]
    s1_meta = emb_meta_all.loc[s1_s].copy()
    s1_meta["group"] = ["Ctrl" if s.startswith("N") else "LoF4" for s in s1_s]
    print("  [SENSITIVITY 1] LoF4 (Z1,Z2,Z3,Z5) vs WT4 (N1-N4), ~sex + group", flush=True)
    s1_raw, _ = run_pydeseq2(emb_cnt_full[s1_s], s1_meta, "~sex + group", ["group", "LoF4", "Ctrl"], 10, 3, 6)
    s1_df = annotate_and_save_emb(s1_raw, emb_cnt_full, emb_tpm_full, prim_wt, ["Z1", "Z2", "Z3", "Z5"], OUT_DIR / "01b_EmbryonicBrain_Sensitivity_LoF4_vs_WT4.csv")
    print(f"    LoF4 DEGs (padj<0.05): {(s1_df['padj']<0.05).sum():,}", flush=True)

    # SENSITIVITY 2: All Z (Z1-Z5) vs WT4 (N1-N4)
    s2_meta = emb_meta_all.loc[emb_samples].copy()
    s2_meta["group"] = ["Ctrl" if s.startswith("N") else "AllZ5" for s in emb_samples]
    print("  [SENSITIVITY 2] All Z (Z1-Z5) vs WT4 (N1-N4), ~sex + group", flush=True)
    s2_raw, _ = run_pydeseq2(emb_cnt_full[emb_samples], s2_meta, "~sex + group", ["group", "AllZ5", "Ctrl"], 10, 3, 6)
    s2_df = annotate_and_save_emb(s2_raw, emb_cnt_full, emb_tpm_full, prim_wt, ["Z1", "Z2", "Z3", "Z4", "Z5"], OUT_DIR / "01b_EmbryonicBrain_Sensitivity_AllZ5_vs_WT4.csv")
    print(f"    AllZ5 DEGs (padj<0.05): {(s2_df['padj']<0.05).sum():,}", flush=True)

    # SENSITIVITY 3: Q118X (Z1-Z3) vs N1-N3 (excluding hindbrain-outlier N4)
    s3_wt = ["N1", "N2", "N3"]
    s3_s = s3_wt + prim_mut
    s3_meta = emb_meta_all.loc[s3_s].copy()
    s3_meta["group"] = ["Ctrl" if s in s3_wt else "Q118X" for s in s3_s]
    print("  [SENSITIVITY 3] True p.Q118X (Z1-Z3) vs N1-N3 (excl. Hoxb5+ N4), ~sex + group", flush=True)
    s3_raw, _ = run_pydeseq2(emb_cnt_full[s3_s], s3_meta, "~sex + group", ["group", "Q118X", "Ctrl"], 10, 3, 6)
    s3_df = annotate_and_save_emb(s3_raw, emb_cnt_full, emb_tpm_full, s3_wt, prim_mut, OUT_DIR / "01b_EmbryonicBrain_Sensitivity_Q118X_vs_N1toN3.csv")
    print(f"    Q118X vs N1-N3 DEGs (padj<0.05): {(s3_df['padj']<0.05).sum():,}", flush=True)

    # ── 2. Load Human iPSC-derived NSC RNAi ──────────────────────────────────
    print("\n[2/6] Loading Human NSC RNAi counts, FPKM, and running PyDESeq2...", flush=True)
    nsc_cnt_full = pd.read_csv(NSC_BASE / r"3.Quant\1.Count\gene_count.xls", sep="\t", index_col="gene_id")
    nsc_fpkm_full = pd.read_csv(NSC_BASE / r"3.Quant\1.Count\gene_fpkm.xls", sep="\t", index_col="gene_id")
    nsc_novo = pd.read_csv(NSC_BASE / r"0.SupFile\all_compare.xls", sep="\t", index_col="gene_id", low_memory=False)
    nsc_wt_s = ["N1", "N2", "N3"]
    nsc_kd_s = ["ZC4H2_siRNA1", "ZC4H2_siRNA2", "ZC4H2_siRNA3"]
    nsc_samples = nsc_wt_s + nsc_kd_s
    nsc_meta = pd.DataFrame({
        "sample_id": nsc_samples,
        "group": ["Ctrl"] * 3 + ["ZC4H2_shRNA"] * 3,
        "allele_group": ["Ctrl"] * 3 + ["ZC4H2_shRNA"] * 3,
        "sex": ["M"] * 6,
    }).set_index("sample_id")

    nsc_res, nsc_norm_log2 = run_pydeseq2(
        nsc_cnt_full[nsc_samples], nsc_meta, design="~group",
        contrast=["group", "ZC4H2_shRNA", "Ctrl"], min_count=10, min_samples=2, n_cpus=6,
    )
    nsc_res["gene"] = nsc_cnt_full.loc[nsc_res.index, "gene_name"].values
    nsc_res["chrom"] = nsc_cnt_full.loc[nsc_res.index, "gene_chr"].astype(str).values
    nsc_res["biotype"] = nsc_cnt_full.loc[nsc_res.index, "gene_biotype"].values
    nsc_res["Ctrl_mean_FPKM"] = nsc_fpkm_full.loc[nsc_res.index, nsc_wt_s].mean(axis=1).round(4)
    nsc_res["KD_mean_FPKM"] = nsc_fpkm_full.loc[nsc_res.index, nsc_kd_s].mean(axis=1).round(4)
    nsc_res["Ctrl_FPKM_percentile"] = add_pct_rank(nsc_res["Ctrl_mean_FPKM"])

    common_novo = nsc_res.index.intersection(nsc_novo.index)
    v_pair = pd.DataFrame({
        "ours": nsc_res.loc[common_novo, "log2FoldChange"],
        "novo": pd.to_numeric(nsc_novo.loc[common_novo, "SvsN_log2FoldChange"], errors="coerce"),
    }).dropna()
    novo_r = float(stats.pearsonr(v_pair["ours"], v_pair["novo"])[0])
    print(f"  NSC PyDESeq2 vs Novogene DESeq2 log2FC Pearson r = {novo_r:.5f} (n={len(v_pair):,})", flush=True)

    # 1:1 Human <-> Mouse ortholog map
    print("\n[3/6] Building audited 1:1 Human<->Mouse ortholog map...", flush=True)
    ortho_df = build_1to1_ortholog_map(
        nsc_res["gene"].dropna().unique().tolist(),
        emb_res["gene"].dropna().unique().tolist(),
    )
    ortho_df.to_csv(OUT_DIR / "01g_Human_Mouse_1to1_Orthologs.csv", index=False)
    hs_to_mm = dict(zip(ortho_df["human_symbol"], ortho_df["mouse_symbol"]))
    mm_to_hs = dict(zip(ortho_df["mouse_symbol"], ortho_df["human_symbol"]))
    nsc_pc_n = int((nsc_res["biotype"] == "protein_coding").sum())
    emb_pc_n = int((emb_res["biotype"] == "protein_coding").sum())
    ortho_rate_nsc = round(len(ortho_df) / max(nsc_pc_n, 1) * 100, 2)
    ortho_rate_emb = round(len(ortho_df) / max(emb_pc_n, 1) * 100, 2)
    print(f"  1:1 orthologs: {len(ortho_df):,} ({ortho_rate_nsc}% NSC PC; {ortho_rate_emb}% Brain PC)", flush=True)

    nsc_res["mouse_ortholog"] = nsc_res["gene"].map(hs_to_mm)
    nsc_res = nsc_res.reset_index()
    nsc_cols = ["gene_id", "gene", "mouse_ortholog", "chrom", "biotype", "baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj", "Ctrl_mean_FPKM", "KD_mean_FPKM", "Ctrl_FPKM_percentile"]
    nsc_res = nsc_res[[c for c in nsc_cols if c in nsc_res.columns]].sort_values("padj", na_position="last")
    nsc_res.to_csv(OUT_DIR / "01c_NSC_RNAi_DEGs.csv", index=False)
    print(f"  NSC DEGs (padj<0.05): {(nsc_res['padj']<0.05).sum():,} (Up={((nsc_res['padj']<0.05)&(nsc_res['log2FoldChange']>0)).sum():,}, Down={((nsc_res['padj']<0.05)&(nsc_res['log2FoldChange']<0)).sum():,})", flush=True)

    pca_nsc, corr_nsc = compute_pca_and_corr(nsc_norm_log2, nsc_meta, "NSC_RNAi")
    pd.concat([pca_emb, pca_nsc], ignore_index=True).to_csv(OUT_DIR / "01e_Bulk_PCA_Coords.csv", index=False)
    pd.concat([corr_emb, corr_nsc], axis=0).to_csv(OUT_DIR / "01f_Bulk_Sample_Corr.csv")

    # Audit summary table (including all 3 sensitivity contrasts)
    audit_rows = [
        {
            "dataset": "EmbryonicBrain_Primary_Q118X_vs_WT4",
            "species": "Mus musculus (GRCm39_iCre, direct CRISPR F0 GJS022021085713-09, iCre=0)",
            "file_type": "Raw PE150 FASTQ -> STAR 2.7.11b GeneCounts + SJ.out.tab + locus BAM",
            "source_path": r"F:\ZC4H2项目\ZC4H2胎鼠脑组织RNA-seq",
            "n_ctrl": 4, "n_mut": 3,
            "ctrl_samples": "N1(F),N2(M),N3(F),N4(M,Hoxb5+)",
            "mut_samples": "Z1(M,75%),Z2(F,94.4%),Z3(M,100%)",
            "excluded_note": "Z4 (M, c.350_352del in-frame p.Leu117del, 98.7%) & Z5 (F, c.351delG NMD-escape, 57.3%) held out for allelic comparison",
            "de_method": "PyDESeq2 0.7.0 (design=~sex + group)",
            "n_genes_tested": len(emb_res), "n_protein_coding_tested": emb_pc_n,
            "n_deg_padj05": int((emb_res["padj"] < 0.05).sum()),
            "n_deg_up": int(((emb_res["padj"] < 0.05) & (emb_res["log2FoldChange"] > 0)).sum()),
            "n_deg_down": int(((emb_res["padj"] < 0.05) & (emb_res["log2FoldChange"] < 0)).sum()),
            "ortho_1to1_count": len(ortho_df), "ortho_1to1_pct_pc": ortho_rate_emb,
            "pc1_var_pct": float(pca_emb["PC1_var_pct"].iloc[0]), "pc2_var_pct": float(pca_emb["PC2_var_pct"].iloc[0]),
        },
        {
            "dataset": "EmbryonicBrain_Sens1_LoF4_vs_WT4",
            "species": "Mus musculus", "file_type": "Sensitivity contrast", "source_path": r"F:\ZC4H2项目\ZC4H2胎鼠脑组织RNA-seq",
            "n_ctrl": 4, "n_mut": 4, "ctrl_samples": "N1-N4 (2M+2F)", "mut_samples": "Z1,Z2,Z3,Z5 (2M+2F, all C-ZnF lost)",
            "excluded_note": "Excludes Z4 (in-frame)", "de_method": "PyDESeq2 0.7.0 (design=~sex + group)",
            "n_genes_tested": len(s1_df), "n_protein_coding_tested": emb_pc_n,
            "n_deg_padj05": int((s1_df["padj"] < 0.05).sum()),
            "n_deg_up": int(((s1_df["padj"] < 0.05) & (s1_df["log2FoldChange"] > 0)).sum()),
            "n_deg_down": int(((s1_df["padj"] < 0.05) & (s1_df["log2FoldChange"] < 0)).sum()),
            "ortho_1to1_count": len(ortho_df), "ortho_1to1_pct_pc": ortho_rate_emb,
            "pc1_var_pct": np.nan, "pc2_var_pct": np.nan,
        },
        {
            "dataset": "EmbryonicBrain_Sens2_AllZ5_vs_WT4",
            "species": "Mus musculus", "file_type": "Sensitivity contrast", "source_path": r"F:\ZC4H2项目\ZC4H2胎鼠脑组织RNA-seq",
            "n_ctrl": 4, "n_mut": 5, "ctrl_samples": "N1-N4 (2M+2F)", "mut_samples": "Z1-Z5 (3M+2F, mixed 3 alleles)",
            "excluded_note": "None", "de_method": "PyDESeq2 0.7.0 (design=~sex + group)",
            "n_genes_tested": len(s2_df), "n_protein_coding_tested": emb_pc_n,
            "n_deg_padj05": int((s2_df["padj"] < 0.05).sum()),
            "n_deg_up": int(((s2_df["padj"] < 0.05) & (s2_df["log2FoldChange"] > 0)).sum()),
            "n_deg_down": int(((s2_df["padj"] < 0.05) & (s2_df["log2FoldChange"] < 0)).sum()),
            "ortho_1to1_count": len(ortho_df), "ortho_1to1_pct_pc": ortho_rate_emb,
            "pc1_var_pct": np.nan, "pc2_var_pct": np.nan,
        },
        {
            "dataset": "EmbryonicBrain_Sens3_Q118X_vs_N1toN3",
            "species": "Mus musculus", "file_type": "Sensitivity contrast", "source_path": r"F:\ZC4H2项目\ZC4H2胎鼠脑组织RNA-seq",
            "n_ctrl": 3, "n_mut": 3, "ctrl_samples": "N1-N3 (1M+2F)", "mut_samples": "Z1-Z3 (2M+1F)",
            "excluded_note": "Excludes N4 (Hoxb5+ hindbrain outlier), Z4, Z5", "de_method": "PyDESeq2 0.7.0 (design=~sex + group)",
            "n_genes_tested": len(s3_df), "n_protein_coding_tested": emb_pc_n,
            "n_deg_padj05": int((s3_df["padj"] < 0.05).sum()),
            "n_deg_up": int(((s3_df["padj"] < 0.05) & (s3_df["log2FoldChange"] > 0)).sum()),
            "n_deg_down": int(((s3_df["padj"] < 0.05) & (s3_df["log2FoldChange"] < 0)).sum()),
            "ortho_1to1_count": len(ortho_df), "ortho_1to1_pct_pc": ortho_rate_emb,
            "pc1_var_pct": np.nan, "pc2_var_pct": np.nan,
        },
        {
            "dataset": "NSC_RNAi",
            "species": "Homo sapiens (GRCh38 Ensembl, ATCC ACS-1011 male iPSC-NSC)",
            "file_type": "Pre-quantified gene_count.xls + gene_fpkm.xls + 5 rMATS AS tables",
            "source_path": str(NSC_BASE),
            "n_ctrl": 3, "n_mut": 3,
            "ctrl_samples": "N1,N2,N3 (M)", "mut_samples": "ZC4H2_siRNA1..3 (M, shRNA-1)",
            "excluded_note": "Pure acute LoF (no truncated protein)",
            "de_method": f"PyDESeq2 0.7.0 (design=~group; Novogene r={novo_r:.4f})",
            "n_genes_tested": len(nsc_res), "n_protein_coding_tested": nsc_pc_n,
            "n_deg_padj05": int((nsc_res["padj"] < 0.05).sum()),
            "n_deg_up": int(((nsc_res["padj"] < 0.05) & (nsc_res["log2FoldChange"] > 0)).sum()),
            "n_deg_down": int(((nsc_res["padj"] < 0.05) & (nsc_res["log2FoldChange"] < 0)).sum()),
            "ortho_1to1_count": len(ortho_df), "ortho_1to1_pct_pc": ortho_rate_nsc,
            "pc1_var_pct": float(pca_nsc["PC1_var_pct"].iloc[0]), "pc2_var_pct": float(pca_nsc["PC2_var_pct"].iloc[0]),
        },
    ]
    pd.DataFrame(audit_rows).to_csv(OUT_DIR / "01_New_Bulk_Datasets_Audit.csv", index=False)

    # ── 3. Path A (NMD) & Allelic Audit across all 3 datasets ────────────────
    print("\n[4/6] Auditing Zc4h2, Rnf220, and NMD machinery genes...", flush=True)
    b5 = pd.read_csv(BATCH5_CSV)
    thal_b5 = b5[b5["celltype"] == "Thal_Relay_Rnf220"].set_index("gene")

    adata = ad.read_h5ad(H5AD_PATH)
    X_cnt = adata.layers["counts"].tocsr() if sp.issparse(adata.layers["counts"]) else sp.csr_matrix(adata.layers["counts"])
    obs_df = adata.obs.copy()
    var_names = adata.var_names.tolist()
    var_idx = {g: i for i, g in enumerate(var_names)}

    ctrl_m_mask = (obs_df["group_clean"] == "Control_M").values
    hemi_m_mask = (obs_df["group_clean"] == "Hemi_M").values
    ctrl_tot = float(X_cnt[ctrl_m_mask].sum())
    hemi_tot = float(X_cnt[hemi_m_mask].sum())

    def sn_pb_stats(gene_name: str) -> dict:
        if gene_name not in var_idx:
            return {"sn_wb_ctrl_cpm": np.nan, "sn_wb_hemi_cpm": np.nan, "sn_wb_log2fc": np.nan, "sn_thal_b5_lfc": np.nan, "sn_thal_b5_fdr": np.nan}
        gcol = np.asarray(X_cnt[:, var_idx[gene_name]].todense()).ravel()
        c_cpm = gcol[ctrl_m_mask].sum() / max(ctrl_tot, 1.0) * 1e6
        h_cpm = gcol[hemi_m_mask].sum() / max(hemi_tot, 1.0) * 1e6
        tlfc = float(thal_b5.loc[gene_name, "logFC"]) if gene_name in thal_b5.index else np.nan
        tfdr = float(thal_b5.loc[gene_name, "FDR"]) if gene_name in thal_b5.index else np.nan
        return {
            "sn_wb_ctrl_cpm": round(c_cpm, 3), "sn_wb_hemi_cpm": round(h_cpm, 3),
            "sn_wb_log2fc": round(float(np.log2((h_cpm + 0.1) / (c_cpm + 0.1))), 4),
            "sn_thal_b5_lfc": round(tlfc, 4) if np.isfinite(tlfc) else np.nan,
            "sn_thal_b5_fdr": tfdr,
        }

    emb_by_gene = emb_res.sort_values("baseMean", ascending=False).drop_duplicates("gene").set_index("gene")
    emb_tpm_uniq_all = emb_tpm_full.copy()
    emb_tpm_uniq_all["s"] = emb_tpm_uniq_all[emb_samples].sum(axis=1)
    emb_tpm_uniq_all = emb_tpm_uniq_all.sort_values("s", ascending=False).drop_duplicates("gene_name").set_index("gene_name")
    nsc_by_gene = nsc_res.sort_values("baseMean", ascending=False).drop_duplicates("gene").set_index("gene")

    wt_ie5 = float(emb_meta_all.loc[prim_wt, "intron_to_exon5_ratio"].mean())
    q_ie5 = float(emb_meta_all.loc[prim_mut, "intron_to_exon5_ratio"].mean())

    nmd_rows = []
    for g in ["Zc4h2", "Rnf220"] + NMD_GENES_MM:
        hs = mm_to_hs.get(g, g.upper())
        sn_s = sn_pb_stats(g)
        er = emb_by_gene.loc[g] if g in emb_by_gene.index else None
        nr = nsc_by_gene.loc[hs] if hs in nsc_by_gene.index else None
        z4_tpm = float(emb_tpm_uniq_all.loc[g, "Z4"]) if g in emb_tpm_uniq_all.index else np.nan
        z5_tpm = float(emb_tpm_uniq_all.loc[g, "Z5"]) if g in emb_tpm_uniq_all.index else np.nan
        nmd_rows.append({
            "mouse_gene": g, "human_gene": hs,
            "category": "Target_Key" if g in ("Zc4h2", "Rnf220") else "NMD_Machinery",
            **sn_s,
            "emb_ctrl_TPM": float(er["WT_mean_TPM"]) if er is not None else np.nan,
            "emb_Q118X_TPM": float(er["Mut_mean_TPM"]) if er is not None else np.nan,
            "emb_Z4_inframe_TPM": round(z4_tpm, 4) if np.isfinite(z4_tpm) else np.nan,
            "emb_Z5_escape_TPM": round(z5_tpm, 4) if np.isfinite(z5_tpm) else np.nan,
            "emb_TPM_pct": float(er["WT_TPM_percentile"]) if er is not None else np.nan,
            "emb_log2FC": round(float(er["log2FoldChange"]), 4) if er is not None else np.nan,
            "emb_stat": round(float(er["stat"]), 4) if er is not None else np.nan,
            "emb_padj": float(er["padj"]) if er is not None and pd.notna(er["padj"]) else np.nan,
            "wt_intron_exon5_ratio": round(wt_ie5, 4) if g == "Zc4h2" else np.nan,
            "q118x_intron_exon5_ratio": round(q_ie5, 4) if g == "Zc4h2" else np.nan,
            "nsc_ctrl_FPKM": float(nr["Ctrl_mean_FPKM"]) if nr is not None else np.nan,
            "nsc_kd_FPKM": float(nr["KD_mean_FPKM"]) if nr is not None else np.nan,
            "nsc_FPKM_pct": float(nr["Ctrl_FPKM_percentile"]) if nr is not None else np.nan,
            "nsc_log2FC": round(float(nr["log2FoldChange"]), 4) if nr is not None else np.nan,
            "nsc_stat": round(float(nr["stat"]), 4) if nr is not None else np.nan,
            "nsc_padj": float(nr["padj"]) if nr is not None and pd.notna(nr["padj"]) else np.nan,
        })
    nmd_df = pd.DataFrame(nmd_rows)
    nmd_df.to_csv(OUT_DIR / "01d_Zc4h2_Rnf220_NMD_Comparison.csv", index=False)
    print(nmd_df[nmd_df["category"] == "Target_Key"][["mouse_gene", "sn_thal_b5_lfc", "emb_ctrl_TPM", "emb_Q118X_TPM", "emb_Z4_inframe_TPM", "emb_Z5_escape_TPM", "emb_log2FC", "emb_padj", "nsc_ctrl_FPKM", "nsc_log2FC", "nsc_padj"]].to_string(index=False), flush=True)
    print(f"  Zc4h2 intron-only/exon5 ratio: WT={wt_ie5:.4f} vs Q118X={q_ie5:.4f} ({q_ie5/max(wt_ie5,1e-6):.1f}x increase!)", flush=True)

    # ── 4. Task 2A: Embryonic Brain Bulk GSEA Replication (Primary Q118X) ────
    print("\n[5/6] Running Embryonic Brain Bulk GSEA replication (Q118X vs WT, 2,000 perms)...", flush=True)
    emb_auto = emb_res[emb_res["chrom"].isin(AUTOSOMES_MM)].dropna(subset=["stat", "gene"]).copy()
    emb_auto["abs_stat"] = emb_auto["stat"].abs()
    emb_rank = emb_auto.sort_values("abs_stat", ascending=False).drop_duplicates("gene").set_index("gene")["stat"].sort_values(ascending=False)

    def get_b5_set(ct: str, direction: str, fdr_thr: float | None = None, p_thr: float | None = None, top_n: int | None = None) -> list[str]:
        sub = b5[(b5["celltype"] == ct) & (b5["is_autosome"] == True)].copy()
        if fdr_thr is not None:
            sub = sub[sub["FDR"] < fdr_thr]
        elif p_thr is not None:
            sub = sub[sub["PValue"] < p_thr]
        sub = sub[sub["logFC"] > 0] if direction == "Up" else sub[sub["logFC"] < 0]
        if top_n is not None and len(sub) > top_n:
            sub = sub.reindex(sub["logFC"].abs().sort_values(ascending=False).index).head(top_n)
        return sorted(sub["gene"].dropna().unique().tolist())

    collectri_mm = dc.op.collectri(organism="mouse")
    hdac5_all = sorted(collectri_mm[collectri_mm["source"] == "Hdac5"]["target"].unique().tolist())
    hdac5_rep = sorted(collectri_mm[(collectri_mm["source"] == "Hdac5") & (collectri_mm["weight"] < 0)]["target"].unique().tolist())

    epi_df = pd.read_csv(S2C_EPI_CSV)
    epi_sets = {}
    for _, r in epi_df.drop_duplicates("module").iterrows():
        mname = str(r["module"]).split(" (")[0].replace(" ", "_").replace("/", "_")
        epi_sets[f"Epi_{mname}"] = [x.strip() for x in str(r["genes"]).split(",") if x.strip()]

    gene_sets = {
        "Thal_Relay_400_Up": get_b5_set("Thal_Relay_Rnf220", "Up", fdr_thr=0.05),
        "Thal_Relay_400_Down": get_b5_set("Thal_Relay_Rnf220", "Down", fdr_thr=0.05),
        "ExN_L5_6_SCPN_Nom_Up": get_b5_set("ExN_L5_6_SCPN", "Up", p_thr=0.05, top_n=250),
        "ExN_L5_6_SCPN_Nom_Down": get_b5_set("ExN_L5_6_SCPN", "Down", p_thr=0.05, top_n=250),
        "Microglia_BAM_Act_Up": get_b5_set("Microglia_BAM", "Up", p_thr=0.05, top_n=250),
        "Microglia_BAM_Nom_Down": get_b5_set("Microglia_BAM", "Down", p_thr=0.05, top_n=250),
        "Hdac5_CollecTRI_All": hdac5_all,
        "Hdac5_CollecTRI_Repressed": hdac5_rep,
        "OXPHOS_Complex_I_IV": sorted([g for g in emb_rank.index if g.startswith(OXPHOS_PREFIXES_MM)]),
        "RNA_Splicing_Core": sorted([g for g in SPLICING_GENES_MM if g in emb_rank.index]),
        **epi_sets,
    }
    gene_sets = {k: v for k, v in gene_sets.items() if len(set(v) & set(emb_rank.index)) >= 5}
    for mk in ("Marchf1", "Insyn2b", "Ptpre", "Ctnna2"):
        print(f"  Microglia_BAM_Act_Up contains {mk}: {mk in gene_sets.get('Microglia_BAM_Act_Up', [])}", flush=True)

    pre = gp.prerank(
        rnk=emb_rank, gene_sets=gene_sets, min_size=5, max_size=1000,
        permutation_num=2000, seed=42, threads=6, outdir=None, no_plot=True, verbose=False,
    )
    gsea_res = pre.res2d.copy().sort_values("FDR q-val")
    gsea_res.to_csv(OUT_DIR / "02a_EmbryonicBrain_GSEA_Replication.csv", index=False)
    print(gsea_res[["Term", "NES", "NOM p-val", "FDR q-val", "Tag %"]].to_string(index=False), flush=True)

    curves = {}
    for term in pre.results:
        r = pre.results[term]
        curves[term] = {
            "nes": float(r["nes"]), "pval": float(r["pval"]), "fdr": float(r["fdr"]),
            "hits": [int(x) for x in r["hits"]], "res": [round(float(x), 5) for x in r["RES"]],
        }
    (OUT_DIR / "02a_GSEA_Curves.json").write_text(json.dumps(curves), encoding="utf-8")

    # Core axis comparison table (including sensitivity LoF4 & Q118X_vs_N1toN3 log2FC!)
    s1_idx = s1_df.sort_values("baseMean", ascending=False).drop_duplicates("gene").set_index("gene")
    s3_idx = s3_df.sort_values("baseMean", ascending=False).drop_duplicates("gene").set_index("gene")
    core_rows = []
    for g in CORE_AXIS_MM:
        hs = mm_to_hs.get(g, g.upper())
        tb = thal_b5.loc[g] if g in thal_b5.index else None
        er = emb_by_gene.loc[g] if g in emb_by_gene.index else None
        nr = nsc_by_gene.loc[hs] if hs in nsc_by_gene.index else None
        sn_lfc = float(tb["logFC"]) if tb is not None else np.nan
        emb_lfc = float(er["log2FoldChange"]) if er is not None else np.nan
        nsc_lfc = float(nr["log2FoldChange"]) if nr is not None else np.nan
        core_rows.append({
            "mouse_gene": g, "human_gene": hs,
            "snRNA_Thal_b5_logFC": round(sn_lfc, 4) if np.isfinite(sn_lfc) else np.nan,
            "snRNA_Thal_b5_P": float(tb["PValue"]) if tb is not None else np.nan,
            "snRNA_Thal_b5_FDR": float(tb["FDR"]) if tb is not None else np.nan,
            "emb_WT_TPM": float(er["WT_mean_TPM"]) if er is not None else np.nan,
            "emb_Q118X_TPM": float(er["Mut_mean_TPM"]) if er is not None else np.nan,
            "emb_log2FC": round(emb_lfc, 4) if np.isfinite(emb_lfc) else np.nan,
            "emb_stat": round(float(er["stat"]), 4) if er is not None else np.nan,
            "emb_pvalue": float(er["pvalue"]) if er is not None and pd.notna(er["pvalue"]) else np.nan,
            "emb_padj": float(er["padj"]) if er is not None and pd.notna(er["padj"]) else np.nan,
            "emb_LoF4_log2FC": round(float(s1_idx.loc[g, "log2FoldChange"]), 4) if g in s1_idx.index else np.nan,
            "emb_Q118X_vs_N1N3_log2FC": round(float(s3_idx.loc[g, "log2FoldChange"]), 4) if g in s3_idx.index else np.nan,
            "dir_concordant_sn_vs_emb": bool(np.sign(sn_lfc) == np.sign(emb_lfc)) if (np.isfinite(sn_lfc) and np.isfinite(emb_lfc)) else None,
            "nsc_Ctrl_FPKM": float(nr["Ctrl_mean_FPKM"]) if nr is not None else np.nan,
            "nsc_log2FC": round(nsc_lfc, 4) if np.isfinite(nsc_lfc) else np.nan,
            "nsc_stat": round(float(nr["stat"]), 4) if nr is not None else np.nan,
            "nsc_pvalue": float(nr["pvalue"]) if nr is not None and pd.notna(nr["pvalue"]) else np.nan,
            "nsc_padj": float(nr["padj"]) if nr is not None and pd.notna(nr["padj"]) else np.nan,
            "dir_concordant_sn_vs_nsc": bool(np.sign(sn_lfc) == np.sign(nsc_lfc)) if (np.isfinite(sn_lfc) and np.isfinite(nsc_lfc)) else None,
        })
    pd.DataFrame(core_rows).to_csv(OUT_DIR / "02b_Core_Axis_Bulk_vs_snRNA.csv", index=False)

    # ── 5. Task 2B: Sparse snRNA-Referenced Bulk Deconvolution (ALL 9 samples) ─
    print("\n[6/6] Running sparse snRNA-referenced Bulk deconvolution (NNLS + NuSVR, all 9 samples)...", flush=True)
    ctrl_idx = np.where(ctrl_m_mask)[0]
    X_ctrl = X_cnt[ctrl_idx]
    var_df = adata.var.copy()
    valid_gene_mask = (
        var_df["chrom"].astype(str).isin(AUTOSOMES_MM)
        & (~var_df["mt"].astype(bool))
        & (~var_df["ribo"].astype(bool))
        & (~var_df["hb"].astype(bool))
        & (~var_df.index.str.lower().str.contains("icre"))
    ).values

    emb_tpm_auto = emb_tpm_full[emb_tpm_full["chrom"].isin(AUTOSOMES_MM)].copy()
    emb_tpm_auto["sum_tpm"] = emb_tpm_auto[emb_samples].sum(axis=1)
    emb_tpm_uniq = emb_tpm_auto.sort_values("sum_tpm", ascending=False).drop_duplicates("gene_name").set_index("gene_name")[emb_samples]

    common_g = [g for g in np.array(var_names)[valid_gene_mask] if g in emb_tpm_uniq.index]
    common_g_idx = np.array([var_idx[g] for g in common_g], dtype=int)
    X_sub = X_ctrl[:, common_g_idx].tocsc()
    Y_bulk_all = emb_tpm_uniq.loc[common_g].values
    cell_totals = np.asarray(X_ctrl.sum(axis=1)).ravel()
    obs_ctrl = obs_df.iloc[ctrl_idx]

    deconv_prop_rows = []
    deconv_stat_rows = []

    for level_col, top_k in [("celltype_L1", 50), ("celltype_L2", 40)]:
        cts = sorted(obs_ctrl[level_col].astype(str).unique().tolist())
        sig_cpm = np.zeros((len(common_g), len(cts)), dtype=np.float64)
        for j, ct in enumerate(cts):
            cm = (obs_ctrl[level_col].astype(str).values == ct)
            csum = np.asarray(X_sub[cm].sum(axis=0)).ravel().astype(np.float64)
            sig_cpm[:, j] = csum / max(float(cell_totals[cm].sum()), 1.0) * 1e6

        sorted_vals = np.sort(sig_cpm, axis=1)
        max1, max2 = sorted_vals[:, -1], sorted_vals[:, -2]
        argmax1 = np.argmax(sig_cpm, axis=1)
        fe_score = (max1 + 1.0) / (max2 + 1.0)
        marker_mask = np.zeros(len(common_g), dtype=bool)
        for j in range(len(cts)):
            idx_j = np.where((argmax1 == j) & (max1 >= 25.0))[0]
            if len(idx_j) > 0:
                marker_mask[idx_j[np.argsort(fe_score[idx_j])[::-1][:top_k]]] = True
        m_idx = np.where(marker_mask)[0]
        print(f"  Deconv {level_col}: {len(cts)} types, {len(m_idx)} markers", flush=True)

        A = sig_cpm[m_idx, :]
        for method in ("NNLS", "NuSVR"):
            props = np.zeros((len(emb_samples), len(cts)), dtype=np.float64)
            for si, s in enumerate(emb_samples):
                y = Y_bulk_all[m_idx, si]
                if method == "NNLS":
                    w, _ = nnls(A, y)
                else:
                    sc_y = np.std(y) if np.std(y) > 0 else 1.0
                    A_s = A / (np.std(A, axis=0, keepdims=True) + 1e-6)
                    svr = NuSVR(kernel="linear", nu=0.5, C=1.0)
                    svr.fit(A_s, y / sc_y)
                    w = np.clip(svr.coef_.ravel(), 0.0, None)
                tot_w = w.sum()
                props[si, :] = (w / tot_w) if tot_w > 0 else (1.0 / len(cts))

            for si, s in enumerate(emb_samples):
                for j, ct in enumerate(cts):
                    deconv_prop_rows.append({
                        "level": level_col, "method": method, "sample_id": s,
                        "allele_group": ALLELE_MAP[s][0],
                        "sex": emb_meta_all.loc[s, "sex"],
                        "cell_type": ct, "proportion": round(float(props[si, j]), 6),
                    })

            wt_idx = [emb_samples.index(s) for s in ["N1", "N2", "N3", "N4"]]
            for cname, mut_list in [("Q118X_vs_WT4", ["Z1", "Z2", "Z3"]), ("LoF4_vs_WT4", ["Z1", "Z2", "Z3", "Z5"])]:
                mt_idx = [emb_samples.index(s) for s in mut_list]
                for j, ct in enumerate(cts):
                    vw, vm = props[wt_idx, j], props[mt_idx, j]
                    mw_p = float(stats.mannwhitneyu(vm, vw, alternative="two-sided").pvalue)
                    t_p = float(stats.ttest_ind(vm, vw, equal_var=False).pvalue) if (np.std(vm) + np.std(vw) > 0) else 1.0
                    l2fc = float(np.log2((vm.mean() + 1e-4) / (vw.mean() + 1e-4)))
                    deconv_stat_rows.append({
                        "contrast": cname, "level": level_col, "method": method, "cell_type": ct,
                        "mean_Ctrl": round(float(vw.mean()), 5), "mean_Mut": round(float(vm.mean()), 5),
                        "diff_Mut_minus_Ctrl": round(float(vm.mean() - vw.mean()), 5),
                        "Prop_log2FC": round(l2fc, 4), "MWU_p": mw_p, "Welch_t_p": t_p,
                    })

    pd.DataFrame(deconv_prop_rows).to_csv(OUT_DIR / "02c_Bulk_Deconvolution_Proportions.csv", index=False)
    ds_df = pd.DataFrame(deconv_stat_rows)
    ds_df.to_csv(OUT_DIR / "02c_Bulk_Deconvolution_Stats.csv", index=False)
    key_l2 = ["Thal_Relay_Rnf220", "Microglia_BAM", "ExN_L5_6_SCPN", "OPC"]
    print("\n  Key L2 deconvolution (Primary Q118X_vs_WT4):")
    print(ds_df[(ds_df["contrast"] == "Q118X_vs_WT4") & (ds_df["level"] == "celltype_L2") & (ds_df["cell_type"].isin(key_l2))].sort_values(["cell_type", "method"]).to_string(index=False), flush=True)
    print(f"\nDONE 20b_stage8_bulk_de_gsea_deconv.py in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
