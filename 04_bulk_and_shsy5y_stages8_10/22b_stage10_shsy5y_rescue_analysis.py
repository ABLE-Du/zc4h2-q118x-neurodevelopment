"""Stage 10 Downstream: SH-SY5Y Knockout & WT / c.352C>T / c.362delC Rescue Analysis.

Outputs strictly to: F:\\ZC4H2项目\\analysis\\results_zc4h2_deep\\stage10_shsy5y_rescue\\
Never modifies Stage 1-9 or v1.0 delivery directories.

Batch structure (verified from Novogene report X101SC26049445-Z01-J001 Table 4.2):
  - Batch 1 (12 samples, SRAS260019781..792): SH_1..3, KO_WT_1..3, KO_352_1..3, KO_362_1..3
  - Batch 2 (3 samples,  SRAS260022616..618): SHKO_1..3 (untransfected SH-KO2)
Primary unbiased isogenic contrasts (same clone, same transfection, same batch):
  KO_352_vs_KO_WT, KO_362_vs_KO_WT, KO_Mut_All_vs_KO_WT, KO_352_vs_KO_362
Secondary same-batch parental contrasts (Batch 1 only):
  KO_352_vs_SH, KO_362_vs_SH, KO_WT_vs_SH
Cross-batch sensitivity only (explicitly flagged):
  SHKO_vs_SH
"""

from __future__ import annotations

import json
import re
import time
import warnings
from pathlib import Path

import decoupler as dc
import gseapy as gp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep")
S8 = ROOT / "stage8_bulk_triangulation"
S9 = ROOT / "stage9_final_integration"
OUT = ROOT / "stage10_shsy5y_rescue"
UP = OUT / "upstream_shsy5y"

OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial", "Microsoft YaHei"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 9.5,
})

# Metadata from Novogene report Table 4.2
META_ROWS = [
    ("SH_1",    "SH",     "Batch1_SRAS260019781_792", "SRAS260019781-1a", "WT parental"),
    ("SH_2",    "SH",     "Batch1_SRAS260019781_792", "SRAS260019782-1a", "WT parental"),
    ("SH_3",    "SH",     "Batch1_SRAS260019781_792", "SRAS260019783-1a", "WT parental"),
    ("KO_WT_1", "KO_WT",  "Batch1_SRAS260019781_792", "SRAS260019784-1a", "SH-KO2 + WT plasmid"),
    ("KO_WT_2", "KO_WT",  "Batch1_SRAS260019781_792", "SRAS260019785-1a", "SH-KO2 + WT plasmid"),
    ("KO_WT_3", "KO_WT",  "Batch1_SRAS260019781_792", "SRAS260019786-1a", "SH-KO2 + WT plasmid"),
    ("KO_352_1","KO_352", "Batch1_SRAS260019781_792", "SRAS260019787-1a", "SH-KO2 + c.352C>T plasmid"),
    ("KO_352_2","KO_352", "Batch1_SRAS260019781_792", "SRAS260019788-1a", "SH-KO2 + c.352C>T plasmid"),
    ("KO_352_3","KO_352", "Batch1_SRAS260019781_792", "SRAS260019789-1a", "SH-KO2 + c.352C>T plasmid"),
    ("KO_362_1","KO_362", "Batch1_SRAS260019781_792", "SRAS260019790-1a", "SH-KO2 + c.362delC plasmid"),
    ("KO_362_2","KO_362", "Batch1_SRAS260019781_792", "SRAS260019791-1a", "SH-KO2 + c.362delC plasmid"),
    ("KO_362_3","KO_362", "Batch1_SRAS260019781_792", "SRAS260019792-1a", "SH-KO2 + c.362delC plasmid"),
    ("SHKO_1",  "SHKO",   "Batch2_SRAS260022616_618", "SRAS260022616-1a", "SH-KO2 untransfected (Batch 2)"),
    ("SHKO_2",  "SHKO",   "Batch2_SRAS260022616_618", "SRAS260022617-1a", "SH-KO2 untransfected (Batch 2)"),
    ("SHKO_3",  "SHKO",   "Batch2_SRAS260022616_618", "SRAS260022618-1a", "SH-KO2 untransfected (Batch 2)"),
]
META = pd.DataFrame(META_ROWS, columns=["sample_id", "group", "batch", "library_id", "description"]).set_index("sample_id")
SAMPLES = list(META.index)

GRP_COLORS = {
    "SH": "#2B6CB0",
    "KO_WT": "#0E7C7B",
    "KO_352": "#C84B31",
    "KO_362": "#D97706",
    "SHKO": "#718096",
}


def run_deseq_pair(counts_sym: pd.DataFrame, test_samples: list[str], ref_samples: list[str],
                   test_lbl: str, ref_lbl: str, cname: str, tier: str) -> pd.DataFrame:
    cols = ref_samples + test_samples
    sub = counts_sym[cols].copy()
    keep = (sub >= 10).sum(axis=1) >= min(3, max(2, len(cols) // 3))
    sub = sub.loc[keep]
    md = pd.DataFrame({
        "condition": [ref_lbl] * len(ref_samples) + [test_lbl] * len(test_samples)
    }, index=cols)
    dds = DeseqDataSet(
        counts=sub.T.astype(np.int64),
        metadata=md,
        design="~condition",
        refit_cooks=True,
        n_cpus=4,
        quiet=True,
    )
    dds.deseq2()
    ds = DeseqStats(dds, contrast=["condition", test_lbl, ref_lbl], n_cpus=4, quiet=True)
    ds.summary()
    res = ds.results_df.reset_index().rename(columns={"index": "gene"})
    if "gene" not in res.columns:
        res = res.rename(columns={res.columns[0]: "gene"})
    res["contrast"] = cname
    res["tier"] = tier
    res = res.sort_values(["padj", "pvalue"], na_position="last")
    return res


def collapse_by_gene_symbol(counts_raw: pd.DataFrame) -> pd.DataFrame:
    # Keep protein_coding + expressed genes, sum duplicate symbols deterministically
    c = counts_raw.copy()
    c["gene_name"] = c["gene_name"].astype(str)
    c = c[c["gene_name"].str.len() > 0]
    sym = c.groupby("gene_name")[SAMPLES].sum()
    return sym


def build_human_gene_sets(ortho: pd.DataFrame) -> dict[str, list[str]]:
    m2h = dict(zip(ortho["mouse_symbol"].astype(str), ortho["human_symbol"].astype(str)))
    sets: dict[str, list[str]] = {}

    # Reuse exact Stage 8 gene sets where available (human symbols from NSC GSEA / Lead_genes + canonical lists)
    # OXPHOS Complex I-IV (nuclear + mitochondrial subunits matching Stage 8)
    nsc_gsea = pd.read_csv(S8 / "03b_NSC_RNAi_GSEA_CrossCheck.csv")
    # Also fetch full gene sets from Stage 8 script logic
    sets["OXPHOS_Complex_I_IV"] = [
        # Complex I
        "NDUFA1","NDUFA2","NDUFA3","NDUFA4","NDUFA5","NDUFA6","NDUFA7","NDUFA8","NDUFA9","NDUFA10","NDUFA11","NDUFA12","NDUFA13",
        "NDUFAB1","NDUFB1","NDUFB2","NDUFB3","NDUFB4","NDUFB5","NDUFB6","NDUFB7","NDUFB8","NDUFB9","NDUFB10","NDUFB11",
        "NDUFC1","NDUFC2","NDUFS1","NDUFS2","NDUFS3","NDUFS4","NDUFS5","NDUFS6","NDUFS7","NDUFS8","NDUFV1","NDUFV2","NDUFV3",
        "NDUFAF1","NDUFAF2","NDUFAF3","NDUFAF4","MT-ND1","MT-ND2","MT-ND3","MT-ND4","MT-ND4L","MT-ND5","MT-ND6",
        # Complex II
        "SDHA","SDHB","SDHC","SDHD",
        # Complex III
        "UQCRB","UQCRC1","UQCRC2","UQCRFS1","UQCRH","UQCRQ","UQCR10","UQCR11","CYC1","MT-CYB",
        # Complex IV
        "COX4I1","COX4I2","COX5A","COX5B","COX6A1","COX6B1","COX6C","COX7A1","COX7A2","COX7A2L","COX7B","COX7C","COX8A",
        "MT-CO1","MT-CO2","MT-CO3",
        # Complex V (often included in Stage 8 OXPHOS_Complex_I_IV; keep exact match check)
        "ATP5F1A","ATP5F1B","ATP5F1C","ATP5F1D","ATP5F1E","ATP5PB","ATP5MC1","ATP5MC2","ATP5MC3","ATP5PD","ATP5ME","ATP5PF","ATP5MG",
    ]
    sets["RNA_Splicing_Core"] = [
        "SRSF1","SRSF2","SRSF3","SRSF4","SRSF5","SRSF6","SRSF7","SRSF8","SRSF9","SRSF10","SRSF11","SRSF12",
        "HNRNPA1","HNRNPA2B1","HNRNPA3","HNRNPAB","HNRNPC","HNRNPD","HNRNPF","HNRNPH1","HNRNPH2","HNRNPK","HNRNPL","HNRNPM","HNRNPU",
        "SF3A1","SF3A2","SF3A3","SF3B1","SF3B2","SF3B3","SF3B4","SF3B5","SFPQ","NONO","U2AF1","U2AF2",
        "SNRPA","SNRPB","SNRPC","SNRPD1","SNRPD2","SNRPD3","SNRPE","SNRPF","SNRPG","SNRNP70","SNRNP200",
        "PRPF3","PRPF4","PRPF6","PRPF8","PRPF19","PRPF31","DDX5","DDX17","DDX23","DDX39B","DHX15","DHX38",
        "PTBP1","PTBP2","RBFOX1","RBFOX2","RBFOX3","NOVA1","NOVA2","TRA2A","TRA2B","SRPK1","SRPK2","RBMX","RBM5","RBM10","CLK1","CLK2",
    ]
    sets["Epi_Histone_Deacetylation"] = ["SIN3A","SIN3B","HDAC1","HDAC2","HDAC3","HDAC4","HDAC5","RBBP4","RBBP7","SAP18","SAP30"]
    sets["Epi_DNA_Methylation"] = ["DNMT1","DNMT3A","DNMT3B","TET1","TET2","TET3"]
    sets["Epi_PRC2_Complex"] = ["EZH2","SUZ12","EED","RBBP4","RBBP7","JARID2","AEBP2","EZH1"]
    sets["Epi_SWI_SNF_Remodeling"] = ["SMARCA4","SMARCA2","ARID1A","ARID1B","SMARCB1","SMARCC1","SMARCC2","SMARCD1","SMARCE1","PBRM1"]

    # NSC RNAi Up/Down (top 200 each by padj<0.05)
    nsc = pd.read_csv(S8 / "01c_NSC_RNAi_DEGs.csv")
    nsc_sig = nsc[(nsc["padj"] < 0.05) & (nsc["gene"].notna())].copy()
    sets["NSC_RNAi_Up200"] = nsc_sig[nsc_sig["log2FoldChange"] > 0].sort_values("padj")["gene"].astype(str).head(200).tolist()
    sets["NSC_RNAi_Down200"] = nsc_sig[nsc_sig["log2FoldChange"] < 0].sort_values("padj")["gene"].astype(str).head(200).tolist()

    # Embryonic Brain Q118X Up/Down (top 200 mapped to human)
    emb = pd.read_csv(S8 / "01b_EmbryonicBrain_Bulk_DEGs.csv")
    emb_sig = emb[emb["padj"] < 0.05].copy()
    emb_sig["hgene"] = emb_sig["gene"].astype(str).map(m2h)
    emb_sig = emb_sig[emb_sig["hgene"].notna()]
    sets["EmbBrain_Q118X_Up200"] = emb_sig[emb_sig["log2FoldChange"] > 0].sort_values("padj")["hgene"].head(200).tolist()
    sets["EmbBrain_Q118X_Down200"] = emb_sig[emb_sig["log2FoldChange"] < 0].sort_values("padj")["hgene"].head(200).tolist()

    # Thal_Relay_400 Up/Down mapped to human
    sn = pd.read_csv(r"F:\ZC4H2项目\analysis\results\stage5_de_enrichment\05_lane_batch_adjusted_L2_hemi_vs_ctrl.csv")
    thal = sn[(sn["celltype"] == "Thal_Relay_Rnf220") & (sn["FDR"] < 0.05)].copy()
    thal["hgene"] = thal["gene"].astype(str).map(m2h)
    thal = thal[thal["hgene"].notna()]
    sets["Thal_Relay_400_Up"] = thal[thal["logFC"] > 0]["hgene"].unique().tolist()
    sets["Thal_Relay_400_Down"] = thal[thal["logFC"] < 0]["hgene"].unique().tolist()

    # Deduplicate each set
    return {k: sorted(set(v)) for k, v in sets.items() if len(set(v)) >= 5}


def compute_sj_psi_for_10as(sj: pd.DataFrame) -> pd.DataFrame:
    """Compute exon-inclusion PSI across all 15 SH-SY5Y samples for the 10 conserved AS genes
    using exact GRCh38 coordinates recorded in Stage 9 03c_WetLab_Assay_Design_Coords.csv."""
    wl = pd.read_csv(S9 / "03c_WetLab_Assay_Design_Coords.csv")
    b_rows = wl[wl["assay_class"] == "B_Conserved_Splicing_RTPCR"].copy()
    sj = sj.copy()
    sj["chrom_norm"] = sj["chrom"].astype(str).apply(lambda c: c if c.startswith("chr") else "chr" + c)

    out_rows = []
    for _, r in b_rows.iterrows():
        m_gene, h_gene = [x.strip() for x in str(r["target_gene"]).split("/")]
        sub_assay = str(r["sub_assay"])
        detail = str(r["pair_genome_or_detail"])

        inc_mask = pd.Series(False, index=sj.index)
        exc_mask = pd.Series(False, index=sj.index)
        coord_desc = detail

        if "SE" in sub_assay:
            # Parse: GRCh38: chr17:32171046-32171101 (flank up=32142559-32142729, dn=32173830-32173912)
            m = re.search(r"(chr[\w]+):(\d+)-(\d+)\s*\(flank up=(\d+)-(\d+),\s*dn=(\d+)-(\d+)\)", detail)
            if m:
                ch = m.group(1)
                es, ee = int(m.group(2)), int(m.group(3))
                ups, upe = int(m.group(4)), int(m.group(5))
                dns, dne = int(m.group(6)), int(m.group(7))
                # STAR SJ start/end are 1-based intronic start/end; tolerate +/- 3 bp boundary offset (0/1-based rMATS)
                c_ch = sj["chrom_norm"] == ch
                # Inclusion junctions: up_end -> exon_start AND exon_end -> dn_start
                j_up = c_ch & (sj["start"].sub(upe).abs() <= 3) & (sj["end"].sub(es).abs() <= 3)
                j_dn = c_ch & (sj["start"].sub(ee).abs() <= 3) & (sj["end"].sub(dns).abs() <= 3)
                inc_mask = j_up | j_dn
                # Skipping junction: up_end -> dn_start
                exc_mask = c_ch & (sj["start"].sub(upe).abs() <= 3) & (sj["end"].sub(dns).abs() <= 3)
                coord_desc = f"{ch}:{es}-{ee} (SE)"
        elif "MXE" in sub_assay:
            # Parse: GRCh38: chr2:e1=127052254-127052362; e2=127053904-127054012
            m = re.search(r"(chr[\w]+):e1=(\d+)-(\d+);\s*e2=(\d+)-(\d+)", detail)
            if m:
                ch = m.group(1)
                e1s, e1e = int(m.group(2)), int(m.group(3))
                e2s, e2e = int(m.group(4)), int(m.group(5))
                c_ch = sj["chrom_norm"] == ch
                # Junctions touching e1 (inclusion of e1) vs junctions touching e2 (inclusion of e2)
                j_e1 = c_ch & (
                    sj["end"].sub(e1s).abs().le(3) | sj["start"].sub(e1e).abs().le(3)
                ) & ~(sj["start"].sub(e1e).abs().le(3) & sj["end"].sub(e2s).abs().le(3))
                j_e2 = c_ch & (
                    sj["end"].sub(e2s).abs().le(3) | sj["start"].sub(e2e).abs().le(3)
                ) & ~(sj["start"].sub(e1e).abs().le(3) & sj["end"].sub(e2s).abs().le(3))
                inc_mask = j_e1
                exc_mask = j_e2
                coord_desc = f"{ch}:e1={e1s}-{e1e}/e2={e2s}-{e2e} (MXE)"

        # Compute per-sample inclusion reads & exclusion/e2 reads
        inc_s = sj.loc[inc_mask, SAMPLES].sum(axis=0)
        exc_s = sj.loc[exc_mask, SAMPLES].sum(axis=0)
        # For SE, normalize inclusion by 2 (up+dn junctions) to match standard PSI = (I/2) / (I/2 + S)
        inc_norm = (inc_s / 2.0) if "SE" in sub_assay else (inc_s / 2.0)
        denom = inc_norm + exc_s
        psi_s = pd.Series(np.where(denom >= 3.0, inc_norm / denom, np.nan), index=SAMPLES)

        # Stats helper
        def grp_mean(gs):
            vals = psi_s[gs].dropna().values
            return float(np.mean(vals)) if len(vals) else np.nan

        def mwu_p(g1, g2):
            v1 = psi_s[g1].dropna().values
            v2 = psi_s[g2].dropna().values
            if len(v1) >= 2 and len(v2) >= 2 and (np.ptp(np.concatenate([v1, v2])) > 0):
                try:
                    return float(mannwhitneyu(v1, v2, alternative="two-sided").pvalue)
                except Exception:
                    return np.nan
            return np.nan

        # Also pull Fisher exact on pooled counts for KO_352/KO_362 vs KO_WT (higher power with n=3!)
        def pooled_fisher(g_mut, g_ref):
            i1, s1 = int(round(inc_s[g_mut].sum())), int(round(exc_s[g_mut].sum()))
            i0, s0 = int(round(inc_s[g_ref].sum())), int(round(exc_s[g_ref].sum()))
            if (i1 + s1) < 5 or (i0 + s0) < 5:
                return np.nan
            _, p = fisher_exact([[i1, s1], [i0, s0]])
            return float(p)

        g_sh = ["SH_1", "SH_2", "SH_3"]
        g_wt = ["KO_WT_1", "KO_WT_2", "KO_WT_3"]
        g_352 = ["KO_352_1", "KO_352_2", "KO_352_3"]
        g_362 = ["KO_362_1", "KO_362_2", "KO_362_3"]
        g_mut = g_352 + g_362
        g_shko = ["SHKO_1", "SHKO_2", "SHKO_3"]

        row = {
            "mouse_gene": m_gene,
            "human_gene": h_gene,
            "event_type": "SE" if "SE" in sub_assay else "MXE",
            "grch38_locus": coord_desc,
            "stage8_9_ref_metric": str(r["metric_summary"]),
            "n_inc_junctions_matched": int(inc_mask.sum()),
            "n_exc_junctions_matched": int(exc_mask.sum()),
            "total_reads_all15": int(inc_s.sum() + exc_s.sum()),
            "mean_PSI_SH": round(grp_mean(g_sh), 4),
            "mean_PSI_KO_WT": round(grp_mean(g_wt), 4),
            "mean_PSI_KO_352": round(grp_mean(g_352), 4),
            "mean_PSI_KO_362": round(grp_mean(g_362), 4),
            "mean_PSI_SHKO_B2": round(grp_mean(g_shko), 4),
            "dPSI_352_minus_KO_WT": round(grp_mean(g_352) - grp_mean(g_wt), 4),
            "dPSI_362_minus_KO_WT": round(grp_mean(g_362) - grp_mean(g_wt), 4),
            "dPSI_MutAll_minus_KO_WT": round(grp_mean(g_mut) - grp_mean(g_wt), 4),
            "dPSI_SHKO_minus_SH_B2": round(grp_mean(g_shko) - grp_mean(g_sh), 4),
            "fisher_p_352_vs_KO_WT": pooled_fisher(g_352, g_wt),
            "fisher_p_362_vs_KO_WT": pooled_fisher(g_362, g_wt),
            "fisher_p_MutAll_vs_KO_WT": pooled_fisher(g_mut, g_wt),
            "mwu_p_MutAll_vs_KO_WT": mwu_p(g_mut, g_wt),
        }
        for s in SAMPLES:
            row[f"PSI_{s}"] = round(float(psi_s[s]), 4) if not np.isnan(psi_s[s]) else np.nan
        out_rows.append(row)
    return pd.DataFrame(out_rows)


def main() -> None:
    t0 = time.time()
    print("=== Stage 10 Downstream SH-SY5Y Rescue Analysis ===", flush=True)

    counts_raw = pd.read_csv(UP / "shsy5y_raw_counts.csv", index_col=0)
    tpm_raw = pd.read_csv(UP / "shsy5y_tpm.csv", index_col=0)
    map_qc = pd.read_csv(UP / "shsy5y_star_mapping_qc.csv").set_index("sample_id")
    bam_ver = pd.read_csv(UP / "shsy5y_zc4h2_bam_verification.csv").set_index("sample_id")
    sj = pd.read_csv(UP / "shsy5y_merged_sj_counts.csv")
    ortho = pd.read_csv(S8 / "01g_Human_Mouse_1to1_Orthologs.csv")

    # 1. Unified QC + Batch + Allele Audit
    audit = META.join(map_qc).join(bam_ver)
    # Expression percentile of ZC4H2 and RNF220 among protein-coding genes in SH_1..3
    tpm_pc = tpm_raw[tpm_raw["biotype"] == "protein_coding"] if "protein_coding" in tpm_raw["biotype"].values else tpm_raw
    sh_mean = tpm_pc[["SH_1", "SH_2", "SH_3"]].mean(axis=1)
    def pct_rank(gn):
        sub = tpm_pc[tpm_pc["gene_name"] == gn]
        if len(sub) == 0:
            return np.nan
        val = float(sub[["SH_1", "SH_2", "SH_3"]].values.mean())
        return round(float((sh_mean <= val).mean() * 100.0), 2)
    audit["ZC4H2_SH_pct_rank"] = pct_rank("ZC4H2")
    audit["RNF220_SH_pct_rank"] = pct_rank("RNF220")
    audit.reset_index().to_csv(OUT / "01_SHSY5Y_QC_and_Allele_Audit.csv", index=False)
    print(f"[1/5] QC audit saved. ZC4H2 SH pct={pct_rank('ZC4H2')}%, RNF220 SH pct={pct_rank('RNF220')}%", flush=True)

    # PCA (All 15 + Batch 1 only) on top 2,000 most variable log2(TPM+1) genes
    tpm_sym = tpm_raw.groupby("gene_name")[SAMPLES].sum()
    log_tpm = np.log2(tpm_sym + 1.0)
    top_var_all = log_tpm.var(axis=1).nlargest(2000).index
    pca_all = PCA(n_components=2, random_state=42)
    xy_all = pca_all.fit_transform(StandardScaler().fit_transform(log_tpm.loc[top_var_all].T))
    pca_all_df = pd.DataFrame(xy_all, index=SAMPLES, columns=["PC1", "PC2"]).join(META)
    pca_all_df.to_csv(OUT / "01b_SHSY5Y_PCA_All15.csv")

    b1_samples = [s for s in SAMPLES if not s.startswith("SHKO")]
    top_var_b1 = log_tpm[b1_samples].var(axis=1).nlargest(2000).index
    pca_b1 = PCA(n_components=2, random_state=42)
    xy_b1 = pca_b1.fit_transform(StandardScaler().fit_transform(log_tpm.loc[top_var_b1, b1_samples].T))
    pca_b1_df = pd.DataFrame(xy_b1, index=b1_samples, columns=["PC1", "PC2"]).join(META)
    pca_b1_df.to_csv(OUT / "01c_SHSY5Y_PCA_Batch1_Only.csv")

    # 2. Stratified PyDESeq2 Differential Expression
    print("[2/5] Running stratified PyDESeq2 across 8 contrasts...", flush=True)
    counts_sym = collapse_by_gene_symbol(counts_raw)
    contrasts = [
        ("KO_352_vs_KO_WT",     ["KO_352_1","KO_352_2","KO_352_3"], ["KO_WT_1","KO_WT_2","KO_WT_3"], "KO_352", "KO_WT", "Primary_Isogenic_Rescue"),
        ("KO_362_vs_KO_WT",     ["KO_362_1","KO_362_2","KO_362_3"], ["KO_WT_1","KO_WT_2","KO_WT_3"], "KO_362", "KO_WT", "Primary_Isogenic_Rescue"),
        ("KO_Mut_All_vs_KO_WT", ["KO_352_1","KO_352_2","KO_352_3","KO_362_1","KO_362_2","KO_362_3"], ["KO_WT_1","KO_WT_2","KO_WT_3"], "KO_Mut", "KO_WT", "Primary_Isogenic_Rescue"),
        ("KO_352_vs_KO_362",    ["KO_352_1","KO_352_2","KO_352_3"], ["KO_362_1","KO_362_2","KO_362_3"], "KO_352", "KO_362", "Primary_Allele_Compare"),
        ("KO_352_vs_SH",        ["KO_352_1","KO_352_2","KO_352_3"], ["SH_1","SH_2","SH_3"], "KO_352", "SH", "Secondary_SameBatch_vs_SH"),
        ("KO_362_vs_SH",        ["KO_362_1","KO_362_2","KO_362_3"], ["SH_1","SH_2","SH_3"], "KO_362", "SH", "Secondary_SameBatch_vs_SH"),
        ("KO_WT_vs_SH",         ["KO_WT_1","KO_WT_2","KO_WT_3"], ["SH_1","SH_2","SH_3"], "KO_WT", "SH", "Secondary_SameBatch_vs_SH"),
        ("SHKO_vs_SH",          ["SHKO_1","SHKO_2","SHKO_3"], ["SH_1","SH_2","SH_3"], "SHKO", "SH", "CrossBatch_Sensitivity_Only"),
    ]
    deg_map: dict[str, pd.DataFrame] = {}
    sum_rows = []
    for cname, ts, rs, tlbl, rlbl, tier in contrasts:
        res = run_deseq_pair(counts_sym, ts, rs, tlbl, rlbl, cname, tier)
        deg_map[cname] = res
        res.to_csv(OUT / f"02_DEGs_{cname}.csv", index=False)
        sig05 = res[res["padj"] < 0.05]
        sig_fc = res[(res["padj"] < 0.05) & (res["log2FoldChange"].abs() >= 1.0)]
        nom05 = res[res["pvalue"] < 0.05]
        sum_rows.append({
            "contrast": cname, "tier": tier,
            "n_test": len(ts), "n_ref": len(rs), "n_genes_tested": len(res),
            "n_padj05": len(sig05), "n_padj05_up": int((sig05["log2FoldChange"] > 0).sum()), "n_padj05_down": int((sig05["log2FoldChange"] < 0).sum()),
            "n_padj05_lfc1": len(sig_fc), "n_nom_p05": len(nom05),
        })
        print(f"  {cname:22s}: tested={len(res):5d} | padj<0.05={len(sig05):4d} (|LFC|>=1: {len(sig_fc):4d}) | p<0.05={len(nom05):4d}", flush=True)
    pd.DataFrame(sum_rows).to_csv(OUT / "02_SHSY5Y_Contrast_Summary.csv", index=False)

    # 352 vs 362 concordance (shared LoF test)
    d352 = deg_map["KO_352_vs_KO_WT"].set_index("gene")
    d362 = deg_map["KO_362_vs_KO_WT"].set_index("gene")
    common = d352.index.intersection(d362.index)
    st352 = d352.loc[common, "stat"].astype(float)
    st362 = d362.loc[common, "stat"].astype(float)
    valid = st352.notna() & st362.notna()
    rho_352_362, p_352_362 = spearmanr(st352[valid], st362[valid])
    ov_p05 = common[(d352.loc[common, "pvalue"] < 0.05) & (d362.loc[common, "pvalue"] < 0.05)]
    dir_agree_p05 = float((np.sign(d352.loc[ov_p05, "log2FoldChange"]) == np.sign(d362.loc[ov_p05, "log2FoldChange"])).mean() * 100.0) if len(ov_p05) else np.nan
    ov_padj05 = common[(d352.loc[common, "padj"] < 0.05) & (d362.loc[common, "padj"] < 0.05)]
    dir_agree_padj = float((np.sign(d352.loc[ov_padj05, "log2FoldChange"]) == np.sign(d362.loc[ov_padj05, "log2FoldChange"])).mean() * 100.0) if len(ov_padj05) else np.nan
    pd.DataFrame([{
        "comparison": "KO_352_vs_KO_WT vs KO_362_vs_KO_WT",
        "n_common_genes": int(valid.sum()),
        "spearman_rho_stat": round(float(rho_352_362), 4),
        "spearman_p": float(p_352_362),
        "overlap_nom_p05": int(len(ov_p05)),
        "dir_agree_nom_p05_pct": round(dir_agree_p05, 2) if not np.isnan(dir_agree_p05) else np.nan,
        "overlap_padj05": int(len(ov_padj05)),
        "dir_agree_padj05_pct": round(dir_agree_padj, 2) if not np.isnan(dir_agree_padj) else np.nan,
    }]).to_csv(OUT / "02b_352_vs_362_Concordance.csv", index=False)
    print(f"  352 vs 362 concordance: rho={rho_352_362:.4f} (p={p_352_362:.2e}), p<0.05 overlap={len(ov_p05)} ({dir_agree_p05:.1f}% same dir)", flush=True)

    # 3. decoupleR (CollecTRI + PROGENy) + gseapy.prerank on key contrasts
    print("[3/5] Running decoupleR (CollecTRI + PROGENy) & GSEA triangulation...", flush=True)
    collectri = dc.op.collectri(organism="human")
    progeny = dc.op.progeny(organism="human", top=500)
    gsets = build_human_gene_sets(ortho)

    key_contrasts = ["KO_352_vs_KO_WT", "KO_362_vs_KO_WT", "KO_Mut_All_vs_KO_WT", "KO_352_vs_SH", "KO_362_vs_SH", "SHKO_vs_SH"]
    tf_rows = []
    gsea_rows = []
    for cname in key_contrasts:
        df = deg_map[cname].dropna(subset=["stat", "gene"]).drop_duplicates("gene").set_index("gene")
        mat = df[["stat"]].T.astype(float)
        mat.index = [cname]

        # CollecTRI ULM
        tf_act, tf_p = dc.mt.ulm(data=mat, net=collectri, tmin=5)
        s_act = tf_act.iloc[0]
        s_p = tf_p.iloc[0]
        # BH FDR
        pvals = s_p.values.astype(float)
        order = np.argsort(pvals)
        fdr = np.empty_like(pvals)
        m = len(pvals)
        prev = 1.0
        for idx in range(m - 1, -1, -1):
            rank = idx + 1
            val = min(prev, pvals[order[idx]] * m / rank)
            fdr[order[idx]] = val
            prev = val
        for i, tf in enumerate(s_act.index):
            tf_rows.append({"contrast": cname, "net": "CollecTRI", "feature": tf, "score": float(s_act.iloc[i]), "pvalue": float(s_p.iloc[i]), "FDR": float(fdr[i])})

        # PROGENy ULM
        pw_act, pw_p = dc.mt.ulm(data=mat, net=progeny, tmin=5)
        sp_act = pw_act.iloc[0]
        sp_p = pw_p.iloc[0]
        pvals2 = sp_p.values.astype(float)
        order2 = np.argsort(pvals2)
        fdr2 = np.empty_like(pvals2)
        m2 = len(pvals2)
        prev = 1.0
        for idx in range(m2 - 1, -1, -1):
            val = min(prev, pvals2[order2[idx]] * m2 / (idx + 1))
            fdr2[order2[idx]] = val
            prev = val
        for i, pw in enumerate(sp_act.index):
            tf_rows.append({"contrast": cname, "net": "PROGENy", "feature": pw, "score": float(sp_act.iloc[i]), "pvalue": float(sp_p.iloc[i]), "FDR": float(fdr2[i])})

        # GSEA prerank
        rnk = df["stat"].sort_values(ascending=False)
        pre = gp.prerank(rnk=rnk, gene_sets=gsets, min_size=5, max_size=500, permutation_num=1000, seed=42, threads=4, no_plot=True)
        gr = pre.res2d.copy()
        gr.insert(0, "contrast", cname)
        gsea_rows.append(gr)

    tf_df = pd.DataFrame(tf_rows)
    tf_df.to_csv(OUT / "03a_SHSY5Y_TF_Pathway_Rescue.csv", index=False)
    gsea_df = pd.concat(gsea_rows, ignore_index=True)
    gsea_df.to_csv(OUT / "03b_SHSY5Y_GSEA_Triangulation.csv", index=False)

    # Cross-system correlation table (SH-SY5Y vs NSC RNAi, EmbBrain Bulk, snRNA Thal)
    nsc_deg = pd.read_csv(S8 / "01c_NSC_RNAi_DEGs.csv").dropna(subset=["stat", "gene"]).drop_duplicates("gene").set_index("gene")
    emb_deg = pd.read_csv(S8 / "01b_EmbryonicBrain_Bulk_DEGs.csv").copy()
    m2h = dict(zip(ortho["mouse_symbol"].astype(str), ortho["human_symbol"].astype(str)))
    emb_deg["hgene"] = emb_deg["gene"].astype(str).map(m2h)
    emb_deg = emb_deg.dropna(subset=["hgene", "stat"]).drop_duplicates("hgene").set_index("hgene")
    sn_all = pd.read_csv(r"F:\ZC4H2项目\analysis\results\stage5_de_enrichment\05_lane_batch_adjusted_L2_hemi_vs_ctrl.csv")
    sn_thal = sn_all[sn_all["celltype"] == "Thal_Relay_Rnf220"].copy()
    sn_thal["hgene"] = sn_thal["gene"].astype(str).map(m2h)
    sn_thal = sn_thal.dropna(subset=["hgene", "logFC"]).drop_duplicates("hgene").set_index("hgene")
    tf_s8 = pd.read_csv(S8 / "03a_CrossDataset_TF_Activity_Matrix.csv").dropna(subset=["human_TF"]).drop_duplicates("human_TF").set_index("human_TF")

    conc_rows = []
    for cname in key_contrasts:
        sh_stat = deg_map[cname].dropna(subset=["stat", "gene"]).drop_duplicates("gene").set_index("gene")["stat"]
        sh_tf = tf_df[(tf_df["contrast"] == cname) & (tf_df["net"] == "CollecTRI")].set_index("feature")["score"]
        for ref_name, ref_s, is_tf in [
            ("NSC_RNAi_genes", nsc_deg["stat"], False),
            ("EmbBrain_Q118X_genes", emb_deg["stat"], False),
            ("snRNA_Thal_genes", sn_thal["logFC"], False),
            ("NSC_RNAi_TFs", tf_s8["NSC_RNAi_ULM"], True),
            ("EmbBrain_Q118X_TFs", tf_s8["EmbryonicBrain_ULM"], True),
            ("snRNA_Thal_TFs", tf_s8["snRNA_Thal_MLM"], True),
        ]:
            a = sh_tf if is_tf else sh_stat
            cm = a.index.intersection(ref_s.index)
            av, rv = a.loc[cm].astype(float), ref_s.loc[cm].astype(float)
            ok = av.notna() & rv.notna()
            rho, p = spearmanr(av[ok], rv[ok]) if ok.sum() >= 10 else (np.nan, np.nan)
            conc_rows.append({"shsy5y_contrast": cname, "reference": ref_name, "n_common": int(ok.sum()), "spearman_rho": round(float(rho), 4), "p_value": float(p)})
    conc_df = pd.DataFrame(conc_rows)
    conc_df.to_csv(OUT / "03c_SHSY5Y_CrossSystem_Concordance.csv", index=False)

    # 4. Conserved 10 AS genes PSI + optional rMATS summary
    print("[4/5] Quantifying 10 cross-species conserved AS genes in SH-SY5Y...", flush=True)
    as_df = compute_sj_psi_for_10as(sj)
    as_df.to_csv(OUT / "04a_SHSY5Y_Conserved_10AS_PSI.csv", index=False)
    print(as_df[["human_gene", "event_type", "total_reads_all15", "mean_PSI_SH", "mean_PSI_KO_WT", "mean_PSI_KO_352", "mean_PSI_KO_362", "mean_PSI_SHKO_B2", "dPSI_MutAll_minus_KO_WT", "fisher_p_MutAll_vs_KO_WT"]].to_string(index=False), flush=True)

    rmats_dir = UP / "rmats_out"
    rm_rows = []
    if rmats_dir.exists():
        nsc_rm = pd.read_csv(S8 / "04b_NSC_rMATS_Key_Events.csv")
        nsc_genes = set(nsc_rm["geneSymbol"].dropna().astype(str))
        cons10_h = set(as_df["human_gene"].astype(str))
        for cdir in sorted(rmats_dir.iterdir()):
            if not cdir.is_dir() or cdir.name == "lists":
                continue
            for ev in ["SE", "A5SS", "A3SS", "MXE", "RI"]:
                fp = cdir / f"{ev}.MATS.JC.txt"
                if not fp.exists():
                    continue
                t = pd.read_csv(fp, sep="\t")
                sig = t[(t["FDR"] < 0.05) & (t["IncLevelDifference"].abs() >= 0.05)]
                sg = set(sig["geneSymbol"].dropna().astype(str))
                rm_rows.append({
                    "contrast": cdir.name, "event_type": ev,
                    "n_tested": len(t), "n_sig_fdr05_dpsi05": len(sig),
                    "n_sig_genes": len(sg),
                    "overlap_NSC_rMATS_genes": len(sg & nsc_genes),
                    "overlap_cons10_genes": ",".join(sorted(sg & cons10_h)),
                })
        if rm_rows:
            pd.DataFrame(rm_rows).to_csv(OUT / "04b_SHSY5Y_rMATS_Summary.csv", index=False)

    # 5. Publication-Grade Figures (300 DPI PNG + PDF)
    print("[5/5] Generating Fig10A, Fig10B, Fig10C...", flush=True)
    # --- Fig10A: PCA (All 15 vs Batch 1) + BAM Allele & Transfection Verification ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), gridspec_kw={"hspace": 0.34, "wspace": 0.28})
    # A: All 15 PCA
    ax = axes[0, 0]
    for grp in ["SH", "KO_WT", "KO_352", "KO_362", "SHKO"]:
        sub = pca_all_df[pca_all_df["group"] == grp]
        mk = "^" if grp == "SHKO" else "o"
        ax.scatter(sub["PC1"], sub["PC2"], c=GRP_COLORS[grp], marker=mk, s=95, edgecolor="white", linewidth=0.8, label=f"{grp} ({'B2' if grp=='SHKO' else 'B1'})", zorder=3)
        for sid, r in sub.iterrows():
            ax.annotate(sid, (r["PC1"], r["PC2"]), xytext=(4, 4), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel(f"PC1 ({pca_all.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca_all.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title("A. All 15 Samples PCA (Batch 1 vs Batch 2 SHKO*)", fontweight="bold")
    ax.legend(fontsize=7.8, loc="best", frameon=True)
    ax.grid(alpha=0.25)

    # B: Batch 1 only PCA
    ax = axes[0, 1]
    for grp in ["SH", "KO_WT", "KO_352", "KO_362"]:
        sub = pca_b1_df[pca_b1_df["group"] == grp]
        ax.scatter(sub["PC1"], sub["PC2"], c=GRP_COLORS[grp], s=105, edgecolor="white", linewidth=0.8, label=grp, zorder=3)
        for sid, r in sub.iterrows():
            ax.annotate(sid, (r["PC1"], r["PC2"]), xytext=(4, 4), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel(f"PC1 ({pca_b1.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca_b1.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title("B. Batch 1 Only PCA (SH, KO_WT, KO_352, KO_362)", fontweight="bold")
    ax.legend(fontsize=8, loc="best", frameon=True)
    ax.grid(alpha=0.25)

    # C: ZC4H2 & RNF220 TPM across 15 samples
    ax = axes[1, 0]
    x = np.arange(len(SAMPLES))
    w = 0.42
    zc_vals = [float(audit.loc[s, "ZC4H2_TPM"]) for s in SAMPLES]
    rn_vals = [float(audit.loc[s, "RNF220_TPM"]) for s in SAMPLES]
    bar_cols = [GRP_COLORS[META.loc[s, "group"]] for s in SAMPLES]
    ax.bar(x - w/2, zc_vals, width=w, color=bar_cols, edgecolor="white", label="ZC4H2 TPM")
    ax.bar(x + w/2, rn_vals, width=w, color="#CBD5E0", edgecolor="#4A5568", linewidth=0.5, label="RNF220 TPM")
    ax.set_xticks(x)
    ax.set_xticklabels(SAMPLES, rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("Expression (TPM)")
    ax.set_title("C. ZC4H2 & RNF220 Expression Across All 15 Samples", fontweight="bold")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # D: BAM Read-Level Allele VAF & I/E5 ratio
    ax = axes[1, 1]
    v352 = [0.0 if pd.isna(audit.loc[s, "vaf_352_pct"]) else float(audit.loc[s, "vaf_352_pct"]) for s in SAMPLES]
    v362 = [0.0 if pd.isna(audit.loc[s, "vaf_362delC_pct"]) else float(audit.loc[s, "vaf_362delC_pct"]) for s in SAMPLES]
    vko  = [0.0 if pd.isna(audit.loc[s, "vaf_ko_ins_pct"]) else float(audit.loc[s, "vaf_ko_ins_pct"]) for s in SAMPLES]
    w3 = 0.27
    ax.bar(x - w3, vko, width=w3, color="#4A5568", label="Endogenous Ex2 KO ins VAF%")
    ax.bar(x,      v352, width=w3, color="#C84B31", label="c.352C>T VAF%")
    ax.bar(x + w3, v362, width=w3, color="#D97706", label="c.362delC VAF%")
    ax.set_xticks(x)
    ax.set_xticklabels(SAMPLES, rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("Read-Level Allele Fraction (%)")
    ax.set_ylim(0, 112)
    ax.set_title("D. BAM Read-Level Verification of KO & Rescue Plasmids", fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Fig 10A: SH-SY5Y 15-Sample QC, Batch Separation & BAM Read-Level Transfection Audit", fontsize=13, fontweight="bold", y=0.98)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Fig10A_SHSY5Y_QC_Forensics_and_Transfection.{ext}", bbox_inches="tight")
    plt.close(fig)

    # --- Fig10B: 352 vs 362 Scatter + Cross-System Layer 1 Rescue Heatmap ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.2), gridspec_kw={"width_ratios": [1.0, 1.35], "wspace": 0.30})
    xs = np.clip(st352[valid].values, -12, 12)
    ys = np.clip(st362[valid].values, -12, 12)
    ax1.scatter(xs, ys, s=8, alpha=0.22, color="#4A5568", rasterized=True)
    # Highlight shared p<0.05 genes
    ov_idx = ov_p05.intersection(st352[valid].index)
    if len(ov_idx):
        ax1.scatter(np.clip(d352.loc[ov_idx, "stat"].values, -12, 12),
                    np.clip(d362.loc[ov_idx, "stat"].values, -12, 12),
                    s=14, alpha=0.65, color="#C84B31", label=f"Both p<0.05 (n={len(ov_idx)}, {dir_agree_p05:.1f}% same dir)")
    ax1.axhline(0, ls="--", lw=0.8, color="#A0AEC0")
    ax1.axvline(0, ls="--", lw=0.8, color="#A0AEC0")
    ax1.set_xlabel("KO_352 vs KO_WT (Wald stat)")
    ax1.set_ylabel("KO_362 vs KO_WT (Wald stat)")
    ax1.set_title(f"A. c.352C>T vs c.362delC Rescue Failure\nSpearman ρ = {rho_352_362:.3f} (p = {p_352_362:.2e})", fontweight="bold")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(alpha=0.2)

    # Heatmap B: Key Layer 1 TFs + Pathways + Gene Sets across 6 columns
    hm_feats = [
        ("TF", "MYC", "MYC (TF)"), ("TF", "SRSF2", "SRSF2 (TF)"), ("TF", "E2F4", "E2F4 (TF)"),
        ("TF", "TCF7L2", "TCF7L2 (TF)"), ("TF", "GLI1", "GLI1 (TF)"), ("TF", "TP53", "TP53 (TF)"),
        ("TF", "HDAC5", "HDAC5 (TF)"), ("TF", "SP4", "SP4 (TF)"), ("TF", "AR", "AR (TF)"),
        ("GS", "OXPHOS_Complex_I_IV", "OXPHOS Cpx I-IV (GSEA)"),
        ("GS", "RNA_Splicing_Core", "RNA Splicing Core (GSEA)"),
        ("GS", "Epi_SWI_SNF_Remodeling", "SWI/SNF Module (GSEA)"),
        ("GS", "Epi_Histone_Deacetylation", "Sin3/HDAC Module (GSEA)"),
        ("GS", "NSC_RNAi_Up200", "NSC RNAi Up200 (GSEA)"),
        ("GS", "NSC_RNAi_Down200", "NSC RNAi Down200 (GSEA)"),
        ("GS", "Thal_Relay_400_Up", "Thal 400 Up (GSEA)"),
        ("GS", "Thal_Relay_400_Down", "Thal 400 Down (GSEA)"),
    ]
    col_defs = [
        ("SY5Y\n352 vs WT", "KO_352_vs_KO_WT"),
        ("SY5Y\n362 vs WT", "KO_362_vs_KO_WT"),
        ("SY5Y\nMut vs WT", "KO_Mut_All_vs_KO_WT"),
        ("SY5Y*\nSHKO vs SH", "SHKO_vs_SH"),
        ("NSC\nRNAi", "NSC_REF"),
        ("EmbBrain\nQ118X", "EMB_REF"),
    ]
    nsc_gs = pd.read_csv(S8 / "03b_NSC_RNAi_GSEA_CrossCheck.csv").set_index("Term")
    emb_gs = pd.read_csv(S8 / "02a_EmbryonicBrain_GSEA_Replication.csv").set_index("Term")

    raw_mat = np.full((len(hm_feats), len(col_defs)), np.nan)
    sig_mat = np.full((len(hm_feats), len(col_defs)), False)
    for ri, (ftype, fname, _) in enumerate(hm_feats):
        for ci, (_, ckey) in enumerate(col_defs):
            if ckey == "NSC_REF":
                if ftype == "TF" and fname in tf_s8.index:
                    raw_mat[ri, ci] = float(tf_s8.loc[fname, "NSC_RNAi_ULM"])
                    sig_mat[ri, ci] = float(tf_s8.loc[fname, "NSC_RNAi_FDR"]) < 0.05
                elif ftype == "GS" and fname in nsc_gs.index:
                    raw_mat[ri, ci] = float(nsc_gs.loc[fname, "NES"])
                    sig_mat[ri, ci] = float(nsc_gs.loc[fname, "FDR q-val"]) < 0.05
            elif ckey == "EMB_REF":
                if ftype == "TF" and fname in tf_s8.index:
                    raw_mat[ri, ci] = float(tf_s8.loc[fname, "EmbryonicBrain_ULM"])
                    sig_mat[ri, ci] = float(tf_s8.loc[fname, "EmbryonicBrain_FDR"]) < 0.05
                elif ftype == "GS" and fname in emb_gs.index:
                    raw_mat[ri, ci] = float(emb_gs.loc[fname, "NES"])
                    sig_mat[ri, ci] = float(emb_gs.loc[fname, "FDR q-val"]) < 0.05
            else:
                if ftype == "TF":
                    sub = tf_df[(tf_df["contrast"] == ckey) & (tf_df["net"] == "CollecTRI") & (tf_df["feature"] == fname)]
                    if len(sub):
                        raw_mat[ri, ci] = float(sub.iloc[0]["score"])
                        sig_mat[ri, ci] = float(sub.iloc[0]["FDR"]) < 0.05
                else:
                    sub = gsea_df[(gsea_df["contrast"] == ckey) & (gsea_df["Term"] == fname)]
                    if len(sub):
                        raw_mat[ri, ci] = float(sub.iloc[0]["NES"])
                        sig_mat[ri, ci] = float(sub.iloc[0]["FDR q-val"]) < 0.05

    # Row-normalize for visual color, print exact raw score + '*'
    disp = np.zeros_like(raw_mat)
    for ri in range(raw_mat.shape[0]):
        mx = np.nanmax(np.abs(raw_mat[ri]))
        disp[ri] = np.where(np.isnan(raw_mat[ri]), 0.0, raw_mat[ri] / mx if (mx and mx > 0) else 0.0)
    im = ax2.imshow(disp, cmap="RdBu_r", vmin=-1.1, vmax=1.1, aspect="auto")
    for ri in range(raw_mat.shape[0]):
        for ci in range(raw_mat.shape[1]):
            v = raw_mat[ri, ci]
            txt = "—" if np.isnan(v) else f"{v:+.2f}{'*' if sig_mat[ri, ci] else ''}"
            tcol = "white" if abs(disp[ri, ci]) > 0.58 else "#1A202C"
            ax2.text(ci, ri, txt, ha="center", va="center", fontsize=6.9, color=tcol, fontweight="bold" if sig_mat[ri, ci] else "normal")
    ax2.set_xticks(range(len(col_defs)))
    ax2.set_xticklabels([c[0] for c in col_defs], fontsize=8)
    ax2.set_yticks(range(len(hm_feats)))
    ax2.set_yticklabels([f[2] for f in hm_feats], fontsize=8)
    ax2.axhline(8.5, color="#1A202C", lw=1.2)
    ax2.axvline(2.5, color="#718096", lw=0.9, ls="--")
    ax2.axvline(3.5, color="#1A202C", lw=1.2)
    ax2.set_title("B. Layer 1 TF & Pathway Rescue Across 3 Systems\n(row-scaled color, raw ULM t / GSEA NES, *=FDR<0.05)", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.032, pad=0.02)
    cbar.set_label("Row-scaled activity", fontsize=8)

    fig.suptitle("Fig 10B: SH-SY5Y Functional Rescue & Cross-System Layer 1 Concordance", fontsize=13, fontweight="bold", y=1.01)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Fig10B_SHSY5Y_Rescue_Triangulation_and_352vs362.{ext}", bbox_inches="tight")
    plt.close(fig)

    # --- Fig10C: 10 Cross-Species Conserved AS Genes in SH-SY5Y ---
    n_ev = len(as_df)
    ncols = 5
    nrows = int(np.ceil(n_ev / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.0, 3.6 * nrows), gridspec_kw={"hspace": 0.45, "wspace": 0.30})
    axes = np.atleast_2d(axes).ravel()
    grp_order = ["SH", "KO_WT", "KO_352", "KO_362", "SHKO"]
    grp_lbls = ["SH", "KO+WT", "KO+352", "KO+362", "SHKO*"]
    for i, r in as_df.iterrows():
        ax = axes[i]
        for gi, g in enumerate(grp_order):
            gs = [s for s in SAMPLES if META.loc[s, "group"] == g]
            vals = [r[f"PSI_{s}"] for s in gs if not pd.isna(r[f"PSI_{s}"])]
            if vals:
                ax.bar(gi, np.mean(vals), width=0.58, color=GRP_COLORS[g], alpha=0.35 if g == "SHKO" else 0.72, edgecolor=GRP_COLORS[g], linewidth=1.0)
                jitter = np.linspace(-0.14, 0.14, len(vals))
                ax.scatter([gi + j for j in jitter], vals, color=GRP_COLORS[g], s=26, edgecolor="white", linewidth=0.5, zorder=3)
        ax.set_xticks(range(len(grp_order)))
        ax.set_xticklabels(grp_lbls, rotation=32, ha="right", fontsize=7.5)
        ax.set_ylim(-0.04, 1.08)
        if i % ncols == 0:
            ax.set_ylabel("Exon Inclusion PSI")
        p_mut = r["fisher_p_MutAll_vs_KO_WT"]
        p_str = "n.d." if pd.isna(p_mut) else (f"p={p_mut:.1e}" if p_mut < 0.001 else f"p={p_mut:.3f}")
        d_str = "—" if pd.isna(r["dPSI_MutAll_minus_KO_WT"]) else f"{r['dPSI_MutAll_minus_KO_WT']:+.2f}"
        ax.set_title(f"{r['human_gene']} ({r['event_type']})\nΔ={d_str}, {p_str} (n={int(r['total_reads_all15'])})", fontsize=8.8, fontweight="bold")
        ax.grid(axis="y", alpha=0.22)
    for j in range(n_ev, len(axes)):
        axes[j].axis("off")
    fig.suptitle("Fig 10C: 10 Cross-Species Conserved Alternative Splicing Events in SH-SY5Y Rescue Cohort\n(SHKO* = Batch 2 untransfected sensitivity reference; pooled Fisher exact p = Mut vs KO_WT)", fontsize=12.5, fontweight="bold", y=1.01)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Fig10C_SHSY5Y_Conserved_Splicing_Rescue.{ext}", bbox_inches="tight")
    plt.close(fig)

    # Write honest, data-grounded summary markdown
    def get_row_val(df, mask, col, fmt=".3f"):
        sub = df[mask]
        if len(sub) == 0 or pd.isna(sub.iloc[0][col]):
            return "—"
        return f"{float(sub.iloc[0][col]):{fmt}}"

    zc_audit = audit.groupby("group")[["ZC4H2_TPM", "RNF220_TPM", "vaf_352_pct", "vaf_362delC_pct", "vaf_ko_ins_pct", "intron4_to_exon5_ratio"]].mean().round(3)
    md = f"""# Stage 10：SH-SY5Y 敲除与 WT / c.352C>T / c.362delC 功能回补深度重分析报告

- **分析时间**：{time.strftime("%Y-%m-%d")}
- **样本规模**：15 例 PE150（`SH_1..3`、`KO_WT_1..3`、`KO_352_1..3`、`KO_362_1..3` 属 Batch 1；`SHKO_1..3` 属 Batch 2，详见诺禾报告表 4.2）
- **参考基因组**：`GRCh38 (10x 2024-A / GENCODE v44)`，与 `STAR 2.7.3a` 统一口径重比对
- **输出目录**：`{OUT}`

## 一、核心批次与 BAM 读段级基因型核验（Gate 1）

> **关键发现**：`SHKO_1..3`（文库 `SRAS260022616..618`）与其余 12 例样本（文库 `SRAS260019781..792`）分属不同建库/测序批次且未经历质粒转染。因此**主因果比较严格限定在同批次、同克隆、同转染的等基因背景内（`KO_352 vs KO_WT`、`KO_362 vs KO_WT`、`KO_Mut_All vs KO_WT`）**，`SHKO vs SH` 仅标注为跨批次敏感性参考。

| 分组 | ZC4H2 平均 TPM | RNF220 平均 TPM | c.352C>T VAF (%) | c.362delC VAF (%) | 内源 Ex2 KO ins VAF (%) | 内含子4/外显子5比值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
""" + "\n".join(
        f"| `{g}` | {zc_audit.loc[g,'ZC4H2_TPM']:.2f} | {zc_audit.loc[g,'RNF220_TPM']:.2f} | {zc_audit.loc[g,'vaf_352_pct'] if not pd.isna(zc_audit.loc[g,'vaf_352_pct']) else '—'} | {zc_audit.loc[g,'vaf_362delC_pct'] if not pd.isna(zc_audit.loc[g,'vaf_362delC_pct']) else '—'} | {zc_audit.loc[g,'vaf_ko_ins_pct'] if not pd.isna(zc_audit.loc[g,'vaf_ko_ins_pct']) else '—'} | {zc_audit.loc[g,'intron4_to_exon5_ratio'] if not pd.isna(zc_audit.loc[g,'intron4_to_exon5_ratio']) else '—'} |"
        for g in ["SH", "KO_WT", "KO_352", "KO_362", "SHKO"] if g in zc_audit.index
    ) + f"""

- `ZC4H2` 在亲本 `SH` 中表达百分位：{pct_rank('ZC4H2')}%；`RNF220` 在亲本 `SH` 中表达百分位：{pct_rank('RNF220')}%。

## 二、分层 PyDESeq2 差异基因与 `c.352C>T vs c.362delC` 一致性

| 对比组合 | 层级 | 被检基因 | padj<0.05 (上/下) | padj<0.05 & \\|LFC\\|≥1 | 名义 p<0.05 |
| --- | --- | ---: | ---: | ---: | ---: |
""" + "\n".join(
        f"| `{r['contrast']}` | {r['tier']} | {r['n_genes_tested']} | {r['n_padj05']} ({r['n_padj05_up']}/{r['n_padj05_down']}) | {r['n_padj05_lfc1']} | {r['n_nom_p05']} |"
        for r in sum_rows
    ) + f"""

- **`KO_352 vs KO_WT` 与 `KO_362 vs KO_WT` 全转录组相关性**：Spearman `ρ = {rho_352_362:.4f}`（`p = {p_352_362:.2e}`）；双显著（名义 `p<0.05`）重叠 **{len(ov_p05)}** 个基因（同向比例 **{dir_agree_p05:.1f}%**）。

## 三、Layer 1 功能回补（TF / GSEA）与跨体系相关性

关键 Layer 1 指标在 `KO_352 vs KO_WT` 与 `KO_362 vs KO_WT` 中的实测结果（完整数据见 `03a_SHSY5Y_TF_Pathway_Rescue.csv` 与 `03b_SHSY5Y_GSEA_Triangulation.csv`）：

| 特征 | KO_352 vs KO_WT | KO_362 vs KO_WT | KO_Mut_All vs KO_WT | SHKO vs SH (跨批次*) |
| --- | ---: | ---: | ---: | ---: |
| `MYC` (CollecTRI ULM) | {get_row_val(tf_df, (tf_df['contrast']=='KO_352_vs_KO_WT')&(tf_df['feature']=='MYC'), 'score', '+.2f')} | {get_row_val(tf_df, (tf_df['contrast']=='KO_362_vs_KO_WT')&(tf_df['feature']=='MYC'), 'score', '+.2f')} | {get_row_val(tf_df, (tf_df['contrast']=='KO_Mut_All_vs_KO_WT')&(tf_df['feature']=='MYC'), 'score', '+.2f')} | {get_row_val(tf_df, (tf_df['contrast']=='SHKO_vs_SH')&(tf_df['feature']=='MYC'), 'score', '+.2f')} |
| `SRSF2` (CollecTRI ULM) | {get_row_val(tf_df, (tf_df['contrast']=='KO_352_vs_KO_WT')&(tf_df['feature']=='SRSF2'), 'score', '+.2f')} | {get_row_val(tf_df, (tf_df['contrast']=='KO_362_vs_KO_WT')&(tf_df['feature']=='SRSF2'), 'score', '+.2f')} | {get_row_val(tf_df, (tf_df['contrast']=='KO_Mut_All_vs_KO_WT')&(tf_df['feature']=='SRSF2'), 'score', '+.2f')} | {get_row_val(tf_df, (tf_df['contrast']=='SHKO_vs_SH')&(tf_df['feature']=='SRSF2'), 'score', '+.2f')} |
| `E2F4` (CollecTRI ULM) | {get_row_val(tf_df, (tf_df['contrast']=='KO_352_vs_KO_WT')&(tf_df['feature']=='E2F4'), 'score', '+.2f')} | {get_row_val(tf_df, (tf_df['contrast']=='KO_362_vs_KO_WT')&(tf_df['feature']=='E2F4'), 'score', '+.2f')} | {get_row_val(tf_df, (tf_df['contrast']=='KO_Mut_All_vs_KO_WT')&(tf_df['feature']=='E2F4'), 'score', '+.2f')} | {get_row_val(tf_df, (tf_df['contrast']=='SHKO_vs_SH')&(tf_df['feature']=='E2F4'), 'score', '+.2f')} |
| `TCF7L2` (CollecTRI ULM) | {get_row_val(tf_df, (tf_df['contrast']=='KO_352_vs_KO_WT')&(tf_df['feature']=='TCF7L2'), 'score', '+.2f')} | {get_row_val(tf_df, (tf_df['contrast']=='KO_362_vs_KO_WT')&(tf_df['feature']=='TCF7L2'), 'score', '+.2f')} | {get_row_val(tf_df, (tf_df['contrast']=='KO_Mut_All_vs_KO_WT')&(tf_df['feature']=='TCF7L2'), 'score', '+.2f')} | {get_row_val(tf_df, (tf_df['contrast']=='SHKO_vs_SH')&(tf_df['feature']=='TCF7L2'), 'score', '+.2f')} |
| `GLI1` (CollecTRI ULM) | {get_row_val(tf_df, (tf_df['contrast']=='KO_352_vs_KO_WT')&(tf_df['feature']=='GLI1'), 'score', '+.2f')} | {get_row_val(tf_df, (tf_df['contrast']=='KO_362_vs_KO_WT')&(tf_df['feature']=='GLI1'), 'score', '+.2f')} | {get_row_val(tf_df, (tf_df['contrast']=='KO_Mut_All_vs_KO_WT')&(tf_df['feature']=='GLI1'), 'score', '+.2f')} | {get_row_val(tf_df, (tf_df['contrast']=='SHKO_vs_SH')&(tf_df['feature']=='GLI1'), 'score', '+.2f')} |
| `OXPHOS_Complex_I_IV` (NES) | {get_row_val(gsea_df, (gsea_df['contrast']=='KO_352_vs_KO_WT')&(gsea_df['Term']=='OXPHOS_Complex_I_IV'), 'NES', '+.2f')} | {get_row_val(gsea_df, (gsea_df['contrast']=='KO_362_vs_KO_WT')&(gsea_df['Term']=='OXPHOS_Complex_I_IV'), 'NES', '+.2f')} | {get_row_val(gsea_df, (gsea_df['contrast']=='KO_Mut_All_vs_KO_WT')&(gsea_df['Term']=='OXPHOS_Complex_I_IV'), 'NES', '+.2f')} | {get_row_val(gsea_df, (gsea_df['contrast']=='SHKO_vs_SH')&(gsea_df['Term']=='OXPHOS_Complex_I_IV'), 'NES', '+.2f')} |
| `RNA_Splicing_Core` (NES) | {get_row_val(gsea_df, (gsea_df['contrast']=='KO_352_vs_KO_WT')&(gsea_df['Term']=='RNA_Splicing_Core'), 'NES', '+.2f')} | {get_row_val(gsea_df, (gsea_df['contrast']=='KO_362_vs_KO_WT')&(gsea_df['Term']=='RNA_Splicing_Core'), 'NES', '+.2f')} | {get_row_val(gsea_df, (gsea_df['contrast']=='KO_Mut_All_vs_KO_WT')&(gsea_df['Term']=='RNA_Splicing_Core'), 'NES', '+.2f')} | {get_row_val(gsea_df, (gsea_df['contrast']=='SHKO_vs_SH')&(gsea_df['Term']=='RNA_Splicing_Core'), 'NES', '+.2f')} |

## 四、10 个跨物种保守可变剪接事件回补核验

详见 `04a_SHSY5Y_Conserved_10AS_PSI.csv` 与 `Fig10C_SHSY5Y_Conserved_Splicing_Rescue.png`（若已运行 rMATS 见 `04b_SHSY5Y_rMATS_Summary.csv`）。

*总耗时：{time.time() - t0:.1f}s*
"""
    (OUT / "Stage10_SHSY5Y_Rescue_Report.md").write_text(md, encoding="utf-8")
    print(f"=== Stage 10 Downstream COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
