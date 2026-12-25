"""Stage 8 Tasks 3, 4 & 5: Cross-system decoupleR (TF + PROGENy) & Epigenetic triangulation,
Path B (pure LoF vs p.Q118X) concordance, Tier 1 vs Tier 2 classification,
Srsf2 & alternative splicing audit (NSC rMATS + Embryonic Brain junction-level PSI),
and 4 publication-grade 300 DPI figures (Fig8A-Fig8D, PNG + PDF).

Always run with: D:\\ZC4H2_Analysis\\venv_sc\\Scripts\\python.exe
All outputs go strictly to:
  F:/ZC4H2项目/analysis/results_zc4h2_deep/stage8_bulk_triangulation/
"""

from __future__ import annotations

import json
import re
import time
import warnings
from collections import defaultdict
from pathlib import Path

import decoupler as dc
import gseapy as gp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=FutureWarning)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})

OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage8_bulk_triangulation")
EMB_UP = OUT_DIR / "upstream_embryonic_brain"
NSC_BASE = Path(r"F:\ZC4H2项目\ZC4H2 RNAi 神经干细胞RNA-seq\Result_X101SC22011714-Z01-J001-B1-16")
GTF_PATH = Path(r"D:\ZC4H2_Analysis\ref\GRCm39_iCre_merged\genes_iCre.gtf")
BATCH5_CSV = Path(r"F:\ZC4H2项目\analysis\results\stage5_de_enrichment\05_lane_batch_adjusted_L2_hemi_vs_ctrl.csv")
S2A_PROG_CSV = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage2_ptm_epigenetic\Stage2A_Core_PROGENy_Pathways.csv")
S2B_TF_CSV = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage2_ptm_epigenetic\Stage2B_MultiSubtype_TF_Comparison.csv")
S2C_EPI_CSV = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage2_ptm_epigenetic\Stage2C_Epigenetic_Module_Scores.csv")

AUTOSOMES_MM = {f"chr{i}" for i in range(1, 20)}
AUTOSOMES_HS = {str(i) for i in range(1, 23)} | {f"chr{i}" for i in range(1, 23)}
OXPHOS_PREFIXES_HS = ("NDUFA", "NDUFB", "NDUFS", "NDUFV", "COX4I", "COX5", "COX6", "COX7", "COX8", "UQCR", "ATP5", "SDHA", "SDHB", "SDHC", "SDHD", "MT-ND", "MT-CO", "MT-CY", "MT-ATP")
SPLICING_GENES_MM = [
    "Srsf1", "Srsf2", "Srsf3", "Srsf4", "Srsf5", "Srsf6", "Srsf7", "Srsf9", "Srsf10", "Srsf11",
    "Sfpq", "Nono", "Ptbp1", "Ptbp2", "Rbfox1", "Rbfox2", "Rbfox3", "Nova1", "Nova2",
    "Hnrnpa1", "Hnrnpa2b1", "Hnrnpc", "Hnrnpf", "Hnrnph1", "Hnrnpk", "Hnrnpl", "Hnrnpm", "Hnrnpu",
    "Sf3b1", "Sf3b2", "Sf3b3", "Sf3a1", "U2af1", "U2af2", "Snrnp70", "Snrpa", "Snrpb", "Snrpd1",
    "Snrpd2", "Snrpd3", "Prpf3", "Prpf4", "Prpf6", "Prpf8", "Prpf19", "Prpf31", "Prpf40a",
    "Tra2a", "Tra2b", "Clk1", "Clk2", "Clk3", "Clk4", "Srpk1", "Srpk2", "Rbm5", "Rbm10", "Rbm25", "Rbm39",
    "Ddx5", "Ddx17", "Ddx23", "Ddx46", "Dhx9", "Dhx15", "Dhx38", "Eftud2", "Cdc5l",
]
FOCUS_TFS_MM = ["Myc", "Trp53", "Srsf2", "Rest", "Dot1l", "Ar", "Hdac5", "Sp4", "Sfpq", "Tet1", "Hdac7", "Tcf7l2", "Ezh2", "Sin3b", "Zfp804a", "Mef2a", "Crebbp", "Rbpj", "Rb1", "E2f4"]
KEY_SPLICE_PREFIXES = ("HDAC5", "SIN3B", "CAMK2", "SLIT2", "SOX5", "GRIA1", "RNF220", "ZC4H2", "SRSF", "REST", "MEF2", "EPHA4", "SP4", "MYC", "TP53", "DOT1L", "AR", "TET1", "SFPQ")


def run_ulm_on_stat(stat_series: pd.Series, net: pd.DataFrame, tmin: int = 5) -> tuple[pd.Series, pd.Series, pd.Series]:
    mat = pd.DataFrame([stat_series.values], index=["contrast"], columns=stat_series.index)
    res = dc.mt.ulm(data=mat, net=net, tmin=tmin, verbose=False)
    scores_df, pvals_df = res[0], res[1]
    sc = scores_df.iloc[0].astype(float)
    pv = pvals_df.iloc[0].astype(float).clip(lower=1e-300, upper=1.0)
    fdr = pd.Series(multipletests(pv.fillna(1.0).values, method="fdr_bh")[1], index=pv.index)
    return sc, pv, fdr


def pairwise_concordance(s1: pd.Series, s2: pd.Series, label1: str, label2: str, level: str) -> dict:
    df = pd.DataFrame({"a": s1, "b": s2}).dropna()
    n = len(df)
    if n < 10:
        return {"level": level, "sys_1": label1, "sys_2": label2, "n_common": n, "spearman_rho": np.nan, "spearman_p": np.nan}
    rho, sp_p = stats.spearmanr(df["a"], df["b"])
    uu = int(((df["a"] > 0) & (df["b"] > 0)).sum())
    dd = int(((df["a"] < 0) & (df["b"] < 0)).sum())
    ud = int(((df["a"] > 0) & (df["b"] < 0)).sum())
    du = int(((df["a"] < 0) & (df["b"] > 0)).sum())
    tot = uu + dd + ud + du
    conc_pct = (uu + dd) / max(tot, 1) * 100.0
    odds, fish_p = stats.fisher_exact([[uu, ud], [du, dd]])
    # Also compute concordance on top 20% |a| subset (RRHO2-style extreme signal)
    thr_a = df["a"].abs().quantile(0.80)
    thr_b = df["b"].abs().quantile(0.80)
    ext = df[(df["a"].abs() >= thr_a) & (df["b"].abs() >= thr_b)]
    ext_conc = float(((np.sign(ext["a"]) == np.sign(ext["b"])).mean()) * 100.0) if len(ext) >= 5 else np.nan
    ext_rho = float(stats.spearmanr(ext["a"], ext["b"])[0]) if len(ext) >= 10 else np.nan
    return {
        "level": level,
        "sys_1": label1,
        "sys_2": label2,
        "n_common": n,
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(sp_p),
        "quad_UU": uu,
        "quad_DD": dd,
        "quad_UD": ud,
        "quad_DU": du,
        "concordance_pct": round(conc_pct, 2),
        "fisher_odds": round(float(odds), 3),
        "fisher_p": float(fish_p),
        "top20_n": len(ext),
        "top20_concordance_pct": round(ext_conc, 2) if np.isfinite(ext_conc) else np.nan,
        "top20_spearman_rho": round(ext_rho, 4) if np.isfinite(ext_rho) else np.nan,
    }


def load_gene_spans_from_gtf(gtf_path: Path) -> dict[str, list[tuple[int, int, str]]]:
    spans: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    re_gnm = re.compile(r'gene_name "([^"]+)"')
    re_gid = re.compile(r'gene_id "([^"]+)"')
    with open(gtf_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) >= 9 and p[2] == "gene":
                m = re_gnm.search(p[8]) or re_gid.search(p[8])
                if m:
                    spans[p[0]].append((int(p[3]), int(p[4]), m.group(1)))
    for ch in spans:
        spans[ch].sort()
    return spans


def map_coord_to_gene(chrom: str, start: int, end: int, spans: dict[str, list[tuple[int, int, str]]]) -> str:
    arr = spans.get(chrom, [])
    hits = []
    # Quick binary search start bound
    lo, hi = 0, len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid][1] < start:
            lo = mid + 1
        else:
            hi = mid
    for i in range(max(0, lo - 2), min(len(arr), lo + 25)):
        gs, ge, gn = arr[i]
        if gs > end:
            break
        if gs <= end and ge >= start:
            hits.append(gn)
    return hits[0] if hits else "Intergenic"


def main() -> None:
    t0 = time.time()
    print("[1/6] Loading Stage 8 Task 1/2 outputs & prior snRNA references...", flush=True)
    emb_res = pd.read_csv(OUT_DIR / "01b_EmbryonicBrain_Bulk_DEGs.csv")
    nsc_res = pd.read_csv(OUT_DIR / "01c_NSC_RNAi_DEGs.csv")
    nmd_df = pd.read_csv(OUT_DIR / "01d_Zc4h2_Rnf220_NMD_Comparison.csv")
    pca_df = pd.read_csv(OUT_DIR / "01e_Bulk_PCA_Coords.csv")
    ortho_df = pd.read_csv(OUT_DIR / "01g_Human_Mouse_1to1_Orthologs.csv")
    emb_gsea = pd.read_csv(OUT_DIR / "02a_EmbryonicBrain_GSEA_Replication.csv")
    gsea_curves = json.loads((OUT_DIR / "02a_GSEA_Curves.json").read_text(encoding="utf-8"))
    core_axis = pd.read_csv(OUT_DIR / "02b_Core_Axis_Bulk_vs_snRNA.csv")
    deconv_props = pd.read_csv(OUT_DIR / "02c_Bulk_Deconvolution_Proportions.csv")
    deconv_stats = pd.read_csv(OUT_DIR / "02c_Bulk_Deconvolution_Stats.csv")
    emb_qc = pd.read_csv(EMB_UP / "embryonic_brain_locus_genotype_qc.csv")

    b5 = pd.read_csv(BATCH5_CSV)
    s2a_prog = pd.read_csv(S2A_PROG_CSV)
    s2b_tf = pd.read_csv(S2B_TF_CSV).set_index("TF")
    s2c_epi = pd.read_csv(S2C_EPI_CSV)

    hs_to_mm = dict(zip(ortho_df["human_symbol"], ortho_df["mouse_symbol"]))
    mm_to_hs = dict(zip(ortho_df["mouse_symbol"], ortho_df["human_symbol"]))

    # Ranked autosomal Wald stat vectors
    emb_auto = emb_res[emb_res["chrom"].isin(AUTOSOMES_MM)].dropna(subset=["stat", "gene"]).copy()
    emb_auto["abs_stat"] = emb_auto["stat"].abs()
    emb_stat = emb_auto.sort_values("abs_stat", ascending=False).drop_duplicates("gene").set_index("gene")["stat"]

    nsc_auto = nsc_res[nsc_res["chrom"].astype(str).isin(AUTOSOMES_HS)].dropna(subset=["stat", "gene"]).copy()
    nsc_auto["abs_stat"] = nsc_auto["stat"].abs()
    nsc_stat_hs = nsc_auto.sort_values("abs_stat", ascending=False).drop_duplicates("gene").set_index("gene")["stat"]

    # ── 2. Task 3A: Same-pipeline decoupleR (CollecTRI + PROGENy) + Epigenetic ─
    print("[2/6] Running decoupleR ULM (CollecTRI + PROGENy) on both Bulk datasets...", flush=True)
    col_mm = dc.op.collectri(organism="mouse")
    col_hs = dc.op.collectri(organism="human")
    prog_mm = dc.op.progeny(organism="mouse", top=500)
    prog_hs = dc.op.progeny(organism="human", top=500)

    emb_tf_sc, emb_tf_p, emb_tf_fdr = run_ulm_on_stat(emb_stat, col_mm, tmin=5)
    nsc_tf_sc_hs, nsc_tf_p_hs, nsc_tf_fdr_hs = run_ulm_on_stat(nsc_stat_hs, col_hs, tmin=5)

    # Map human TF symbols 1:1 to mouse TF symbols (fallback to TitleCase only if in col_mm)
    col_mm_tfs = set(col_mm["source"].unique())
    nsc_tf_mapped = {}
    for htf in nsc_tf_sc_hs.index:
        mtf = hs_to_mm.get(htf)
        if mtf is None and htf.title() in col_mm_tfs:
            mtf = htf.title()
        if mtf is not None and mtf not in nsc_tf_mapped:
            nsc_tf_mapped[mtf] = (float(nsc_tf_sc_hs[htf]), float(nsc_tf_p_hs[htf]), float(nsc_tf_fdr_hs[htf]), htf)

    all_tfs = sorted(set(s2b_tf.index) | set(emb_tf_sc.index) | set(nsc_tf_mapped.keys()))
    tf_rows = []
    for tf in all_tfs:
        nsc_t = nsc_tf_mapped.get(tf)
        sn_th = float(s2b_tf.loc[tf, "Thal_Relay_Rnf220"]) if (tf in s2b_tf.index and pd.notna(s2b_tf.loc[tf, "Thal_Relay_Rnf220"])) else np.nan
        sn_th_f = float(s2b_tf.loc[tf, "FDR_Thal_Relay_Rnf220"]) if (tf in s2b_tf.index and pd.notna(s2b_tf.loc[tf, "FDR_Thal_Relay_Rnf220"])) else np.nan
        sn_sc = float(s2b_tf.loc[tf, "ExN_L5_6_SCPN"]) if (tf in s2b_tf.index and pd.notna(s2b_tf.loc[tf, "ExN_L5_6_SCPN"])) else np.nan
        sn_sc_f = float(s2b_tf.loc[tf, "FDR_ExN_L5_6_SCPN"]) if (tf in s2b_tf.index and pd.notna(s2b_tf.loc[tf, "FDR_ExN_L5_6_SCPN"])) else np.nan
        emb_s = float(emb_tf_sc[tf]) if tf in emb_tf_sc.index else np.nan
        emb_p = float(emb_tf_p[tf]) if tf in emb_tf_p.index else np.nan
        emb_f = float(emb_tf_fdr[tf]) if tf in emb_tf_fdr.index else np.nan
        nsc_s, nsc_p, nsc_f, htf = nsc_t if nsc_t is not None else (np.nan, np.nan, np.nan, mm_to_hs.get(tf, tf.upper()))
        tf_rows.append({
            "TF": tf,
            "human_TF": htf,
            "snRNA_Thal_MLM": round(sn_th, 4) if np.isfinite(sn_th) else np.nan,
            "snRNA_Thal_FDR": sn_th_f,
            "snRNA_SCPN_MLM": round(sn_sc, 4) if np.isfinite(sn_sc) else np.nan,
            "snRNA_SCPN_FDR": sn_sc_f,
            "EmbryonicBrain_ULM": round(emb_s, 4) if np.isfinite(emb_s) else np.nan,
            "EmbryonicBrain_p": emb_p,
            "EmbryonicBrain_FDR": emb_f,
            "NSC_RNAi_ULM": round(nsc_s, 4) if np.isfinite(nsc_s) else np.nan,
            "NSC_RNAi_p": nsc_p,
            "NSC_RNAi_FDR": nsc_f,
        })
    tf_mat = pd.DataFrame(tf_rows)
    tf_mat.to_csv(OUT_DIR / "03a_CrossDataset_TF_Activity_Matrix.csv", index=False)
    print(f"  TF matrix saved: {len(tf_mat)} TFs (Emb FDR<0.05={(tf_mat['EmbryonicBrain_FDR']<0.05).sum()}, NSC FDR<0.05={(tf_mat['NSC_RNAi_FDR']<0.05).sum()})", flush=True)

    # PROGENy pathways + 4 Epigenetic modules + OXPHOS + RNA Splicing on NSC RNAi
    emb_p_sc, emb_p_pv, emb_p_fdr = run_ulm_on_stat(emb_stat, prog_mm, tmin=5)
    nsc_p_sc, nsc_p_pv, nsc_p_fdr = run_ulm_on_stat(nsc_stat_hs, prog_hs, tmin=5)

    # Run gseapy.prerank on Human NSC RNAi for Epigenetic modules, OXPHOS, RNA Splicing, and Thal400 orthologs
    nsc_rank_hs = nsc_stat_hs.sort_values(ascending=False)
    nsc_sets = {}
    for _, r in s2c_epi.drop_duplicates("module").iterrows():
        mname = str(r["module"]).split(" (")[0].replace(" ", "_").replace("/", "_")
        m_mm = [x.strip() for x in str(r["genes"]).split(",") if x.strip()]
        nsc_sets[f"Epi_{mname}"] = [mm_to_hs.get(g, g.upper()) for g in m_mm]
    nsc_sets["OXPHOS_Complex_I_IV"] = sorted([g for g in nsc_rank_hs.index if g.startswith(OXPHOS_PREFIXES_HS)])
    nsc_sets["RNA_Splicing_Core"] = [mm_to_hs.get(g, g.upper()) for g in SPLICING_GENES_MM]
    for ct, dr, nm in [
        ("Thal_Relay_Rnf220", "Up", "Thal_Relay_400_Up"),
        ("Thal_Relay_Rnf220", "Down", "Thal_Relay_400_Down"),
    ]:
        sub = b5[(b5["celltype"] == ct) & (b5["is_autosome"] == True) & (b5["FDR"] < 0.05)]
        sub = sub[sub["logFC"] > 0] if dr == "Up" else sub[sub["logFC"] < 0]
        nsc_sets[nm] = [mm_to_hs[g] for g in sub["gene"].tolist() if g in mm_to_hs]
    nsc_sets["Hdac5_CollecTRI_All"] = [mm_to_hs.get(g, g.upper()) for g in col_mm[col_mm["source"] == "Hdac5"]["target"].unique()]
    nsc_sets = {k: v for k, v in nsc_sets.items() if len(set(v) & set(nsc_rank_hs.index)) >= 5}

    nsc_pre = gp.prerank(
        rnk=nsc_rank_hs, gene_sets=nsc_sets, min_size=5, max_size=1000,
        permutation_num=2000, seed=42, threads=6, outdir=None, no_plot=True, verbose=False,
    )
    nsc_gsea = nsc_pre.res2d.copy().sort_values("FDR q-val")
    nsc_gsea.to_csv(OUT_DIR / "03b_NSC_RNAi_GSEA_CrossCheck.csv", index=False)
    print("  NSC RNAi GSEA cross-check:\n" + nsc_gsea[["Term", "NES", "NOM p-val", "FDR q-val"]].to_string(index=False), flush=True)

    # Combine PROGENy + Epigenetic + OXPHOS + Splicing into 03b_CrossDataset_PROGENy_Epigenetic.csv
    prog_epi_rows = []
    sn_th_prog = s2a_prog[s2a_prog["cell_type"] == "Thal_Relay_Rnf220"].set_index("pathway")
    sn_sc_prog = s2a_prog[s2a_prog["cell_type"] == "ExN_L5_6_SCPN"].set_index("pathway")
    for pw in sorted(set(emb_p_sc.index) | set(nsc_p_sc.index)):
        prog_epi_rows.append({
            "feature": pw,
            "feature_type": "PROGENy",
            "snRNA_Thal_score": round(float(sn_th_prog.loc[pw, "mlm_diff"]), 4) if pw in sn_th_prog.index else np.nan,
            "snRNA_Thal_FDR": float(sn_th_prog.loc[pw, "mlm_FDR"]) if pw in sn_th_prog.index else np.nan,
            "snRNA_SCPN_score": round(float(sn_sc_prog.loc[pw, "mlm_diff"]), 4) if pw in sn_sc_prog.index else np.nan,
            "snRNA_SCPN_FDR": float(sn_sc_prog.loc[pw, "mlm_FDR"]) if pw in sn_sc_prog.index else np.nan,
            "EmbryonicBrain_score": round(float(emb_p_sc[pw]), 4) if pw in emb_p_sc.index else np.nan,
            "EmbryonicBrain_FDR": float(emb_p_fdr[pw]) if pw in emb_p_fdr.index else np.nan,
            "NSC_RNAi_score": round(float(nsc_p_sc[pw]), 4) if pw in nsc_p_sc.index else np.nan,
            "NSC_RNAi_FDR": float(nsc_p_fdr[pw]) if pw in nsc_p_fdr.index else np.nan,
        })

    eg_map = emb_gsea.set_index("Term")
    ng_map = nsc_gsea.set_index("Term")
    sn_epi_th = s2c_epi[s2c_epi["cell_type"] == "Thal_Relay_Rnf220"].copy()
    sn_epi_sc = s2c_epi[s2c_epi["cell_type"] == "ExN_L5_6_SCPN"].copy()
    sn_epi_th["key"] = "Epi_" + sn_epi_th["module"].str.split(r" \(").str[0].str.replace(" ", "_").str.replace("/", "_")
    sn_epi_sc["key"] = "Epi_" + sn_epi_sc["module"].str.split(r" \(").str[0].str.replace(" ", "_").str.replace("/", "_")
    sn_epi_th = sn_epi_th.set_index("key")
    sn_epi_sc = sn_epi_sc.set_index("key")

    for term, ftype in [
        ("Epi_Histone_Deacetylation", "Epigenetic_Module"),
        ("Epi_DNA_Methylation", "Epigenetic_Module"),
        ("Epi_PRC2_Complex", "Epigenetic_Module"),
        ("Epi_SWI_SNF_Remodeling", "Epigenetic_Module"),
        ("OXPHOS_Complex_I_IV", "Metabolism_Benchmark"),
        ("RNA_Splicing_Core", "Splicing_Module"),
    ]:
        # Scale snRNA diff (*10 only for visual plot separately; store raw diff here!)
        prog_epi_rows.append({
            "feature": term,
            "feature_type": ftype,
            "snRNA_Thal_score": round(float(sn_epi_th.loc[term, "diff_Hemi_minus_Ctrl"]), 4) if term in sn_epi_th.index else np.nan,
            "snRNA_Thal_FDR": float(sn_epi_th.loc[term, "MWU_FDR"]) if term in sn_epi_th.index else np.nan,
            "snRNA_SCPN_score": round(float(sn_epi_sc.loc[term, "diff_Hemi_minus_Ctrl"]), 4) if term in sn_epi_sc.index else np.nan,
            "snRNA_SCPN_FDR": float(sn_epi_sc.loc[term, "MWU_FDR"]) if term in sn_epi_sc.index else np.nan,
            "EmbryonicBrain_score": round(float(eg_map.loc[term, "NES"]), 4) if term in eg_map.index else np.nan,
            "EmbryonicBrain_FDR": float(eg_map.loc[term, "FDR q-val"]) if term in eg_map.index else np.nan,
            "NSC_RNAi_score": round(float(ng_map.loc[term, "NES"]), 4) if term in ng_map.index else np.nan,
            "NSC_RNAi_FDR": float(ng_map.loc[term, "FDR q-val"]) if term in ng_map.index else np.nan,
        })
    prog_epi_df = pd.DataFrame(prog_epi_rows)
    prog_epi_df.to_csv(OUT_DIR / "03b_CrossDataset_PROGENy_Epigenetic.csv", index=False)

    # ── 3. Task 3B/C: Pairwise Concordance & Tier 1 vs Tier 2 Classification ─
    print("[3/6] Computing pairwise Spearman/4-quadrant concordance & Tier 1/2 classification...", flush=True)
    sn_th_lfc = b5[(b5["celltype"] == "Thal_Relay_Rnf220") & (b5["is_autosome"] == True)].set_index("gene")["logFC"]
    sn_sc_lfc = b5[(b5["celltype"] == "ExN_L5_6_SCPN") & (b5["is_autosome"] == True)].set_index("gene")["logFC"]
    nsc_stat_mm = nsc_stat_hs.rename(index=lambda h: hs_to_mm.get(h, None))
    nsc_stat_mm = nsc_stat_mm[nsc_stat_mm.index.notna()]
    nsc_stat_mm = nsc_stat_mm[~nsc_stat_mm.index.duplicated(keep="first")]

    sys_tx = {
        "snRNA_Thal_Relay": sn_th_lfc,
        "snRNA_ExN_SCPN": sn_sc_lfc,
        "EmbryonicBrain_Bulk": emb_stat,
        "NSC_RNAi": nsc_stat_mm,
    }
    sys_tf = {
        "snRNA_Thal_Relay": tf_mat.set_index("TF")["snRNA_Thal_MLM"],
        "snRNA_ExN_SCPN": tf_mat.set_index("TF")["snRNA_SCPN_MLM"],
        "EmbryonicBrain_Bulk": tf_mat.set_index("TF")["EmbryonicBrain_ULM"],
        "NSC_RNAi": tf_mat.set_index("TF")["NSC_RNAi_ULM"],
    }
    names = list(sys_tx.keys())
    conc_rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            conc_rows.append(pairwise_concordance(sys_tx[names[i]], sys_tx[names[j]], names[i], names[j], "Transcriptome_1to1"))
            conc_rows.append(pairwise_concordance(sys_tf[names[i]], sys_tf[names[j]], names[i], names[j], "CollecTRI_TF_Activity"))
    conc_df = pd.DataFrame(conc_rows)
    conc_df.to_csv(OUT_DIR / "03d_Pairwise_Concordance_Stats.csv", index=False)
    print(conc_df[["level", "sys_1", "sys_2", "n_common", "spearman_rho", "spearman_p", "concordance_pct", "top20_concordance_pct"]].to_string(index=False), flush=True)

    # Classify Tier 1 (Cell-Autonomous Direct Core) vs Tier 2 (In Vivo Context/Microenvironment)
    tf_idx = tf_mat.set_index("TF")
    class_rows = []
    for tf in tf_idx.index:
        r = tf_idx.loc[tf]
        nsc_sig = pd.notna(r["NSC_RNAi_FDR"]) and r["NSC_RNAi_FDR"] < 0.05
        emb_sig = pd.notna(r["EmbryonicBrain_FDR"]) and r["EmbryonicBrain_FDR"] < 0.05
        th_sig = pd.notna(r["snRNA_Thal_FDR"]) and r["snRNA_Thal_FDR"] < 0.05
        sc_sig = pd.notna(r["snRNA_SCPN_FDR"]) and r["snRNA_SCPN_FDR"] < 0.05
        nsc_s = r["NSC_RNAi_ULM"]
        # Check concordance with any significant in vivo dataset
        conc_invivo = []
        div_invivo = []
        for nm, val, sig in [
            ("Thal", r["snRNA_Thal_MLM"], th_sig),
            ("SCPN", r["snRNA_SCPN_MLM"], sc_sig),
            ("EmbBulk", r["EmbryonicBrain_ULM"], emb_sig),
        ]:
            if sig and pd.notna(val) and pd.notna(nsc_s):
                if np.sign(val) == np.sign(nsc_s):
                    conc_invivo.append(nm)
                else:
                    div_invivo.append(nm)
        if nsc_sig and len(conc_invivo) >= 1 and len(div_invivo) == 0:
            tier = "Tier1_CellAutonomous_Direct_Core"
        elif nsc_sig and len(conc_invivo) >= 1 and len(div_invivo) >= 1:
            tier = "Mixed_Partial_Concordance"
        elif nsc_sig and len(div_invivo) >= 1 and len(conc_invivo) == 0:
            tier = "Divergent_NSC_vs_InVivo"
        elif (th_sig or sc_sig or emb_sig) and not nsc_sig:
            tier = "Tier2_InVivo_Context_or_Microenvironment"
        elif nsc_sig and not (th_sig or sc_sig or emb_sig):
            tier = "NSC_Specific_Acute_or_Proliferation"
        else:
            tier = "Not_Sig_Across_Systems"

        # Save all focus TFs + anything significant in >= 1 system
        if tf in FOCUS_TFS_MM or tier != "Not_Sig_Across_Systems":
            class_rows.append({
                "feature": tf,
                "kind": "TF_Activity",
                "snRNA_Thal": r["snRNA_Thal_MLM"],
                "snRNA_Thal_FDR": r["snRNA_Thal_FDR"],
                "snRNA_SCPN": r["snRNA_SCPN_MLM"],
                "snRNA_SCPN_FDR": r["snRNA_SCPN_FDR"],
                "EmbryonicBrain": r["EmbryonicBrain_ULM"],
                "EmbryonicBrain_FDR": r["EmbryonicBrain_FDR"],
                "NSC_RNAi": r["NSC_RNAi_ULM"],
                "NSC_RNAi_FDR": r["NSC_RNAi_FDR"],
                "concordant_invivo_hits": ",".join(conc_invivo),
                "divergent_invivo_hits": ",".join(div_invivo),
                "classification": tier,
            })

    # Also add key genes/markers/modules to the classification table
    ca_idx = core_axis.set_index("mouse_gene")
    for g, default_note in [
        ("Slit2", "Mature_Thalamic_Axon_Guidance"),
        ("Sox5", "Thalamic_Relay_TF"),
        ("Gria1", "Synaptic_AMPA_Receptor"),
        ("Camk2a", "HDAC5_Export_Kinase"),
        ("Fstl5", "Thalamic_Driver"),
        ("Epha4", "Axon_Guidance"),
        ("Marchf1", "Microglia_BAM_Marker"),
        ("Insyn2b", "Microglia_BAM_Marker"),
        ("Ptpre", "Microglia_BAM_Marker"),
        ("Ctnna2", "Microglia_BAM_Marker"),
    ]:
        if g not in ca_idx.index:
            continue
        r = ca_idx.loc[g]
        th_sig = pd.notna(r["snRNA_Thal_b5_FDR"]) and r["snRNA_Thal_b5_FDR"] < 0.05
        emb_sig = pd.notna(r["emb_padj"]) and r["emb_padj"] < 0.05
        nsc_sig = pd.notna(r["nsc_padj"]) and r["nsc_padj"] < 0.05
        if nsc_sig and (th_sig or emb_sig) and (
            (th_sig and np.sign(r["nsc_log2FC"]) == np.sign(r["snRNA_Thal_b5_logFC"]))
            or (emb_sig and np.sign(r["nsc_log2FC"]) == np.sign(r["emb_log2FC"]))
        ):
            tier = "Tier1_CellAutonomous_Direct_Core"
        elif (th_sig or emb_sig or default_note == "Microglia_BAM_Marker") and not nsc_sig:
            tier = "Tier2_InVivo_Context_or_Microenvironment"
        elif nsc_sig and (th_sig or emb_sig):
            tier = "Divergent_NSC_vs_InVivo"
        else:
            tier = "Weak_or_Context_Specific"
        class_rows.append({
            "feature": f"{g}_mRNA ({default_note})",
            "kind": "Gene_mRNA",
            "snRNA_Thal": r["snRNA_Thal_b5_logFC"],
            "snRNA_Thal_FDR": r["snRNA_Thal_b5_FDR"],
            "snRNA_SCPN": np.nan,
            "snRNA_SCPN_FDR": np.nan,
            "EmbryonicBrain": r["emb_log2FC"],
            "EmbryonicBrain_FDR": r["emb_padj"],
            "NSC_RNAi": r["nsc_log2FC"],
            "NSC_RNAi_FDR": r["nsc_padj"],
            "concordant_invivo_hits": "",
            "divergent_invivo_hits": "",
            "classification": tier,
        })

    # Add Col1a1 ECM check
    emb_g = emb_res.sort_values("baseMean", ascending=False).drop_duplicates("gene").set_index("gene")
    nsc_g = nsc_res.sort_values("baseMean", ascending=False).drop_duplicates("gene").set_index("gene")
    col1_emb = emb_g.loc["Col1a1"] if "Col1a1" in emb_g.index else None
    col1_nsc = nsc_g.loc["COL1A1"] if "COL1A1" in nsc_g.index else None
    class_rows.append({
        "feature": "Col1a1_mRNA (ECM_Meningeal)",
        "kind": "Gene_mRNA",
        "snRNA_Thal": np.nan, "snRNA_Thal_FDR": np.nan, "snRNA_SCPN": np.nan, "snRNA_SCPN_FDR": np.nan,
        "EmbryonicBrain": float(col1_emb["log2FoldChange"]) if col1_emb is not None else np.nan,
        "EmbryonicBrain_FDR": float(col1_emb["padj"]) if col1_emb is not None else np.nan,
        "NSC_RNAi": float(col1_nsc["log2FoldChange"]) if col1_nsc is not None else np.nan,
        "NSC_RNAi_FDR": float(col1_nsc["padj"]) if col1_nsc is not None else np.nan,
        "concordant_invivo_hits": "", "divergent_invivo_hits": "",
        "classification": "Tier2_InVivo_Context_or_Microenvironment",
    })

    for _, pr in prog_epi_df[prog_epi_df["feature_type"].isin(["Epigenetic_Module", "Metabolism_Benchmark", "Splicing_Module"])].iterrows():
        nsc_s = pd.notna(pr["NSC_RNAi_FDR"]) and pr["NSC_RNAi_FDR"] < 0.05
        emb_s = pd.notna(pr["EmbryonicBrain_FDR"]) and pr["EmbryonicBrain_FDR"] < 0.05
        th_s = pd.notna(pr["snRNA_Thal_FDR"]) and pr["snRNA_Thal_FDR"] < 0.05
        if nsc_s and (emb_s or th_s):
            same = (emb_s and np.sign(pr["NSC_RNAi_score"]) == np.sign(pr["EmbryonicBrain_score"])) or (
                th_s and np.sign(pr["NSC_RNAi_score"]) == np.sign(pr["snRNA_Thal_score"])
            )
            tier = "Tier1_CellAutonomous_Direct_Core" if same else "Divergent_NSC_vs_InVivo"
        elif nsc_s:
            tier = "NSC_Specific_Acute_or_Proliferation"
        elif emb_s or th_s:
            tier = "Tier2_InVivo_Context_or_Microenvironment"
        else:
            tier = "Not_Sig_Across_Systems"
        class_rows.append({
            "feature": pr["feature"],
            "kind": pr["feature_type"],
            "snRNA_Thal": pr["snRNA_Thal_score"], "snRNA_Thal_FDR": pr["snRNA_Thal_FDR"],
            "snRNA_SCPN": pr["snRNA_SCPN_score"], "snRNA_SCPN_FDR": pr["snRNA_SCPN_FDR"],
            "EmbryonicBrain": pr["EmbryonicBrain_score"], "EmbryonicBrain_FDR": pr["EmbryonicBrain_FDR"],
            "NSC_RNAi": pr["NSC_RNAi_score"], "NSC_RNAi_FDR": pr["NSC_RNAi_FDR"],
            "concordant_invivo_hits": "", "divergent_invivo_hits": "",
            "classification": tier,
        })

    cls_df = pd.DataFrame(class_rows)
    cls_df.to_csv(OUT_DIR / "03c_Autonomous_vs_Microenv_Classification.csv", index=False)
    print("  Tier 1 Cell-Autonomous Direct Core hits:")
    t1 = cls_df[cls_df["classification"] == "Tier1_CellAutonomous_Direct_Core"]
    print(t1[["feature", "kind", "snRNA_Thal", "snRNA_SCPN", "EmbryonicBrain", "NSC_RNAi"]].head(25).to_string(index=False), flush=True)

    # ── 4. Task 4: Srsf2 & Alternative Splicing Check ────────────────────────
    print("[4/6] Running Srsf2 target check, NSC rMATS audit & Embryonic Brain junction-PSI...", flush=True)
    # 4A. Parse NSC rMATS (all 5 event types)
    rmats_summary = []
    rmats_key_hits = []
    nsc_sig_as_genes = set()
    nsc_bg_as_genes = set()
    for ev in ("SE", "A3SS", "A5SS", "MXE", "RI"):
        f_all = NSC_BASE / f"6.AS\\1.daslist\\SvsN\\SvsN_{ev}.xls"
        f_sig = NSC_BASE / f"6.AS\\1.daslist\\SvsN\\SvsN_{ev}_significant.xls"
        da = pd.read_csv(f_all, sep="\t", usecols=["GeneID", "geneSymbol", "FDR", "IncLevelDifference"])
        ds = pd.read_csv(f_sig, sep="\t")
        bg_g = set(da["geneSymbol"].dropna().astype(str))
        sg_g = set(ds["geneSymbol"].dropna().astype(str))
        nsc_bg_as_genes |= bg_g
        nsc_sig_as_genes |= sg_g
        rmats_summary.append({
            "event_type": ev,
            "total_tested": len(da),
            "sig_events": len(ds),
            "unique_sig_genes": len(sg_g),
            "pct_sig": round(len(ds) / max(len(da), 1) * 100.0, 2),
        })
        for r in ds.itertuples(index=False):
            gsym = str(getattr(r, "geneSymbol", ""))
            if any(gsym.startswith(pf) for pf in KEY_SPLICE_PREFIXES):
                rmats_key_hits.append({
                    "event_type": ev,
                    "geneSymbol": gsym,
                    "mouse_ortholog": hs_to_mm.get(gsym, ""),
                    "chr": str(getattr(r, "chr", "")),
                    "FDR": float(getattr(r, "FDR", np.nan)),
                    "IncLevelDifference": float(getattr(r, "IncLevelDifference", np.nan)),
                })
    rmats_sum_df = pd.DataFrame(rmats_summary)
    rmats_key_df = pd.DataFrame(rmats_key_hits).sort_values("FDR") if rmats_key_hits else pd.DataFrame()
    rmats_key_df.to_csv(OUT_DIR / "04b_NSC_rMATS_Key_Events.csv", index=False)

    # Check enrichment of Thal_Relay_400 DEGs in NSC rMATS significant AS genes
    thal400_hs = set(mm_to_hs[g] for g in b5[(b5["celltype"] == "Thal_Relay_Rnf220") & (b5["FDR"] < 0.05)]["gene"] if g in mm_to_hs)
    ov_as_thal = sorted(nsc_sig_as_genes & thal400_hs)
    bg_u = nsc_bg_as_genes
    a_ov = len(ov_as_thal)
    b_ov = len((thal400_hs & bg_u) - nsc_sig_as_genes)
    c_ov = len(nsc_sig_as_genes - thal400_hs)
    d_ov = len(bg_u - thal400_hs - nsc_sig_as_genes)
    or_as, p_as = stats.fisher_exact([[a_ov, b_ov], [c_ov, d_ov]])
    print(f"  NSC rMATS total sig events={rmats_sum_df['sig_events'].sum()} ({len(nsc_sig_as_genes)} unique genes); overlap w/ Thal400 orthologs: {a_ov} (OR={or_as:.2f}, P={p_as:.4f})", flush=True)

    # 4B. Embryonic Brain junction-level PSI (Primary Q118X Z1-Z3 vs WT N1-N4)
    sj_p = EMB_UP / "embryonic_brain_sj_merged.tsv.gz"
    sj = pd.read_csv(sj_p, sep="\t")
    emb_s = [c for c in sj.columns if c not in ("chrom", "start", "end", "strand", "annotated")]
    wt_s = ["N1", "N2", "N3", "N4"]
    mt_s = ["Z1", "Z2", "Z3"]
    mat_sj = sj[emb_s].values.astype(np.float64)

    # Keep autosomal junctions
    auto_mask = sj["chrom"].astype(str).isin(AUTOSOMES_MM).values
    sj = sj.loc[auto_mask].reset_index(drop=True)
    mat_sj = mat_sj[auto_mask]

    # Build donor/acceptor groups sharing exact anchor with >=2 junctions
    anchor_map: dict[tuple[str, int, str, int], list[int]] = defaultdict(list)
    for idx_j, r in enumerate(sj.itertuples(index=False)):
        anchor_map[(r.chrom, int(r.strand), "D", int(r.start))].append(idx_j)
        anchor_map[(r.chrom, int(r.strand), "A", int(r.end))].append(idx_j)

    wt_i = [emb_s.index(s) for s in wt_s]
    mt_i = [emb_s.index(s) for s in mt_s]
    psi_rows = []
    seen_j = set()
    for (ch, strd, atype, pos), idxs in anchor_map.items():
        if len(idxs) < 2:
            continue
        sub = mat_sj[idxs]
        cl_tot = sub.sum(axis=0)
        if (cl_tot[wt_i] >= 10).sum() < 3 or (cl_tot[mt_i] >= 10).sum() < 2:
            continue
        # Test each junction in cluster (avoid double-testing exact same junction+anchor)
        for li, ji in enumerate(idxs):
            if ji in seen_j:
                continue
            vals = sub[li] / np.maximum(cl_tot, 1.0)
            vw, vm = vals[wt_i], vals[mt_i]
            dpsi = float(vm.mean() - vw.mean())
            if abs(dpsi) < 0.05:
                continue
            # Welch t-test (robust for small n=4 vs 5 continuous PSI)
            sd_tot = np.std(vm) + np.std(vw)
            if sd_tot == 0:
                continue
            p_t = float(stats.ttest_ind(vm, vw, equal_var=False).pvalue)
            if not np.isfinite(p_t):
                continue
            seen_j.add(ji)
            r0 = sj.iloc[ji]
            psi_rows.append({
                "chrom": ch,
                "start": int(r0["start"]),
                "end": int(r0["end"]),
                "strand": int(strd),
                "anchor_type": atype,
                "annotated": int(r0["annotated"]),
                "cluster_size": len(idxs),
                "mean_PSI_Ctrl": round(float(vw.mean()), 4),
                "mean_PSI_Mut": round(float(vm.mean()), 4),
                "delta_PSI": round(dpsi, 4),
                "p_value": p_t,
            })

    emb_psi_df = pd.DataFrame(psi_rows)
    emb_sig_as_genes_mm = set()
    if len(emb_psi_df) > 0:
        emb_psi_df["FDR"] = multipletests(emb_psi_df["p_value"].values, method="fdr_bh")[1]
        emb_psi_df.sort_values("p_value", inplace=True)
        # Map top 500 + all FDR<0.1 junctions to gene names using GTF
        spans = load_gene_spans_from_gtf(GTF_PATH)
        emb_psi_df["gene"] = [map_coord_to_gene(r.chrom, r.start, r.end, spans) for r in emb_psi_df.itertuples()]
        emb_psi_df.to_csv(OUT_DIR / "04c_EmbryonicBrain_Junction_PSI.csv", index=False)
        emb_sig_as_genes_mm = set(emb_psi_df[(emb_psi_df["p_value"] < 0.01) & (emb_psi_df["delta_PSI"].abs() >= 0.10)]["gene"]) - {"Intergenic"}
        n_fdr05 = int((emb_psi_df["FDR"] < 0.05).sum())
        n_p01 = int(((emb_psi_df["p_value"] < 0.01) & (emb_psi_df["delta_PSI"].abs() >= 0.10)).sum())
        print(f"  Embryonic Brain junction-PSI tested (|dPSI|>=0.05): {len(emb_psi_df):,}; FDR<0.05={n_fdr05}; P<0.01 & |dPSI|>=0.10={n_p01} ({len(emb_sig_as_genes_mm)} genes)", flush=True)
    else:
        n_fdr05 = 0
        n_p01 = 0

    emb_as_hs = {mm_to_hs[g] for g in emb_sig_as_genes_mm if g in mm_to_hs}
    ov_emb_nsc_as = sorted(emb_as_hs & nsc_sig_as_genes)
    print(f"  Gene-level AS overlap (Emb P<0.01,|dPSI|>=0.10 vs NSC rMATS sig): {len(ov_emb_nsc_as)} genes -> {ov_emb_nsc_as[:15]}", flush=True)

    # 4C. Srsf2 target concordance & summary table
    srsf2_targets_mm = sorted(col_mm[col_mm["source"] == "Srsf2"]["target"].unique().tolist())
    srsf2_rows = []
    # Header summary metrics row
    srsf2_row_tf = tf_idx.loc["Srsf2"] if "Srsf2" in tf_idx.index else None
    srsf2_summary = [
        {
            "record_type": "Srsf2_TF_Activity",
            "gene": "Srsf2",
            "snRNA_Thal": float(srsf2_row_tf["snRNA_Thal_MLM"]) if srsf2_row_tf is not None else np.nan,
            "snRNA_Thal_FDR": float(srsf2_row_tf["snRNA_Thal_FDR"]) if srsf2_row_tf is not None else np.nan,
            "EmbryonicBrain": float(srsf2_row_tf["EmbryonicBrain_ULM"]) if srsf2_row_tf is not None else np.nan,
            "EmbryonicBrain_FDR": float(srsf2_row_tf["EmbryonicBrain_FDR"]) if srsf2_row_tf is not None else np.nan,
            "NSC_RNAi": float(srsf2_row_tf["NSC_RNAi_ULM"]) if srsf2_row_tf is not None else np.nan,
            "NSC_RNAi_FDR": float(srsf2_row_tf["NSC_RNAi_FDR"]) if srsf2_row_tf is not None else np.nan,
            "note": f"rMATS sig events={int(rmats_sum_df['sig_events'].sum())} ({len(nsc_sig_as_genes)} genes); Emb junction-PSI FDR<0.05={n_fdr05}, P<0.01|dPSI|>=0.10={n_p01}; overlap={len(ov_emb_nsc_as)}",
        },
        {
            "record_type": "RNA_Splicing_Core_GSEA",
            "gene": "RNA_Splicing_Core",
            "snRNA_Thal": np.nan, "snRNA_Thal_FDR": np.nan,
            "EmbryonicBrain": float(eg_map.loc["RNA_Splicing_Core", "NES"]) if "RNA_Splicing_Core" in eg_map.index else np.nan,
            "EmbryonicBrain_FDR": float(eg_map.loc["RNA_Splicing_Core", "FDR q-val"]) if "RNA_Splicing_Core" in eg_map.index else np.nan,
            "NSC_RNAi": float(ng_map.loc["RNA_Splicing_Core", "NES"]) if "RNA_Splicing_Core" in ng_map.index else np.nan,
            "NSC_RNAi_FDR": float(ng_map.loc["RNA_Splicing_Core", "FDR q-val"]) if "RNA_Splicing_Core" in ng_map.index else np.nan,
            "note": f"Thal400 overlap w/ NSC rMATS: n={a_ov}, OR={or_as:.2f}, P={p_as:.4f}",
        },
    ]
    for g in ["Srsf2"] + srsf2_targets_mm:
        hs = mm_to_hs.get(g, g.upper())
        sn_v = float(sn_th_lfc[g]) if g in sn_th_lfc.index else np.nan
        sn_f = float(b5[(b5["celltype"] == "Thal_Relay_Rnf220") & (b5["gene"] == g)]["FDR"].min()) if g in sn_th_lfc.index else np.nan
        eb_v = float(emb_g.loc[g, "log2FoldChange"]) if g in emb_g.index else np.nan
        eb_f = float(emb_g.loc[g, "padj"]) if g in emb_g.index else np.nan
        ns_v = float(nsc_g.loc[hs, "log2FoldChange"]) if hs in nsc_g.index else np.nan
        ns_f = float(nsc_g.loc[hs, "padj"]) if hs in nsc_g.index else np.nan
        srsf2_summary.append({
            "record_type": "Srsf2_mRNA" if g == "Srsf2" else "Srsf2_CollecTRI_Target",
            "gene": g,
            "snRNA_Thal": round(sn_v, 4) if np.isfinite(sn_v) else np.nan,
            "snRNA_Thal_FDR": sn_f,
            "EmbryonicBrain": round(eb_v, 4) if np.isfinite(eb_v) else np.nan,
            "EmbryonicBrain_FDR": eb_f,
            "NSC_RNAi": round(ns_v, 4) if np.isfinite(ns_v) else np.nan,
            "NSC_RNAi_FDR": ns_f,
            "note": "In_NSC_rMATS_sig" if hs in nsc_sig_as_genes else "",
        })
    pd.DataFrame(srsf2_summary).to_csv(OUT_DIR / "04_Splicing_and_Srsf2_Check.csv", index=False)

    # ── 5. Task 5: 4 Publication Figures (300 DPI PNG + PDF) ─────────────────
    print("[5/6] Generating Fig8A–Fig8D (300 DPI PNG + PDF)...", flush=True)
    plot_fig8a(pca_df, nmd_df, emb_qc)
    plot_fig8b(gsea_curves, deconv_props, deconv_stats)
    plot_fig8c(tf_idx, cls_df, prog_epi_df)
    plot_fig8d(core_axis, tf_idx, prog_epi_df, nmd_df)
    print(f"DONE 20c_stage8_triangulation_splicing_figs.py in {time.time() - t0:.1f}s!", flush=True)


def plot_fig8a(pca_df: pd.DataFrame, nmd_df: pd.DataFrame, emb_qc: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(18.0, 9.6), facecolor="white")
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.0, 1.0, 1.35], height_ratios=[1.0, 1.0], wspace=0.30, hspace=0.38, left=0.06, right=0.97, top=0.87, bottom=0.10)

    # Panel A: Embryonic Brain Bulk PCA (all 9 samples colored by verified allele_group!)
    ax1 = fig.add_subplot(gs[0, 0])
    pe = pca_df[pca_df["dataset"] == "EmbryonicBrain_Bulk"]
    style_map = {
        "WT": ("#2563eb", "o", "WT (N1–N3)"),
        "WT_N4_outlier": ("#60a5fa", "s", "WT N4 (Hoxb5+)"),
        "Q118X_NMD": ("#dc2626", "D", "p.Q118X NMD (Z1–Z3)"),
        "InFrame_Z4": ("#16a34a", "^", "p.Leu117del (Z4)"),
        "NMDEscape_Z5": ("#9333ea", "P", "c.351delG Escape (Z5)"),
    }
    for ag, (col, mk, lbl) in style_map.items():
        ss = pe[pe["allele_group"] == ag]
        if len(ss) > 0:
            ax1.scatter(ss["PC1"], ss["PC2"], c=col, marker=mk, s=95, edgecolor="white", lw=0.8, label=lbl, zorder=4)
            for _, r in ss.iterrows():
                ax1.annotate(f"{r['sample_id']}({r['sex']})", (r["PC1"], r["PC2"]), xytext=(5, 4), textcoords="offset points", fontsize=7.4, color="#1f2937")
    ax1.set_xlabel(f"PC1 ({pe['PC1_var_pct'].iloc[0]:.1f}%)")
    ax1.set_ylabel(f"PC2 ({pe['PC2_var_pct'].iloc[0]:.1f}%)")
    ax1.set_title("A. Embryonic Brain PCA (All 9 Samples, 3 Alleles)")
    ax1.legend(fontsize=6.9, frameon=True, loc="best")
    ax1.grid(alpha=0.2)

    # Panel B: NSC RNAi PCA
    ax2 = fig.add_subplot(gs[0, 1])
    pn = pca_df[pca_df["dataset"] == "NSC_RNAi"]
    for grp, col in [("Ctrl", "#2563eb"), ("ZC4H2_shRNA", "#ea580c")]:
        sub = pn[pn["group"] == grp]
        ax2.scatter(sub["PC1"], sub["PC2"], c=col, s=100, edgecolor="white", lw=0.8, label=grp)
        for _, r in sub.iterrows():
            short = r["sample_id"].replace("ZC4H2_siRNA", "KD")
            ax2.annotate(short, (r["PC1"], r["PC2"]), xytext=(5, 5), textcoords="offset points", fontsize=7.8, color="#1f2937")
    ax2.set_xlabel(f"PC1 ({pn['PC1_var_pct'].iloc[0]:.1f}%)")
    ax2.set_ylabel(f"PC2 ({pn['PC2_var_pct'].iloc[0]:.1f}%)")
    ax2.set_title("B. Human iPSC-NSC RNAi PCA (n=3 vs 3)")
    ax2.legend(fontsize=7.5, frameon=True, loc="best")
    ax2.grid(alpha=0.2)

    # Panel C: Path A (NMD) — Zc4h2 & Rnf220 log2FC side-by-side
    ax3 = fig.add_subplot(gs[0, 2])
    nmd_idx = nmd_df.set_index("mouse_gene")
    x_pos = np.arange(2)
    w = 0.25
    vals_sn = [nmd_idx.loc["Zc4h2", "sn_thal_b5_lfc"], nmd_idx.loc["Rnf220", "sn_thal_b5_lfc"]]
    vals_eb = [nmd_idx.loc["Zc4h2", "emb_log2FC"], nmd_idx.loc["Rnf220", "emb_log2FC"]]
    vals_ns = [nmd_idx.loc["Zc4h2", "nsc_log2FC"], nmd_idx.loc["Rnf220", "nsc_log2FC"]]
    b1 = ax3.bar(x_pos - w, vals_sn, width=w, color="#64748b", edgecolor="#1f2937", lw=0.6, label="snRNA Thal (nuclear pre-mRNA)")
    b2 = ax3.bar(x_pos, vals_eb, width=w, color="#dc2626", edgecolor="#1f2937", lw=0.6, label="Embryonic Brain Bulk (mature mRNA)")
    b3 = ax3.bar(x_pos + w, vals_ns, width=w, color="#ea580c", edgecolor="#1f2937", lw=0.6, label="NSC RNAi (pure LoF)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax3.text(bar.get_x() + bar.get_width() / 2, h - 0.04 if h < 0 else h + 0.04, f"{h:.2f}",
                         ha="center", va="top" if h < 0 else "bottom", fontsize=7.6, fontweight="bold")
    ax3.axhline(0, color="#111827", lw=0.9)
    ax3.set_xticks(x_pos); ax3.set_xticklabels(["Zc4h2", "Rnf220"], fontsize=10, fontweight="bold")
    ax3.set_ylabel("log2 Fold Change (Mut / KD vs Ctrl)")
    ax3.set_title("C. Path A (NMD) Test: Nuclear vs Mature Zc4h2 & Rnf220")
    ax3.legend(fontsize=7.3, frameon=True, loc="lower right")
    y_min = min([v for v in vals_sn + vals_eb + vals_ns if np.isfinite(v)] + [-0.5]) - 0.30
    y_max = max([v for v in vals_sn + vals_eb + vals_ns if np.isfinite(v)] + [0.3]) + 0.25
    ax3.set_ylim(y_min, y_max)
    ax3.grid(axis="y", alpha=0.2)

    # Panel D: Embryonic Brain Zc4h2 TPM & verified allele across all 9 samples
    ax4 = fig.add_subplot(gs[1, 0:2])
    eq = emb_qc.copy()
    sx = np.arange(len(eq))
    allele_col_bar = {
        "N1": "#2563eb", "N2": "#2563eb", "N3": "#2563eb", "N4": "#60a5fa",
        "Z1": "#dc2626", "Z2": "#dc2626", "Z3": "#dc2626", "Z4": "#16a34a", "Z5": "#9333ea",
    }
    allele_tag = {
        "N1": "WT(F)\n0%", "N2": "WT(M)\n0%", "N3": "WT(F)\n0.4%", "N4": "WT(M)\nHoxb5+",
        "Z1": "Q118X(M)\n75%", "Z2": "Q118X(F)\n94%", "Z3": "Q118X(M)\n100%", "Z4": "3bp del\n(in-frame)", "Z5": "c.351delG\n6nt-EJ",
    }
    cols_q = [allele_col_bar.get(s, "#64748b") for s in eq["sample_id"]]
    ax4.bar(sx, eq["Zc4h2_tpm"], color=cols_q, edgecolor="#1f2937", lw=0.6, alpha=0.90)
    for idx_b, r in eq.iterrows():
        s = r["sample_id"]
        ie5 = r["Zc4h2_intron_only_reads"] / max(r["Zc4h2_exon5_reads"], 1)
        ax4.text(idx_b, r["Zc4h2_tpm"] + max(eq["Zc4h2_tpm"].max() * 0.025, 0.2),
                 f"{r['Zc4h2_tpm']:.1f}\n{allele_tag.get(s, '')}\nI/E5={ie5:.3f}", ha="center", va="bottom", fontsize=6.6)
    ax4.set_xticks(sx); ax4.set_xticklabels(eq["sample_id"].tolist(), fontweight="bold")
    ax4.set_ylabel("Zc4h2 Expression (TPM)")
    ax4.set_ylim(0, max(eq["Zc4h2_tpm"].max() * 1.38, 1.0))
    ax4.set_title("D. Embryonic Brain Zc4h2 TPM, Verified Allele & Intron/Exon5 NMD Signature")
    ax4.grid(axis="y", alpha=0.2)

    # Panel E: NMD machinery genes log2FC
    ax5 = fig.add_subplot(gs[1, 2])
    nm_sub = nmd_df[nmd_df["category"] == "NMD_Machinery"].copy()
    yy = np.arange(len(nm_sub))
    ax5.barh(yy - 0.18, nm_sub["emb_log2FC"].fillna(0), height=0.35, color="#dc2626", alpha=0.85, label="Embryonic Brain Bulk")
    ax5.barh(yy + 0.18, nm_sub["nsc_log2FC"].fillna(0), height=0.35, color="#ea580c", alpha=0.85, label="NSC RNAi")
    ax5.axvline(0, color="#111827", lw=0.8)
    ax5.set_yticks(yy); ax5.set_yticklabels(nm_sub["mouse_gene"].tolist(), fontsize=8.3)
    ax5.set_xlabel("log2 Fold Change (Mut / KD vs Ctrl)")
    ax5.set_title("E. NMD Machinery Genes (Upf / Smg / EJC)")
    ax5.legend(fontsize=7.3, frameon=True, loc="best")
    ax5.grid(axis="x", alpha=0.2)

    fig.suptitle("Fig 8A: Bulk RNA-seq QC, Genotype Verification & Path A (NMD) Adjudication", fontsize=14.5, fontweight="bold", y=0.955)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig8A_Bulk_QC_and_NMD_Check.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def plot_fig8b(gsea_curves: dict, deconv_props: pd.DataFrame, deconv_stats: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(18.2, 7.6), facecolor="white")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.05], wspace=0.26, left=0.055, right=0.975, top=0.85, bottom=0.14)

    # Panel A: GSEA running enrichment curves
    ax1 = fig.add_subplot(gs[0, 0])
    plot_terms = [
        ("Thal_Relay_400_Up", "#dc2626", "Thal_Relay_400_Up"),
        ("Thal_Relay_400_Down", "#2563eb", "Thal_Relay_400_Down"),
        ("Hdac5_CollecTRI_All", "#7c3aed", "Hdac5_CollecTRI_Targets"),
        ("Microglia_BAM_Act_Up", "#059669", "Microglia_BAM_Act_Up"),
    ]
    for term, col, lbl in plot_terms:
        if term not in gsea_curves:
            continue
        c = gsea_curves[term]
        y = np.array(c["res"])
        x = np.linspace(0, 1, len(y))
        ax1.plot(x, y, color=col, lw=2.3, label=f"{lbl} (NES={c['nes']:+.2f}, FDR={c['fdr']:.3g})")
    ax1.axhline(0, color="#374151", lw=0.8, ls="--")
    ax1.set_xlabel("Normalized Rank in Embryonic Brain Bulk (Mut vs Ctrl Wald stat)")
    ax1.set_ylabel("Running Enrichment Score (ES)")
    ax1.set_title("A. GSEA Replication of snRNA-seq Signatures in Embryonic Brain Bulk")
    ax1.legend(fontsize=8.2, frameon=True, loc="best")
    ax1.grid(alpha=0.2)

    # Panel B: Scale-balanced L1 Deconvolution box/strip plot (Log2_NNLS, avoiding Ttr/Choroid dominance)
    ax2 = fig.add_subplot(gs[0, 1])
    sb_p_path = OUT_DIR / "02c_Bulk_Deconvolution_Proportions_ScaleBalanced.csv"
    sb_s_path = OUT_DIR / "02c_Bulk_Deconvolution_Stats_ScaleBalanced.csv"
    if sb_p_path.exists() and sb_s_path.exists():
        dprops_b = pd.read_csv(sb_p_path)
        dstats_b = pd.read_csv(sb_s_path)
        key_cts = ["Cortical_ExN", "Subcortical_Maturing_N", "Microglia_Immune", "Vascular_Meningeal", "Choroid_Ependymal", "Radial_Glia_Astro"]
        sub_p = dprops_b[(dprops_b["level"] == "celltype_L1") & (dprops_b["method"] == "Log2_NNLS") & (dprops_b["cell_type"].isin(key_cts))]
        sub_s = dstats_b[(dstats_b["contrast"] == "Q118X_vs_WT4") & (dstats_b["level"] == "celltype_L1") & (dstats_b["method"] == "Log2_NNLS") & (dstats_b["cell_type"].isin(key_cts))].set_index("cell_type")
        ttl_b = "B. Scale-Balanced L1 Bulk Deconvolution (Log2_NNLS, Ttr-excl.)"
        x_lbls = ["Cortical\nExN", "Subcort.\nMat. N", "Microglia\nImmune", "Vascular\nMening.", "Choroid\nEpend.", "Radial\nGlia/Astro"]
        y_off = 1.4
    else:
        key_cts = ["Thal_Relay_Rnf220", "Microglia_BAM", "ExN_L5_6_SCPN", "OPC"]
        sub_p = deconv_props[(deconv_props["level"] == "celltype_L2") & (deconv_props["method"] == "NNLS") & (deconv_props["cell_type"].isin(key_cts))]
        sub_s = deconv_stats[(deconv_stats["contrast"] == "Q118X_vs_WT4") & (deconv_stats["level"] == "celltype_L2") & (deconv_stats["method"] == "NNLS") & (deconv_stats["cell_type"].isin(key_cts))].set_index("cell_type")
        ttl_b = "B. snRNA-Referenced Bulk Deconvolution (NNLS, Primary Q118X vs WT)"
        x_lbls = key_cts
        y_off = 0.35

    x_base = np.arange(len(key_cts))
    rng = np.random.default_rng(42)
    ymax_list = []
    for i, ct in enumerate(key_cts):
        sct = sub_p[sub_p["cell_type"] == ct]
        vw = sct[sct["allele_group"].isin(["WT", "WT_N4_outlier"])]["proportion"].values * 100.0
        vm = sct[sct["allele_group"] == "Q118X_NMD"]["proportion"].values * 100.0
        vz4 = sct[sct["allele_group"] == "InFrame_Z4"]["proportion"].values * 100.0
        vz5 = sct[sct["allele_group"] == "NMDEscape_Z5"]["proportion"].values * 100.0
        ax2.boxplot([vw], positions=[i - 0.18], widths=0.28, patch_artist=True, showfliers=False,
                    boxprops=dict(facecolor="#bfdbfe", edgecolor="#1d4ed8"), medianprops=dict(color="#1e3a8a", lw=1.6))
        ax2.boxplot([vm], positions=[i + 0.18], widths=0.28, patch_artist=True, showfliers=False,
                    boxprops=dict(facecolor="#fecaca", edgecolor="#b91c1c"), medianprops=dict(color="#7f1d1d", lw=1.6))
        ax2.scatter(np.full_like(vw, i - 0.18) + rng.uniform(-0.05, 0.05, len(vw)), vw, c="#1d4ed8", s=38, zorder=4, edgecolor="white", lw=0.6)
        ax2.scatter(np.full_like(vm, i + 0.18) + rng.uniform(-0.05, 0.05, len(vm)), vm, c="#b91c1c", s=38, zorder=4, edgecolor="white", lw=0.6)
        if len(vz4):
            ax2.scatter([i + 0.36], vz4, c="#16a34a", marker="^", s=50, zorder=5, edgecolor="white", lw=0.6)
        if len(vz5):
            ax2.scatter([i + 0.36], vz5, c="#9333ea", marker="P", s=50, zorder=5, edgecolor="white", lw=0.6)
        top_y = max(np.concatenate([vw, vm, vz4, vz5]).max() if (len(vw)+len(vm)) else 0, 1.0)
        ymax_list.append(top_y)
        if ct in sub_s.index:
            lfc = sub_s.loc[ct, "Prop_log2FC"]
            pv = sub_s.loc[ct, "MWU_p"]
            ax2.text(i, top_y + y_off, f"{lfc:+.2f}\nP={pv:.2f}", ha="center", va="bottom", fontsize=7.0,
                     bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#d1d5db", alpha=0.90))

    ax2.set_xticks(x_base); ax2.set_xticklabels(x_lbls, fontsize=8.3, fontweight="bold")
    ax2.set_ylabel("Predicted Proportion in Bulk Brain (%)")
    ax2.set_ylim(0, max(ymax_list + [5.0]) * 1.28)
    ax2.set_title(ttl_b, fontsize=10.5)
    ax2.legend(handles=[
        Patch(fc="#bfdbfe", ec="#1d4ed8", label="WT (N1–N4)"),
        Patch(fc="#fecaca", ec="#b91c1c", label="Q118X NMD (Z1–Z3)"),
        plt.Line2D([0], [0], marker="^", color="w", mfc="#16a34a", ms=8, label="Z4 (in-frame)"),
        plt.Line2D([0], [0], marker="P", color="w", mfc="#9333ea", ms=8, label="Z5 (NMD-escape)"),
    ], fontsize=7.6, frameon=True, loc="upper right")
    ax2.text(0.5, -0.15, "Note: Rare L2 Thal_Relay_Rnf220 falls at bulk deconvolution floor (≤0.02% Log2_NuSVR, ≤1.08% Raw_NuSVR).",
             transform=ax2.transAxes, ha="center", fontsize=7.2, color="#4b5563", style="italic")
    ax2.grid(axis="y", alpha=0.2)

    fig.suptitle("Fig 8B: Embryonic Brain Bulk Replication of Thal_Relay_400 Signatures & Cell Proportions", fontsize=14.2, fontweight="bold", y=0.955)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig8B_Thal400_GSEA_and_Deconvolution.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def plot_fig8c(tf_idx: pd.DataFrame, cls_df: pd.DataFrame, prog_epi_df: pd.DataFrame) -> None:
    # Select informative TFs: focus TFs present + top shared/divergent TFs
    cls_tf = cls_df[cls_df["kind"] == "TF_Activity"].set_index("feature")
    chosen_tfs = [t for t in FOCUS_TFS_MM if t in tf_idx.index]
    # Add up to 6 top Tier1 and 4 top Divergent TFs if not already included
    t1_extra = cls_tf[(cls_tf["classification"] == "Tier1_CellAutonomous_Direct_Core") & (~cls_tf.index.isin(chosen_tfs))].copy()
    if len(t1_extra) > 0:
        t1_extra["mag"] = t1_extra["NSC_RNAi"].abs().fillna(0) + t1_extra["EmbryonicBrain"].abs().fillna(0)
        chosen_tfs += t1_extra.sort_values("mag", ascending=False).head(6).index.tolist()
    div_extra = cls_tf[(cls_tf["classification"] == "Divergent_NSC_vs_InVivo") & (~cls_tf.index.isin(chosen_tfs))].copy()
    if len(div_extra) > 0:
        div_extra["mag"] = div_extra["NSC_RNAi"].abs().fillna(0) + div_extra["EmbryonicBrain"].abs().fillna(0)
        chosen_tfs += div_extra.sort_values("mag", ascending=False).head(4).index.tolist()

    # Build z-scaled-by-column matrix for visual comparability while printing raw score + stars
    cols = ["snRNA_Thal_MLM", "snRNA_SCPN_MLM", "EmbryonicBrain_ULM", "NSC_RNAi_ULM"]
    fcols = ["snRNA_Thal_FDR", "snRNA_SCPN_FDR", "EmbryonicBrain_FDR", "NSC_RNAi_FDR"]
    col_labels = ["snRNA\nThal_Relay\n(MLM Δ)", "snRNA\nExN_SCPN\n(MLM Δ)", "Emb. Brain\nBulk\n(ULM t)", "NSC\nRNAi\n(ULM t)"]

    tf_sub = tf_idx.loc[chosen_tfs].copy()
    mat_tf_raw = tf_sub[cols].values.astype(np.float64)
    mat_tf_fdr = tf_sub[fcols].values.astype(np.float64)
    # Normalize each column to [-1, 1] by 95th abs percentile so MLM Δ (~0.3-1.0) and ULM t (~2-6) share clean color scale
    scales_tf = np.nanpercentile(np.abs(mat_tf_raw), 95, axis=0)
    scales_tf = np.where((scales_tf == 0) | (~np.isfinite(scales_tf)), 1.0, scales_tf)
    mat_tf_norm = np.clip(mat_tf_raw / scales_tf, -1.3, 1.3)

    # Bottom panel: PROGENy + 4 Epigenetic + OXPHOS + Splicing
    pe_sub = prog_epi_df.copy().reset_index(drop=True)
    pe_cols = ["snRNA_Thal_score", "snRNA_SCPN_score", "EmbryonicBrain_score", "NSC_RNAi_score"]
    pe_fcols = ["snRNA_Thal_FDR", "snRNA_SCPN_FDR", "EmbryonicBrain_FDR", "NSC_RNAi_FDR"]
    mat_pe_raw = pe_sub[pe_cols].values.astype(np.float64)
    mat_pe_fdr = pe_sub[pe_fcols].values.astype(np.float64)
    scales_pe = np.nanpercentile(np.abs(mat_pe_raw), 95, axis=0)
    scales_pe = np.where((scales_pe == 0) | (~np.isfinite(scales_pe)), 1.0, scales_pe)
    mat_pe_norm = np.clip(mat_pe_raw / scales_pe, -1.3, 1.3)

    tier_colors = {
        "Tier1_CellAutonomous_Direct_Core": "#16a34a",
        "Mixed_Partial_Concordance": "#eab308",
        "Divergent_NSC_vs_InVivo": "#dc2626",
        "Tier2_InVivo_Context_or_Microenvironment": "#2563eb",
        "NSC_Specific_Acute_or_Proliferation": "#ea580c",
        "Not_Sig_Across_Systems": "#94a3b8",
    }

    fig = plt.figure(figsize=(11.8, 16.0), facecolor="white")
    gs = gridspec.GridSpec(2, 2, width_ratios=[0.18, 4.2], height_ratios=[len(chosen_tfs), len(pe_sub)],
                           wspace=0.04, hspace=0.14, left=0.23, right=0.88, top=0.875, bottom=0.07)

    # Upper: TFs
    ax_bar = fig.add_subplot(gs[0, 0])
    t_cols_bar = [tier_colors.get(cls_tf.loc[t, "classification"] if t in cls_tf.index else "Not_Sig_Across_Systems", "#94a3b8") for t in chosen_tfs]
    for i, c in enumerate(t_cols_bar):
        ax_bar.add_patch(plt.Rectangle((0, i - 0.5), 1, 1, color=c, ec="white", lw=0.6))
    ax_bar.set_xlim(0, 1); ax_bar.set_ylim(len(chosen_tfs) - 0.5, -0.5)
    ax_bar.set_xticks([]); ax_bar.set_yticks(np.arange(len(chosen_tfs))); ax_bar.set_yticklabels(chosen_tfs, fontsize=8.4, fontweight="bold")
    for sp_ in ax_bar.spines.values(): sp_.set_visible(False)

    ax_tf = fig.add_subplot(gs[0, 1])
    im1 = ax_tf.imshow(mat_tf_norm, aspect="auto", cmap="RdBu_r", vmin=-1.3, vmax=1.3)
    for i in range(mat_tf_raw.shape[0]):
        for j in range(mat_tf_raw.shape[1]):
            v = mat_tf_raw[i, j]
            f = mat_tf_fdr[i, j]
            if np.isfinite(v):
                st = "**" if (np.isfinite(f) and f < 0.01) else ("*" if (np.isfinite(f) and f < 0.05) else "")
                tc = "white" if abs(mat_tf_norm[i, j]) > 0.78 else "#111827"
                ax_tf.text(j, i, f"{v:+.2f}{st}", ha="center", va="center", fontsize=7.0, color=tc, fontweight="bold" if st else "normal")
            else:
                ax_tf.text(j, i, "—", ha="center", va="center", fontsize=7.0, color="#6b7280")
    ax_tf.set_xticks(np.arange(4)); ax_tf.set_xticklabels(col_labels, fontsize=8.6, fontweight="bold")
    ax_tf.xaxis.tick_top()
    ax_tf.set_yticks([])
    ax_tf.set_title("A. Key & Shared/Divergent CollecTRI TF Activities (col-normalized color, raw value shown)", pad=28, fontsize=10.2)

    # Lower: PROGENy + Epigenetic + OXPHOS + Splicing
    ax_bar2 = fig.add_subplot(gs[1, 0])
    ftype_col = {"PROGENy": "#64748b", "Epigenetic_Module": "#7c3aed", "Metabolism_Benchmark": "#d97706", "Splicing_Module": "#0d9488"}
    for i, r in pe_sub.iterrows():
        ax_bar2.add_patch(plt.Rectangle((0, i - 0.5), 1, 1, color=ftype_col.get(r["feature_type"], "#94a3b8"), ec="white", lw=0.6))
    ax_bar2.set_xlim(0, 1); ax_bar2.set_ylim(len(pe_sub) - 0.5, -0.5)
    ax_bar2.set_xticks([]); ax_bar2.set_yticks(np.arange(len(pe_sub))); ax_bar2.set_yticklabels(pe_sub["feature"].tolist(), fontsize=8.2, fontweight="bold")
    for sp_ in ax_bar2.spines.values(): sp_.set_visible(False)

    ax_pe = fig.add_subplot(gs[1, 1])
    ax_pe.imshow(mat_pe_norm, aspect="auto", cmap="RdBu_r", vmin=-1.3, vmax=1.3)
    for i in range(mat_pe_raw.shape[0]):
        for j in range(mat_pe_raw.shape[1]):
            v = mat_pe_raw[i, j]
            f = mat_pe_fdr[i, j]
            if np.isfinite(v):
                st = "**" if (np.isfinite(f) and f < 0.01) else ("*" if (np.isfinite(f) and f < 0.05) else "")
                tc = "white" if abs(mat_pe_norm[i, j]) > 0.78 else "#111827"
                fmt = f"{v:+.3f}{st}" if abs(v) < 0.1 else f"{v:+.2f}{st}"
                ax_pe.text(j, i, fmt, ha="center", va="center", fontsize=6.9, color=tc, fontweight="bold" if st else "normal")
            else:
                ax_pe.text(j, i, "—", ha="center", va="center", fontsize=7.0, color="#6b7280")
    ax_pe.set_xticks(np.arange(4)); ax_pe.set_xticklabels(["snRNA_Thal", "snRNA_SCPN", "Emb. Brain", "NSC RNAi"], fontsize=8.8, fontweight="bold")
    ax_pe.set_yticks([])
    ax_pe.set_title("B. PROGENy Pathways, 4 Epigenetic Modules, OXPHOS & RNA Splicing", pad=8, fontsize=10.5)

    cax = fig.add_axes([0.90, 0.35, 0.018, 0.30])
    cb = fig.colorbar(im1, cax=cax)
    cb.set_label("Col-normalized Activity\n(Red = Up / Act., Blue = Down / Rep.)", fontsize=8.2)

    leg_items = [
        Patch(fc="#16a34a", label="Tier 1: Cell-Autonomous Direct Core"),
        Patch(fc="#eab308", label="Mixed Partial Concordance"),
        Patch(fc="#dc2626", label="Divergent (NSC vs In Vivo)"),
        Patch(fc="#2563eb", label="Tier 2: In Vivo Context / Microenv."),
        Patch(fc="#ea580c", label="NSC-Specific (Acute/Prolif.)"),
    ]
    fig.legend(handles=leg_items, loc="lower center", bbox_to_anchor=(0.55, 0.008), ncol=3, fontsize=8.0, frameon=True, facecolor="#f9fafb")
    fig.suptitle("Fig 8C: Cross-System Triangulation of TF, Pathway & Epigenetic Activities", fontsize=13.8, fontweight="bold", y=0.978)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig8C_Triangulation_TF_Epigenetic_Concordance.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def plot_fig8d(core_axis: pd.DataFrame, tf_idx: pd.DataFrame, prog_epi_df: pd.DataFrame, nmd_df: pd.DataFrame) -> None:
    ca = core_axis.set_index("mouse_gene")
    pe = prog_epi_df.set_index("feature")
    nm = nmd_df.set_index("mouse_gene")

    def dir_score(val: float, fdr: float) -> tuple[float, str]:
        if not np.isfinite(val):
            return 0.0, "N/A"
        sig = np.isfinite(fdr) and fdr < 0.05
        sgn = "↑" if val > 0 else "↓"
        if sig:
            return (1.0 if val > 0 else -1.0), f"{sgn} {val:+.2f}*"
        return (0.35 if val > 0 else -0.35), f"{sgn} {val:+.2f}"

    # Build curated 4-dimension evidence matrix rows
    rows = []
    # 1. Zc4h2 (mRNA)
    rows.append(("Zc4h2 (mRNA / NMD)", [
        dir_score(nm.loc["Zc4h2", "sn_thal_b5_lfc"], nm.loc["Zc4h2", "sn_thal_b5_fdr"]),
        dir_score(nm.loc["Zc4h2", "emb_log2FC"], nm.loc["Zc4h2", "emb_padj"]),
        dir_score(nm.loc["Zc4h2", "nsc_log2FC"], nm.loc["Zc4h2", "nsc_padj"]),
        (-1.0, "Q118X ΔZnF\n(CC kept)"),
    ]))
    # 2. Rnf220 (mRNA + AF3)
    rows.append(("Rnf220 (Co-factor)", [
        dir_score(nm.loc["Rnf220", "sn_thal_b5_lfc"], nm.loc["Rnf220", "sn_thal_b5_fdr"]),
        dir_score(nm.loc["Rnf220", "emb_log2FC"], nm.loc["Rnf220", "emb_padj"]),
        dir_score(nm.loc["Rnf220", "nsc_log2FC"], nm.loc["Rnf220", "nsc_padj"]),
        (1.0, "Bound\n(ipTM 0.55)"),
    ]))
    # 3. TF activity candidates
    for tf, lbl, af3_note in [
        ("Hdac5", "HDAC5 (TF act.)", (0.0, "No static\n(Cat 0.27)")),
        ("Sp4", "SP4 (TF act.)", (0.0, "No static\n(S6 0.22)")),
        ("Myc", "Myc (TF act.)", (0.0, "Not modeled")),
        ("Trp53", "Trp53 (TF act.)", (0.0, "Not modeled")),
        ("Srsf2", "Srsf2 (TF act.)", (0.0, "Not modeled")),
        ("Sin3b", "Sin3b (TF act.)", (0.0, "No static\n(0.21; 1Zn)")),
    ]:
        if tf in tf_idx.index:
            r = tf_idx.loc[tf]
            rows.append((lbl, [
                dir_score(r["snRNA_Thal_MLM"], r["snRNA_Thal_FDR"]),
                dir_score(r["EmbryonicBrain_ULM"], r["EmbryonicBrain_FDR"]),
                dir_score(r["NSC_RNAi_ULM"], r["NSC_RNAi_FDR"]),
                af3_note,
            ]))
    # 4. Core driver mRNAs
    for g, lbl in [
        ("Camk2a", "Camk2a (mRNA)"),
        ("Slit2", "Slit2 (mRNA)"),
        ("Sox5", "Sox5 (mRNA)"),
        ("Gria1", "Gria1 (mRNA)"),
    ]:
        if g in ca.index:
            r = ca.loc[g]
            af3_t = (0.0, "No static\n(0.13)") if g == "Sox5" else (0.0, "Not modeled")
            rows.append((lbl, [
                dir_score(r["snRNA_Thal_b5_logFC"], r["snRNA_Thal_b5_FDR"]),
                dir_score(r["emb_log2FC"], r["emb_padj"]),
                dir_score(r["nsc_log2FC"], r["nsc_padj"]),
                af3_t,
            ]))
    # 5. Epigenetic & OXPHOS modules
    for feat, lbl in [
        ("Epi_Histone_Deacetylation", "Sin3/Hdac (Module)"),
        ("OXPHOS_Complex_I_IV", "OXPHOS (Cpx I–IV)"),
        ("RNA_Splicing_Core", "RNA Splicing (Core)"),
    ]:
        if feat in pe.index:
            r = pe.loc[feat]
            rows.append((lbl, [
                dir_score(r["snRNA_Thal_score"], r["snRNA_Thal_FDR"]),
                dir_score(r["EmbryonicBrain_score"], r["EmbryonicBrain_FDR"]),
                dir_score(r["NSC_RNAi_score"], r["NSC_RNAi_FDR"]),
                (0.0, "N/A"),
            ]))

    ylabels = [r[0] for r in rows]
    mat = np.array([[c[0] for c in r[1]] for r in rows], dtype=np.float64)
    texts = [[c[1] for c in r[1]] for r in rows]

    fig, ax = plt.subplots(figsize=(10.2, 9.8), facecolor="white")
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-1.2, vmax=1.2)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            tc = "white" if abs(v) > 0.75 else "#111827"
            ax.text(j, i, texts[i][j], ha="center", va="center", fontsize=8.0, color=tc, fontweight="bold" if abs(v) >= 0.9 else "normal")
    for xline in np.arange(0.5, 4.0, 1.0):
        ax.axvline(xline, color="white", lw=2.0)
    for yline in np.arange(0.5, len(rows), 1.0):
        ax.axhline(yline, color="white", lw=1.6)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(["snRNA-seq\n(Thal_Relay_Rnf220)", "Embryonic Brain\nBulk (Mut vs Ctrl)", "Human iPSC-NSC\nRNAi (Pure LoF)", "AlphaFold 3\n(Structural Binding)"],
                       fontsize=9.4, fontweight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels(ylabels, fontsize=9.2, fontweight="bold")
    ax.set_title("Fig 8D: Four-Dimensional Evidence Summary Matrix (snRNA + Bulk + NSC + AF3)", fontsize=11.8, fontweight="bold", pad=38)
    fig.text(0.54, 0.025, "Strong Red/Blue (±1.0, *): FDR < 0.05  |  Pale Red/Blue (±0.35): nominal / trend direction  |  White (0.0): no static AF3 binding or N/A",
             ha="center", fontsize=8.0, color="#374151")
    plt.subplots_adjust(left=0.23, right=0.96, top=0.85, bottom=0.07)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig8D_Evidence_Summary_Matrix.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
