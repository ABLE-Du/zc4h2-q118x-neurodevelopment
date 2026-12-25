"""Stage 11 Step 1: Four-Model Harmonization, Extended 1:1 Ortholog Mapping & Tiered Replication.

Models (all read-only):
  - M1 (Primary Discovery): Mouse E18.5 snRNA-seq
      * M1_Thal: Thal_Relay_Rnf220 (lane-batch adjusted Pseudobulk)
      * M1_WB:   Whole-brain edgeR Pseudobulk (pan-brain complement)
  - M2 (Replication 1): Mouse E18.5 Brain Bulk RNA-seq (F0 CRISPR p.Q118X)
      * Primary: Q118X vs WT4 (conservative, retains N4*)
      * Sensitivity: Q118X vs N1-N3 (excludes hindbrain-contaminated N4*)
  - M3 (Replication 2): Human iPSC-NSC RNAi (shRNA pure LoF)
  - M4 (Replication 3): Human SH-SY5Y Isogenic Same-Batch Rescue (KO_Mut_All [352+362] vs KO_WT)

Output: F:\\ZC4H2项目\\analysis\\results_zc4h2_deep\\stage11_four_model_reproducibility\\
"""

from __future__ import annotations

import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, hypergeom, norm, spearmanr

warnings.filterwarnings("ignore")

ROOT = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep")
S5 = Path(r"F:\ZC4H2项目\analysis\results\stage5_de_enrichment")
OUT = ROOT / "stage11_four_model_reproducibility"
OUT.mkdir(parents=True, exist_ok=True)


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    fdr = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return fdr
    pv = p[ok]
    order = np.argsort(pv)
    m = len(pv)
    res = np.empty(m, dtype=float)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, pv[order[i]] * m / (i + 1))
        res[order[i]] = val
        prev = val
    fdr[ok] = res
    return fdr


def signed_z(lfc: np.ndarray, pval: np.ndarray, clip: float = 12.0) -> np.ndarray:
    lfc = np.asarray(lfc, dtype=float)
    pv = np.asarray(pval, dtype=float)
    z = np.full_like(lfc, np.nan)
    ok = np.isfinite(lfc) & np.isfinite(pv) & (pv >= 0) & (pv <= 1)
    if ok.sum() == 0:
        return z
    pp = np.clip(pv[ok], 1e-300, 1.0)
    mag = norm.isf(pp / 2.0)
    sgn = np.where(lfc[ok] >= 0, 1.0, -1.0)
    z[ok] = np.clip(sgn * mag, -clip, clip)
    return z


def is_sex_or_mt(chrom: str, gene: str) -> bool:
    c = str(chrom).strip().lower().replace("chr", "")
    g = str(gene).strip().upper()
    if c in {"x", "y", "m", "mt", "icre"}:
        return True
    if g.startswith("MT-") or g in {"ICRE", "XIST", "TSIX", "ZC4H2"}:
        return True
    return False


def main() -> None:
    t0 = time.time()
    print("=== Stage 11 Step 1: Four-Model Harmonization & Replication ===", flush=True)

    # 1. Load all 4 models + sensitivity tables
    ortho_base = pd.read_csv(ROOT / "stage8_bulk_triangulation/01g_Human_Mouse_1to1_Orthologs.csv")
    sn_l2 = pd.read_csv(S5 / "05_lane_batch_adjusted_L2_hemi_vs_ctrl.csv")
    sn_wb = pd.read_csv(S5 / "05_pseudobulk_edgeR_wholebrain_hemi_vs_ctrl.csv")
    emb_wt4 = pd.read_csv(ROOT / "stage8_bulk_triangulation/01b_EmbryonicBrain_Bulk_DEGs.csv")
    emb_n3 = pd.read_csv(ROOT / "stage8_bulk_triangulation/01b_EmbryonicBrain_Sensitivity_Q118X_vs_N1toN3.csv")
    nsc = pd.read_csv(ROOT / "stage8_bulk_triangulation/01c_NSC_RNAi_DEGs.csv")
    sy_mut = pd.read_csv(ROOT / "stage10_shsy5y_rescue/02_DEGs_KO_Mut_All_vs_KO_WT.csv")
    sy_352 = pd.read_csv(ROOT / "stage10_shsy5y_rescue/02_DEGs_KO_352_vs_KO_WT.csv")
    sy_362 = pd.read_csv(ROOT / "stage10_shsy5y_rescue/02_DEGs_KO_362_vs_KO_WT.csv")

    # 2. Build extended unambiguous 1:1 mouse -> human ortholog dictionary
    m2h = dict(zip(ortho_base["mouse_symbol"].astype(str), ortho_base["human_symbol"].astype(str)))
    used_h = set(m2h.values())
    h_universe = set(nsc["gene"].dropna().astype(str)) | set(sy_mut["gene"].dropna().astype(str))

    mouse_candidates = sorted(
        set(sn_l2["gene"].dropna().astype(str))
        | set(sn_wb["gene"].dropna().astype(str))
        | set(emb_wt4["gene"].dropna().astype(str))
    )
    added = []
    # Check uniqueness: ensure two distinct mouse genes don't map to the same human symbol
    upper_to_m = {}
    for mg in mouse_candidates:
        if mg in m2h:
            continue
        ug = mg.upper()
        if ug in h_universe and ug not in used_h:
            upper_to_m.setdefault(ug, []).append(mg)
    for ug, mlist in sorted(upper_to_m.items()):
        if len(mlist) == 1:
            mg = mlist[0]
            m2h[mg] = ug
            used_h.add(ug)
            added.append((mg, ug, "strict_exact_upper_1to1"))

    ortho_ext = pd.concat([
        ortho_base[["human_symbol", "mouse_symbol", "source"]],
        pd.DataFrame(added, columns=["mouse_symbol", "human_symbol", "source"])[["human_symbol", "mouse_symbol", "source"]],
    ], ignore_index=True)
    ortho_ext.to_csv(OUT / "00_Extended_Human_Mouse_1to1_Orthologs.csv", index=False)
    print(f"  Orthologs: base={len(ortho_base)} + strict_upper={len(added)} -> total={len(ortho_ext)}", flush=True)

    # 3. Map each dataset onto unique human symbol index
    thal = sn_l2[sn_l2["celltype"] == "Thal_Relay_Rnf220"].copy()
    thal["hgene"] = thal["gene"].astype(str).map(m2h)
    thal = thal.dropna(subset=["hgene"]).sort_values("PValue").drop_duplicates("hgene").set_index("hgene")

    wb = sn_wb.copy()
    wb["hgene"] = wb["gene"].astype(str).map(m2h)
    wb = wb.dropna(subset=["hgene"]).sort_values("PValue").drop_duplicates("hgene").set_index("hgene")

    e_wt4 = emb_wt4.copy()
    e_wt4["hgene"] = e_wt4["gene"].astype(str).map(m2h)
    e_wt4 = e_wt4.dropna(subset=["hgene"]).sort_values("pvalue").drop_duplicates("hgene").set_index("hgene")

    e_n3 = emb_n3.copy()
    e_n3["hgene"] = e_n3["gene"].astype(str).map(m2h)
    e_n3 = e_n3.dropna(subset=["hgene"]).sort_values("pvalue").drop_duplicates("hgene").set_index("hgene")

    m3 = nsc.dropna(subset=["gene"]).copy()
    m3["gene"] = m3["gene"].astype(str)
    m3 = m3.sort_values("pvalue").drop_duplicates("gene").set_index("gene")

    m4 = sy_mut.dropna(subset=["gene"]).copy(); m4["gene"] = m4["gene"].astype(str)
    m4 = m4.sort_values("pvalue").drop_duplicates("gene").set_index("gene")

    m4_352 = sy_352.dropna(subset=["gene"]).copy(); m4_352["gene"] = m4_352["gene"].astype(str)
    m4_352 = m4_352.sort_values("pvalue").drop_duplicates("gene").set_index("gene")

    m4_362 = sy_362.dropna(subset=["gene"]).copy(); m4_362["gene"] = m4_362["gene"].astype(str)
    m4_362 = m4_362.sort_values("pvalue").drop_duplicates("gene").set_index("gene")

    # Separate ZC4H2 QC check row
    qc_row = {
        "human_gene": "ZC4H2",
        "m1_thal_lfc": float(thal.loc["ZC4H2", "logFC"]) if "ZC4H2" in thal.index else np.nan,
        "m1_thal_fdr": float(thal.loc["ZC4H2", "FDR"]) if "ZC4H2" in thal.index else np.nan,
        "m1_wb_lfc": float(wb.loc["ZC4H2", "logFC"]) if "ZC4H2" in wb.index else np.nan,
        "m2_wt4_lfc": float(e_wt4.loc["ZC4H2", "log2FoldChange"]) if "ZC4H2" in e_wt4.index else np.nan,
        "m2_wt4_padj": float(e_wt4.loc["ZC4H2", "padj"]) if "ZC4H2" in e_wt4.index else np.nan,
        "m3_nsc_lfc": float(m3.loc["ZC4H2", "log2FoldChange"]) if "ZC4H2" in m3.index else np.nan,
        "m3_nsc_padj": float(m3.loc["ZC4H2", "padj"]) if "ZC4H2" in m3.index else np.nan,
        "m4_mut_lfc": float(m4.loc["ZC4H2", "log2FoldChange"]) if "ZC4H2" in m4.index else np.nan,
        "m4_mut_padj": float(m4.loc["ZC4H2", "padj"]) if "ZC4H2" in m4.index else np.nan,
    }
    pd.DataFrame([qc_row]).to_csv(OUT / "00b_ZC4H2_PositiveControl_QC.csv", index=False)

    # 4. Build unified autosomal master gene matrix across 1:1 ortholog universe
    h2m = dict(zip(ortho_ext["human_symbol"], ortho_ext["mouse_symbol"]))
    all_h = sorted(set(ortho_ext["human_symbol"].astype(str)))
    master = pd.DataFrame(index=all_h)
    master.index.name = "human_gene"
    master["mouse_gene"] = [h2m[h] for h in all_h]

    # Attach chromosome info from mouse snRNA / EmbBrain / human NSC
    chr_m = {}
    for df, col in [(wb, "chrom"), (thal, "chrom"), (e_wt4, "chrom"), (m3, "chrom")]:
        for idx, c in df[col].items():
            if idx not in chr_m and pd.notna(c):
                chr_m[idx] = str(c)
    master["chrom_ref"] = [chr_m.get(h, "") for h in all_h]
    master["is_excluded_sex_mt"] = [is_sex_or_mt(chr_m.get(h, ""), h) for h in all_h]

    def attach(src, prefix, c_lfc, c_p, c_fdr, c_stat=None):
        master[f"{prefix}_lfc"] = src[c_lfc].reindex(master.index)
        master[f"{prefix}_p"] = src[c_p].reindex(master.index)
        master[f"{prefix}_fdr"] = src[c_fdr].reindex(master.index)
        if c_stat and c_stat in src.columns:
            master[f"{prefix}_stat"] = src[c_stat].reindex(master.index)

    attach(thal, "m1_thal", "logFC", "PValue", "FDR")
    attach(wb, "m1_wb", "logFC", "PValue", "FDR", "signed_stat")
    attach(e_wt4, "m2_wt4", "log2FoldChange", "pvalue", "padj", "stat")
    attach(e_n3, "m2_n3", "log2FoldChange", "pvalue", "padj", "stat")
    attach(m3, "m3_nsc", "log2FoldChange", "pvalue", "padj", "stat")
    attach(m4, "m4_mut", "log2FoldChange", "pvalue", "padj", "stat")
    attach(m4_352, "m4_352", "log2FoldChange", "pvalue", "padj", "stat")
    attach(m4_362, "m4_362", "log2FoldChange", "pvalue", "padj", "stat")

    # Compute signed Z-scores for primary 4 models {M1_Thal, M2_WT4, M3_NSC, M4_Mut}
    for pfx in ["m1_thal", "m1_wb", "m2_wt4", "m2_n3", "m3_nsc", "m4_mut"]:
        master[f"{pfx}_z"] = signed_z(master[f"{pfx}_lfc"].values, master[f"{pfx}_p"].values)

    # Stouffer equal-weight Meta-Z across {M1_Thal, M2_WT4, M3_NSC, M4_Mut}
    z_mat = master[["m1_thal_z", "m2_wt4_z", "m3_nsc_z", "m4_mut_z"]].values
    n_tested = np.sum(np.isfinite(z_mat), axis=1)
    z_sum = np.nansum(z_mat, axis=1)
    meta_z = np.where(n_tested >= 2, z_sum / np.sqrt(np.maximum(n_tested, 1)), np.nan)
    meta_p = np.where(np.isfinite(meta_z), 2.0 * norm.sf(np.abs(meta_z)), np.nan)
    master["n_models_tested"] = n_tested
    master["Meta_Z_4model"] = meta_z
    master["Meta_P_4model"] = meta_p
    master["Meta_FDR_4model"] = bh_fdr(meta_p)

    # Also compute directional agreement relative to M1_Thal (and relative to M1_WB)
    for label, m2p in [("wt4", "m2_wt4"), ("n3", "m2_n3")]:
        s1 = np.sign(master["m1_thal_lfc"])
        for k, mp in [("m2", m2p), ("m3", "m3_nsc"), ("m4", "m4_mut")]:
            master[f"{k}_samedir_fdr05_{label}"] = (master[f"{mp}_fdr"] < 0.05) & (np.sign(master[f"{mp}_lfc"]) == s1)
            master[f"{k}_samedir_p05_{label}"] = (master[f"{mp}_p"] < 0.05) & (np.sign(master[f"{mp}_lfc"]) == s1)
        master[f"n_rep_fdr05_{label}"] = (
            master[f"m2_samedir_fdr05_{label}"].astype(int)
            + master[f"m3_samedir_fdr05_{label}"].astype(int)
            + master[f"m4_samedir_fdr05_{label}"].astype(int)
        )
        master[f"n_rep_p05_{label}"] = (
            master[f"m2_samedir_p05_{label}"].astype(int)
            + master[f"m3_samedir_p05_{label}"].astype(int)
            + master[f"m4_samedir_p05_{label}"].astype(int)
        )
        master[f"cross_species_fdr05_{label}"] = master[f"m3_samedir_fdr05_{label}"] | master[f"m4_samedir_fdr05_{label}"]
        master[f"cross_species_p05_{label}"] = master[f"m3_samedir_p05_{label}"] | master[f"m4_samedir_p05_{label}"]

    # Same-dir consistency across all 4 models relative to M1_WB (for Tier C Pan-Brain)
    s_wb = np.sign(master["m1_wb_lfc"])
    master["wb_m2_sf"] = (master["m2_wt4_fdr"] < 0.05) & (np.sign(master["m2_wt4_lfc"]) == s_wb)
    master["wb_m3_sf"] = (master["m3_nsc_fdr"] < 0.05) & (np.sign(master["m3_nsc_lfc"]) == s_wb)
    master["wb_m4_sf"] = (master["m4_mut_fdr"] < 0.05) & (np.sign(master["m4_mut_lfc"]) == s_wb)
    master["wb_m2_sp"] = (master["m2_wt4_p"] < 0.05) & (np.sign(master["m2_wt4_lfc"]) == s_wb)
    master["wb_m3_sp"] = (master["m3_nsc_p"] < 0.05) & (np.sign(master["m3_nsc_lfc"]) == s_wb)
    master["wb_m4_sp"] = (master["m4_mut_p"] < 0.05) & (np.sign(master["m4_mut_lfc"]) == s_wb)
    master["wb_n_rep_fdr05"] = master[["wb_m2_sf", "wb_m3_sf", "wb_m4_sf"]].sum(axis=1)
    master["wb_n_rep_p05"] = master[["wb_m2_sp", "wb_m3_sp", "wb_m4_sp"]].sum(axis=1)
    master["wb_cross_species_p05"] = master["wb_m3_sp"] | master["wb_m4_sp"]

    # Attach autosomal flag & filter for replication sets
    auto = master[~master["is_excluded_sex_mt"]].copy()
    master.reset_index().to_csv(OUT / "01_FourModel_Master_Gene_Matrix.csv", index=False)

    # 5. Extract Tier A, Tier B, Tier C (STRICTLY AUTOSOMAL!)
    m1_fdr = auto[auto["m1_thal_fdr"] < 0.05].copy()
    tierA = m1_fdr[m1_fdr["n_rep_fdr05_wt4"] >= 1].copy()
    tierA["TierA_Subgroup"] = np.where(
        tierA["n_rep_fdr05_wt4"] >= 2, "MultiModel_ge2_FDR05",
        np.where(tierA["cross_species_fdr05_wt4"], "CrossSpecies_M1_plus_Human", "Mouse_M1_plus_M2_Only")
    )
    tierA = tierA.sort_values(["n_rep_fdr05_wt4", "cross_species_fdr05_wt4", "Meta_FDR_4model"], ascending=[False, False, True])
    tierA.reset_index().to_csv(OUT / "02a_TierA_Strict_Replicated_Genes.csv", index=False)

    m1_p05 = auto[auto["m1_thal_p"] < 0.05].copy()
    tierB = m1_p05[(m1_p05["n_rep_p05_wt4"] >= 2) | (m1_p05["n_rep_fdr05_wt4"] >= 1)].copy()
    tierB["is_TierB_Core_ge2_P05"] = tierB["n_rep_p05_wt4"] >= 2
    tierB["is_TierA_Overlap"] = tierB["m1_thal_fdr"] < 0.05
    tierB = tierB.sort_values(["is_TierA_Overlap", "n_rep_p05_wt4", "n_rep_fdr05_wt4", "Meta_FDR_4model"], ascending=[False, False, False, True])
    tierB.reset_index().to_csv(OUT / "02b_TierB_Expanded_Conserved_Genes.csv", index=False)

    wb_p05 = auto[auto["m1_wb_p"] < 0.05].copy()
    tierC = wb_p05[(wb_p05["wb_n_rep_fdr05"] >= 2) | (wb_p05["wb_m2_sp"] & wb_p05["wb_cross_species_p05"])].copy()
    tierC = tierC.sort_values(["wb_n_rep_fdr05", "wb_n_rep_p05", "Meta_FDR_4model"], ascending=[False, False, True])
    tierC.reset_index().to_csv(OUT / "02c_TierC_PanBrain_Conserved_Genes.csv", index=False)

    # Also save strict autosomal background lists for Step 2 ORA
    bg_thal = sorted(auto[auto["m1_thal_p"].notna()].index.tolist())
    bg_wb = sorted(auto[auto["m1_wb_p"].notna()].index.tolist())
    bg_all4 = sorted(auto[auto["n_models_tested"] == 4].index.tolist())
    pd.DataFrame({"gene": bg_thal}).to_csv(OUT / "00c_BG_Autosomal_M1_Thal.csv", index=False)
    pd.DataFrame({"gene": bg_wb}).to_csv(OUT / "00c_BG_Autosomal_M1_WB.csv", index=False)
    pd.DataFrame({"gene": bg_all4}).to_csv(OUT / "00c_BG_Autosomal_All4.csv", index=False)

    # 6. Replication Statistics Summary (hypergeometric enrichment + directional concordance %)
    stat_rows = []
    for m1_lbl, m1_sub in [("M1_Thal_FDR05", m1_fdr), ("M1_Thal_P05", m1_p05)]:
        for m_lbl, mp_lfc, mp_p, mp_fdr in [
            ("M2_EmbBrain_WT4", "m2_wt4_lfc", "m2_wt4_p", "m2_wt4_fdr"),
            ("M2_EmbBrain_N1toN3", "m2_n3_lfc", "m2_n3_p", "m2_n3_fdr"),
            ("M3_NSC_RNAi", "m3_nsc_lfc", "m3_nsc_p", "m3_nsc_fdr"),
            ("M4_SY5Y_MutAll", "m4_mut_lfc", "m4_mut_p", "m4_mut_fdr"),
        ]:
            univ = auto[auto["m1_thal_p"].notna() & auto[mp_p].notna()]
            N = len(univ)
            K_fdr = int((univ[mp_fdr] < 0.05).sum())
            sub = m1_sub[m1_sub[mp_p].notna()]
            n = len(sub)
            hits_any_fdr = sub[sub[mp_fdr] < 0.05]
            hits_same_fdr = hits_any_fdr[np.sign(hits_any_fdr[mp_lfc]) == np.sign(hits_any_fdr["m1_thal_lfc"])]
            hits_same_p05 = sub[(sub[mp_p] < 0.05) & (np.sign(sub[mp_lfc]) == np.sign(sub["m1_thal_lfc"]))]
            dir_pct = (len(hits_same_fdr) / len(hits_any_fdr) * 100.0) if len(hits_any_fdr) > 0 else np.nan
            p_hyper_any = float(hypergeom.sf(len(hits_any_fdr) - 1, N, K_fdr, n)) if len(hits_any_fdr) > 0 else 1.0
            # Expected same-dir under random sign = 0.5 * K_fdr * (n / N)
            exp_same_fdr = 0.5 * K_fdr * n / max(N, 1)
            stat_rows.append({
                "discovery_set": m1_lbl,
                "replication_model": m_lbl,
                "universe_N": N,
                "discovery_tested_n": n,
                "rep_model_fdr05_K": K_fdr,
                "overlap_any_dir_fdr05": len(hits_any_fdr),
                "overlap_same_dir_fdr05": len(hits_same_fdr),
                "expected_same_dir_fdr05": round(exp_same_fdr, 2),
                "enrichment_fold_same_dir": round(len(hits_same_fdr) / exp_same_fdr, 2) if exp_same_fdr > 0 else np.nan,
                "dir_concordance_fdr05_pct": round(dir_pct, 2) if np.isfinite(dir_pct) else np.nan,
                "hypergeom_p_any_fdr05": p_hyper_any,
                "overlap_same_dir_p05": len(hits_same_p05),
                "rho_within_discovery": round(float(spearmanr(sub["m1_thal_lfc"], sub[mp_lfc]).statistic), 4) if len(sub) >= 10 else np.nan,
            })

    stats_df = pd.DataFrame(stat_rows)
    stats_df.to_csv(OUT / "02d_Replication_Stats_Summary.csv", index=False)

    # Also save exact UpSet combination counts for M1_Thal_FDR05 (WT4) & M1_Thal_P05 (WT4)
    upset_rows = []
    for set_lbl, df_s in [("Thal_FDR05_WT4", m1_fdr), ("Thal_FDR05_N1toN3", m1_fdr), ("Thal_P05_WT4", m1_p05)]:
        suf = "n3" if "N1toN3" in set_lbl else "wt4"
        combos = (
            df_s[f"m2_samedir_fdr05_{suf}"].map({True: "M2", False: ""})
            + "+" + df_s[f"m3_samedir_fdr05_{suf}"].map({True: "M3", False: ""})
            + "+" + df_s[f"m4_samedir_fdr05_{suf}"].map({True: "M4", False: ""})
        ).apply(lambda s: "+".join([x for x in s.split("+") if x]) or "M1_Only")
        vc = combos.value_counts()
        for k, v in vc.items():
            upset_rows.append({"set_label": set_lbl, "combo": k, "count": int(v)})
    pd.DataFrame(upset_rows).to_csv(OUT / "02e_UpSet_Combination_Counts.csv", index=False)

    print(f"\n=== SUMMARY (autosomal-only, excluded chrX/Y/M/iCre/ZC4H2) ===")
    print(f"  BG autosomal M1_Thal: {len(bg_thal)} | M1_WB: {len(bg_wb)} | All 4 tested: {len(bg_all4)}")
    print(f"  M1 Thal FDR<0.05 autosomal mapped: {len(m1_fdr)} | P<0.05: {len(m1_p05)}")
    print(f"  Tier A (Strict M1 FDR<0.05 + >=1 same-dir padj<0.05 WT4): {len(tierA)}")
    print(f"    - MultiModel (>=2 other FDR<0.05): {(tierA['n_rep_fdr05_wt4']>=2).sum()}")
    print(f"    - CrossSpecies (M1 + >=1 Human M3/M4 FDR<0.05): {tierA['cross_species_fdr05_wt4'].sum()}")
    print(f"  Tier B (Expanded M1 P<0.05): {len(tierB)} | Core >=2 P<0.05: {tierB['is_TierB_Core_ge2_P05'].sum()}")
    print(f"  Tier C (Pan-Brain M1 WB P<0.05 conserved): {len(tierC)}")
    print("\n  Pairwise Replication Summary (M1_Thal_FDR05):")
    print(stats_df[stats_df["discovery_set"] == "M1_Thal_FDR05"][
        ["replication_model", "discovery_tested_n", "overlap_same_dir_fdr05", "expected_same_dir_fdr05", "enrichment_fold_same_dir", "dir_concordance_fdr05_pct", "hypergeom_p_any_fdr05"]
    ].to_string(index=False))
    print(f"\n[Step 1 DONE] Elapsed {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
