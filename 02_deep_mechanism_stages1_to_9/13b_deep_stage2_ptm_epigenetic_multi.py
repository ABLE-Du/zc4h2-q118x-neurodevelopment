"""Deep Mechanistic Pipeline — Stage 2:
Post-Translational Direct Target Discovery (decoupleR MLM + AUCell + Replicate-level
batch5 ULM + RF Co-Expression), Sin3B/HDAC & 4 Epigenetic Module Audit, and
Multi-Subtype Shared vs Specific TF Heatmap."""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import scanpy as sc
import decoupler as dc
from scipy import sparse
from scipy.stats import mannwhitneyu
from sklearn.ensemble import ExtraTreesRegressor
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=FutureWarning)

IN_H5AD = Path(r"D:\ZC4H2_Analysis\downstream\04_annotated_all7.h5ad")
GATE1_JSON = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage1_decoupling\Stage1_Gate1_Selected_Targets.json")
COLLECTRI_CSV = Path(r"F:\ZC4H2项目\analysis\results\stage6_advanced\resources\collectri_mouse.csv")
PROGENY_CSV = Path(r"F:\ZC4H2项目\analysis\results\stage6_advanced\resources\progeny_mouse.csv")
S5_B5_L2 = Path(r"F:\ZC4H2项目\analysis\results\stage5_de_enrichment\05_lane_batch_adjusted_L2_hemi_vs_ctrl.csv")
OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage2_ptm_epigenetic")

CLASSICAL_TFS = ["Smad1", "Smad5", "Smad3", "Gli1", "Gli2", "Gli3", "Ctnnb1", "Tcf7l2", "Lef1", "Stat1", "Stat3"]
SIN3B_AXIS = ["Sin3b", "Sin3a", "Hdac1", "Hdac2", "Hdac3", "E2f1", "E2f4", "Myc", "Trp53", "Sp1", "Rest"]

EPI_MODULES = {
    "DNA Methylation\n(Dnmt/Tet)": ["Dnmt1", "Dnmt3a", "Dnmt3b", "Tet1", "Tet2", "Tet3"],
    "Histone Deacetylation\n(Sin3/Hdac)": ["Sin3b", "Sin3a", "Hdac1", "Hdac2", "Hdac3", "Hdac4", "Hdac5", "Hdac6"],
    "PRC2 Complex\n(Ezh/Suz12/Eed)": ["Ezh2", "Ezh1", "Suz12", "Eed", "Rbbp4", "Rbbp7", "Jarid2"],
    "SWI/SNF Remodeling\n(Smarca/Arid)": ["Smarca4", "Smarca2", "Arid1a", "Arid1b", "Smarcb1", "Smarcc1", "Smarcc2", "Smarcd1"],
}


def run_mlm_on_subset(ad_sub: sc.AnnData, net: pd.DataFrame, tmin: int = 5) -> pd.DataFrame:
    """Run dc.mt.mlm on a sparse AnnData subset; fallback cleanly to tmin=10 or dc.mt.ulm if rank-deficient."""
    ad_tmp = ad_sub.copy()
    n_det = np.asarray((ad_tmp.X > 0).sum(axis=0)).ravel()
    ad_tmp = ad_tmp[:, n_det >= 3].copy()
    try:
        dc.mt.mlm(data=ad_tmp, net=net[["source", "target", "weight"]], tmin=tmin, raw=False, bsize=2000, verbose=False)
        res = ad_tmp.obsm["score_mlm"]
    except AssertionError:
        try:
            dc.mt.mlm(data=ad_tmp, net=net[["source", "target", "weight"]], tmin=max(tmin, 10), raw=False, bsize=2000, verbose=False)
            res = ad_tmp.obsm["score_mlm"]
        except AssertionError:
            print("    [warn] MLM rank-deficient on small subtype; falling back to dc.mt.ulm.", flush=True)
            dc.mt.ulm(data=ad_tmp, net=net[["source", "target", "weight"]], tmin=tmin, raw=False, bsize=2000, verbose=False)
            res = ad_tmp.obsm["score_ulm"]
    return res if isinstance(res, pd.DataFrame) else pd.DataFrame(res, index=ad_tmp.obs_names)


def run_aucell_on_subset(ad_sub: sc.AnnData, net_pos: pd.DataFrame, tmin: int = 5) -> pd.DataFrame:
    """Run dc.mt.aucell on a sparse AnnData subset (matching pySCENIC AUCell engine)."""
    ad_tmp = ad_sub.copy()
    n_det = np.asarray((ad_tmp.X > 0).sum(axis=0)).ravel()
    ad_tmp = ad_tmp[:, n_det >= 3].copy()
    dc.mt.aucell(data=ad_tmp, net=net_pos[["source", "target", "weight"]], tmin=tmin, raw=False, bsize=2000, verbose=False)
    res = ad_tmp.obsm["score_aucell"]
    return res if isinstance(res, pd.DataFrame) else pd.DataFrame(res, index=ad_tmp.obs_names)


def compute_tf_diff_table(
    ad_sub: sc.AnnData,
    mlm_df: pd.DataFrame,
    aucell_df: pd.DataFrame | None,
    b5_ct: pd.DataFrame,
    collectri: pd.DataFrame,
    subtype: str,
    run_rf_check: bool = True,
) -> pd.DataFrame:
    grp = ad_sub.obs["group_clean"].astype(str).to_numpy()
    mc = grp == "Control_M"
    mh = grp == "Hemi_M"

    # Replicate-level batch5 pseudobulk ULM (eliminates pseudoreplication & lane_batch bias)
    ulm_map = {}
    if len(b5_ct) >= 200:
        signed_stat = np.sign(b5_ct["logFC"].to_numpy(dtype=np.float64)) * (-np.log10(np.maximum(b5_ct["PValue"].to_numpy(dtype=np.float64), 1e-300)))
        smat = pd.DataFrame([signed_stat], index=[subtype], columns=b5_ct["gene"].astype(str).tolist())
        smat = smat.loc[:, ~smat.columns.duplicated()]
        u_est, u_pval = dc.mt.ulm(data=smat, net=collectri[["source", "target", "weight"]], tmin=5)
        u_fdr = multipletests(np.nan_to_num(u_pval.loc[subtype].to_numpy(dtype=np.float64), nan=1.0), method="fdr_bh")[1]
        for tf_n, es, pv, fd in zip(u_est.columns, u_est.loc[subtype], u_pval.loc[subtype], u_fdr):
            ulm_map[tf_n] = (float(es), float(pv), float(fd))

    b5_idx = b5_ct.drop_duplicates("gene").set_index("gene")
    vnames = {g: i for i, g in enumerate(ad_sub.var_names)}

    rows = []
    for tf in mlm_df.columns:
        v_c = mlm_df.loc[mc, tf].to_numpy(dtype=np.float64)
        v_h = mlm_df.loc[mh, tf].to_numpy(dtype=np.float64)
        diff = float(np.mean(v_h) - np.mean(v_c))
        p_mw = float(mannwhitneyu(v_h, v_c, alternative="two-sided").pvalue)

        # Own mRNA log2FC (sparse column slice)
        if tf in vnames:
            col = ad_sub.X[:, vnames[tf]]
            arr = np.asarray(col.todense()).ravel().astype(np.float64) if sparse.issparse(col) else np.asarray(col).ravel().astype(np.float64)
            expm1_c = float(np.expm1(arr[mc]).mean())
            expm1_h = float(np.expm1(arr[mh]).mean())
            mrna_lfc = float(np.log2((expm1_h + 1e-4) / (expm1_c + 1e-4)))
            mrna_pct_c = float((arr[mc] > 0).mean() * 100.0)
            mrna_pct_h = float((arr[mh] > 0).mean() * 100.0)
            mrna_p = float(mannwhitneyu(arr[mh], arr[mc], alternative="two-sided").pvalue)
        else:
            mrna_lfc, mrna_pct_c, mrna_pct_h, mrna_p = 0.0, 0.0, 0.0, 1.0

        b5_lfc = float(b5_idx.loc[tf, "logFC"]) if tf in b5_idx.index else np.nan
        b5_p = float(b5_idx.loc[tf, "PValue"]) if tf in b5_idx.index else np.nan
        b5_f = float(b5_idx.loc[tf, "FDR"]) if tf in b5_idx.index else np.nan

        au_diff, au_p = np.nan, np.nan
        if aucell_df is not None and tf in aucell_df.columns:
            ac = aucell_df.loc[mc, tf].to_numpy(dtype=np.float64)
            ah = aucell_df.loc[mh, tf].to_numpy(dtype=np.float64)
            au_diff = float(np.mean(ah) - np.mean(ac))
            au_p = float(mannwhitneyu(ah, ac, alternative="two-sided").pvalue)

        u_sc, u_p, u_f = ulm_map.get(tf, (np.nan, np.nan, np.nan))
        rows.append({
            "cell_type": subtype,
            "TF": tf,
            "mlm_mean_Ctrl": round(float(np.mean(v_c)), 4),
            "mlm_mean_Hemi": round(float(np.mean(v_h)), 4),
            "mlm_activity_diff": round(diff, 4),
            "mlm_MWU_p": p_mw,
            "mrna_sc_log2FC": round(mrna_lfc, 4),
            "mrna_Ctrl_pct": round(mrna_pct_c, 2),
            "mrna_Hemi_pct": round(mrna_pct_h, 2),
            "mrna_MWU_p": mrna_p,
            "batch5_logFC": round(b5_lfc, 4) if not np.isnan(b5_lfc) else np.nan,
            "batch5_PValue": b5_p,
            "batch5_FDR": b5_f,
            "aucell_diff": round(au_diff, 5) if not np.isnan(au_diff) else np.nan,
            "aucell_MWU_p": au_p,
            "batch5_ulm_score": round(u_sc, 4) if not np.isnan(u_sc) else np.nan,
            "batch5_ulm_p": u_p,
            "batch5_ulm_FDR": u_f,
            "is_classical_prior": tf in CLASSICAL_TFS,
            "is_sin3b_axis": tf in SIN3B_AXIS,
        })
    df = pd.DataFrame(rows)
    df["mlm_FDR"] = multipletests(df["mlm_MWU_p"].fillna(1.0), method="fdr_bh")[1]
    am = df["aucell_MWU_p"].notna()
    df["aucell_FDR"] = np.nan
    if am.any():
        df.loc[am, "aucell_FDR"] = multipletests(df.loc[am, "aucell_MWU_p"], method="fdr_bh")[1]

    # Flag exact CollecTRI twin-target OLS multicollinearity explosions (e.g. Mycn/Mycs, Kdm5c/Kdm5d, Zkscan3/Zkscan4, Hmga1/Hmga1b)
    df["is_collinear_artifact"] = df["mlm_activity_diff"].abs() > 5.0
    # Define PTM candidate: |mRNA log2FC| < 0.25 & MLM FDR < 0.05 & NOT a collinear OLS artifact
    df["aucell_same_dir"] = np.where(df["aucell_diff"].notna(), np.sign(df["aucell_diff"]) == np.sign(df["mlm_activity_diff"]), True)
    df["ulm_same_dir"] = np.where(df["batch5_ulm_score"].notna(), np.sign(df["batch5_ulm_score"]) == np.sign(df["mlm_activity_diff"]), True)
    df["is_PTM_candidate"] = (df["mrna_sc_log2FC"].abs() < 0.25) & (df["mlm_FDR"] < 0.05) & (~df["is_collinear_artifact"])
    df["is_PTM_cross_validated"] = df["is_PTM_candidate"] & df["aucell_same_dir"] & df["ulm_same_dir"]

    # Empirical GRNBoost2-style RF co-expression validation on Top 20 PTM candidates (subset-only!)
    df["rf_target_mean_importance"] = np.nan
    if run_rf_check:
        cand_tfs = df[df["is_PTM_candidate"]].reindex(df[df["is_PTM_candidate"]]["mlm_activity_diff"].abs().sort_values(ascending=False).index)["TF"].head(20).tolist()
        expressed_tfs = [t for t in cand_tfs if t in vnames and (df.loc[df["TF"] == t, "mrna_Ctrl_pct"].iloc[0] + df.loc[df["TF"] == t, "mrna_Hemi_pct"].iloc[0]) >= 5.0]
        if len(expressed_tfs) >= 3:
            # Slice top 300 variable genes + candidate TFs inside this small subtype only
            tf_cols = [vnames[t] for t in expressed_tfs]
            X_tf = ad_sub.X[:, tf_cols].toarray().astype(np.float32) if sparse.issparse(ad_sub.X) else np.asarray(ad_sub.X[:, tf_cols], dtype=np.float32)
            imp_map = {t: [] for t in expressed_tfs}
            # Test up to 60 CollecTRI targets of these TFs that are expressed in >= 10% nuclei
            cand_tgts = collectri[collectri["source"].isin(expressed_tfs) & collectri["target"].isin(vnames.keys())]["target"].unique().tolist()
            n_det_sub = np.asarray((ad_sub.X > 0).mean(axis=0)).ravel()
            cand_tgts = [g for g in cand_tgts if n_det_sub[vnames[g]] >= 0.15 and g not in expressed_tfs][:60]
            for tg in cand_tgts:
                y_col = ad_sub.X[:, vnames[tg]]
                y = np.asarray(y_col.todense()).ravel().astype(np.float32) if sparse.issparse(y_col) else np.asarray(y_col, dtype=np.float32)
                reg = ExtraTreesRegressor(n_estimators=80, max_depth=8, n_jobs=6, random_state=42)
                reg.fit(X_tf, y)
                tg_srcs = set(collectri.loc[collectri["target"] == tg, "source"].astype(str).tolist())
                for ti, t in enumerate(expressed_tfs):
                    if t in tg_srcs:
                        imp_map[t].append(float(reg.feature_importances_[ti]))
            for t, vals in imp_map.items():
                if vals:
                    df.loc[df["TF"] == t, "rf_target_mean_importance"] = round(float(np.mean(vals)), 4)

    return df.sort_values(["is_PTM_candidate", "mlm_MWU_p"], ascending=[False, True]).reset_index(drop=True)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/6] Loading Gate 1 targets, CollecTRI/PROGENy, and sparse h5ad...", flush=True)
    with open(GATE1_JSON, encoding="utf-8") as fh:
        gate1 = json.load(fh)
    top_dep = gate1["top_core_rnf220_dep"]
    top_indep = gate1["top_core_rnf220_indep"]
    stage2b_cts = gate1["top4_for_stage2b"]
    print(f"  Core Dep={top_dep} | Core Indep={top_indep} | Multi-subtype={stage2b_cts}", flush=True)

    collectri = pd.read_csv(COLLECTRI_CSV)
    collectri_pos = collectri[collectri["weight"] > 0].drop_duplicates(["source", "target"])
    progeny = pd.read_csv(PROGENY_CSV)
    b5_l2 = pd.read_csv(S5_B5_L2)

    adata = sc.read_h5ad(IN_H5AD)
    assert sparse.issparse(adata.X), "adata.X must remain sparse!"
    autosomal_mask = ~adata.var["chrom"].astype(str).isin(["chrX", "chrY", "chrM", "iCre"])
    adata_m = adata[adata.obs["group_clean"].isin(["Control_M", "Hemi_M"]).to_numpy(), autosomal_mask].copy()
    del adata

    # Step 2: Core 2 subtypes (RNF220-Dep & RNF220-Indep) MLM + AUCell + PROGENy + batch5 ULM
    print("[2/6] Running decoupleR MLM + AUCell + PROGENy + batch5 ULM on Top 2 core subtypes...", flush=True)
    tf_tables = {}
    pw_rows = []
    epi_rows = []
    epi_scores_cache = {}
    sin3b_rows = []

    for ct in (top_dep, top_indep):
        ad_sub = adata_m[adata_m.obs["celltype_L2"].astype(str) == ct, :].copy()
        print(f"  [{ct}] subset shape={ad_sub.shape} (Ctrl={(ad_sub.obs['group_clean']=='Control_M').sum()}, Hemi={(ad_sub.obs['group_clean']=='Hemi_M').sum()})", flush=True)
        # Keep only genes needed for speed while remaining sparse
        mlm_tf = run_mlm_on_subset(ad_sub, collectri, tmin=5)
        au_tf = run_aucell_on_subset(ad_sub, collectri_pos, tmin=5)
        b5_ct = b5_l2[b5_l2["celltype"] == ct].copy()
        tdf = compute_tf_diff_table(ad_sub, mlm_tf, au_tf, b5_ct, collectri, ct, run_rf_check=True)
        tf_tables[ct] = tdf
        n_ptm = int(tdf["is_PTM_candidate"].sum())
        n_cv = int(tdf["is_PTM_cross_validated"].sum())
        print(f"    -> {len(tdf)} TFs | PTM candidates={n_ptm} | cross-validated (AUCell+ULM)={n_cv}", flush=True)

        # PROGENy pathways (MLM + replicate-level batch5 ULM)
        mlm_pw = run_mlm_on_subset(ad_sub, progeny, tmin=5)
        grp = ad_sub.obs["group_clean"].astype(str).to_numpy()
        mc, mh = grp == "Control_M", grp == "Hemi_M"
        u_pw_map = {}
        if len(b5_ct) >= 200:
            ss = np.sign(b5_ct["logFC"].to_numpy(dtype=np.float64)) * (-np.log10(np.maximum(b5_ct["PValue"].to_numpy(dtype=np.float64), 1e-300)))
            smat = pd.DataFrame([ss], index=[ct], columns=b5_ct["gene"].astype(str).tolist())
            smat = smat.loc[:, ~smat.columns.duplicated()]
            pe, pp = dc.mt.ulm(data=smat, net=progeny[["source", "target", "weight"]], tmin=5)
            pf = multipletests(np.nan_to_num(pp.loc[ct].to_numpy(dtype=np.float64), nan=1.0), method="fdr_bh")[1]
            for pn, e, p, f in zip(pe.columns, pe.loc[ct], pp.loc[ct], pf):
                u_pw_map[pn] = (float(e), float(p), float(f))
        tmp_pw = []
        for pw in mlm_pw.columns:
            vc = mlm_pw.loc[mc, pw].to_numpy(dtype=np.float64)
            vh = mlm_pw.loc[mh, pw].to_numpy(dtype=np.float64)
            up, upv, uf = u_pw_map.get(pw, (np.nan, np.nan, np.nan))
            tmp_pw.append({
                "cell_type": ct, "pathway": pw,
                "mlm_mean_Ctrl": round(float(np.mean(vc)), 4),
                "mlm_mean_Hemi": round(float(np.mean(vh)), 4),
                "mlm_diff": round(float(np.mean(vh) - np.mean(vc)), 4),
                "mlm_MWU_p": float(mannwhitneyu(vh, vc, alternative="two-sided").pvalue),
                "batch5_ulm_score": round(up, 4) if not np.isnan(up) else np.nan,
                "batch5_ulm_p": upv, "batch5_ulm_FDR": uf,
            })
        pw_ct_df = pd.DataFrame(tmp_pw)
        pw_ct_df["mlm_FDR"] = multipletests(pw_ct_df["mlm_MWU_p"], method="fdr_bh")[1]
        pw_rows.append(pw_ct_df)

        # Sin3B / HDAC axis audit
        for g in SIN3B_AXIS:
            hit = tdf[tdf["TF"] == g]
            b5_hit = b5_ct[b5_ct["gene"] == g]
            if len(hit):
                r = hit.iloc[0]
                sin3b_rows.append({
                    "cell_type": ct, "gene": g,
                    "in_collectri_TF": True,
                    "mrna_sc_log2FC": r["mrna_sc_log2FC"],
                    "batch5_logFC": r["batch5_logFC"],
                    "batch5_PValue": r["batch5_PValue"],
                    "mlm_activity_diff": r["mlm_activity_diff"],
                    "mlm_FDR": r["mlm_FDR"],
                    "aucell_diff": r["aucell_diff"],
                    "batch5_ulm_score": r["batch5_ulm_score"],
                    "is_PTM_candidate": bool(r["is_PTM_candidate"]),
                })
            elif len(b5_hit):
                sin3b_rows.append({
                    "cell_type": ct, "gene": g,
                    "in_collectri_TF": False,
                    "mrna_sc_log2FC": np.nan,
                    "batch5_logFC": round(float(b5_hit["logFC"].iloc[0]), 4),
                    "batch5_PValue": float(b5_hit["PValue"].iloc[0]),
                    "mlm_activity_diff": np.nan, "mlm_FDR": np.nan,
                    "aucell_diff": np.nan, "batch5_ulm_score": np.nan,
                    "is_PTM_candidate": False,
                })

        # 4 Epigenetic Enzyme Family Module Scores (sc.tl.score_genes on sparse AnnData)
        epi_scores_cache[ct] = {}
        tmp_epi = []
        for mname, glist in EPI_MODULES.items():
            present = [g for g in glist if g in ad_sub.var_names]
            if len(present) < 2:
                continue
            sc.tl.score_genes(ad_sub, gene_list=present, score_name="_epi_tmp", ctrl_size=50, n_bins=25, random_state=42, use_raw=False)
            vals = ad_sub.obs["_epi_tmp"].to_numpy(dtype=np.float64)
            vc, vh = vals[mc], vals[mh]
            p_mw = float(mannwhitneyu(vh, vc, alternative="two-sided").pvalue)
            epi_scores_cache[ct][mname] = (vc, vh, p_mw)
            tmp_epi.append({
                "cell_type": ct, "module": mname.replace("\n", " "),
                "n_genes_present": len(present), "genes": ",".join(present),
                "mean_Ctrl": round(float(vc.mean()), 4),
                "mean_Hemi": round(float(vh.mean()), 4),
                "diff_Hemi_minus_Ctrl": round(float(vh.mean() - vc.mean()), 4),
                "MWU_p": p_mw,
            })
        edf = pd.DataFrame(tmp_epi)
        edf["MWU_FDR"] = multipletests(edf["MWU_p"], method="fdr_bh")[1]
        epi_rows.append(edf)

    all_tf_df = pd.concat(tf_tables.values(), ignore_index=True)
    all_tf_df.to_csv(OUT_DIR / "Stage2A_Core_TF_PTM_Quadrant.csv", index=False, encoding="utf-8-sig")
    pd.concat(pw_rows, ignore_index=True).sort_values("mlm_MWU_p").to_csv(OUT_DIR / "Stage2A_Core_PROGENy_Pathways.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(sin3b_rows).to_csv(OUT_DIR / "Stage2C_Sin3B_HDAC_Axis_Check.csv", index=False, encoding="utf-8-sig")
    epi_all_df = pd.concat(epi_rows, ignore_index=True)
    epi_all_df.to_csv(OUT_DIR / "Stage2C_Epigenetic_Module_Scores.csv", index=False, encoding="utf-8-sig")

    # Step 3: Render Fig 2A — Dual-panel PTM Quadrant Scatter
    print("[3/6] Rendering Fig2A_PTM_Quadrant_TF_Activity...", flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(20.0, 9.0), facecolor="white")
    for ax, (ct, tag_lbl) in zip(axes, [(top_dep, "RNF220-Dependent Core"), (top_indep, "RNF220-Independent Core")]):
        df = tf_tables[ct]
        df_plot = df[~df["is_collinear_artifact"]].copy()
        x = df_plot["mrna_sc_log2FC"].to_numpy()
        y = df_plot["mlm_activity_diff"].to_numpy()
        xc = np.clip(x, -2.5, 2.5)
        df = df_plot

        ax.axvspan(-0.25, 0.25, color="#fee2e2", alpha=0.45, zorder=0, label="PTM zone (|mRNA log2FC| < 0.25)")
        ax.axhline(0, ls="--", color="#374151", lw=0.8, zorder=1)
        ax.axvline(0, ls="--", color="#374151", lw=0.8, zorder=1)

        # Background non-sig
        m_bg = (~df["is_PTM_candidate"]) & (~df["is_classical_prior"]) & (~df["is_sin3b_axis"])
        ax.scatter(xc[m_bg], y[m_bg], c="#cbd5e1", s=24, alpha=0.55, edgecolors="none", zorder=2)

        # Transcriptional (|lfc|>=0.25, FDR<0.05)
        m_tr = (df["mrna_sc_log2FC"].abs() >= 0.25) & (df["mlm_FDR"] < 0.05) & (~df["is_classical_prior"])
        ax.scatter(xc[m_tr], y[m_tr], c="#2563eb", s=34, alpha=0.68, edgecolors="white", lw=0.3, zorder=3, label="Transcriptional (|lfc|≥0.25, FDR<0.05)")

        # PTM candidates
        m_ptm = df["is_PTM_candidate"] & (~df["is_classical_prior"]) & (~df["is_sin3b_axis"])
        ax.scatter(xc[m_ptm], y[m_ptm], c="#dc2626", s=58, alpha=0.88, edgecolors="#7f1d1d", lw=0.55, zorder=4, label="PTM candidate (|lfc|<0.25, FDR<0.05)")

        # Sin3B/HDAC axis squares
        m_sin = df["is_sin3b_axis"]
        ax.scatter(xc[m_sin], y[m_sin], c="#7c3aed", marker="s", s=82, edgecolors="#111111", lw=0.7, zorder=5, label="Sin3B/HDAC/E2F axis")

        # Classical prior diamonds
        m_cls = df["is_classical_prior"]
        ax.scatter(xc[m_cls], y[m_cls], c="#f59e0b", marker="D", s=88, edgecolors="#111111", lw=0.8, zorder=6, label="Classical prior (SMAD/GLI/CTNNB1/STAT)")

        # Label Top 10 PTM + top classical + Sin3B axis (simple vertical repulsion)
        top_ptm_names = df[df["is_PTM_candidate"]].reindex(df[df["is_PTM_candidate"]]["mlm_activity_diff"].abs().sort_values(ascending=False).index)["TF"].head(10).tolist()
        lbl_names = list(dict.fromkeys(top_ptm_names + [t for t in CLASSICAL_TFS if t in df["TF"].values and (abs(df.loc[df["TF"]==t, "mlm_activity_diff"].iloc[0]) >= 0.08 or df.loc[df["TF"]==t, "mlm_FDR"].iloc[0] < 0.05)] + [t for t in ["Sin3b", "Hdac1", "Hdac2", "Myc", "Trp53", "E2f4"] if t in df["TF"].values]))
        pts = []
        for t in lbl_names:
            rr = df.loc[df["TF"] == t].iloc[0]
            px = float(np.clip(rr["mrna_sc_log2FC"], -2.5, 2.5))
            py = float(rr["mlm_activity_diff"])
            col = "#b91c1c" if rr["is_PTM_candidate"] else ("#92400e" if rr["is_classical_prior"] else "#5b21b6")
            pts.append([px, py, t, col])
        # Gentle label offset avoiding pile-up
        pts_left = sorted([p for p in pts if p[0] < 0], key=lambda p: p[1])
        pts_right = sorted([p for p in pts if p[0] >= 0], key=lambda p: p[1])
        ylim_abs_l = max(float(np.percentile(np.abs(y[np.isfinite(y)]), 99.5)) * 1.25, 0.75)
        min_dy = ylim_abs_l * 0.105
        for side, sign in [(pts_left, -1), (pts_right, 1)]:
            last_y = -1e9
            for px, py, t, col in side:
                ty = max(py, last_y + min_dy)
                last_y = ty
                tx = px + sign * 0.42 if abs(px) < 0.30 else px + sign * 0.22
                tx = float(np.clip(tx, -2.42, 2.42))
                ax.annotate(t, xy=(px, py), xytext=(tx, ty), fontsize=7.4, fontweight="bold", color=col,
                            ha="right" if sign < 0 else "left", va="center",
                            arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.6, alpha=0.8), zorder=7)

        ax.set_xlim(-2.65, 2.65)
        y_fin = y[np.isfinite(y)]
        ylim_abs = max(float(np.percentile(np.abs(y_fin), 99.5)) * 1.25, 0.75) if len(y_fin) else 1.0
        ax.set_ylim(-ylim_abs, ylim_abs)
        ax.set_xlabel("TF Own mRNA log2FC (Hemi_M / Control_M, clipped ±2.5)", fontsize=9.8, fontweight="bold")
        ax.set_ylabel("TF Activity Diff (Hemi_M − Control_M, decoupleR MLM)", fontsize=9.8, fontweight="bold")
        ax.set_title(f"{tag_lbl}: {ct}\n(PTM FDR<0.05: n={int(df['is_PTM_candidate'].sum())}, AUCell+ULM verified: n={int(df['is_PTM_cross_validated'].sum())})",
                     fontsize=11.6, fontweight="bold", pad=10)
        ax.legend(loc="best", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)
        ax.grid(alpha=0.22); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    fig.suptitle("Fig 2A: Post-Translational Direct Target Discovery — TF Own mRNA log2FC vs Regulon Activity Diff",
                 fontsize=14.6, fontweight="bold", y=0.965)
    fig.text(0.5, 0.015, "Note: CollecTRI twin-target OLS collinear pairs (|diff|>5: Hmga1/Hmga1b, Mycn/Mycs, Zkscan3/Zkscan4, Kdm5c/Kdm5d) excluded from plot; cross-validated via AUCell + batch5 ULM + ExtraTrees RF.",
             ha="center", fontsize=8.1, color="#374151")
    fig.tight_layout(rect=[0, 0.03, 1, 0.935])
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig2A_PTM_Quadrant_TF_Activity.{ext}", dpi=300, facecolor="white")
    plt.close(fig)

    # Step 4: Render Fig 2C — 4 Epigenetic Modules + Sin3B/HDAC Axis Summary
    print("[4/6] Rendering Fig2C_Epigenetic_Modules_and_Sin3B...", flush=True)
    fig = plt.figure(figsize=(19.5, 9.6), facecolor="white")
    gs = gridspec.GridSpec(2, 4, height_ratios=[1.0, 0.95], hspace=0.45, wspace=0.26,
                           left=0.055, right=0.975, top=0.86, bottom=0.08)
    mnames = list(EPI_MODULES.keys())
    for ri, (ct, tag_lbl) in enumerate([(top_dep, f"DEP: {top_dep}"), (top_indep, f"IND: {top_indep}")]):
        for ci, mn in enumerate(mnames):
            ax = fig.add_subplot(gs[ri, ci])
            if mn not in epi_scores_cache[ct]:
                ax.axis("off"); continue
            vc, vh, p_mw = epi_scores_cache[ct][mn]
            fdr_v = float(epi_all_df.loc[(epi_all_df["cell_type"] == ct) & (epi_all_df["module"] == mn.replace("\n", " ")), "MWU_FDR"].iloc[0])
            vp = ax.violinplot([vc, vh], positions=[0, 1], widths=0.62, showmeans=False, showmedians=True, showextrema=False)
            for bi, col in zip(vp["bodies"], ["#2563eb", "#dc2626"]):
                bi.set_facecolor(col); bi.set_alpha(0.65); bi.set_edgecolor("#111111"); bi.set_linewidth(0.7)
            vp["cmedians"].set_color("#111111"); vp["cmedians"].set_linewidth(1.8)
            ax.boxplot([vc, vh], positions=[0, 1], widths=0.20, showfliers=False,
                       medianprops=dict(color="white", lw=1.2), boxprops=dict(color="#111111", lw=0.8))
            st = "***" if fdr_v < 0.001 else ("**" if fdr_v < 0.01 else ("*" if fdr_v < 0.05 else "ns"))
            diff = vh.mean() - vc.mean()
            ax.set_xticks([0, 1]); ax.set_xticklabels(["Control_M", "Hemi_M"], fontsize=8.4, fontweight="bold")
            ax.set_title(f"{mn}\nΔ={diff:+.3f}  FDR={fdr_v:.2e} ({st})", fontsize=9.0, fontweight="bold",
                         color="#991b1b" if fdr_v < 0.05 else "#374151", pad=6)
            if ci == 0:
                ax.set_ylabel(f"{tag_lbl}\nModule Score", fontsize=9.0, fontweight="bold")
            ax.grid(axis="y", alpha=0.22); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    fig.suptitle("Fig 2C: Epigenetic Enzyme Family Module Scores (Hemi_M vs Control_M, Mann-Whitney U + BH-FDR)",
                 fontsize=14.4, fontweight="bold", y=0.95)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig2C_Epigenetic_Modules_and_Sin3B.{ext}", dpi=300, facecolor="white")
    plt.close(fig)

    # Step 5: Stage 2B Multi-Subtype TF Comparison Heatmap (Top 4 perturbed subtypes)
    print(f"[5/6] Running multi-subtype TF comparison on {stage2b_cts}...", flush=True)
    for ct in stage2b_cts:
        if ct not in tf_tables:
            ad_sub = adata_m[adata_m.obs["celltype_L2"].astype(str) == ct, :].copy()
            print(f"  [{ct}] subset shape={ad_sub.shape}...", flush=True)
            mlm_tf = run_mlm_on_subset(ad_sub, collectri, tmin=5)
            b5_ct = b5_l2[b5_l2["celltype"] == ct].copy()
            tf_tables[ct] = compute_tf_diff_table(ad_sub, mlm_tf, None, b5_ct, collectri, ct, run_rf_check=False)

    # Pivot activity_diff & FDR
    diff_mat = pd.DataFrame({ct: tf_tables[ct].set_index("TF")["mlm_activity_diff"] for ct in stage2b_cts})
    fdr_mat = pd.DataFrame({ct: tf_tables[ct].set_index("TF")["mlm_FDR"] for ct in stage2b_cts})
    mrna_mat = pd.DataFrame({ct: tf_tables[ct].set_index("TF")["mrna_sc_log2FC"] for ct in stage2b_cts})

    # Mask collinear twin-target OLS explosions (|diff| > 5) before multi-subtype classification & heatmap
    diff_mat_clean = diff_mat.mask(diff_mat.abs() > 5.0, np.nan)
    fdr_mat_clean = fdr_mat.mask(diff_mat.abs() > 5.0, np.nan)
    cls_list = []
    for tf in diff_mat_clean.index:
        sigs = [ct for ct in stage2b_cts if pd.notna(fdr_mat_clean.loc[tf, ct]) and fdr_mat_clean.loc[tf, ct] < 0.05 and abs(diff_mat_clean.loc[tf, ct]) >= 0.08]
        if len(sigs) == 0:
            cls_list.append("Not_Sig")
        elif len(sigs) == 1:
            cls_list.append(f"Specific_{sigs[0]}")
        else:
            signs = {int(np.sign(diff_mat_clean.loc[tf, c])) for c in sigs if diff_mat_clean.loc[tf, c] != 0}
            cls_list.append("Shared_Consistent" if len(signs) == 1 else "Shared_Divergent")

    comp_df = diff_mat_clean.copy()
    comp_df["category"] = cls_list
    comp_df["max_abs_diff"] = diff_mat_clean.abs().max(axis=1)
    for ct in stage2b_cts:
        comp_df[f"FDR_{ct}"] = fdr_mat_clean[ct]
        comp_df[f"mRNA_lfc_{ct}"] = mrna_mat[ct]
    comp_df = comp_df.reset_index().rename(columns={"index": "TF"})
    comp_df.to_csv(OUT_DIR / "Stage2B_MultiSubtype_TF_Comparison.csv", index=False, encoding="utf-8-sig")

    # Select top Shared_Consistent (12) + top 4 Specific per subtype + Sin3b/classical if sig
    picks = []
    picks += comp_df[comp_df["category"] == "Shared_Consistent"].sort_values("max_abs_diff", ascending=False)["TF"].head(12).tolist()
    picks += comp_df[comp_df["category"] == "Shared_Divergent"].sort_values("max_abs_diff", ascending=False)["TF"].head(4).tolist()
    for ct in stage2b_cts:
        picks += comp_df[comp_df["category"] == f"Specific_{ct}"].sort_values("max_abs_diff", ascending=False)["TF"].head(4).tolist()
    picks = list(dict.fromkeys(picks))
    # Limit to readable heatmap
    hm_df = comp_df.set_index("TF").loc[picks]
    mat = hm_df[stage2b_cts].to_numpy(dtype=np.float64)
    fmat = np.column_stack([hm_df[f"FDR_{ct}"].to_numpy(dtype=np.float64) for ct in stage2b_cts])

    print("[6/6] Rendering Fig2B_MultiSubtype_TF_Heatmap...", flush=True)
    fig, ax = plt.subplots(figsize=(12.8, max(8.5, len(picks) * 0.34 + 2.4)), facecolor="white")
    vmax = float(np.nanpercentile(np.abs(mat), 97)) if np.any(np.isfinite(mat)) else 1.0
    vmax = max(vmax, 0.35)
    im = ax.imshow(np.nan_to_num(mat, nan=0.0), aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    for ri in range(len(picks)):
        for ci in range(len(stage2b_cts)):
            fv = fmat[ri, ci]
            st = "***" if fv < 0.001 else ("**" if fv < 0.01 else ("*" if fv < 0.05 else ""))
            val = mat[ri, ci]
            if st and np.isfinite(val):
                tc = "white" if abs(val) > 0.55 * vmax else "#111111"
                ax.text(ci, ri, f"{val:+.2f}\n{st}", ha="center", va="center", fontsize=6.9, fontweight="bold", color=tc)
    ax.set_xticks(range(len(stage2b_cts)))
    ax.set_xticklabels([f"{c}\n({'DEP' if c==top_dep else ('IND' if c==top_indep else 'Sub')})" for c in stage2b_cts], fontsize=9.2, fontweight="bold")
    yls = [f"{t}  [{hm_df.loc[t, 'category'].replace('Specific_', 'Spec:')}]" for t in picks]
    ax.set_yticks(range(len(picks))); ax.set_yticklabels(yls, fontsize=8.0, fontweight="bold")
    cat_cols = {"Shared_Consistent": "#991b1b", "Shared_Divergent": "#d97706"}
    for tl, t in zip(ax.get_yticklabels(), picks):
        tl.set_color(cat_cols.get(hm_df.loc[t, "category"], "#1e3a8a"))
    # Divider lines between categories
    prev_cat = hm_df.iloc[0]["category"]
    for ri in range(1, len(picks)):
        cur_cat = hm_df.iloc[ri]["category"]
        if cur_cat != prev_cat:
            ax.axhline(ri - 0.5, color="#111111", lw=1.4)
            prev_cat = cur_cat
    cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("TF Activity Diff (Hemi_M − Control_M, MLM)", fontsize=9.2, fontweight="bold")
    ax.set_title("Fig 2B: Multi-Subtype TF Activity Comparison — Shared Consistent vs Subtype-Specific\n(* FDR<0.05, ** FDR<0.01, *** FDR<0.001)",
                 fontsize=12.4, fontweight="bold", pad=12)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig2B_MultiSubtype_TF_Heatmap.{ext}", dpi=300, facecolor="white")
    plt.close(fig)

    print(f"DONE Stage 2 in {(time.time() - t0):.1f}s", flush=True)


if __name__ == "__main__":
    main()
