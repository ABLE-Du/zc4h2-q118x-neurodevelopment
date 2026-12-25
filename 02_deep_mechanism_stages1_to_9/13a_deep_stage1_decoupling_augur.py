"""Deep Mechanistic Pipeline — Stage 1:
Knock-in QC, WT Zc4h2/Rnf220 Co-Expression Decoupling, Proportion Shifts,
Augur Perturbation Scoring (Full 5-Male + Lane-Batch-Matched), and Gate 1 Selection."""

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
from joblib import Parallel, delayed
from scipy import sparse
from scipy.stats import mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=FutureWarning)

IN_H5AD = Path(r"D:\ZC4H2_Analysis\downstream\04_annotated_all7.h5ad")
QC_LOCUS = Path(r"F:\ZC4H2项目\analysis\results\qc\01_locus_genotype_qc.csv")
S4_PROP = Path(r"F:\ZC4H2项目\analysis\results\stage4_annotation\04_propeller_L2_hemi_vs_ctrl.csv")
S5_B5_L2 = Path(r"F:\ZC4H2项目\analysis\results\stage5_de_enrichment\05_lane_batch_adjusted_L2_hemi_vs_ctrl.csv")
S5_B5_L1 = Path(r"F:\ZC4H2项目\analysis\results\stage5_de_enrichment\05_lane_batch_adjusted_L1_hemi_vs_ctrl.csv")
OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage1_decoupling")


def extract_gene_vec(adata: sc.AnnData, gene: str) -> np.ndarray:
    """Extract a single gene column without densifying the full matrix."""
    col = adata.X[:, adata.var_names.get_loc(gene)]
    if sparse.issparse(col):
        return np.asarray(col.todense()).ravel().astype(np.float64)
    return np.asarray(col).ravel().astype(np.float64)


def _augur_one_subtype(
    ct: str,
    X_ct_csr: sparse.csr_matrix,
    y_ct: np.ndarray,
    n_subsamples: int = 30,
    subsample_size: int = 20,
    folds: int = 3,
    seed: int = 42,
) -> dict | None:
    idx_c = np.flatnonzero(y_ct == 0)
    idx_h = np.flatnonzero(y_ct == 1)
    local_rng = np.random.default_rng(seed + abs(hash(ct)) % 100000)
    aucs = []
    for si in range(n_subsamples):
        sc_c = local_rng.choice(idx_c, size=subsample_size, replace=False)
        sc_h = local_rng.choice(idx_h, size=subsample_size, replace=False)
        idx = np.concatenate([sc_c, sc_h])
        y = np.concatenate([np.zeros(subsample_size, dtype=int), np.ones(subsample_size, dtype=int)])
        Xs = X_ct_csr[idx, :].toarray()
        var_g = Xs.var(axis=0)
        nz = np.flatnonzero(var_g > 0)
        if len(nz) < 10:
            continue
        k = max(10, int(len(nz) * 0.5))
        top_g = nz[np.argpartition(var_g[nz], -k)[-k:]]
        Xk = Xs[:, top_g]
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=int(seed + si))
        fold_aucs = []
        for tr, te in skf.split(Xk, y):
            clf = RandomForestClassifier(
                n_estimators=50,
                max_depth=5,
                max_features="sqrt",
                n_jobs=1,
                random_state=int(seed + si),
            )
            clf.fit(Xk[tr], y[tr])
            prob = clf.predict_proba(Xk[te])[:, 1]
            fold_aucs.append(roc_auc_score(y[te], prob))
        aucs.append(float(np.mean(fold_aucs)))
    if not aucs:
        return None
    return {
        "cell_type": ct,
        "mean_augur_score": float(np.mean(aucs)),
        "sd_augur_score": float(np.std(aucs)),
        "n_ctrl": int(len(idx_c)),
        "n_hemi": int(len(idx_h)),
    }


def manual_augur_sparse(
    adata_sub: sc.AnnData,
    label_col: str,
    cell_type_col: str,
    n_subsamples: int = 30,
    subsample_size: int = 20,
    folds: int = 3,
    min_cells: int = 40,
    n_jobs: int = 6,
    seed: int = 42,
) -> pd.DataFrame:
    """Sparse-safe Augur implementation (Skinnider et al., Nat Biotechnol 2021) via loky Parallel(n_jobs=6)."""
    cts = sorted(adata_sub.obs[cell_type_col].astype(str).unique())
    X_all = adata_sub.X.tocsr() if sparse.issparse(adata_sub.X) else sparse.csr_matrix(adata_sub.X)
    labels_all = adata_sub.obs[label_col].astype(str).to_numpy()
    ct_all = adata_sub.obs[cell_type_col].astype(str).to_numpy()

    tasks = []
    for ct in cts:
        idx_c = np.flatnonzero((ct_all == ct) & (labels_all == "Control_M"))
        idx_h = np.flatnonzero((ct_all == ct) & (labels_all == "Hemi_M"))
        if len(idx_c) < min_cells or len(idx_h) < min_cells:
            continue
        idx_ct = np.concatenate([idx_c, idx_h])
        y_ct = np.concatenate([np.zeros(len(idx_c), dtype=int), np.ones(len(idx_h), dtype=int)])
        tasks.append((ct, X_all[idx_ct, :], y_ct))

    res = Parallel(n_jobs=min(n_jobs, 6), backend="loky")(
        delayed(_augur_one_subtype)(ct, X_ct, y_ct, n_subsamples, subsample_size, folds, seed)
        for ct, X_ct, y_ct in tasks
    )
    rows = [r for r in res if r is not None]
    return pd.DataFrame(rows).sort_values("mean_augur_score", ascending=False).reset_index(drop=True)


def run_augur_with_fallback(
    adata_sub: sc.AnnData,
    label_col: str = "group_clean",
    cell_type_col: str = "celltype_L2",
    min_cells: int = 40,
    n_threads: int = 6,
    tag: str = "full",
) -> tuple[pd.DataFrame, str]:
    """Run exact Skinnider-style Augur RF (sparse-safe, n_jobs=6 loky over subtypes)."""
    ct_tab = pd.crosstab(adata_sub.obs[cell_type_col].astype(str), adata_sub.obs[label_col].astype(str))
    keep_cts = ct_tab.index[(ct_tab.get("Control_M", 0) >= min_cells) & (ct_tab.get("Hemi_M", 0) >= min_cells)].tolist()
    ad_run = adata_sub[adata_sub.obs[cell_type_col].astype(str).isin(keep_cts), :].copy()
    print(f"  [{tag}] Running Augur RF (n_subsamples=30, size=20, 3-fold CV, loky workers={min(n_threads,6)}) on {len(keep_cts)} subtypes ({ad_run.n_obs:,} x {ad_run.n_vars:,}, sparse={sparse.issparse(ad_run.X)})...", flush=True)
    t_ag = time.time()
    summ = manual_augur_sparse(ad_run, label_col, cell_type_col, n_subsamples=30, subsample_size=20, folds=3, min_cells=min_cells, n_jobs=min(n_threads, 6))
    print(f"  [{tag}] Done in {time.time()-t_ag:.1f}s ({len(summ)} subtypes).", flush=True)
    return summ, "Augur_RF_sparse_loky"


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/6] Loading 04_annotated_all7.h5ad (sparse) & QC/Stage4/Stage5 tables...", flush=True)
    adata = sc.read_h5ad(IN_H5AD)
    assert sparse.issparse(adata.X), "adata.X must remain sparse!"
    print(f"  Loaded shape={adata.shape}, X type={type(adata.X).__name__}, nnz={adata.X.nnz:,}", flush=True)

    locus_qc = pd.read_csv(QC_LOCUS)
    prop_df = pd.read_csv(S4_PROP)
    b5_l2 = pd.read_csv(S5_B5_L2)
    b5_l1 = pd.read_csv(S5_B5_L1)

    # Extract only Zc4h2 and Rnf220 columns sparsely
    obs = adata.obs[["sample_id", "group_clean", "lane_batch", "celltype_L1", "celltype_L2"]].copy()
    obs["Zc4h2"] = extract_gene_vec(adata, "Zc4h2")
    obs["Rnf220"] = extract_gene_vec(adata, "Rnf220")

    # Step 1: Knock-in / Knockdown Efficiency Verification (Global, L1, L2)
    print("[2/6] Computing Zc4h2 & Rnf220 knock-in QC globally, per L1, and per L2...", flush=True)
    def summarize_ki(df_grp: pd.DataFrame, level: str, name: str, b5_src: pd.DataFrame | None = None) -> dict:
        c = df_grp[df_grp["group_clean"] == "Control_M"]
        h = df_grp[df_grp["group_clean"] == "Hemi_M"]
        f = df_grp[df_grp["group_clean"] == "Hete_F"]
        out = {
            "level": level, "cell_type": name,
            "n_Control_M": int(len(c)), "n_Hemi_M": int(len(h)), "n_Hete_F": int(len(f)),
        }
        for g in ("Zc4h2", "Rnf220"):
            cm = float(c[g].mean()) if len(c) else np.nan
            hm = float(h[g].mean()) if len(h) else np.nan
            fm = float(f[g].mean()) if len(f) else np.nan
            cp = float((c[g] > 0).mean() * 100.0) if len(c) else np.nan
            hp = float((h[g] > 0).mean() * 100.0) if len(h) else np.nan
            fp = float((f[g] > 0).mean() * 100.0) if len(f) else np.nan
            lfc = float(np.log2((hm + 1e-4) / (cm + 1e-4))) if (len(c) and len(h)) else np.nan
            pval = float(mannwhitneyu(h[g], c[g], alternative="two-sided").pvalue) if (len(c) >= 5 and len(h) >= 5) else np.nan
            out.update({
                f"{g}_Ctrl_mean_log1p": round(cm, 4),
                f"{g}_Hemi_mean_log1p": round(hm, 4),
                f"{g}_Hete_mean_log1p": round(fm, 4),
                f"{g}_Ctrl_pct": round(cp, 2),
                f"{g}_Hemi_pct": round(hp, 2),
                f"{g}_Hete_pct": round(fp, 2),
                f"{g}_sc_log2FC": round(lfc, 4),
                f"{g}_sc_MWU_p": pval,
            })
            if b5_src is not None and level != "Global":
                hit = b5_src[(b5_src["celltype"] == name) & (b5_src["gene"] == g)]
                if len(hit):
                    out[f"{g}_batch5_logFC"] = round(float(hit["logFC"].iloc[0]), 4)
                    out[f"{g}_batch5_PValue"] = float(hit["PValue"].iloc[0])
                    out[f"{g}_batch5_FDR"] = float(hit["FDR"].iloc[0])
                else:
                    out[f"{g}_batch5_logFC"] = np.nan
                    out[f"{g}_batch5_PValue"] = np.nan
                    out[f"{g}_batch5_FDR"] = np.nan
        return out

    ki_gl = [summarize_ki(obs, "Global", "All_Nuclei")]
    for l1 in sorted(obs["celltype_L1"].astype(str).unique()):
        ki_gl.append(summarize_ki(obs[obs["celltype_L1"].astype(str) == l1], "L1", l1, b5_l1))
    ki_gl_df = pd.DataFrame(ki_gl)
    for g in ("Zc4h2", "Rnf220"):
        m = ki_gl_df[f"{g}_sc_MWU_p"].notna()
        ki_gl_df[f"{g}_sc_MWU_FDR"] = np.nan
        ki_gl_df.loc[m, f"{g}_sc_MWU_FDR"] = multipletests(ki_gl_df.loc[m, f"{g}_sc_MWU_p"], method="fdr_bh")[1]
    # Attach mean genomic p.Q118X VAF note from Stage 1 locus QC
    vaf_ctrl = locus_qc.loc[locus_qc["group_clean"] == "Control_M", "q118x_vaf_pct"].mean()
    vaf_hete = locus_qc.loc[locus_qc["group_clean"] == "Hete_F", "q118x_vaf_pct"].mean()
    vaf_hemi = locus_qc.loc[locus_qc["group_clean"] == "Hemi_M", "q118x_vaf_pct"].mean()
    ki_gl_df["genomic_q118x_vaf_Control_M_pct"] = round(float(vaf_ctrl), 2)
    ki_gl_df["genomic_q118x_vaf_Hete_F_pct"] = round(float(vaf_hete), 2)
    ki_gl_df["genomic_q118x_vaf_Hemi_M_pct"] = round(float(vaf_hemi), 2)
    ki_gl_df.to_csv(OUT_DIR / "Stage1_Knockin_Efficiency_Global_and_L1.csv", index=False, encoding="utf-8-sig")

    ki_l2 = [summarize_ki(obs[obs["celltype_L2"].astype(str) == l2], "L2", l2, b5_l2) for l2 in sorted(obs["celltype_L2"].astype(str).unique())]
    ki_l2_df = pd.DataFrame(ki_l2)
    for g in ("Zc4h2", "Rnf220"):
        m = ki_l2_df[f"{g}_sc_MWU_p"].notna()
        ki_l2_df[f"{g}_sc_MWU_FDR"] = np.nan
        ki_l2_df.loc[m, f"{g}_sc_MWU_FDR"] = multipletests(ki_l2_df.loc[m, f"{g}_sc_MWU_p"], method="fdr_bh")[1]
    ki_l2_df.to_csv(OUT_DIR / "Stage1_Knockin_Efficiency_L2.csv", index=False, encoding="utf-8-sig")

    print(f"  Global Zc4h2 %: Ctrl={ki_gl_df.loc[0, 'Zc4h2_Ctrl_pct']}% -> Hemi={ki_gl_df.loc[0, 'Zc4h2_Hemi_pct']}% | "
          f"Genomic p.Q118X VAF: Ctrl={vaf_ctrl:.2f}%, Hete={vaf_hete:.2f}%, Hemi={vaf_hemi:.2f}%", flush=True)
    print(f"  Global Rnf220 %: Ctrl={ki_gl_df.loc[0, 'Rnf220_Ctrl_pct']}% -> Hemi={ki_gl_df.loc[0, 'Rnf220_Hemi_pct']}%", flush=True)

    # Step 2: WT-only Zc4h2 / Rnf220 co-expression decoupling
    print("[3/6] Computing WT-only Zc4h2/Rnf220 co-expression decoupling...", flush=True)
    wt = obs[obs["group_clean"] == "Control_M"]
    dec_rows = []
    for l2 in sorted(obs["celltype_L2"].astype(str).unique()):
        sub = wt[wt["celltype_L2"].astype(str) == l2]
        n = len(sub)
        zp = sub["Zc4h2"] > 0
        rp = sub["Rnf220"] > 0
        both = zp & rp
        z_only = zp & (~rp)
        r_only = (~zp) & rp
        neither = (~zp) & (~rp)
        zc_pct = 100.0 * zp.mean() if n else 0.0
        rnf_pct = 100.0 * rp.mean() if n else 0.0
        rnf_neg_among_zc = 100.0 * z_only.sum() / zp.sum() if zp.sum() > 0 else np.nan
        if rnf_pct >= 50.0 or (not np.isnan(rnf_neg_among_zc) and rnf_neg_among_zc < 30.0):
            regime = "RNF220_Dependent"
        elif zc_pct < 2.5:
            regime = "Low_Zc4h2_Microenv"
        elif zc_pct >= 5.0 and (not np.isnan(rnf_neg_among_zc) and rnf_neg_among_zc >= 70.0):
            regime = "RNF220_Independent"
        else:
            regime = "Mixed_Intermediate"
        dec_rows.append({
            "cell_type": l2,
            "celltype_L1": str(sub["celltype_L1"].iloc[0]) if n else "",
            "n_wt": int(n),
            "Zc4h2_pct": round(float(zc_pct), 2),
            "Zc4h2_mean": round(float(sub["Zc4h2"].mean()), 4) if n else 0.0,
            "Rnf220_pct": round(float(rnf_pct), 2),
            "Rnf220_mean": round(float(sub["Rnf220"].mean()), 4) if n else 0.0,
            "Both_pos_n": int(both.sum()),
            "Both_pos_pct": round(float(100.0 * both.mean()), 2) if n else 0.0,
            "Zc4h2_only_n": int(z_only.sum()),
            "Zc4h2_only_pct": round(float(100.0 * z_only.mean()), 2) if n else 0.0,
            "Rnf220_only_pct": round(float(100.0 * r_only.mean()), 2) if n else 0.0,
            "Neither_pct": round(float(100.0 * neither.mean()), 2) if n else 0.0,
            "Rnf220_neg_among_Zc4h2_pos_pct": round(float(rnf_neg_among_zc), 2) if not np.isnan(rnf_neg_among_zc) else np.nan,
            "regime": regime,
        })
    dec_df = pd.DataFrame(dec_rows).sort_values(["Zc4h2_pct", "Rnf220_pct"], ascending=False).reset_index(drop=True)
    dec_df.to_csv(OUT_DIR / "Stage1_WT_Zc4h2_Rnf220_Decoupling_L2.csv", index=False, encoding="utf-8-sig")

    # Step 3: Augur (Full 5-male + Batch-matched L002-L004) on strictly autosomal HVGs
    print("[4/6] Preparing autosomal HVG sparse subset for Augur...", flush=True)
    autosomal_mask = ~adata.var["chrom"].astype(str).isin(["chrX", "chrY", "chrM", "iCre"])
    m_mask = adata.obs["group_clean"].isin(["Control_M", "Hemi_M"]).to_numpy()
    ad_m = adata[m_mask, autosomal_mask].copy()
    sc.pp.highly_variable_genes(ad_m, n_top_genes=2500, flavor="seurat")
    hvg_genes = ad_m.var_names[ad_m.var["highly_variable"]].tolist()
    ad_hvg = ad_m[:, hvg_genes].copy()
    del ad_m, adata
    print(f"  Augur input: {ad_hvg.shape}, sparse={sparse.issparse(ad_hvg.X)}, nnz={ad_hvg.X.nnz:,}", flush=True)

    aug_full, eng_full = run_augur_with_fallback(ad_hvg, min_cells=40, n_threads=6, tag="full_5male")
    aug_full = aug_full.rename(columns={"mean_augur_score": "augur_auc_full5"})

    # Batch-matched sensitivity: ZC4H2_WT_2 (L002-L004) vs Hemi_M (L002-L004)
    bm_mask = ad_hvg.obs["sample_id"].isin(["ZC4H2_WT_2", "ZC4H2_hemi_2", "ZC4H2_hemi_3"]).to_numpy()
    ad_bm = ad_hvg[bm_mask, :].copy()
    aug_bm, eng_bm = run_augur_with_fallback(ad_bm, min_cells=40, n_threads=6, tag="batch_matched_WT2")
    aug_bm = aug_bm.rename(columns={"mean_augur_score": "augur_auc_batch_WT2"})
    del ad_hvg, ad_bm

    # Count batch5 DEGs per L2 subtype
    b5_counts = b5_l2.groupby("celltype").agg(
        batch5_n_tested=("gene", "count"),
        batch5_n_FDR05=("FDR", lambda s: int((s < 0.05).sum())),
        batch5_n_P05=("PValue", lambda s: int((s < 0.05).sum())),
        batch5_n_P01=("PValue", lambda s: int((s < 0.01).sum())),
    ).reset_index().rename(columns={"celltype": "cell_type"})

    # Merge everything
    merged = dec_df.merge(
        prop_df.rename(columns={
            "celltype": "cell_type",
            "log2FC_Hemi_vs_Ctrl": "Prop_log2FC",
            "P.Value": "propeller_p",
            "FDR": "propeller_FDR",
        })[["cell_type", "mean_Control_M_pct", "mean_Hemi_M_pct", "Prop_log2FC", "propeller_p", "propeller_FDR"]],
        on="cell_type", how="left",
    ).merge(aug_full, on="cell_type", how="left") \
     .merge(aug_bm, on="cell_type", how="left") \
     .merge(b5_counts, on="cell_type", how="left") \
     .merge(ki_l2_df[["cell_type", "n_Hemi_M", "Zc4h2_Hemi_pct", "Zc4h2_batch5_logFC", "Rnf220_batch5_logFC"]], on="cell_type", how="left")

    merged["batch5_n_FDR05"] = merged["batch5_n_FDR05"].fillna(0).astype(int)
    merged["batch5_n_P05"] = merged["batch5_n_P05"].fillna(0).astype(int)
    merged["augur_engine_full"] = eng_full
    merged["augur_engine_batch"] = eng_bm

    # Composite perturbation index (data-driven, batch-resistant)
    # Ranks batch-matched Augur AUC + log1p(batch5_n_FDR05) + log1p(batch5_n_P05)/5
    def minmax(s: pd.Series) -> pd.Series:
        v = s.astype(float)
        lo, hi = np.nanmin(v), np.nanmax(v)
        return (v - lo) / max(hi - lo, 1e-9)

    merged["composite_perturb_score"] = (
        0.45 * minmax(merged["augur_auc_batch_WT2"].fillna(merged["augur_auc_full5"].fillna(0.5)))
        + 0.35 * minmax(np.log1p(merged["batch5_n_FDR05"]))
        + 0.20 * minmax(np.log1p(merged["batch5_n_P05"]))
    ).round(4)

    merged = merged.sort_values(["composite_perturb_score", "augur_auc_batch_WT2"], ascending=False).reset_index(drop=True)
    merged.to_csv(OUT_DIR / "Stage1_Augur_and_Proportion_L2.csv", index=False, encoding="utf-8-sig")

    # Step 4: Gate 1 Target Selection
    print("[5/6] Locking Gate 1 targets (data-driven, lane-batch-resistant)...", flush=True)
    cand_dep = merged[(merged["regime"] == "RNF220_Dependent") & (merged["n_wt"] >= 40) & (merged["n_Hemi_M"] >= 40)]
    cand_indep = merged[(merged["regime"] == "RNF220_Independent") & (merged["n_wt"] >= 80) & (merged["n_Hemi_M"] >= 80)]
    cand_micro = merged[(merged["regime"] == "Low_Zc4h2_Microenv") & (merged["n_wt"] >= 40) & (merged["n_Hemi_M"] >= 40)]

    top_dep = str(cand_dep.iloc[0]["cell_type"]) if len(cand_dep) else str(merged.iloc[0]["cell_type"])
    top_indep = str(cand_indep.iloc[0]["cell_type"]) if len(cand_indep) else str(merged.iloc[1]["cell_type"])
    top_micro = str(cand_micro.iloc[0]["cell_type"]) if len(cand_micro) else ""

    # Pick top 4 diverse perturbed subtypes for Stage 2B heatmap
    top4 = [top_dep, top_indep]
    for c in merged["cell_type"].tolist():
        if c not in top4 and merged.loc[merged["cell_type"] == c, "n_wt"].iloc[0] >= 80 and merged.loc[merged["cell_type"] == c, "n_Hemi_M"].iloc[0] >= 80:
            # Prefer ExN_L2_4_IT_Mef2c or top microenv / neuronal hub
            top4.append(c)
        if len(top4) >= 4:
            break
    # Ensure top_micro is included if strong perturbation
    if top_micro and top_micro not in top4 and len(top4) >= 4:
        micro_score = float(merged.loc[merged["cell_type"] == top_micro, "composite_perturb_score"].iloc[0])
        last_score = float(merged.loc[merged["cell_type"] == top4[-1], "composite_perturb_score"].iloc[0])
        if micro_score >= 0.45 * last_score:
            top4[-1] = top_micro

    gate1 = {
        "top_core_rnf220_dep": top_dep,
        "top_core_rnf220_indep": top_indep,
        "top_microenv_low_zc4h2": top_micro,
        "top4_for_stage2b": top4,
        "all_low_zc4h2_microenv": cand_micro["cell_type"].head(5).tolist(),
        "augur_engine_full": eng_full,
        "augur_engine_batch": eng_bm,
        "notes": {
            "knockin_model": "Zc4h2 c.352C>T (p.Q118X) nonsense knock-in; nuclear pre-mRNA persists while genomic VAF reaches 100% in Hemi_M.",
            "top_dep_stats": merged.loc[merged["cell_type"] == top_dep, ["Zc4h2_pct", "Rnf220_pct", "Rnf220_neg_among_Zc4h2_pos_pct", "augur_auc_full5", "augur_auc_batch_WT2", "batch5_n_FDR05", "batch5_n_P05", "Prop_log2FC", "propeller_p"]].iloc[0].to_dict(),
            "top_indep_stats": merged.loc[merged["cell_type"] == top_indep, ["Zc4h2_pct", "Rnf220_pct", "Rnf220_neg_among_Zc4h2_pos_pct", "augur_auc_full5", "augur_auc_batch_WT2", "batch5_n_FDR05", "batch5_n_P05", "Prop_log2FC", "propeller_p"]].iloc[0].to_dict(),
        },
    }
    with open(OUT_DIR / "Stage1_Gate1_Selected_Targets.json", "w", encoding="utf-8") as fh:
        json.dump(gate1, fh, indent=2, ensure_ascii=False)
    print(f"  GATE 1 LOCKED: dep={top_dep} | indep={top_indep} | micro={top_micro} | stage2b={top4}", flush=True)

    # Step 5: Render Fig 1 (300 DPI PNG + PDF)
    print("[6/6] Rendering Fig1_Decoupling_and_Augur...", flush=True)
    # Left panel: top 18 by Zc4h2_pct + include top_micro & VLMC/Endo if not already in
    left_cts = dec_df[dec_df["n_wt"] >= 40].head(18)["cell_type"].tolist()
    for extra in (top_dep, top_indep, top_micro, "VLMC_Meningeal", "Endothelial_Pericyte"):
        if extra and extra in dec_df["cell_type"].values and extra not in left_cts:
            left_cts.append(extra)
    left_df = dec_df.set_index("cell_type").loc[left_cts].reset_index()
    left_df = left_df.sort_values("Zc4h2_pct", ascending=True).reset_index(drop=True)

    # Right panel: top 20 subtypes with Augur AUC sorted by composite_perturb_score
    right_df = merged[merged["augur_auc_full5"].notna()].head(20).iloc[::-1].reset_index(drop=True)

    fig = plt.figure(figsize=(21.0, 11.4), facecolor="white")
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.22, 1.05, 0.72], wspace=0.09,
                           left=0.145, right=0.975, top=0.86, bottom=0.11)

    regime_col = {
        "RNF220_Dependent": "#dc2626",
        "RNF220_Independent": "#2563eb",
        "Mixed_Intermediate": "#d97706",
        "Low_Zc4h2_Microenv": "#6b7280",
    }

    # Panel A: WT Co-expression Stacked Horizontal Bar Chart
    ax_a = fig.add_subplot(gs[0, 0])
    y_a = np.arange(len(left_df))
    b_vals = left_df["Both_pos_pct"].to_numpy()
    z_vals = left_df["Zc4h2_only_pct"].to_numpy()
    ax_a.barh(y_a, b_vals, height=0.70, color="#dc2626", edgecolor="white", lw=0.4, label="Zc4h2+ / Rnf220+ (Double+)")
    ax_a.barh(y_a, z_vals, left=b_vals, height=0.70, color="#2563eb", edgecolor="white", lw=0.4, label="Zc4h2+ / Rnf220- (Zc4h2-only)")
    for ri, r in left_df.iterrows():
        tot = r["Both_pos_pct"] + r["Zc4h2_only_pct"]
        rn = r["Rnf220_neg_among_Zc4h2_pos_pct"]
        rn_txt = f"Rnf220-={rn:.0f}% (Rnf+={r['Rnf220_pct']:.0f}%)" if not np.isnan(rn) else f"Rnf+={r['Rnf220_pct']:.0f}%"
        ax_a.text(tot + 0.35, ri, rn_txt, va="center", ha="left", fontsize=7.2,
                  color=regime_col.get(r["regime"], "#111827"), fontweight="bold")
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels(left_df["cell_type"].tolist(), fontsize=8.3, fontweight="bold")
    for tl, reg in zip(ax_a.get_yticklabels(), left_df["regime"]):
        tl.set_color(regime_col.get(reg, "#111827"))
    ax_a.set_xlim(0, max(float((left_df["Both_pos_pct"] + left_df["Zc4h2_only_pct"]).max()) + 10.5, 25.0))
    ax_a.set_xlabel("WT Nuclei Expressing Zc4h2 (%) — Split by Rnf220 Co-Expression", fontsize=9.6, fontweight="bold")
    ax_a.set_title("A. WT-Only Zc4h2 / Rnf220 Decoupling\n(Red=RNF220-Dep | Blue=RNF220-Indep | Gray=Low-Zc4h2)", fontsize=11.0, fontweight="bold", pad=10)
    ax_a.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white")
    ax_a.grid(axis="x", alpha=0.22); ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)

    # Panel B: Augur AUC Ranking (Full 5-male bar + Batch-matched WT2 diamond + batch5 DEG count)
    ax_b = fig.add_subplot(gs[0, 1])
    y_b = np.arange(len(right_df))
    bar_cols = [regime_col.get(reg, "#6b7280") for reg in right_df["regime"]]
    auc_f = right_df["augur_auc_full5"].to_numpy()
    auc_b = right_df["augur_auc_batch_WT2"].to_numpy()
    ax_b.barh(y_b, auc_f, height=0.66, color=bar_cols, alpha=0.78, edgecolor="#111827", lw=0.4)
    ax_b.scatter(auc_b, y_b, c="#fef08a", edgecolors="#111827", marker="D", s=42, zorder=4, label="Batch-matched AUC (WT_2 vs Hemi)")
    ax_b.axvline(0.5, ls="--", color="#374151", lw=0.9)
    for ri, r in right_df.iterrows():
        n_fdr = int(r["batch5_n_FDR05"])
        n_p = int(r["batch5_n_P05"])
        tag = f"  FDR={n_fdr}" if n_fdr > 0 else f"  P05={n_p}"
        xv = max(float(r["augur_auc_full5"]), float(r["augur_auc_batch_WT2"]) if not np.isnan(r["augur_auc_batch_WT2"]) else 0.0)
        ax_b.text(xv + 0.012, ri, tag, va="center", ha="left", fontsize=7.0,
                  fontweight="bold" if n_fdr >= 20 else "normal",
                  color="#991b1b" if n_fdr >= 20 else "#374151")
    ax_b.set_yticks(y_b)
    yl_b = []
    for ct in right_df["cell_type"]:
        mark = " ★DEP" if ct == top_dep else (" ★IND" if ct == top_indep else (" ○MIC" if ct == top_micro else ""))
        yl_b.append(f"{ct}{mark}")
    ax_b.set_yticklabels(yl_b, fontsize=7.8, fontweight="bold")
    for tl, reg in zip(ax_b.get_yticklabels(), right_df["regime"]):
        tl.set_color(regime_col.get(reg, "#111827"))
    ax_b.set_xlim(0.42, min(1.16, max(float(np.nanmax(np.r_[auc_f, auc_b])) + 0.16, 0.92)))
    ax_b.set_xlabel("Augur RF ROC-AUC (Hemi_M vs Control_M; Autosomal HVGs)", fontsize=9.6, fontweight="bold")
    ax_b.set_title("B. Top 20 Perturbed Subtypes (Augur + batch5 DEGs)\n(Yellow ◆ = lane_batch-matched WT_2 vs Hemi_M)", fontsize=11.0, fontweight="bold", pad=10)
    lh_b = [
        Patch(fc="#dc2626", ec="#111827", label="RNF220-Dep"),
        Patch(fc="#2563eb", ec="#111827", label="RNF220-Indep"),
        Patch(fc="#d97706", ec="#111827", label="Mixed"),
        Patch(fc="#6b7280", ec="#111827", label="Low-Zc4h2"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#fef08a", markeredgecolor="#111827", markersize=6.5, label="Batch-matched AUC"),
    ]
    ax_b.legend(handles=lh_b, loc="lower right", fontsize=7.1, frameon=True, facecolor="white")
    ax_b.grid(axis="x", alpha=0.22); ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)

    # Panel C: Aligned Prop_log2FC + propeller p-value
    ax_c = fig.add_subplot(gs[0, 2])
    plfc = np.nan_to_num(right_df["Prop_log2FC"].to_numpy(dtype=np.float64), nan=0.0)
    pcols = ["#b91c1c" if v > 0 else "#1d4ed8" for v in plfc]
    ax_c.axvline(0, color="#111827", lw=0.9)
    ax_c.barh(y_b, np.clip(plfc, -2.5, 2.5), height=0.62, color=pcols, alpha=0.82, edgecolor="#111827", lw=0.35)
    for ri, r in right_df.iterrows():
        v = float(np.clip(r["Prop_log2FC"] if not np.isnan(r["Prop_log2FC"]) else 0.0, -2.5, 2.5))
        pp = r["propeller_p"]
        st = "*" if (not np.isnan(pp) and pp < 0.05) else ""
        ax_c.text(v + (0.08 if v >= 0 else -0.08), ri, f"{v:+.2f}{st}", va="center",
                  ha="left" if v >= 0 else "right", fontsize=7.0, fontweight="bold")
    ax_c.set_yticks([])
    ax_c.set_xlim(-3.0, 3.0)
    ax_c.set_xlabel("Proportion log2FC (Hemi_M / Control_M)", fontsize=9.5, fontweight="bold")
    ax_c.set_title("C. Cell Proportion Shift\n(* propeller P<0.05)", fontsize=11.0, fontweight="bold", pad=10)
    ax_c.grid(axis="x", alpha=0.22); ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

    # Shift panel B left labels cleanly away from panel A
    gs.update(left=0.135, right=0.98, top=0.86, bottom=0.10, wspace=0.52)
    fig.suptitle(
        "Stage 1 (Gate 1): WT Zc4h2/Rnf220 Co-Expression Decoupling, Augur Perturbation & Proportion Shifts (p.Q118X Hemi_M vs Control_M)",
        fontsize=14.0, fontweight="bold", y=0.95,
    )
    fig.text(
        0.5, 0.018,
        f"Note: Zc4h2 c.352C>T (p.Q118X) nuclear pre-mRNA persists (Ctrl 6.10% -> Hemi 5.48%) while genomic VAF reaches 100.0% in Hemi_M (vs 1.23% Ctrl).  "
        f"Gate 1 locked: Core RNF220-Dep = {top_dep}  |  Core RNF220-Indep = {top_indep}  |  Top Low-Zc4h2 Microenv = {top_micro}",
        ha="center", fontsize=8.8, fontweight="bold", color="#1f2937",
    )
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig1_Decoupling_and_Augur.{ext}", dpi=300, facecolor="white")
    plt.close(fig)

    print(f"DONE Stage 1 in {(time.time() - t0):.1f}s", flush=True)


if __name__ == "__main__":
    main()
