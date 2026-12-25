"""Stage 6C: Regulon Activity & RSS (decoupler 2.3.1 AUCell + CollecTRI mouse)
and Replicate-Level Differential TF & PROGENy Pathway Activity (pseudobulk edgeR ULM)."""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import scanpy as sc
import decoupler as dc
from scipy.spatial.distance import jensenshannon
from statsmodels.stats.multitest import multipletests


IN_H5AD = Path(r"D:\ZC4H2_Analysis\downstream\04_annotated_all7.h5ad")
STAGE5_DIR = Path(r"F:\ZC4H2项目\analysis\results\stage5_de_enrichment")
OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results\stage6_advanced")
RES_DIR = OUT_DIR / "resources"

L1_ORDER = [
    "Cortical_ExN",
    "Subcortical_ExN_Mod",
    "Subcortical_Maturing_N",
    "Telencephalic_GABA",
    "Striatal_MSN",
    "Subcortical_GABA",
    "Cerebellar_Lineage",
    "Radial_Glia_Astro",
    "OPC_Oligo",
    "Choroid_Ependymal",
    "Microglia_Immune",
    "Vascular_Meningeal",
]
L1_PALETTE = {
    "Cortical_ExN": "#1f77b4",
    "Subcortical_ExN_Mod": "#17becf",
    "Subcortical_Maturing_N": "#98c1d9",
    "Telencephalic_GABA": "#d62728",
    "Striatal_MSN": "#ff7f0e",
    "Subcortical_GABA": "#e377c2",
    "Cerebellar_Lineage": "#9467bd",
    "Radial_Glia_Astro": "#2ca02c",
    "OPC_Oligo": "#bcbd22",
    "Choroid_Ependymal": "#8c564b",
    "Microglia_Immune": "#ff1493",
    "Vascular_Meningeal": "#4d4d4d",
}
RSS_SHOW_L1 = [
    "Cortical_ExN", "Subcortical_ExN_Mod", "Telencephalic_GABA",
    "Striatal_MSN", "Radial_Glia_Astro", "Microglia_Immune",
]
TRACK_TFS = ["Lef1", "Sox5", "Mef2c", "Gli1", "Gli2", "Gli3", "Smad1", "Smad3", "E2f1", "E2f4", "Myc", "Trp53"]


def load_or_fetch_resources() -> tuple[pd.DataFrame, pd.DataFrame]:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    c_path = RES_DIR / "collectri_mouse.csv"
    p_path = RES_DIR / "progeny_mouse.csv"
    if c_path.exists():
        print(f"  Loading cached {c_path}", flush=True)
        collectri = pd.read_csv(c_path)
    else:
        print("  Fetching CollecTRI (mouse) via OmniPath...", flush=True)
        collectri = dc.op.collectri(organism="mouse")
        collectri.to_csv(c_path, index=False, encoding="utf-8")
    if p_path.exists():
        print(f"  Loading cached {p_path}", flush=True)
        progeny = pd.read_csv(p_path)
    else:
        print("  Fetching PROGENy (mouse, top=500) via OmniPath...", flush=True)
        progeny = dc.op.progeny(organism="mouse", top=500)
        progeny.to_csv(p_path, index=False, encoding="utf-8")
    print(f"  CollecTRI={collectri.shape}, PROGENy={progeny.shape}", flush=True)
    return collectri, progeny


def compute_rss_matrix(aucell_df: pd.DataFrame, labels: np.ndarray, l1_order: list[str]) -> pd.DataFrame:
    """Exact pySCENIC Jensen-Shannon Divergence RSS: 1 - sqrt(JSD(p_r, p_c))."""
    vals = np.maximum(aucell_df.to_numpy(dtype=np.float64), 0.0)
    col_sums = vals.sum(axis=0, keepdims=True)
    valid_cols = (col_sums.ravel() > 1e-12)
    tfs = aucell_df.columns.to_numpy()[valid_cols]
    vals = vals[:, valid_cols]
    p_r = vals / col_sums[:, valid_cols]

    rss = np.zeros((len(tfs), len(l1_order)), dtype=np.float64)
    for ci, ct in enumerate(l1_order):
        ind = (labels == ct).astype(np.float64)
        p_c = ind / max(ind.sum(), 1.0)
        for ti in range(len(tfs)):
            # scipy jensenshannon returns sqrt(JSD)
            jsd_sqrt = jensenshannon(p_r[:, ti], p_c, base=2.0)
            rss[ti, ci] = 1.0 - (0.0 if np.isnan(jsd_sqrt) else float(jsd_sqrt))
    return pd.DataFrame(rss, index=tfs, columns=l1_order)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/5] Loading CollecTRI & PROGENy mouse resources...", flush=True)
    collectri, progeny = load_or_fetch_resources()

    # Step 2: Single-nucleus AUCell regulon activity & RSS
    print(f"[2/5] Loading {IN_H5AD} for single-nucleus AUCell...", flush=True)
    adata = sc.read_h5ad(IN_H5AD)
    assert adata.X is not None, "adata.X missing!"

    # Subset to genes expressed in >= 50 nuclei (keeps all active TF targets, much faster!)
    n_det = np.asarray((adata.X > 0).sum(axis=0)).ravel()
    keep_g = n_det >= 50
    sub_au = adata[:, keep_g].copy()
    l1_labels = adata.obs["celltype_L1"].astype(str).to_numpy()
    obs_names = adata.obs_names.copy()
    del adata
    print(f"  AUCell input matrix: {sub_au.shape}", flush=True)

    # Positive activation edges for AUCell; run stratified 25k subsample if needed for speed
    collectri_pos = collectri[collectri["weight"] > 0][["source", "target", "weight"]].drop_duplicates(["source", "target"])
    # Check if 25k stratified subsample is cleaner/faster on CPU
    rng = np.random.default_rng(42)
    idx_keep = []
    for ct in L1_ORDER:
        c_idx = np.flatnonzero(l1_labels == ct)
        take = min(len(c_idx), max(550, int(round(28000 * len(c_idx) / len(l1_labels)))))
        idx_keep.append(rng.choice(c_idx, size=take, replace=False))
    idx_keep = np.sort(np.concatenate(idx_keep))
    sub_au_s = sub_au[idx_keep, :].copy()
    l1_s = l1_labels[idx_keep]
    print(f"  Running dc.mt.aucell on stratified {sub_au_s.shape[0]:,} nuclei (all 12 L1 represented)...", flush=True)

    t_au = time.time()
    dc.mt.aucell(data=sub_au_s, net=collectri_pos, tmin=5, raw=False, bsize=10000, verbose=False)
    aucell_key = "score_aucell"
    assert aucell_key in sub_au_s.obsm, f"Expected {aucell_key} in obsm, got {list(sub_au_s.obsm.keys())}"
    aucell_df = sub_au_s.obsm[aucell_key]
    if not isinstance(aucell_df, pd.DataFrame):
        aucell_df = pd.DataFrame(aucell_df, index=sub_au_s.obs_names)
    print(f"  AUCell done in {time.time()-t_au:.1f}s | {aucell_df.shape[1]} active TF regulons", flush=True)

    # Mean AUCell per L1
    au_by_l1 = aucell_df.assign(_L1=l1_s).groupby("_L1").mean().reindex(index=L1_ORDER).T
    au_by_l1.index.name = "TF"
    au_by_l1.to_csv(OUT_DIR / "06c_regulon_aucell_by_L1.csv", encoding="utf-8-sig")

    # Compute exact JSD RSS matrix
    print("[3/5] Computing JSD Regulon Specificity Score (RSS) matrix...", flush=True)
    rss_df = compute_rss_matrix(aucell_df, l1_s, L1_ORDER)
    rss_df.index.name = "TF"
    rss_df.to_csv(OUT_DIR / "06c_regulon_rss_scores_L1.csv", encoding="utf-8-sig")

    # Step 4: Replicate-level differential TF & PROGENy activity via pseudobulk edgeR signed_stat ULM
    print("[4/5] Running pseudobulk-level ULM differential TF & PROGENy activity (Hemi_M vs Control_M)...", flush=True)
    de_l1 = pd.read_csv(STAGE5_DIR / "05_pseudobulk_edgeR_L1_hemi_vs_ctrl.csv")
    de_l2 = pd.read_csv(STAGE5_DIR / "05_pseudobulk_edgeR_L2_hemi_vs_ctrl.csv")
    de_thal = de_l2[de_l2["celltype"] == "Thal_Relay_Rnf220"].copy()
    de_all = pd.concat([de_l1, de_thal], axis=0, ignore_index=True)

    cols_order = L1_ORDER + ["Thal_Relay_Rnf220"]
    stat_mat = de_all.pivot_table(index="celltype", columns="gene", values="signed_stat", aggfunc="first").reindex(index=cols_order)
    stat_mat = stat_mat.fillna(0.0)
    print(f"  Pseudobulk signed_stat matrix: {stat_mat.shape}", flush=True)

    # CollecTRI ULM
    tf_est, tf_pval = dc.mt.ulm(data=stat_mat, net=collectri[["source", "target", "weight"]], tmin=5)
    tf_rows = []
    for ct in cols_order:
        ps = tf_pval.loc[ct].to_numpy(dtype=np.float64)
        es = tf_est.loc[ct].to_numpy(dtype=np.float64)
        _, fdr, _, _ = multipletests(np.nan_to_num(ps, nan=1.0), method="fdr_bh")
        for tf_name, e, p, f in zip(tf_est.columns, es, ps, fdr):
            tf_rows.append({
                "celltype": ct, "TF": tf_name,
                "ulm_score": round(float(e), 4), "p_val": float(p), "fdr": float(f),
            })
    tf_diff_df = pd.DataFrame(tf_rows).sort_values("p_val")
    tf_diff_df.to_csv(OUT_DIR / "06c_differential_tf_activity_Hemi_vs_Ctrl.csv", index=False, encoding="utf-8-sig")
    print(f"  CollecTRI ULM: {len(tf_diff_df):,} TF-lineage pairs | FDR<0.05 = {int((tf_diff_df['fdr']<0.05).sum())}", flush=True)

    # Export top 30 TF-target network table
    top30_tfs = list(dict.fromkeys(
        tf_diff_df.drop_duplicates("TF").head(20)["TF"].tolist()
        + [tf for tf in TRACK_TFS if tf in collectri["source"].values]
    ))[:30]
    net_top = collectri[collectri["source"].isin(top30_tfs) & collectri["target"].isin(stat_mat.columns)].copy()
    net_top.to_csv(OUT_DIR / "06c_collectri_tf_target_network_top.csv", index=False, encoding="utf-8-sig")

    # PROGENy ULM
    pw_est, pw_pval = dc.mt.ulm(data=stat_mat, net=progeny[["source", "target", "weight"]], tmin=5)
    pw_rows = []
    for ct in cols_order:
        ps = pw_pval.loc[ct].to_numpy(dtype=np.float64)
        es = pw_est.loc[ct].to_numpy(dtype=np.float64)
        _, fdr, _, _ = multipletests(np.nan_to_num(ps, nan=1.0), method="fdr_bh")
        for pw_name, e, p, f in zip(pw_est.columns, es, ps, fdr):
            pw_rows.append({
                "celltype": ct, "pathway": pw_name,
                "ulm_score": round(float(e), 4), "p_val": float(p), "fdr": float(f),
            })
    pw_diff_df = pd.DataFrame(pw_rows).sort_values("p_val")
    pw_diff_df.to_csv(OUT_DIR / "06c_progeny_pathway_activity_Hemi_vs_Ctrl.csv", index=False, encoding="utf-8-sig")
    print(f"  PROGENy ULM: {len(pw_diff_df):,} pathway-lineage pairs | FDR<0.05 = {int((pw_diff_df['fdr']<0.05).sum())}", flush=True)

    # Step 5: Generate Fig 6C-1 & Fig 6C-2
    print("[5/5] Generating Fig 6C-1 & Fig 6C-2...", flush=True)
    # Fig 6C-1: Top-3 RSS TFs per L1 AUCell heatmap + 2x3 RSS rank scatter
    picked_tfs = []
    for ct in L1_ORDER:
        top_c = rss_df[ct].sort_values(ascending=False).index.tolist()
        added = 0
        for tf in top_c:
            if tf not in picked_tfs and tf in au_by_l1.index:
                picked_tfs.append(tf); added += 1
            if added >= 3:
                break
    hm_au = au_by_l1.loc[picked_tfs, L1_ORDER].to_numpy(dtype=np.float64)
    mu = hm_au.mean(axis=1, keepdims=True)
    sd = np.maximum(hm_au.std(axis=1, keepdims=True), 1e-6)
    z_au = np.clip((hm_au - mu) / sd, -2.0, 2.5)

    fig = plt.figure(figsize=(18.5, 13.8), facecolor="white")
    gs_o = gridspec.GridSpec(2, 1, height_ratios=[1.05, 1.25], hspace=0.30, left=0.12, right=0.96, top=0.93, bottom=0.06)

    ax_hm = fig.add_subplot(gs_o[0, 0])
    im = ax_hm.imshow(z_au.T, aspect="auto", cmap="RdBu_r", vmin=-2.0, vmax=2.5, interpolation="nearest")
    ax_hm.set_yticks(range(len(L1_ORDER)))
    ax_hm.set_yticklabels(L1_ORDER, fontsize=8.8, fontweight="bold")
    for tl, ct in zip(ax_hm.get_yticklabels(), L1_ORDER):
        tl.set_color(L1_PALETTE[ct])
    ax_hm.set_xticks(range(len(picked_tfs)))
    ax_hm.set_xticklabels(picked_tfs, rotation=52, ha="right", fontsize=7.8, fontweight="bold")
    cb = plt.colorbar(im, ax=ax_hm, fraction=0.018, pad=0.015)
    cb.set_label("AUCell Z-score", fontsize=8.8)
    ax_hm.set_title("A. Top-3 Lineage-Specific TF Regulons per L1 (CollecTRI AUCell Activity)", fontsize=12.0, fontweight="bold", pad=8)

    gs_r = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs_o[1, 0], wspace=0.28, hspace=0.38)
    for idx_r, ct in enumerate(RSS_SHOW_L1):
        ax = fig.add_subplot(gs_r[idx_r // 3, idx_r % 3])
        s = rss_df[ct].sort_values(ascending=False)
        ranks = np.arange(1, len(s) + 1)
        ax.scatter(ranks, s.to_numpy(), s=7, c="#9ca3af", alpha=0.65, linewidths=0)
        ax.scatter(ranks[:6], s.to_numpy()[:6], s=32, c=L1_PALETTE[ct], edgecolors="#111111", linewidths=0.5, zorder=4)
        for rk_i in range(min(6, len(s))):
            ax.text(ranks[rk_i] + len(s) * 0.03, float(s.iloc[rk_i]) - rk_i * (s.iloc[0] - s.iloc[min(20, len(s)-1)]) * 0.06,
                    str(s.index[rk_i]), fontsize=7.2, fontweight="bold", color=L1_PALETTE[ct], va="center")
        ax.set_title(f"{ct}", fontsize=10.2, fontweight="bold", color=L1_PALETTE[ct], pad=4)
        ax.set_xlabel("Regulon rank", fontsize=8.2)
        if idx_r % 3 == 0:
            ax.set_ylabel("RSS (1 - √JSD)", fontsize=8.5)
        ax.grid(alpha=0.22); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    fig.suptitle("Stage 6C: CollecTRI Regulon Activity & Specificity (AUCell + JSD RSS)",
                 fontsize=14.8, fontweight="bold", y=0.97)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"06c_regulon_heatmap_and_rss.{ext}", dpi=260 if ext == "png" else 300, facecolor="white")
    plt.close(fig)

    # Fig 6C-2: Differential TF regulons + 14 PROGENy pathways (pseudobulk ULM)
    tf_est_p = tf_est.T.reindex(columns=cols_order)
    tf_fdr_p = tf_diff_df.pivot(index="TF", columns="celltype", values="fdr").reindex(index=tf_est_p.index, columns=cols_order)
    tf_pv_p  = tf_pval.T.reindex(index=tf_est_p.index, columns=cols_order)

    max_abs_tf = tf_est_p.abs().max(axis=1).sort_values(ascending=False)
    show_tfs = list(dict.fromkeys(
        max_abs_tf.head(24).index.tolist() + [t for t in TRACK_TFS if t in tf_est_p.index]
    ))[:32]
    tf_mat = tf_est_p.loc[show_tfs].to_numpy(dtype=np.float64)
    tf_p_m = tf_pv_p.loc[show_tfs].to_numpy(dtype=np.float64)
    tf_f_m = tf_fdr_p.loc[show_tfs].to_numpy(dtype=np.float64)

    pw_mat = pw_est.T.reindex(columns=cols_order).to_numpy(dtype=np.float64)
    pw_names = pw_est.columns.tolist()
    pw_p_m = pw_pval.T.reindex(index=pw_names, columns=cols_order).to_numpy(dtype=np.float64)
    pw_f_m = pw_diff_df.pivot(index="pathway", columns="celltype", values="fdr").reindex(index=pw_names, columns=cols_order).to_numpy(dtype=np.float64)

    col_lbls = [c.replace("_", " ") for c in L1_ORDER] + ["Thal_Relay_Rnf220 (L2)"]
    fig, (ax_tf, ax_pw) = plt.subplots(1, 2, figsize=(20.0, 11.4), facecolor="white", gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.34})

    im1 = ax_tf.imshow(np.clip(tf_mat, -6.0, 6.0), aspect="auto", cmap="RdBu_r", vmin=-6.0, vmax=6.0, interpolation="nearest")
    ax_tf.set_yticks(range(len(show_tfs))); ax_tf.set_yticklabels(show_tfs, fontsize=8.0, fontweight="bold")
    ax_tf.set_xticks(range(len(cols_order))); ax_tf.set_xticklabels(col_lbls, rotation=42, ha="right", fontsize=8.0, fontweight="bold")
    ax_tf.axvline(len(L1_ORDER) - 0.5, color="#111111", lw=1.6)
    for r in range(tf_mat.shape[0]):
        for c in range(tf_mat.shape[1]):
            star = "**" if tf_f_m[r, c] < 0.05 else ("*" if tf_p_m[r, c] < 0.05 else "")
            if star:
                ax_tf.text(c, r, star, ha="center", va="center", fontsize=7.5, fontweight="bold",
                           color="white" if abs(tf_mat[r, c]) >= 3.2 else "#111111")
    cb1 = plt.colorbar(im1, ax=ax_tf, fraction=0.032, pad=0.02)
    cb1.set_label("ULM t-score (Hemi_M vs Control_M)", fontsize=8.6)
    ax_tf.set_title("A. Differential TF Regulon Activity (CollecTRI)\n(* p<0.05, ** FDR<0.05)", fontsize=11.4, fontweight="bold", pad=8)

    im2 = ax_pw.imshow(np.clip(pw_mat, -5.0, 5.0), aspect="auto", cmap="RdBu_r", vmin=-5.0, vmax=5.0, interpolation="nearest")
    ax_pw.set_yticks(range(len(pw_names))); ax_pw.set_yticklabels(pw_names, fontsize=9.2, fontweight="bold")
    ax_pw.set_xticks(range(len(cols_order))); ax_pw.set_xticklabels(col_lbls, rotation=42, ha="right", fontsize=8.0, fontweight="bold")
    ax_pw.axvline(len(L1_ORDER) - 0.5, color="#111111", lw=1.6)
    for r in range(pw_mat.shape[0]):
        for c in range(pw_mat.shape[1]):
            val = pw_mat[r, c]
            star = "**" if pw_f_m[r, c] < 0.05 else ("*" if pw_p_m[r, c] < 0.05 else "")
            if star:
                ax_pw.text(c, r, f"{val:+.1f}\n{star}", ha="center", va="center", fontsize=6.4, fontweight="bold",
                           color="white" if abs(val) >= 2.8 else "#111111")
    cb2 = plt.colorbar(im2, ax=ax_pw, fraction=0.032, pad=0.02)
    cb2.set_label("ULM t-score (Hemi_M vs Control_M)", fontsize=8.6)
    ax_pw.set_title("B. PROGENy 14 Signaling Pathways Activity\n(Pseudobulk edgeR signed_stat; * p<0.05, ** FDR<0.05)", fontsize=11.4, fontweight="bold", pad=8)

    fig.suptitle("Stage 6C: Replicate-Level Differential TF & Pathway Activity (Hemi_M vs Control_M)",
                 fontsize=14.6, fontweight="bold", y=0.975)
    fig.tight_layout(rect=[0, 0.01, 1, 0.945])
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"06c_differential_tf_and_progeny_Hemi_vs_Ctrl.{ext}", dpi=260 if ext == "png" else 300, facecolor="white")
    plt.close(fig)

    print(f"DONE Stage 6C regulon/RSS/PROGENy in {(time.time()-t0):.1f}s", flush=True)


if __name__ == "__main__":
    main()
