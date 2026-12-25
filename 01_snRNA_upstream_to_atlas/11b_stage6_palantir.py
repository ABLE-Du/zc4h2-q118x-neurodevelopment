"""Stage 6B: Cortical Neurogenesis Pseudotime Trajectory (Palantir 1.4.6)
on ALL cortical continuum nuclei (~28.5k) with dynamic gene cascade & group trend comparison."""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import palantir
import scanpy as sc
from scipy.ndimage import gaussian_filter1d
from scipy.stats import ks_2samp, spearmanr


IN_H5AD = Path(r"D:\ZC4H2_Analysis\downstream\04_annotated_all7.h5ad")
OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results\stage6_advanced")

CORTICAL_L2 = [
    "Radial_Glia_NSC",
    "ExN_IPC_Migrating",
    "ExN_Pallial_Immature",
    "ExN_Limbic_Migrating",
    "ExN_Subplate_Nts",
    "ExN_L6_CT",
    "ExN_L5_6_SCPN",
    "ExN_Callosal_IT",
    "ExN_L2_3_IT",
    "ExN_L2_4_IT_Mef2c",
]
L2_PALETTE = {
    "Radial_Glia_NSC":      "#15803d",
    "ExN_IPC_Migrating":    "#22c55e",
    "ExN_Pallial_Immature": "#84cc16",
    "ExN_Limbic_Migrating": "#eab308",
    "ExN_Subplate_Nts":     "#f97316",
    "ExN_L6_CT":            "#dc2626",
    "ExN_L5_6_SCPN":        "#9333ea",
    "ExN_Callosal_IT":      "#06b6d4",
    "ExN_L2_3_IT":          "#2563eb",
    "ExN_L2_4_IT_Mef2c":    "#1e3a8a",
}
SAMPLE_ORDER = [
    "ZC4H2_WT_1", "WT_1", "ZC4H2_WT_2",
    "ZC4H2_hemi_2", "ZC4H2_hemi_3",
    "ZC4H2_hete_1", "ZC4H2_hete_2",
]
GROUP_ORDER = ["Control_M", "Hete_F", "Hemi_M"]
GROUP_COL = {"Control_M": "#2563eb", "Hete_F": "#7c3aed", "Hemi_M": "#dc2626"}
TREND_GENES = ["Satb2", "Bcl11b", "Mef2c", "Igfbpl1", "Zkscan3", "Cend1", "Unc5d", "Elfn1"]


def pick_root_cell(sub: sc.AnnData) -> str:
    root_markers = [g for g in ["Slc1a3", "Fabp7", "Pax6", "Gli3", "Top2a", "Mki67"] if g in sub.var_names]
    rg_mask = (sub.obs["celltype_L2"].astype(str) == "Radial_Glia_NSC").to_numpy()
    rg_names = sub.obs_names[rg_mask]
    X_rg = sub[rg_mask, root_markers].X
    X_rg = X_rg.toarray() if hasattr(X_rg, "toarray") else np.asarray(X_rg)
    mu = X_rg.mean(axis=0, keepdims=True)
    sd = np.maximum(X_rg.std(axis=0, keepdims=True), 1e-6)
    zsum = ((X_rg - mu) / sd).sum(axis=1)
    best_i = int(np.argmax(zsum))
    root_id = str(rg_names[best_i])
    sample_id = str(sub.obs.loc[root_id, "sample_id"])
    print(f"  Selected root cell: {root_id} (sample={sample_id}, zsum={zsum[best_i]:.2f})", flush=True)
    expr_str = ", ".join(f"{g}={X_rg[best_i, j]:.2f}" for j, g in enumerate(root_markers))
    print(f"  Root marker expr (log1p): {expr_str}", flush=True)
    return root_id


def binned_smooth_curve(x_vals: np.ndarray, pt: np.ndarray, edges: np.ndarray, sigma: float = 1.6) -> np.ndarray:
    n_bins = len(edges) - 1
    out = np.full(n_bins, np.nan, dtype=np.float64)
    idx = np.clip(np.digitize(pt, edges) - 1, 0, n_bins - 1)
    for b in range(n_bins):
        mk = idx == b
        if mk.any():
            out[b] = float(np.mean(x_vals[mk]))
    # Linearly interpolate any empty bins before smoothing
    valid = ~np.isnan(out)
    if valid.sum() >= 2:
        out = np.interp(np.arange(n_bins), np.flatnonzero(valid), out[valid])
        out = gaussian_filter1d(out, sigma=sigma)
    elif valid.sum() == 1:
        out[:] = out[valid][0]
    else:
        out[:] = 0.0
    return out


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[1/5] Loading {IN_H5AD}...", flush=True)
    adata = sc.read_h5ad(IN_H5AD)
    mask_c = adata.obs["celltype_L2"].astype(str).isin(CORTICAL_L2).to_numpy()
    sub = adata[mask_c, :].copy()
    del adata
    sub.obs["celltype_L2"] = pd.Categorical(
        sub.obs["celltype_L2"].astype(str), categories=CORTICAL_L2, ordered=True
    )
    print(f"  Full cortical continuum: {sub.shape}", flush=True)

    print("[2/5] Computing cortical UMAP, diffusion maps & Palantir pseudotime...", flush=True)
    sc.pp.neighbors(sub, use_rep="X_scVI", n_neighbors=30)
    sc.tl.umap(sub, min_dist=0.35, random_state=42)
    root_cell = pick_root_cell(sub)

    palantir.utils.run_diffusion_maps(sub, n_components=10, knn=30, pca_key="X_scVI", seed=42)
    palantir.utils.determine_multiscale_space(sub)
    palantir.core.run_palantir(
        sub, early_cell=root_cell, knn=30, num_waypoints=1200,
        n_jobs=-1, use_early_cell_as_start=True, seed=42,
    )

    pt = sub.obs["palantir_pseudotime"].to_numpy(dtype=np.float64)
    ent = sub.obs["palantir_entropy"].to_numpy(dtype=np.float64)
    # Direction sanity check
    for l2 in ["Radial_Glia_NSC", "ExN_IPC_Migrating", "ExN_Pallial_Immature", "ExN_L6_CT", "ExN_L2_3_IT", "ExN_L2_4_IT_Mef2c"]:
        mk = (sub.obs["celltype_L2"].astype(str) == l2).to_numpy()
        print(f"    mean_pt {l2:22s}: {np.nanmean(pt[mk]):.3f} (med={np.nanmedian(pt[mk]):.3f}, n={int(mk.sum())})", flush=True)

    # Step 3: Export cell scores & group summary
    print("[3/5] Exporting Palantir cell scores & group summary...", flush=True)
    cell_df = pd.DataFrame({
        "cell_id": sub.obs_names.astype(str),
        "sample_id": sub.obs["sample_id"].astype(str).to_numpy(),
        "group_clean": sub.obs["group_clean"].astype(str).to_numpy(),
        "celltype_L2": sub.obs["celltype_L2"].astype(str).to_numpy(),
        "palantir_pseudotime": np.round(pt, 5),
        "palantir_entropy": np.round(ent, 5),
        "umap_ctx_1": np.round(sub.obsm["X_umap"][:, 0], 4),
        "umap_ctx_2": np.round(sub.obsm["X_umap"][:, 1], 4),
    })
    if "palantir_fate_probabilities" in sub.obsm:
        fp = sub.obsm["palantir_fate_probabilities"]
        if isinstance(fp, pd.DataFrame):
            for cn in fp.columns:
                cell_df[f"fate_{cn}"] = np.round(fp[cn].to_numpy(), 4)
    cell_df.to_csv(OUT_DIR / "06b_palantir_pseudotime_cell_scores.csv", index=False, encoding="utf-8-sig")

    sum_rows = []
    # Overall & per-L2 sample summaries
    for l2_tag in ["ALL_CORTICAL"] + CORTICAL_L2:
        df_l = cell_df if l2_tag == "ALL_CORTICAL" else cell_df[cell_df["celltype_L2"] == l2_tag]
        for s in SAMPLE_ORDER:
            ds = df_l[df_l["sample_id"] == s]
            if ds.empty:
                continue
            vals = ds["palantir_pseudotime"].to_numpy()
            ev = ds["palantir_entropy"].to_numpy()
            sum_rows.append({
                "celltype_L2": l2_tag,
                "sample_id": s,
                "group_clean": ds["group_clean"].iloc[0],
                "n_cells": int(len(ds)),
                "median_pt": round(float(np.nanmedian(vals)), 4),
                "iqr_pt": round(float(np.nanpercentile(vals, 75) - np.nanpercentile(vals, 25)), 4),
                "mean_pt": round(float(np.nanmean(vals)), 4),
                "median_entropy": round(float(np.nanmedian(ev)), 4),
                "ks_stat_Hemi_vs_Ctrl": np.nan,
                "ks_pval_Hemi_vs_Ctrl": np.nan,
            })
        # Pooled KS test (reference only!)
        vc = df_l[df_l["group_clean"] == "Control_M"]["palantir_pseudotime"].dropna().to_numpy()
        vh = df_l[df_l["group_clean"] == "Hemi_M"]["palantir_pseudotime"].dropna().to_numpy()
        if len(vc) > 10 and len(vh) > 10:
            ks_s, ks_p = ks_2samp(vh, vc)
            sum_rows.append({
                "celltype_L2": l2_tag,
                "sample_id": "GROUP_DELTA_Hemi_vs_Ctrl",
                "group_clean": "Hemi_minus_Ctrl",
                "n_cells": int(len(vc) + len(vh)),
                "median_pt": round(float(np.median(vh) - np.median(vc)), 4),
                "iqr_pt": np.nan,
                "mean_pt": round(float(np.mean(vh) - np.mean(vc)), 4),
                "median_entropy": round(float(
                    df_l[df_l["group_clean"] == "Hemi_M"]["palantir_entropy"].median()
                    - df_l[df_l["group_clean"] == "Control_M"]["palantir_entropy"].median()
                ), 4),
                "ks_stat_Hemi_vs_Ctrl": round(float(ks_s), 4),
                "ks_pval_Hemi_vs_Ctrl": float(ks_p),
            })
    pd.DataFrame(sum_rows).to_csv(OUT_DIR / "06b_palantir_group_summary.csv", index=False, encoding="utf-8-sig")

    # Step 4: Dynamic genes along 50 pseudotime bins & Hemi_M vs Control_M divergence
    print("[4/5] Computing dynamic pseudotime genes & group divergence...", flush=True)
    # Restrict candidate genes to top 3000 HVGs + trend/key genes + expressed > 3% of cortical cells
    X_full = sub.X
    n_det = np.asarray((X_full > 0).sum(axis=0)).ravel()
    cand_mask = (n_det >= int(0.03 * sub.n_obs))
    if "highly_variable" in sub.var.columns:
        cand_mask = cand_mask & (sub.var["highly_variable"].to_numpy() | sub.var_names.isin(TREND_GENES + ["Notch1", "Tle4", "Cux2", "Rorb", "Slc1a3", "Pax6", "Eomes", "Tbr1", "Rnf220", "Zc4h2"]))
    cand_genes = sub.var_names[cand_mask].tolist()
    print(f"  Candidate dynamic genes evaluated: {len(cand_genes)}", flush=True)

    # Use stratified 6,000 cells for fast exact Spearman correlation across Ctrl+Hemi
    rng = np.random.default_rng(42)
    ch_idx = np.flatnonzero(sub.obs["group_clean"].astype(str).isin(["Control_M", "Hemi_M"]).to_numpy())
    sp_idx = rng.choice(ch_idx, size=min(6000, len(ch_idx)), replace=False)
    X_sp = sub[sp_idx, cand_genes].X
    X_sp = X_sp.toarray() if hasattr(X_sp, "toarray") else np.asarray(X_sp)
    pt_sp = pt[sp_idx]

    # Fast vectorized rank-Pearson == Spearman
    pt_rank = pd.Series(pt_sp).rank().to_numpy()
    pt_rank = (pt_rank - pt_rank.mean()) / np.maximum(pt_rank.std(), 1e-8)
    dyn_rows = []
    edges = np.linspace(0.0, 1.0, 51)
    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    ctrl_mk = (sub.obs["group_clean"].astype(str) == "Control_M").to_numpy()
    hemi_mk = (sub.obs["group_clean"].astype(str) == "Hemi_M").to_numpy()
    hete_mk = (sub.obs["group_clean"].astype(str) == "Hete_F").to_numpy()

    for j, g in enumerate(cand_genes):
        vals = X_sp[:, j]
        if np.std(vals) < 1e-6:
            continue
        r, p = spearmanr(vals, pt_sp)
        if np.isnan(r):
            continue
        dyn_rows.append((g, float(r), abs(float(r)), float(p), j))
    dyn_rows.sort(key=lambda t: t[2], reverse=True)

    top_n = 300
    keep_dyn = dyn_rows[:top_n]
    keep_gene_names = [t[0] for t in keep_dyn]
    # Also ensure TREND_GENES computed for plots
    all_plot_genes = list(dict.fromkeys(keep_gene_names + [g for g in TREND_GENES if g in sub.var_names]))
    X_dyn = sub[:, all_plot_genes].X
    X_dyn = X_dyn.toarray() if hasattr(X_dyn, "toarray") else np.asarray(X_dyn)
    g_to_col = {g: i for i, g in enumerate(all_plot_genes)}

    dyn_out_rows = []
    all_curves_hm = {}
    ctrl_curves, hemi_curves, hete_curves = {}, {}, {}
    for g, r, abs_r, pv, _ in keep_dyn:
        col_i = g_to_col[g]
        c_all  = binned_smooth_curve(X_dyn[:, col_i], pt, edges)
        c_ctrl = binned_smooth_curve(X_dyn[ctrl_mk, col_i], pt[ctrl_mk], edges)
        c_hemi = binned_smooth_curve(X_dyn[hemi_mk, col_i], pt[hemi_mk], edges)
        all_curves_hm[g] = c_all
        ctrl_curves[g] = c_ctrl
        hemi_curves[g] = c_hemi
        peak_pt = float(bin_centers[int(np.argmax(c_all))])
        diff_auc = float(np.mean(c_hemi - c_ctrl))
        abs_diff = float(np.mean(np.abs(c_hemi - c_ctrl)))
        dyn_out_rows.append({
            "gene": g,
            "spearman_r_pt": round(r, 4),
            "abs_r_pt": round(abs_r, 4),
            "p_val": pv,
            "peak_pt": round(peak_pt, 3),
            "hemi_minus_ctrl_mean_diff": round(diff_auc, 4),
            "mean_abs_diff": round(abs_diff, 4),
        })
    dyn_df = pd.DataFrame(dyn_out_rows)
    dyn_df.to_csv(OUT_DIR / "06b_palantir_dynamic_genes.csv", index=False, encoding="utf-8-sig")

    for g in TREND_GENES:
        if g not in sub.var_names:
            continue
        col_i = g_to_col[g]
        ctrl_curves[g] = binned_smooth_curve(X_dyn[ctrl_mk, col_i], pt[ctrl_mk], edges)
        hemi_curves[g] = binned_smooth_curve(X_dyn[hemi_mk, col_i], pt[hemi_mk], edges)
        hete_curves[g] = binned_smooth_curve(X_dyn[hete_mk, col_i], pt[hete_mk], edges)

    # Step 5: Generate Fig 6B-1 & Fig 6B-2
    print("[5/5] Generating Fig 6B-1 & Fig 6B-2...", flush=True)
    umap = sub.obsm["X_umap"]
    root_idx = sub.obs_names.get_loc(root_cell)

    # Fig 6B-1: 2x2 trajectory & group shift
    fig, axes = plt.subplots(2, 2, figsize=(16.2, 12.6), facecolor="white")
    sc1 = axes[0, 0].scatter(umap[:, 0], umap[:, 1], c=pt, cmap="plasma", s=2.2, alpha=0.82, linewidths=0, rasterized=True)
    axes[0, 0].scatter(umap[root_idx, 0], umap[root_idx, 1], c="#00ff00", s=210, marker="*", edgecolors="#111111", linewidths=1.0, zorder=5, label="Root (Radial_Glia_NSC)")
    cb1 = plt.colorbar(sc1, ax=axes[0, 0], fraction=0.042, pad=0.02); cb1.set_label("Pseudotime", fontsize=8.5)
    axes[0, 0].legend(loc="best", fontsize=8.2, frameon=True, facecolor="white")
    axes[0, 0].set_title(f"A. Palantir Pseudotime (n = {sub.n_obs:,} cortical nuclei)", fontsize=11.5, fontweight="bold", pad=6)
    axes[0, 0].set_xticks([]); axes[0, 0].set_yticks([])

    sc2 = axes[0, 1].scatter(umap[:, 0], umap[:, 1], c=ent, cmap="viridis", s=2.2, alpha=0.82, linewidths=0, rasterized=True)
    cb2 = plt.colorbar(sc2, ax=axes[0, 1], fraction=0.042, pad=0.02); cb2.set_label("Entropy", fontsize=8.5)
    axes[0, 1].set_title("B. Differentiation Entropy (Fate Plasticity)", fontsize=11.5, fontweight="bold", pad=6)
    axes[0, 1].set_xticks([]); axes[0, 1].set_yticks([])

    # C. Pseudotime density distribution (group solid + per-sample dashed)
    ax_c = axes[1, 0]
    from scipy.stats import gaussian_kde
    grid_x = np.linspace(0, 1, 200)
    for grp in GROUP_ORDER:
        vals_g = cell_df.loc[cell_df["group_clean"] == grp, "palantir_pseudotime"].dropna().to_numpy()
        kde_g = gaussian_kde(vals_g, bw_method=0.14)
        ax_c.plot(grid_x, kde_g(grid_x), color=GROUP_COL[grp], lw=2.6, label=f"{grp} (med={np.median(vals_g):.2f})")
        for s in cell_df.loc[cell_df["group_clean"] == grp, "sample_id"].unique():
            vs = cell_df.loc[cell_df["sample_id"] == s, "palantir_pseudotime"].dropna().to_numpy()
            if len(vs) > 20:
                ax_c.plot(grid_x, gaussian_kde(vs, bw_method=0.16)(grid_x),
                          color=GROUP_COL[grp], lw=0.9, ls="--", alpha=0.48)
    ax_c.set_xlabel("Palantir pseudotime", fontsize=10.0, fontweight="bold")
    ax_c.set_ylabel("Cell density", fontsize=10.0, fontweight="bold")
    ax_c.set_title("C. Cortical Pseudotime Density\n(Solid = group mean; Dashed = individual samples)", fontsize=11.2, fontweight="bold", pad=6)
    ax_c.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
    ax_c.grid(alpha=0.22); ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

    # D. Per-sample median pseudotime by L2 subtype
    ax_d = axes[1, 1]
    sdf_all = pd.DataFrame(sum_rows)
    sdf_l2 = sdf_all[(sdf_all["celltype_L2"].isin(CORTICAL_L2)) & (sdf_all["sample_id"].isin(SAMPLE_ORDER))]
    offsets = {"Control_M": -0.22, "Hete_F": 0.0, "Hemi_M": 0.22}
    markers = {"Control_M": "o", "Hete_F": "D", "Hemi_M": "s"}
    for grp in GROUP_ORDER:
        gdf = sdf_l2[sdf_l2["group_clean"] == grp]
        for yi, l2 in enumerate(CORTICAL_L2):
            vals = gdf[gdf["celltype_L2"] == l2]["median_pt"].to_numpy()
            if len(vals) == 0:
                continue
            ax_d.scatter(vals, np.full_like(vals, yi + offsets[grp], dtype=float),
                         c=GROUP_COL[grp], marker=markers[grp], s=48, edgecolors="#111111", linewidths=0.45, alpha=0.92, zorder=3)
            ax_d.plot([np.mean(vals), np.mean(vals)], [yi + offsets[grp] - 0.09, yi + offsets[grp] + 0.09],
                      color=GROUP_COL[grp], lw=2.3, zorder=4)
    from matplotlib.lines import Line2D
    lh = [Line2D([0], [0], marker=markers[g], color="w", label=g, markerfacecolor=GROUP_COL[g], markeredgecolor="#111111", markersize=7.5) for g in GROUP_ORDER]
    ax_d.legend(handles=lh, loc="lower right", fontsize=8.5, frameon=True, facecolor="white")
    ax_d.set_yticks(range(len(CORTICAL_L2)))
    ax_d.set_yticklabels(CORTICAL_L2, fontsize=8.4, fontweight="bold")
    ax_d.invert_yaxis()
    ax_d.set_xlabel("Per-sample median Palantir pseudotime", fontsize=9.8, fontweight="bold")
    ax_d.set_title("D. Sample-Level Pseudotime Progression by Stage", fontsize=11.2, fontweight="bold", pad=6)
    ax_d.grid(axis="x", alpha=0.22); ax_d.spines["top"].set_visible(False); ax_d.spines["right"].set_visible(False)

    fig.suptitle("Stage 6B: Cortical Neurogenesis Pseudotime Trajectory (Palantir)", fontsize=15.0, fontweight="bold", y=0.975)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"06b_palantir_trajectory_and_group_shift.{ext}", dpi=260 if ext == "png" else 300, facecolor="white")
    plt.close(fig)

    # Fig 6B-2: Top 40 dynamic gene heatmap + 2x4 Control vs Hemi vs Hete trend curves
    top40 = dyn_df.head(40).sort_values("peak_pt")["gene"].tolist()
    hm_mat = np.vstack([all_curves_hm[g] for g in top40])
    mu = hm_mat.mean(axis=1, keepdims=True)
    sd = np.maximum(hm_mat.std(axis=1, keepdims=True), 1e-6)
    z_hm = np.clip((hm_mat - mu) / sd, -2.0, 2.2)

    fig = plt.figure(figsize=(17.5, 13.8), facecolor="white")
    gs_o = gridspec.GridSpec(2, 1, height_ratios=[1.22, 0.98], hspace=0.26, left=0.09, right=0.97, top=0.93, bottom=0.06)

    ax_hm = fig.add_subplot(gs_o[0, 0])
    im = ax_hm.imshow(z_hm, aspect="auto", cmap="RdYlBu_r", vmin=-1.9, vmax=2.1, interpolation="nearest")
    ax_hm.set_yticks(range(len(top40)))
    ax_hm.set_yticklabels(top40, fontsize=7.6, fontweight="bold")
    ax_hm.set_xticks([0, 12, 24, 36, 49])
    ax_hm.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"], fontsize=8.8)
    ax_hm.set_xlabel("Palantir pseudotime (50 smoothed bins)", fontsize=9.8, fontweight="bold")
    cb = plt.colorbar(im, ax=ax_hm, fraction=0.018, pad=0.015)
    cb.set_label("Row Z-score", fontsize=8.8)
    ax_hm.set_title("A. Top 40 Dynamic Cortical Neurogenesis Genes Ordered by Peak Pseudotime", fontsize=12.0, fontweight="bold", pad=8)

    gs_t = gridspec.GridSpecFromSubplotSpec(2, 4, subplot_spec=gs_o[1, 0], wspace=0.26, hspace=0.38)
    t_avail = [g for g in TREND_GENES if g in ctrl_curves][:8]
    for i, g in enumerate(t_avail):
        ax = fig.add_subplot(gs_t[i // 4, i % 4])
        ax.plot(bin_centers, ctrl_curves[g], color=GROUP_COL["Control_M"], lw=2.2, label="Control_M")
        ax.plot(bin_centers, hete_curves[g], color=GROUP_COL["Hete_F"],    lw=1.8, ls="--", label="Hete_F")
        ax.plot(bin_centers, hemi_curves[g], color=GROUP_COL["Hemi_M"],    lw=2.2, label="Hemi_M")
        ax.set_title(g, fontsize=10.5, fontweight="bold", pad=4)
        ax.set_xlabel("Pseudotime", fontsize=8.2)
        if i % 4 == 0:
            ax.set_ylabel("Mean log1p expr", fontsize=8.5)
        ax.grid(alpha=0.22); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        if i == 0:
            ax.legend(loc="best", fontsize=7.6, frameon=True, facecolor="white")

    fig.suptitle("Stage 6B: Dynamic Gene Cascade & Key ZC4H2/Thesis Gene Trends Along Pseudotime",
                 fontsize=14.5, fontweight="bold", y=0.97)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"06b_palantir_dynamic_gene_heatmap.{ext}", dpi=260 if ext == "png" else 300, facecolor="white")
    plt.close(fig)

    print(f"DONE Stage 6B Palantir in {(time.time()-t0):.1f}s", flush=True)


if __name__ == "__main__":
    main()
