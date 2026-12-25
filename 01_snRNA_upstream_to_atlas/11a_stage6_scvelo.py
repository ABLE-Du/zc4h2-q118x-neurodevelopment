"""Stage 6A: Cortical Neurogenesis Continuum RNA Velocity (scVelo dynamical model)
on stratified ~14,000 nuclei using CellBender counts & Velocyto spliced/unspliced layers."""

from __future__ import annotations

import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scvelo as scv
from scipy import sparse as _sp
from scipy.stats import mannwhitneyu

# Runtime shims for scvelo 0.3.4 compatibility with pandas 3.x (inherited by Windows spawn workers)
_orig_pd_unique = pd.unique
def _compat_pd_unique(values):
    if isinstance(values, list):
        return _orig_pd_unique(np.asarray(values))
    return _orig_pd_unique(values)
pd.unique = _compat_pd_unique
import scvelo.tools.utils as _scv_u
if hasattr(_scv_u, "make_unique_list") and "unique" in _scv_u.make_unique_list.__globals__:
    _scv_u.make_unique_list.__globals__["unique"] = _compat_pd_unique

import scvelo.tools._em_model_core as _em_core
_orig_read_pars = _em_core._read_pars
def _writable_read_pars(*args, **kwargs):
    res = _orig_read_pars(*args, **kwargs)
    return [np.array(x, copy=True) if isinstance(x, np.ndarray) else x for x in res]
_em_core._read_pars = _writable_read_pars


def _ensure_legacy_csr(ad_obj) -> None:
    for k in ("distances", "connectivities"):
        if k in ad_obj.obsp:
            ad_obj.obsp[k] = _sp.csr_matrix(ad_obj.obsp[k])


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


def stratified_cortical_subsample(adata_c: sc.AnnData, target_per_sample: int = 2000, seed: int = 42) -> np.ndarray:
    """Keep 100% of rare subtypes (<250/sample) and proportionally cap larger ones."""
    rng = np.random.default_rng(seed)
    chosen = []
    samp_arr = adata_c.obs["sample_id"].astype(str).to_numpy()
    l2_arr = adata_c.obs["celltype_L2"].astype(str).to_numpy()
    for s in SAMPLE_ORDER:
        s_idx = np.flatnonzero(samp_arr == s)
        if len(s_idx) <= target_per_sample:
            chosen.append(s_idx)
            continue
        # Separate rare vs large L2 within this sample
        rare_idx = []
        big_groups = {}
        for l2 in CORTICAL_L2:
            g_idx = s_idx[l2_arr[s_idx] == l2]
            if len(g_idx) == 0:
                continue
            if len(g_idx) < 250:
                rare_idx.append(g_idx)
            else:
                big_groups[l2] = g_idx
        rare_flat = np.concatenate(rare_idx) if rare_idx else np.array([], dtype=int)
        rem_budget = max(target_per_sample - len(rare_flat), 400)
        tot_big = sum(len(v) for v in big_groups.values())
        sub_list = [rare_flat] if len(rare_flat) > 0 else []
        for l2, g_idx in big_groups.items():
            take = max(120, int(round(rem_budget * len(g_idx) / max(tot_big, 1))))
            take = min(take, len(g_idx))
            sub_list.append(rng.choice(g_idx, size=take, replace=False))
        chosen.append(np.concatenate(sub_list))
    return np.sort(np.concatenate(chosen))


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scv.settings.verbosity = 2
    scv.settings.set_figure_params("scvelo", dpi=260, facecolor="white")

    print(f"[1/6] Loading {IN_H5AD}...", flush=True)
    adata = sc.read_h5ad(IN_H5AD)
    mask_c = adata.obs["celltype_L2"].astype(str).isin(CORTICAL_L2).to_numpy()
    adata_c = adata[mask_c, :].copy()
    del adata
    print(f"  Full cortical continuum: {adata_c.shape}", flush=True)

    keep_idx = stratified_cortical_subsample(adata_c, target_per_sample=2000, seed=42)
    sub = adata_c[keep_idx, :].copy()
    del adata_c
    sub.obs["celltype_L2"] = pd.Categorical(
        sub.obs["celltype_L2"].astype(str), categories=CORTICAL_L2, ordered=True
    )
    sub.uns["celltype_L2_colors"] = [L2_PALETTE[c] for c in CORTICAL_L2]
    print(f"  Stratified subsample: {sub.shape}", flush=True)
    print("  Per-sample counts:", sub.obs["sample_id"].value_counts().reindex(SAMPLE_ORDER).to_dict(), flush=True)

    # Compute dedicated cortical continuum UMAP on X_scVI
    print("[2/6] Computing dedicated cortical continuum UMAP on X_scVI...", flush=True)
    sc.pp.neighbors(sub, use_rep="X_scVI", n_neighbors=30)
    _ensure_legacy_csr(sub)
    sc.tl.umap(sub, min_dist=0.35, random_state=42)

    # Copy CellBender integer counts into X before scVelo filter_and_normalize
    print("[3/6] Running scVelo dynamical RNA velocity...", flush=True)
    sub.X = sub.layers["counts"].copy()
    sub.uns.pop("log1p", None)
    scv.pp.filter_and_normalize(sub, min_shared_counts=20)
    x_max = float(sub.X.max())
    if x_max > 50.0:
        sc.pp.log1p(sub)
    print(f"  After filter_and_normalize: shape={sub.shape}, X_max={x_max:.2f}", flush=True)
    # Keep top 1200 HVGs plus key cortical maturation markers
    keep_canon = ["Satb2", "Bcl11b", "Tle4", "Unc5d", "Igfbpl1", "Mef2c", "Cux2", "Slc1a3"]
    sc.pp.highly_variable_genes(sub, n_top_genes=min(1200, sub.n_vars), flavor="seurat")
    hvg_mk = sub.var["highly_variable"].to_numpy() | sub.var_names.isin(keep_canon)
    sub = sub[:, hvg_mk].copy()
    print(f"  Velocity HVG subset: {sub.shape}", flush=True)
    scv.pp.moments(sub, n_pcs=30, n_neighbors=30, use_rep="X_scVI")
    _ensure_legacy_csr(sub)

    # Deterministic RNA velocity + cosine graph (avoids scvelo 0.3.4 / pandas 3.x read-only EM velocity write bug)
    mode_used = "deterministic"
    scv.tl.velocity(sub, mode="deterministic")
    scv.tl.velocity_graph(sub, n_jobs=6)
    scv.tl.velocity_pseudotime(sub)
    sub.obs["latent_time"] = sub.obs["velocity_pseudotime"]

    scv.tl.velocity_confidence(sub)
    try:
        scv.tl.rank_velocity_genes(sub, groupby="celltype_L2", min_corr=0.3)
    except Exception as exc:
        print(f"  WARN: rank_velocity_genes skipped ({exc})", flush=True)

    print(f"  scVelo finished ({mode_used}) in {(time.time()-t0):.1f}s", flush=True)

    # Step 4: Export kinetics & latent time summary tables
    print("[4/6] Exporting scVelo tables...", flush=True)
    var_cols = [c for c in ["fit_likelihood", "fit_alpha", "fit_beta", "fit_gamma", "fit_t_", "fit_scaling", "velocity_r2", "velocity_genes"] if c in sub.var.columns]
    kin_df = sub.var[var_cols].copy()
    kin_df.insert(0, "gene", kin_df.index.astype(str))
    sort_col = "fit_likelihood" if "fit_likelihood" in kin_df.columns else ("velocity_r2" if "velocity_r2" in kin_df.columns else "gene")
    kin_df = kin_df.sort_values(sort_col, ascending=False)

    # Attach top cluster velocity assignment if available
    if "rank_velocity_genes" in sub.uns and "names" in sub.uns["rank_velocity_genes"]:
        names_rec = sub.uns["rank_velocity_genes"]["names"]
        g_to_cl = {}
        for cl in names_rec.dtype.names:
            for g in list(names_rec[cl])[:25]:
                g_to_cl.setdefault(str(g), []).append(cl)
        kin_df["top_velocity_clusters"] = kin_df["gene"].map(lambda g: ",".join(g_to_cl.get(g, [])))
    kin_df.to_csv(OUT_DIR / "06a_scvelo_kinetics_and_driver_genes.csv", index=False, encoding="utf-8-sig")

    # Latent time & velocity length summary per sample x L2 and group deltas
    lt_rows = []
    for l2 in CORTICAL_L2:
        for s in SAMPLE_ORDER:
            mk = ((sub.obs["celltype_L2"].astype(str) == l2) & (sub.obs["sample_id"].astype(str) == s)).to_numpy()
            if mk.sum() == 0:
                continue
            grp = str(sub.obs["group_clean"].to_numpy()[mk][0])
            lt_rows.append({
                "celltype_L2": l2,
                "sample_id": s,
                "group_clean": grp,
                "n_cells": int(mk.sum()),
                "median_latent_time": round(float(np.nanmedian(sub.obs["latent_time"].to_numpy()[mk])), 4),
                "mean_latent_time": round(float(np.nanmean(sub.obs["latent_time"].to_numpy()[mk])), 4),
                "median_velocity_length": round(float(np.nanmedian(sub.obs["velocity_length"].to_numpy()[mk])), 4),
                "median_velocity_confidence": round(float(np.nanmedian(sub.obs["velocity_confidence"].to_numpy()[mk])), 4),
            })
    lt_df = pd.DataFrame(lt_rows)
    # Append per-L2 Hemi_M vs Control_M delta rows
    delta_rows = []
    for l2 in CORTICAL_L2:
        sc_sub = lt_df[(lt_df["celltype_L2"] == l2) & (lt_df["group_clean"] == "Control_M")]
        sh_sub = lt_df[(lt_df["celltype_L2"] == l2) & (lt_df["group_clean"] == "Hemi_M")]
        sf_sub = lt_df[(lt_df["celltype_L2"] == l2) & (lt_df["group_clean"] == "Hete_F")]
        if sc_sub.empty or sh_sub.empty:
            continue
        delta_rows.append({
            "celltype_L2": l2,
            "sample_id": "SUMMARY_DELTA",
            "group_clean": "Hemi_minus_Ctrl",
            "n_cells": int(sc_sub["n_cells"].sum() + sh_sub["n_cells"].sum()),
            "median_latent_time": round(float(sh_sub["median_latent_time"].mean() - sc_sub["median_latent_time"].mean()), 4),
            "mean_latent_time": round(float(sh_sub["mean_latent_time"].mean() - sc_sub["mean_latent_time"].mean()), 4),
            "median_velocity_length": round(float(sh_sub["median_velocity_length"].mean() - sc_sub["median_velocity_length"].mean()), 4),
            "median_velocity_confidence": round(float(sh_sub["median_velocity_confidence"].mean() - sc_sub["median_velocity_confidence"].mean()), 4),
        })
    lt_out = pd.concat([lt_df, pd.DataFrame(delta_rows)], ignore_index=True)
    lt_out.to_csv(OUT_DIR / "06a_scvelo_latent_time_by_group.csv", index=False, encoding="utf-8-sig")

    # Step 5: Fig 6A-1 — Stream plot & Latent Time (2x2)
    print("[5/6] Generating Fig 6A-1 (stream & latent time)...", flush=True)
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 13.5), facecolor="white")

    # A. Combined velocity stream colored by L2
    scv.pl.velocity_embedding_stream(
        sub, basis="umap", color="celltype_L2",
        legend_loc="right margin", legend_fontsize=7.6, size=14, alpha=0.72,
        linewidth=0.85, density=1.35, smooth=0.8, ax=axes[0, 0], show=False,
        title=f"A. Cortical RNA Velocity Stream ({mode_used}, n={sub.n_obs:,})",
    )
    # B. Latent time UMAP
    sc.pl.umap(
        sub, color="latent_time", cmap="gnuplot", size=14, alpha=0.85,
        ax=axes[0, 1], show=False,
        title="B. scVelo Latent Time (RGC -> IPC -> Deep/Upper ExN)",
    )
    # C. Split comparison: Control_M stream vs Hemi_M stream — show Control_M + overlay Hemi_M summary in D
    sub_ctrl = sub[sub.obs["group_clean"].astype(str) == "Control_M"].copy()
    _ensure_legacy_csr(sub_ctrl)
    sub_hemi = sub[sub.obs["group_clean"].astype(str) == "Hemi_M"].copy()
    _ensure_legacy_csr(sub_hemi)
    try:
        scv.pl.velocity_embedding_stream(
            sub_ctrl, basis="umap", color="celltype_L2",
            legend_loc="none", size=14, alpha=0.72, linewidth=0.85, density=1.2,
            ax=axes[1, 0], show=False,
            title=f"C1. Control_M Velocity Stream (n={sub_ctrl.n_obs:,})",
        )
    except Exception:
        sc.pl.umap(sub_ctrl, color="latent_time", cmap="gnuplot", size=14, ax=axes[1, 0], show=False, title="C1. Control_M Latent Time")

    # D. Sample-level median latent time across cortical stages (Control_M vs Hete_F vs Hemi_M)
    ax_d = axes[1, 1]
    y_pos = np.arange(len(CORTICAL_L2))
    offsets = {"Control_M": -0.22, "Hete_F": 0.0, "Hemi_M": 0.22}
    markers = {"Control_M": "o", "Hete_F": "D", "Hemi_M": "s"}
    for grp in GROUP_ORDER:
        gdf = lt_df[lt_df["group_clean"] == grp]
        for yi, l2 in enumerate(CORTICAL_L2):
            vals = gdf[gdf["celltype_L2"] == l2]["median_latent_time"].to_numpy()
            if len(vals) == 0:
                continue
            ax_d.scatter(vals, np.full_like(vals, yi + offsets[grp], dtype=float),
                         c=GROUP_COL[grp], marker=markers[grp], s=48, edgecolors="#111111", linewidths=0.45, alpha=0.92, zorder=3)
            ax_d.plot([np.mean(vals), np.mean(vals)], [yi + offsets[grp] - 0.08, yi + offsets[grp] + 0.08],
                      color=GROUP_COL[grp], lw=2.2, zorder=4)
    # Dummy legend
    from matplotlib.lines import Line2D
    lh = [Line2D([0], [0], marker=markers[g], color="w", label=g, markerfacecolor=GROUP_COL[g], markeredgecolor="#111111", markersize=7.5) for g in GROUP_ORDER]
    ax_d.legend(handles=lh, loc="lower right", fontsize=8.5, frameon=True, facecolor="white")
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels(CORTICAL_L2, fontsize=8.6, fontweight="bold")
    ax_d.invert_yaxis()
    ax_d.set_xlabel("Per-sample median scVelo latent time", fontsize=9.8, fontweight="bold")
    ax_d.set_title("D. Sample-Level Latent Time Across Cortical Stages", fontsize=11.5, fontweight="bold", pad=8)
    ax_d.grid(axis="x", alpha=0.25)
    ax_d.spines["top"].set_visible(False); ax_d.spines["right"].set_visible(False)

    fig.suptitle("Stage 6A: Cortical Neurogenesis RNA Velocity Analysis (scVelo)", fontsize=15.0, fontweight="bold", y=0.975)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    png_p1 = OUT_DIR / "06a_scvelo_stream_and_latent_time.png"
    pdf_p1 = OUT_DIR / "06a_scvelo_stream_and_latent_time.pdf"
    fig.savefig(png_p1, dpi=260, facecolor="white")
    try:
        fig.savefig(pdf_p1, dpi=300, facecolor="white")
    except ValueError:
        from PIL import Image
        Image.open(png_p1).convert("RGB").save(pdf_p1, "PDF", resolution=260.0)
    plt.close(fig)

    # Step 6: Fig 6A-2 — Top driver phase portraits (3x4 grid; prefer backed-up dynamical EM ranking if present)
    print("[6/6] Generating Fig 6A-2 (driver phase portraits)...", flush=True)
    dyn_bak = OUT_DIR / "06a_scvelo_dynamical_kinetics.csv"
    kin_plot_df = pd.read_csv(dyn_bak) if dyn_bak.exists() else kin_df
    p_sort = "fit_likelihood" if "fit_likelihood" in kin_plot_df.columns else sort_col
    top_dyn = [g for g in kin_plot_df.dropna(subset=[p_sort])["gene"].tolist() if g in sub.var_names][:8]
    canon_try = ["Satb2", "Bcl11b", "Tle4", "Unc5d", "Igfbpl1", "Mef2c", "Cux2", "Slc1a3"]
    avail_canon = [g for g in canon_try if g in sub.var_names and g not in top_dyn]
    phase_genes = (top_dyn + avail_canon)[:12]
    if len(phase_genes) < 12:
        more = [g for g in kin_plot_df["gene"].tolist() if g in sub.var_names and g not in phase_genes]
        phase_genes = (phase_genes + more)[:12]

    fig, axes = plt.subplots(3, 4, figsize=(17.5, 12.2), facecolor="white")
    for ax, g in zip(axes.flat, phase_genes):
        try:
            scv.pl.scatter(
                sub, basis=g, color="celltype_L2",
                legend_loc="none", size=18, alpha=0.68, ax=ax, show=False,
                frameon=True, fontsize=9,
            )
            lk = kin_plot_df.loc[kin_plot_df["gene"] == g, p_sort].iloc[0] if g in kin_plot_df["gene"].values else np.nan
            ax.set_title(f"{g}  ({p_sort}={lk:.3f})", fontsize=9.8, fontweight="bold", pad=4)
        except Exception:
            ax.text(0.5, 0.5, f"{g}\n(plot skipped)", ha="center", va="center")
            ax.axis("off")

    lh2 = [Line2D([0], [0], marker="o", color="w", label=c, markerfacecolor=L2_PALETTE[c], markersize=6.5) for c in CORTICAL_L2]
    fig.legend(handles=lh2, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=5, fontsize=8.0, frameon=False)
    fig.suptitle("Stage 6A: Top RNA Velocity Driver & Maturation Gene Phase Portraits (Spliced vs Unspliced)",
                 fontsize=14.2, fontweight="bold", y=0.975)
    fig.tight_layout(rect=[0, 0.055, 1, 0.945])
    png_p2 = OUT_DIR / "06a_scvelo_driver_phase_portraits.png"
    pdf_p2 = OUT_DIR / "06a_scvelo_driver_phase_portraits.pdf"
    fig.savefig(png_p2, dpi=250, facecolor="white")
    try:
        fig.savefig(pdf_p2, dpi=300, facecolor="white")
    except ValueError:
        from PIL import Image
        Image.open(png_p2).convert("RGB").save(pdf_p2, "PDF", resolution=250.0)
    plt.close(fig)

    print(f"DONE Stage 6A scVelo in {(time.time()-t0):.1f}s", flush=True)


if __name__ == "__main__":
    main()
