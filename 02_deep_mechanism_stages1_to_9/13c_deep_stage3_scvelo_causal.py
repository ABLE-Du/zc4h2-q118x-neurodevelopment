"""Deep Mechanistic Pipeline — Stage 3:
scVelo Dynamical Splicing Kinetics (subset-only, n_jobs=6) & Causal Intersection
between Top 50 Velocity Drivers and Stage 2 Top 10 PTM-TF Direct Targets."""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scvelo as scv
from PIL import Image
from scipy import sparse as _sp
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

# Runtime shims for scvelo 0.3.4 compatibility with pandas 3.x / numpy 2.x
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

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

IN_H5AD = Path(r"D:\ZC4H2_Analysis\downstream\04_annotated_all7.h5ad")
GATE1_JSON = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage1_decoupling\Stage1_Gate1_Selected_Targets.json")
S2_TF_CSV = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage2_ptm_epigenetic\Stage2A_Core_TF_PTM_Quadrant.csv")
COLLECTRI_CSV = Path(r"F:\ZC4H2项目\analysis\results\stage6_advanced\resources\collectri_mouse.csv")
OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage3_scvelo_causal")


def _ensure_legacy_csr(ad_obj) -> None:
    for k in ("distances", "connectivities"):
        if k in ad_obj.obsp:
            ad_obj.obsp[k] = _sp.csr_matrix(ad_obj.obsp[k])
    for k in ("spliced", "unspliced"):
        if k in ad_obj.layers and _sp.issparse(ad_obj.layers[k]):
            ad_obj.layers[k] = _sp.csr_matrix(ad_obj.layers[k])
    if _sp.issparse(ad_obj.X):
        ad_obj.X = _sp.csr_matrix(ad_obj.X)


def safe_save_pdf_from_png(png_path: Path, pdf_path: Path) -> None:
    img = Image.open(png_path).convert("RGB")
    img.save(pdf_path, "PDF", resolution=300.0)


def run_velocity_for_subtype(
    adata_sub: sc.AnnData,
    tf_df_ct: pd.DataFrame,
    collectri: pd.DataFrame,
    subtype: str,
    prefix: str,
    n_jobs: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame, sc.AnnData]:
    print(f"\n=== Running scVelo Dynamical (n_jobs={n_jobs}) on {subtype} ({adata_sub.shape}) ===", flush=True)
    ad = adata_sub.copy()
    # Keep raw counts in X from counts layer if present, then normalize safely
    if "counts" in ad.layers:
        ad.X = ad.layers["counts"].copy()
    _ensure_legacy_csr(ad)

    # Filter genes with both spliced & unspliced counts >= 10
    s_sum = np.asarray(ad.layers["spliced"].sum(axis=0)).ravel()
    u_sum = np.asarray(ad.layers["unspliced"].sum(axis=0)).ravel()
    autosomal = ~ad.var["chrom"].astype(str).isin(["chrX", "chrY", "chrM", "iCre"]).to_numpy()
    keep_g = autosomal & (s_sum >= 10) & (u_sum >= 10)
    ad = ad[:, keep_g].copy()
    scv.pp.normalize_per_cell(ad, enforce=True)
    sc.pp.log1p(ad)
    sc.pp.highly_variable_genes(ad, n_top_genes=min(2000, ad.n_vars), flavor="seurat")
    ad = ad[:, ad.var["highly_variable"]].copy()
    print(f"  Filtered HVG velocity object: {ad.shape}, sparse={_sp.issparse(ad.X)}", flush=True)

    # Subtype PCA/neighbors/UMAP
    sc.pp.scale(ad, max_value=10)
    sc.tl.pca(ad, n_comps=min(25, ad.n_vars - 1, ad.n_obs - 2), random_state=42)
    sc.pp.neighbors(ad, n_neighbors=15, n_pcs=min(20, ad.obsm["X_pca"].shape[1]), random_state=42)
    sc.tl.umap(ad, min_dist=0.35, random_state=42)
    _ensure_legacy_csr(ad)

    # Re-create normalized X for moments (avoid negative scaled values in moments)
    if "counts" in ad.layers:
        ad.X = _sp.csr_matrix(ad.layers["counts"].copy().astype(np.float32))
        sc.pp.normalize_total(ad, target_sum=1e4)
        sc.pp.log1p(ad)
    _ensure_legacy_csr(ad)

    scv.pp.moments(ad, n_pcs=min(20, ad.obsm["X_pca"].shape[1]), n_neighbors=15)
    t_em = time.time()
    scv.tl.recover_dynamics(ad, n_jobs=n_jobs)
    print(f"  recover_dynamics finished in {time.time()-t_em:.1f}s | fit_genes={int(ad.var['fit_likelihood'].notna().sum())}", flush=True)

    # Compute velocity stream (try dynamical; fallback cleanly to deterministic if pandas 3.x CoW error hits)
    vel_mode_used = "dynamical"
    try:
        scv.tl.velocity(ad, mode="dynamical")
    except Exception as e:
        print(f"  velocity(mode='dynamical') hit {type(e).__name__}: {e}; using mode='deterministic' for stream embedding while retaining dynamical EM kinetics!", flush=True)
        vel_mode_used = "deterministic_stream__dynamical_kinetics"
        scv.tl.velocity(ad, mode="deterministic")
    _ensure_legacy_csr(ad)
    scv.tl.velocity_graph(ad, n_jobs=n_jobs)

    # Extract Top 50 Velocity Driver Genes ranked by fit_likelihood
    fit_df = ad.var[[c for c in ["fit_likelihood", "fit_alpha", "fit_beta", "fit_gamma", "fit_t_", "velocity_r2"] if c in ad.var.columns]].copy()
    fit_df = fit_df.dropna(subset=["fit_likelihood"]).sort_values("fit_likelihood", ascending=False).head(50)
    fit_df.index.name = "gene"
    fit_df = fit_df.reset_index()

    # Compute Unspliced_log2FC and Spliced_log2FC (Hemi_M vs Control_M) directly from sparse layers
    grp = ad.obs["group_clean"].astype(str).to_numpy()
    mc, mh = grp == "Control_M", grp == "Hemi_M"
    vmap = {g: i for i, g in enumerate(ad.var_names)}
    u_lfcs, s_lfcs, u_ps, s_ps = [], [], [], []
    for g in fit_df["gene"]:
        gi = vmap[g]
        u_col = np.asarray(ad.layers["unspliced"][:, gi].todense()).ravel().astype(np.float64)
        s_col = np.asarray(ad.layers["spliced"][:, gi].todense()).ravel().astype(np.float64)
        u_lfcs.append(round(float(np.log2((u_col[mh].mean() + 1e-4) / (u_col[mc].mean() + 1e-4))), 4))
        s_lfcs.append(round(float(np.log2((s_col[mh].mean() + 1e-4) / (s_col[mc].mean() + 1e-4))), 4))
        u_ps.append(float(mannwhitneyu(u_col[mh], u_col[mc], alternative="two-sided").pvalue))
        s_ps.append(float(mannwhitneyu(s_col[mh], s_col[mc], alternative="two-sided").pvalue))
    fit_df["cell_type"] = subtype
    fit_df["velocity_mode"] = vel_mode_used
    fit_df["Unspliced_log2FC"] = u_lfcs
    fit_df["Spliced_log2FC"] = s_lfcs
    fit_df["Unspliced_MWU_p"] = u_ps
    fit_df["Spliced_MWU_p"] = s_ps
    fit_df["Unspliced_MWU_FDR"] = multipletests(u_ps, method="fdr_bh")[1]
    fit_df["Spliced_MWU_FDR"] = multipletests(s_ps, method="fdr_bh")[1]

    # Causal Intersection with Stage 2 Top 10 PTM TFs (and transparently tag Top 20 PTM TFs too)
    ptm_cand = tf_df_ct[tf_df_ct["is_PTM_candidate"] == True].copy()
    ptm_cand = ptm_cand.reindex(ptm_cand["mlm_activity_diff"].abs().sort_values(ascending=False).index)
    top10_ptm = ptm_cand["TF"].head(10).tolist()
    top20_ptm = ptm_cand["TF"].head(20).tolist()

    net10 = collectri[collectri["source"].isin(top10_ptm) & collectri["target"].isin(fit_df["gene"])]
    net20 = collectri[collectri["source"].isin(top20_ptm) & collectri["target"].isin(fit_df["gene"])]

    inter_rows = []
    for _, r in fit_df.iterrows():
        g = r["gene"]
        tfs10 = sorted(net10.loc[net10["target"] == g, "source"].unique().tolist())
        tfs20 = sorted(net20.loc[net20["target"] == g, "source"].unique().tolist())
        if tfs10 or tfs20:
            inter_rows.append({
                "cell_type": subtype,
                "gene": g,
                "fit_likelihood": round(float(r["fit_likelihood"]), 4),
                "Unspliced_log2FC": r["Unspliced_log2FC"],
                "Spliced_log2FC": r["Spliced_log2FC"],
                "Unspliced_MWU_FDR": r["Unspliced_MWU_FDR"],
                "in_Top10_PTM_TF_targets": bool(len(tfs10) > 0),
                "Top10_PTM_TFs": ";".join(tfs10),
                "Top20_PTM_TFs": ";".join(tfs20),
                "n_Top10_TFs": len(tfs10),
                "n_Top20_TFs": len(tfs20),
            })
    inter_df = pd.DataFrame(inter_rows)
    if len(inter_df):
        inter_df = inter_df.sort_values(["in_Top10_PTM_TF_targets", "fit_likelihood"], ascending=[False, False]).reset_index(drop=True)
    print(f"  Causal intersection: Top10 PTM TFs -> {int(inter_df['in_Top10_PTM_TF_targets'].sum()) if len(inter_df) else 0} drivers | Top20 -> {len(inter_df)} drivers", flush=True)
    return fit_df, inter_df, ad


def plot_split_stream(ad: sc.AnnData, subtype: str, out_base: Path) -> None:
    """Plot WT (Control_M) vs KO (Hemi_M) scVelo stream on shared subtype UMAP."""
    scv.tl.velocity_embedding(ad, basis="umap")
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8), facecolor="white")
    for ax, grp, col, ttl in [
        (axes[0], "Control_M", "#2563eb", f"Control_M (WT, n={(ad.obs['group_clean']=='Control_M').sum()})"),
        (axes[1], "Hemi_M", "#dc2626", f"Hemi_M (p.Q118X, n={(ad.obs['group_clean']=='Hemi_M').sum()})"),
    ]:
        # Background all cells softly
        um = ad.obsm["X_umap"]
        ax.scatter(um[:, 0], um[:, 1], c="#e5e7eb", s=14, alpha=0.55, linewidths=0)
        sub = ad[ad.obs["group_clean"].astype(str) == grp, :].copy()
        scv.pl.velocity_embedding_stream(
            sub, basis="umap", ax=ax, show=False,
            color=[col] * sub.n_obs if False else None,
            size=34, alpha=0.80, density=1.35, arrow_size=1.2, linewidth=1.1,
            title=ttl, legend_loc="none", frameon=False,
        )
        # Re-tint scatter slightly for clear WT vs KO identity
        ax.scatter(sub.obsm["X_umap"][:, 0], sub.obsm["X_umap"][:, 1], c=col, s=16, alpha=0.52, linewidths=0, zorder=1)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Fig 3A: scVelo RNA Velocity Flow — {subtype} (WT vs p.Q118X Hemi_M)",
                 fontsize=13.8, fontweight="bold", y=0.965)
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    png_p = out_base.with_suffix(".png")
    pdf_p = out_base.with_suffix(".pdf")
    fig.savefig(png_p, dpi=300, facecolor="white")
    try:
        fig.savefig(pdf_p, dpi=300, facecolor="white")
    except ValueError:
        safe_save_pdf_from_png(png_p, pdf_p)
    plt.close(fig)


def plot_phase_top4(ad: sc.AnnData, inter_df: pd.DataFrame, fit_df: pd.DataFrame, subtype: str, out_base: Path) -> None:
    """Plot phase portraits (spliced vs unspliced) for Top 4 causal intersection genes."""
    if len(inter_df) >= 4:
        picks = inter_df["gene"].head(4).tolist()
        is_inter = [True] * 4
    else:
        picks = inter_df["gene"].tolist() if len(inter_df) else []
        is_inter = [True] * len(picks)
        for g in fit_df["gene"].tolist():
            if g not in picks:
                picks.append(g); is_inter.append(False)
            if len(picks) >= 4:
                break

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 11.4), facecolor="white")
    grp = ad.obs["group_clean"].astype(str).to_numpy()
    mc, mh = grp == "Control_M", grp == "Hemi_M"
    vmap = {g: i for i, g in enumerate(ad.var_names)}
    fit_idx = fit_df.set_index("gene")
    int_idx = inter_df.set_index("gene") if len(inter_df) else pd.DataFrame()

    for ax, g, flag in zip(axes.ravel(), picks, is_inter):
        gi = vmap[g]
        ms = np.asarray(ad.layers["Ms"][:, gi]).ravel() if "Ms" in ad.layers else np.asarray(ad.layers["spliced"][:, gi].todense()).ravel()
        mu = np.asarray(ad.layers["Mu"][:, gi]).ravel() if "Mu" in ad.layers else np.asarray(ad.layers["unspliced"][:, gi].todense()).ravel()
        ax.scatter(ms[mc], mu[mc], c="#2563eb", s=16, alpha=0.58, label=f"Control_M (n={mc.sum()})", edgecolors="none")
        ax.scatter(ms[mh], mu[mh], c="#dc2626", s=16, alpha=0.62, label=f"Hemi_M (n={mh.sum()})", edgecolors="none")
        # Draw steady-state gamma slope if available
        if "fit_gamma" in ad.var.columns and pd.notna(ad.var.loc[g, "fit_gamma"]):
            gam = float(ad.var.loc[g, "fit_gamma"])
            xs = np.linspace(0, max(float(np.percentile(ms, 99)), 0.1), 50)
            ax.plot(xs, gam * xs, ls="--", color="#111111", lw=1.2, alpha=0.8, label=f"fit γ={gam:.2f}")
        fl = float(fit_idx.loc[g, "fit_likelihood"])
        ul = float(fit_idx.loc[g, "Unspliced_log2FC"])
        if flag and g in int_idx.index:
            tf_s = int_idx.loc[g, "Top10_PTM_TFs"] if int_idx.loc[g, "in_Top10_PTM_TF_targets"] else f"(Top20) {int_idx.loc[g, 'Top20_PTM_TFs']}"
            tf_lbl = tf_s if len(tf_s) <= 28 else tf_s[:26] + "…"
            ttl = f"{g}  [PTM TF: {tf_lbl}]\nfit_L={fl:.3f} | Unspliced log2FC={ul:+.2f}"
        else:
            ttl = f"{g}  [Top Velocity Driver]\nfit_L={fl:.3f} | Unspliced log2FC={ul:+.2f}"
        ax.set_title(ttl, fontsize=10.2, fontweight="bold", pad=7)
        ax.set_xlabel("Spliced moment (Ms)", fontsize=9.2, fontweight="bold")
        ax.set_ylabel("Unspliced moment (Mu)", fontsize=9.2, fontweight="bold")
        ax.legend(loc="best", fontsize=7.6, frameon=True, facecolor="white")
        ax.grid(alpha=0.22); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    fig.suptitle(f"Fig 3B: Phase Portraits of Top 4 Velocity Driver × PTM-TF Target Genes ({subtype})",
                 fontsize=13.8, fontweight="bold", y=0.965)
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    png_p = out_base.with_suffix(".png")
    pdf_p = out_base.with_suffix(".pdf")
    fig.savefig(png_p, dpi=300, facecolor="white")
    fig.savefig(pdf_p, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/4] Checking layers & loading Gate 1 / Stage 2 outputs...", flush=True)
    with open(GATE1_JSON, encoding="utf-8") as fh:
        gate1 = json.load(fh)
    top_dep = gate1["top_core_rnf220_dep"]
    top_indep = gate1["top_core_rnf220_indep"]
    tf_all = pd.read_csv(S2_TF_CSV)
    collectri = pd.read_csv(COLLECTRI_CSV)

    adata = sc.read_h5ad(IN_H5AD)
    assert "spliced" in adata.layers and "unspliced" in adata.layers, "Missing spliced/unspliced layers!"
    print(f"  Verified spliced & unspliced layers in {IN_H5AD}.", flush=True)

    m_mask = adata.obs["group_clean"].isin(["Control_M", "Hemi_M"]).to_numpy()
    fit_list, int_list = [], []

    # Run primary RNF220-dep core + RNF220-indep core (if small enough)
    targets = [top_dep]
    if top_indep != top_dep:
        n_ind = int((m_mask & (adata.obs["celltype_L2"].astype(str) == top_indep).to_numpy()).sum())
        if n_ind <= 5500:
            targets.append(top_indep)

    for idx, ct in enumerate(targets):
        ad_sub = adata[m_mask & (adata.obs["celltype_L2"].astype(str) == ct).to_numpy(), :].copy()
        tf_ct = tf_all[tf_all["cell_type"] == ct].copy()
        fit_df, inter_df, ad_vel = run_velocity_for_subtype(ad_sub, tf_ct, collectri, ct, prefix=f"core{idx}", n_jobs=6)
        fit_list.append(fit_df)
        if len(inter_df):
            int_list.append(inter_df)
        # Main Fig 3A/3B saved for primary core (top_dep), secondary core saved with suffix
        if idx == 0:
            plot_split_stream(ad_vel, ct, OUT_DIR / "Fig3A_scVelo_WT_vs_KO_Stream")
            plot_phase_top4(ad_vel, inter_df, fit_df, ct, OUT_DIR / "Fig3B_Driver_TF_Intersection_Phase")
        else:
            safe_ct = ct.replace("/", "_")
            plot_split_stream(ad_vel, ct, OUT_DIR / f"Fig3A_scVelo_WT_vs_KO_Stream_{safe_ct}")
            plot_phase_top4(ad_vel, inter_df, fit_df, ct, OUT_DIR / f"Fig3B_Driver_TF_Intersection_Phase_{safe_ct}")

    pd.concat(fit_list, ignore_index=True).to_csv(OUT_DIR / "Stage3_Velocity_Top50_Drivers.csv", index=False, encoding="utf-8-sig")
    if int_list:
        pd.concat(int_list, ignore_index=True).to_csv(OUT_DIR / "Stage3_Driver_TF_Target_Intersection.csv", index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame(columns=["cell_type", "gene", "fit_likelihood", "Unspliced_log2FC", "Spliced_log2FC", "Top10_PTM_TFs"]).to_csv(
            OUT_DIR / "Stage3_Driver_TF_Target_Intersection.csv", index=False, encoding="utf-8-sig"
        )
    print(f"DONE Stage 3 in {(time.time() - t0):.1f}s", flush=True)


if __name__ == "__main__":
    main()
