"""Stage 3: Sex-chromosome-excluded HVG selection, PCA, 3-way batch integration
(Uncorrected vs Harmony vs scVI on RTX 4060 GPU), quantitative integration metrics,
multi-resolution Leiden clustering, Stage-3 figures, cell_metadata.csv & .h5ad."""

from __future__ import annotations

import os
import time
from pathlib import Path

import anndata as ad
import harmonypy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scvi
import torch
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.neighbors import NearestNeighbors


IN_H5AD = Path(r"D:\ZC4H2_Analysis\downstream\02_qc_clean_all7.h5ad")
GTF_PATH = Path(r"D:\ZC4H2_Analysis\ref\GRCm39_iCre_merged\genes_iCre.gtf")
SCVI_MODEL_DIR = Path(r"D:\ZC4H2_Analysis\downstream\scvi_model_all7")
OUT_H5AD = Path(r"D:\ZC4H2_Analysis\downstream\03_integrated_all7.h5ad")
OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results\stage3_integration")

# Standard Tirosh et al. cell cycle genes (mapped case-insensitively to mouse symbols)
S_GENES_HUMAN = [
    "MCM5", "PCNA", "TYMS", "FEN1", "MCM2", "MCM4", "RRM1", "UNG", "GINS2", "MCM6", "CDCA7",
    "DTL", "PRIM1", "UHRF1", "MLF1IP", "HELLS", "RFC2", "RPA2", "NASP", "RAD51AP1", "GMNN",
    "WDR76", "SLBP", "CCNE2", "UBR7", "POLD3", "MSH2", "ATAD2", "RAD51", "RRM2", "CDC45",
    "CDC6", "EXO1", "TIPIN", "DSCC1", "BLM", "CASP8AP2", "USP1", "CLSPN", "POLA1", "CHAF1B",
    "BRIP1", "E2F8",
]
G2M_GENES_HUMAN = [
    "HMGB2", "CDK1", "NUSAP1", "UBE2C", "BIRC5", "TPX2", "TOP2A", "NDC80", "CKS2", "NUF2",
    "CKS1B", "MKI67", "TMPO", "CENPF", "TACC3", "FAM64A", "SMC4", "CCNB2", "CKAP2L", "CKAP2",
    "AURKB", "BUB1", "KIF11", "ANP32E", "TUBB4B", "GTSE1", "KIF20B", "HJURP", "CDCA3", "HN1",
    "CDC20", "TTK", "CDC25C", "KIF2C", "RANGAP1", "NCAPD2", "DLGAP5", "CDCA2", "CDCA8", "ECT2",
    "KIF23", "HMMR", "AURKA", "PSRC1", "ANLN", "LBR", "CKAP5", "CENPE", "CTCF", "NEK2", "G2E3",
    "GAS2L3", "CBX5", "CENPA",
]

LINEAGE_MARKERS = ["Slc17a7", "Gad2", "Pax6", "Aqp4", "Olig1", "P2ry12", "Cldn5", "Ttr"]
LEIDEN_RESOLUTIONS = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5]


def parse_gene_chroms(gtf_path: Path) -> dict[str, str]:
    gene_chrom: dict[str, str] = {}
    with open(gtf_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 9 or parts[2] != "gene":
                continue
            chrom = parts[0]
            attrs = parts[8]
            gid = None
            for kv in attrs.split(";"):
                kv = kv.strip()
                if kv.startswith("gene_id"):
                    gid = kv.split('"')[1]
                    break
            if gid and gid not in gene_chrom:
                gene_chrom[gid] = chrom
    return gene_chrom


def normalized_knn_entropy(emb: np.ndarray, labels: np.ndarray, k: int = 30) -> float:
    uniq, inv = np.unique(labels, return_inverse=True)
    n_cls = len(uniq)
    if n_cls <= 1:
        return 0.0
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=-1).fit(emb)
    idx = nn.kneighbors(emb, return_distance=False)[:, 1:]
    nbr_labels = inv[idx]
    entropies = np.zeros(len(emb), dtype=np.float64)
    log_c = np.log(n_cls)
    for c in range(n_cls):
        p = np.mean(nbr_labels == c, axis=1)
        m = p > 0
        entropies[m] -= p[m] * np.log(p[m])
    return float(np.mean(entropies) / log_c)


def stratified_subsample_idx(groups: np.ndarray, n_target: int = 15000, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    total = len(groups)
    chosen = []
    for g in uniq:
        g_idx = np.flatnonzero(groups == g)
        take = max(1, int(round(n_target * len(g_idx) / total)))
        take = min(take, len(g_idx))
        chosen.append(rng.choice(g_idx, size=take, replace=False))
    return np.sort(np.concatenate(chosen))


def main() -> None:
    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SCVI_MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("medium")
    scvi.settings.seed = 42

    print(f"[1/8] Loading {IN_H5AD}...", flush=True)
    adata = sc.read_h5ad(IN_H5AD)
    print(f"  shape={adata.shape}, layers={list(adata.layers.keys())}", flush=True)

    # Annotate chromosomes from GTF
    print(f"[2/8] Annotating chromosomes from {GTF_PATH}...", flush=True)
    gene_chrom = parse_gene_chroms(GTF_PATH)
    adata.var["chrom"] = adata.var["gene_ids"].map(gene_chrom).fillna("unknown").astype(str)
    print(adata.var["chrom"].value_counts().head(25).to_dict(), flush=True)

    # Normalize & log1p on X (keep counts / raw_counts / Velocyto untouched!)
    print("[3/8] Normalizing X (1e4 + log1p) and scoring cell cycle...", flush=True)
    adata.X = adata.layers["counts"].copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    name_lower_map = {g.lower(): g for g in adata.var_names}
    s_genes = [name_lower_map[g.lower()] for g in S_GENES_HUMAN if g.lower() in name_lower_map]
    g2m_genes = [name_lower_map[g.lower()] for g in G2M_GENES_HUMAN if g.lower() in name_lower_map]
    print(f"  Cell cycle markers matched: S={len(s_genes)}, G2M={len(g2m_genes)}", flush=True)
    sc.tl.score_genes_cell_cycle(adata, s_genes=s_genes, g2m_genes=g2m_genes)
    print("  Phase counts:", adata.obs["phase"].value_counts().to_dict(), flush=True)

    # HVG selection excluding sex/mito/iCre/ribo/hb/Malat1
    print("[4/8] Selecting 3,000 batch-aware HVGs (excluding chrX/Y/M/iCre/ribo/hb/Malat1)...", flush=True)
    excl_chrom = adata.var["chrom"].isin(["chrX", "chrY", "chrM", "iCre"])
    excl_name = (
        adata.var_names.str.match(r"^Rp[sl]\d")
        | adata.var_names.str.match(r"^Hb[ab]-")
        | (adata.var_names == "Malat1")
        | (adata.var_names == "iCre")
    )
    excl_mask = (excl_chrom | excl_name).to_numpy()
    adata.var["excluded_from_hvg"] = excl_mask
    print(f"  Excluded {int(excl_mask.sum())} genes (chrX/Y/M/iCre/ribo/hb/Malat1) from HVG pool.", flush=True)

    adata_cand = adata[:, ~excl_mask].copy()
    sc.pp.highly_variable_genes(
        adata_cand,
        n_top_genes=3000,
        flavor="seurat_v3",
        layer="counts",
        batch_key="sample_id",
        subset=False,
    )
    # Transfer HVG metrics back to full adata
    for col in ["highly_variable", "highly_variable_rank", "means", "variances", "variances_norm", "highly_variable_nbatches"]:
        if col in adata_cand.var.columns:
            if col == "highly_variable":
                adata.var[col] = False
            else:
                adata.var[col] = np.nan
            adata.var.loc[adata_cand.var_names, col] = adata_cand.var[col].values
    adata.var["highly_variable"] = adata.var["highly_variable"].astype(bool)

    n_hvg_bad = int((adata.var["highly_variable"] & adata.var["excluded_from_hvg"]).sum())
    n_hvg = int(adata.var["highly_variable"].sum())
    print(f"  HVGs selected: {n_hvg}, excluded genes in HVG: {n_hvg_bad}", flush=True)
    assert n_hvg == 3000 and n_hvg_bad == 0, f"Unexpected HVG check: n_hvg={n_hvg}, bad={n_hvg_bad}"

    # PCA on scaled HVG copy (keeps adata.X clean log1p!)
    print("[5/8] Running PCA (50 PCs) on scaled 3,000 HVGs...", flush=True)
    adata_hvg = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(adata_hvg, max_value=10)
    sc.tl.pca(adata_hvg, n_comps=50, svd_solver="arpack", random_state=42)
    adata.obsm["X_pca"] = adata_hvg.obsm["X_pca"].copy()
    adata.uns["pca"] = adata_hvg.uns["pca"].copy()
    del adata_hvg, adata_cand

    # Figure 1: HVG scatter & PCA Elbow
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=200)
    means = adata.var["means"].to_numpy()
    vnorm = adata.var["variances_norm"].to_numpy()
    valid = np.isfinite(means) & np.isfinite(vnorm) & (means > 0)
    hv = adata.var["highly_variable"].to_numpy()
    axes[0].scatter(means[valid & ~hv], vnorm[valid & ~hv], s=2, c="#cbd5e0", alpha=0.5, label="Other genes", rasterized=True)
    axes[0].scatter(means[valid & hv], vnorm[valid & hv], s=3.5, c="#e53e3e", alpha=0.7, label="HVG (n=3,000, no X/Y/M)", rasterized=True)
    top_hv_idx = np.argsort(np.nan_to_num(vnorm, nan=-1))[::-1][:15]
    for gi in top_hv_idx:
        if valid[gi]:
            axes[0].text(means[gi], vnorm[gi], adata.var_names[gi], fontsize=7, ha="left", va="bottom")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Mean Expression (log)")
    axes[0].set_ylabel("Normalized Variance (seurat_v3, log)")
    axes[0].set_title("Batch-Aware HVGs (chrX/Y/M/iCre Excluded)", fontweight="bold")
    axes[0].legend(frameon=False, markerscale=3, fontsize=8)
    axes[0].grid(ls=":", alpha=0.4)

    var_ratio = adata.uns["pca"]["variance_ratio"] * 100.0
    cum_var = np.cumsum(var_ratio)
    pcs = np.arange(1, len(var_ratio) + 1)
    axes[1].plot(pcs, var_ratio, "o-", ms=3.5, color="#2b6cb0", label="Individual PC %")
    axes[1].axvline(30, color="#c05621", ls="--", lw=1.0, label="PC=30 cutoff")
    ax2 = axes[1].twinx()
    ax2.plot(pcs, cum_var, "--", color="#2f855a", lw=1.5, label="Cumulative %")
    ax2.set_ylabel("Cumulative Variance Explained (%)", color="#2f855a")
    axes[1].set_xlabel("Principal Component")
    axes[1].set_ylabel("Variance Explained (%)", color="#2b6cb0")
    axes[1].set_title(f"PCA Elbow Plot (PC1–30 = {cum_var[29]:.1f}% var)", fontweight="bold")
    axes[1].grid(ls=":", alpha=0.4)
    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "03_hvg_and_pca_elbow.png", dpi=200)
    fig.savefig(OUT_DIR / "03_hvg_and_pca_elbow.pdf")
    plt.close(fig)

    # 3-way batch integration
    print("[6/8] Running 3-way batch integration (Uncorrected / Harmony / scVI GPU)...", flush=True)
    # 6a. Uncorrected
    t0 = time.time()
    sc.pp.neighbors(adata, use_rep="X_pca", n_pcs=30, n_neighbors=20, key_added="nn_uncorr", random_state=42)
    sc.tl.umap(adata, neighbors_key="nn_uncorr", random_state=42)
    adata.obsm["X_umap_uncorrected"] = adata.obsm["X_umap"].copy()
    print(f"  Uncorrected UMAP done in {time.time()-t0:.1f}s", flush=True)

    # 6b. Harmony
    t0 = time.time()
    ho = harmonypy.run_harmony(
        adata.obsm["X_pca"][:, :30].astype(np.float64),
        adata.obs[["sample_id"]].copy(),
        vars_use=["sample_id"],
        max_iter_harmony=20,
        random_state=42,
    )
    z_corr = np.asarray(ho.Z_corr, dtype=np.float32)
    if z_corr.shape[0] != adata.n_obs:
        z_corr = z_corr.T
    adata.obsm["X_pca_harmony"] = z_corr
    sc.pp.neighbors(adata, use_rep="X_pca_harmony", n_pcs=30, n_neighbors=20, key_added="nn_harmony", random_state=42)
    sc.tl.umap(adata, neighbors_key="nn_harmony", random_state=42)
    adata.obsm["X_umap_harmony"] = adata.obsm["X_umap"].copy()
    print(f"  Harmony UMAP done in {time.time()-t0:.1f}s (Z_corr shape={z_corr.shape})", flush=True)

    # 6c. scVI on RTX 4060 GPU
    t0 = time.time()
    adata_scvi = adata[:, adata.var["highly_variable"]].copy()
    adata_scvi.X = adata_scvi.layers["counts"].copy()
    scvi.model.SCVI.setup_anndata(
        adata_scvi,
        layer="counts",
        batch_key="sample_id",
        continuous_covariate_keys=["pct_counts_mt", "pct_counts_ribo"],
    )
    model = scvi.model.SCVI(adata_scvi, n_layers=2, n_latent=30, gene_likelihood="nb")
    model.train(
        max_epochs=200,
        early_stopping=True,
        batch_size=256,
        accelerator="gpu",
        devices=1,
    )
    model.save(str(SCVI_MODEL_DIR), overwrite=True)
    adata.obsm["X_scVI"] = model.get_latent_representation().astype(np.float32)
    del adata_scvi
    sc.pp.neighbors(adata, use_rep="X_scVI", n_neighbors=20, random_state=42)
    sc.tl.umap(adata, random_state=42)
    adata.obsm["X_umap_scvi"] = adata.obsm["X_umap"].copy()
    print(f"  scVI GPU done in {time.time()-t0:.1f}s (latent shape={adata.obsm['X_scVI'].shape})", flush=True)

    # Multi-resolution Leiden clustering on scVI first (will also compute metrics comparing all 3 reps)
    print("[7/8] Running multi-resolution Leiden clustering & integration metrics...", flush=True)
    sub_idx = stratified_subsample_idx(adata.obs["sample_id"].to_numpy(), n_target=15000, seed=42)
    sub_sample = adata.obs["sample_id"].to_numpy()[sub_idx]
    sub_sex = adata.obs["sex"].to_numpy()[sub_idx]

    res_rows = []
    for res in LEIDEN_RESOLUTIONS:
        key = f"leiden_{res}"
        sc.tl.leiden(adata, resolution=res, key_added=key, flavor="igraph", n_iterations=2, random_state=42)
        vc = adata.obs[key].value_counts()
        sil = float(silhouette_score(adata.obsm["X_scVI"][sub_idx], adata.obs[key].to_numpy()[sub_idx]))
        res_rows.append({
            "resolution": res,
            "n_clusters": int(len(vc)),
            "min_cluster_size": int(vc.min()),
            "median_cluster_size": int(vc.median()),
            "max_cluster_size": int(vc.max()),
            "asw_scvi_15k": round(sil, 4),
        })
        print(f"  {key}: n_clusters={len(vc):2d}, min={vc.min():4d}, med={int(vc.median()):4d}, ASW={sil:.4f}", flush=True)

    res_df = pd.DataFrame(res_rows)
    res_df.to_csv(OUT_DIR / "03_leiden_resolution_metrics.csv", index=False, encoding="utf-8-sig")
    clust_cols = [f"leiden_{r}" for r in LEIDEN_RESOLUTIONS]
    adata.obs[clust_cols].to_csv(OUT_DIR / "03_leiden_clusters_for_clustree.csv", index=True)

    # Integration benchmark across Uncorrected / Harmony / scVI using shared leiden_0.8 labels
    lbl_08 = adata.obs["leiden_0.8"].to_numpy()[sub_idx]
    metric_rows = []
    for m_name, rep_key in [("Uncorrected_PCA30", "X_pca"), ("Harmony_PCA30", "X_pca_harmony"), ("scVI_Latent30", "X_scVI")]:
        emb = adata.obsm[rep_key][sub_idx, :30]
        ent_s = normalized_knn_entropy(emb, sub_sample, k=30)
        ent_x = normalized_knn_entropy(emb, sub_sex, k=30)
        asw_s = float(np.mean(np.abs(silhouette_samples(emb, sub_sample))))
        asw_x = float(np.mean(np.abs(silhouette_samples(emb, sub_sex))))
        asw_bio = float(silhouette_score(emb, lbl_08))
        metric_rows.append({
            "method": m_name,
            "sample_mixing_entropy": round(ent_s, 4),
            "sex_mixing_entropy": round(ent_x, 4),
            "abs_asw_sample": round(asw_s, 4),
            "abs_asw_sex": round(asw_x, 4),
            "asw_leiden08": round(asw_bio, 4),
        })
    m_df = pd.DataFrame(metric_rows)
    m_df.to_csv(OUT_DIR / "03_integration_metrics.csv", index=False, encoding="utf-8-sig")
    print("\n=== Integration Benchmark (15k Stratified Subsample) ===", flush=True)
    print(m_df.to_string(index=False), flush=True)

    # Set primary embedding to scVI unless Harmony strictly beats scVI on both mixing & bio silhouette
    scvi_r = m_df[m_df["method"] == "scVI_Latent30"].iloc[0]
    harm_r = m_df[m_df["method"] == "Harmony_PCA30"].iloc[0]
    if (harm_r["sample_mixing_entropy"] > scvi_r["sample_mixing_entropy"]) and (harm_r["asw_leiden08"] > scvi_r["asw_leiden08"]):
        primary_method = "Harmony_PCA30"
        adata.obsm["X_umap"] = adata.obsm["X_umap_harmony"].copy()
        sc.pp.neighbors(adata, use_rep="X_pca_harmony", n_pcs=30, n_neighbors=20, random_state=42)
        for res in LEIDEN_RESOLUTIONS:
            sc.tl.leiden(adata, resolution=res, key_added=f"leiden_{res}", flavor="igraph", n_iterations=2, random_state=42)
        adata.obs[clust_cols].to_csv(OUT_DIR / "03_leiden_clusters_for_clustree.csv", index=True)
    else:
        primary_method = "scVI_Latent30"
        adata.obsm["X_umap"] = adata.obsm["X_umap_scvi"].copy()
    adata.uns["primary_integration"] = primary_method
    adata.obs["leiden_primary"] = adata.obs["leiden_0.8"].astype(str)
    print(f"Selected primary integration: {primary_method}", flush=True)

    # Figure 2: 3x3 Batch Correction Comparison UMAP
    print("[8/8] Generating Stage-3 UMAP figures, metadata CSV & .h5ad...", flush=True)
    fig, axes = plt.subplots(3, 3, figsize=(16.5, 14.5), dpi=200)
    methods = [
        ("Uncorrected (PCA30)", "X_umap_uncorrected"),
        ("Harmony (PCA30)", "X_umap_harmony"),
        ("scVI (Latent30)", "X_umap_scvi"),
    ]
    covs = [("sample_id", "Sample"), ("lane_batch", "Lane Batch"), ("sex", "Sex")]
    rng = np.random.default_rng(42)
    plot_ord = rng.permutation(adata.n_obs)

    for r_i, (m_title, u_key) in enumerate(methods):
        xy = adata.obsm[u_key][plot_ord]
        for c_i, (cov_col, cov_title) in enumerate(covs):
            ax = axes[r_i, c_i]
            vals = adata.obs[cov_col].astype(str).to_numpy()[plot_ord]
            uniq = sorted(np.unique(vals))
            cmap = plt.get_cmap("tab10" if len(uniq) <= 10 else "tab20")
            for u_i, u in enumerate(uniq):
                mk = vals == u
                ax.scatter(xy[mk, 0], xy[mk, 1], s=0.6, alpha=0.55, color=cmap(u_i), label=u, rasterized=True)
            if r_i == 0:
                ax.set_title(cov_title, fontsize=12, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(f"{m_title}\nUMAP 2", fontsize=10, fontweight="bold")
            else:
                ax.set_ylabel("")
            ax.set_xlabel("UMAP 1" if r_i == 2 else "")
            ax.set_xticks([])
            ax.set_yticks([])
            if r_i == 0:
                ax.legend(markerscale=6, frameon=False, fontsize=7.5, loc="best", ncol=1 if len(uniq) <= 4 else 2)
    fig.suptitle("Batch Integration Benchmark: Uncorrected vs Harmony vs scVI", fontweight="bold", fontsize=14, y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(OUT_DIR / "03_batch_correction_comparison_umap.png", dpi=200)
    fig.savefig(OUT_DIR / "03_batch_correction_comparison_umap.pdf")
    plt.close(fig)

    # Figure 3: Primary Leiden Clusters + Group + Phase + 8 Lineage Marker FeaturePlots
    fig, axes = plt.subplots(3, 4, figsize=(20, 13.5), dpi=200)
    xy_p = adata.obsm["X_umap"]

    # Panel (0,0): Leiden primary clusters with centroids
    ax = axes[0, 0]
    cl_vals = adata.obs["leiden_primary"].astype(str).to_numpy()
    cl_uniq = sorted(np.unique(cl_vals), key=lambda x: int(x))
    cmap_c = plt.get_cmap("tab20")
    for ci, cv in enumerate(cl_uniq):
        mk = cl_vals == cv
        ax.scatter(xy_p[mk, 0], xy_p[mk, 1], s=0.6, alpha=0.6, color=cmap_c(ci % 20), rasterized=True)
        cx, cy = np.median(xy_p[mk, 0]), np.median(xy_p[mk, 1])
        ax.text(cx, cy, cv, fontsize=7, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.65))
    ax.set_title(f"Leiden res=0.8 ({len(cl_uniq)} clusters, {primary_method})", fontweight="bold", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])

    # Panel (0,1): group_clean
    ax = axes[0, 1]
    g_colors = {"Control_M": "#2b6cb0", "Hemi_M": "#e53e3e", "Hete_F": "#d69e2e"}
    g_vals = adata.obs["group_clean"].astype(str).to_numpy()[plot_ord]
    xy_o = xy_p[plot_ord]
    for g in ["Control_M", "Hemi_M", "Hete_F"]:
        mk = g_vals == g
        ax.scatter(xy_o[mk, 0], xy_o[mk, 1], s=0.6, alpha=0.55, color=g_colors.get(g, "gray"), label=f"{g} ({int(mk.sum()):,})", rasterized=True)
    ax.set_title("Biological Group", fontweight="bold", fontsize=10)
    ax.legend(markerscale=6, frameon=False, fontsize=8, loc="best")
    ax.set_xticks([]); ax.set_yticks([])

    # Panel (0,2): cell cycle phase
    ax = axes[0, 2]
    p_colors = {"G1": "#718096", "S": "#3182ce", "G2M": "#dd6b20"}
    p_vals = adata.obs["phase"].astype(str).to_numpy()[plot_ord]
    for ph in ["G1", "S", "G2M"]:
        mk = p_vals == ph
        ax.scatter(xy_o[mk, 0], xy_o[mk, 1], s=0.6, alpha=0.55, color=p_colors.get(ph, "gray"), label=f"{ph} ({int(mk.sum()):,})", rasterized=True)
    ax.set_title("Cell Cycle Phase", fontweight="bold", fontsize=10)
    ax.legend(markerscale=6, frameon=False, fontsize=8, loc="best")
    ax.set_xticks([]); ax.set_yticks([])

    # Panel (0,3): total_counts (log1p)
    ax = axes[0, 3]
    sc_u = ax.scatter(xy_p[:, 0], xy_p[:, 1], c=adata.obs["log1p_total_counts"].to_numpy(), s=0.5, cmap="viridis", alpha=0.65, rasterized=True)
    fig.colorbar(sc_u, ax=ax, shrink=0.75)
    ax.set_title("log1p(Total UMIs)", fontweight="bold", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])

    # Panels (1..2, 0..3): 8 canonical E18.5 mouse brain lineage markers
    flat_axes = axes[1:, :].ravel()
    for i, gene in enumerate(LINEAGE_MARKERS):
        ax = flat_axes[i]
        if gene in adata.var_names:
            expr = adata[:, gene].X
            if hasattr(expr, "toarray"):
                expr = expr.toarray().ravel()
            else:
                expr = np.asarray(expr).ravel()
            ord_e = np.argsort(expr)
            vmax = max(float(np.percentile(expr, 99.5)), 0.5)
            sc_m = ax.scatter(xy_p[ord_e, 0], xy_p[ord_e, 1], c=expr[ord_e], s=0.5, cmap="Reds", alpha=0.75, vmin=0, vmax=vmax, rasterized=True)
            fig.colorbar(sc_m, ax=ax, shrink=0.75)
            ax.set_title(f"{gene} (pct+={100*(expr>0).mean():.1f}%)", fontweight="bold", fontsize=10)
        else:
            ax.set_title(f"{gene} (not found)", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(f"Stage 3 Clustering & E18.5 Brain Lineage Markers (n={adata.n_obs:,} nuclei)", fontweight="bold", fontsize=14, y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(OUT_DIR / "03_leiden_clustering_umap.png", dpi=200)
    fig.savefig(OUT_DIR / "03_leiden_clustering_umap.pdf")
    plt.close(fig)

    # Export complete metadata CSV
    meta = adata.obs.copy()
    meta["umap_1"] = adata.obsm["X_umap"][:, 0]
    meta["umap_2"] = adata.obsm["X_umap"][:, 1]
    meta["umap_uncorr_1"] = adata.obsm["X_umap_uncorrected"][:, 0]
    meta["umap_uncorr_2"] = adata.obsm["X_umap_uncorrected"][:, 1]
    meta["umap_harmony_1"] = adata.obsm["X_umap_harmony"][:, 0]
    meta["umap_harmony_2"] = adata.obsm["X_umap_harmony"][:, 1]
    meta["umap_scvi_1"] = adata.obsm["X_umap_scvi"][:, 0]
    meta["umap_scvi_2"] = adata.obsm["X_umap_scvi"][:, 1]
    meta_csv = OUT_DIR / "cell_metadata.csv"
    meta.to_csv(meta_csv, index=True, encoding="utf-8-sig")
    print(f"Saved metadata CSV: {meta_csv} ({len(meta):,} rows)", flush=True)

    # Save integrated h5ad
    adata.write_h5ad(OUT_H5AD, compression="gzip")
    print(f"[SAVED] {OUT_H5AD} | shape={adata.shape} ({OUT_H5AD.stat().st_size/1024**2:.1f} MB) | elapsed={(time.time()-t_all)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
