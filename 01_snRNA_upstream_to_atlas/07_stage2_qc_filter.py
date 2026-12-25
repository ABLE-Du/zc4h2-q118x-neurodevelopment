"""Stage-2D: Integrate CellBender-filtered matrices, raw GeneFull & Velocyto layers,
scDblFinder scores, apply snRNA-seq QC filtering, emit Stage-2 figures/tables & clean .h5ad."""

from __future__ import annotations

import gzip
from pathlib import Path

import anndata as ad
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io
import scipy.sparse as sp


SAMPLE_SHEET = Path(r"F:\ZC4H2项目\analysis\metadata\sample_sheet.csv")
UPSTREAM_DIR = Path(r"D:\ZC4H2_Analysis\upstream")
CB_DIR = Path(r"D:\ZC4H2_Analysis\cellbender")
QC_OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results\qc")
DOWNSTREAM_DIR = Path(r"D:\ZC4H2_Analysis\downstream")

FORCE_KEEP_GENES = {"Zc4h2", "iCre", "Xist", "Tsix", "Ddx3y", "Eif2s3y", "Uty", "Kdm5d", "Zkscan3"}
MIN_GENES = 500
MIN_UMI = 800
MAX_UMI_CAP = 60000
MAX_GENES_CAP = 10000
MAX_MT_PCT = 5.0
MAD_N = 5.0
MIN_CELLS_PER_GENE = 3


def read_cb_h5(h5_path: Path) -> tuple[sp.csc_matrix, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(h5_path, "r") as hf:
        g = hf["matrix"]
        data = g["data"][:]
        indices = g["indices"][:]
        indptr = g["indptr"][:]
        shape = tuple(int(x) for x in g["shape"][:])
        barcodes = np.array([b.decode("utf-8") if isinstance(b, bytes) else str(b) for b in g["barcodes"][:]])
        fg = g["features"]
        gene_ids = np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in fg["id"][:]])
        gene_names = np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in fg["name"][:]])
    mat = sp.csc_matrix((data, indices, indptr), shape=shape)
    return mat, barcodes, gene_ids, gene_names


def read_mtx_subset_by_bc_and_genes(
    mtx_dir: Path,
    mtx_name: str,
    target_barcodes: np.ndarray,
    target_gene_ids: np.ndarray,
) -> tuple[sp.csr_matrix, int, int]:
    """Read STARsolo raw MTX and slice/align exactly to (target_barcodes x target_gene_ids)."""
    bc_file = mtx_dir / "barcodes.tsv.gz" if (mtx_dir / "barcodes.tsv.gz").exists() else mtx_dir / "barcodes.tsv"
    ft_file = mtx_dir / "features.tsv.gz" if (mtx_dir / "features.tsv.gz").exists() else mtx_dir / "features.tsv"
    mx_file = mtx_dir / f"{mtx_name}.gz" if (mtx_dir / f"{mtx_name}.gz").exists() else mtx_dir / mtx_name

    open_bc = gzip.open if bc_file.suffix == ".gz" else open
    open_ft = gzip.open if ft_file.suffix == ".gz" else open
    with open_bc(bc_file, "rt") as f:
        src_bc = [l.strip() for l in f if l.strip()]
    with open_ft(ft_file, "rt") as f:
        src_genes = [l.rstrip("\n").split("\t")[0] for l in f]

    bc_idx_map = {b: i for i, b in enumerate(src_bc)}
    g_idx_map = {g: i for i, g in enumerate(src_genes)}

    col_idx = np.array([bc_idx_map.get(b, -1) for b in target_barcodes], dtype=np.int64)
    row_idx = np.array([g_idx_map.get(g, -1) for g in target_gene_ids], dtype=np.int64)
    n_bc_matched = int(np.sum(col_idx >= 0))
    n_g_matched = int(np.sum(row_idx >= 0))

    mat = scipy.io.mmread(mx_file).tocsc()
    # Subset columns first (fast on CSC), handling any unmatched barcode gracefully
    valid_col_mask = col_idx >= 0
    if np.all(valid_col_mask):
        sub_c = mat[:, col_idx]
    else:
        tmp_c = mat[:, col_idx[valid_col_mask]].tocoo()
        remap_c = np.flatnonzero(valid_col_mask)
        sub_c = sp.csc_matrix((tmp_c.data, (tmp_c.row, remap_c[tmp_c.col])), shape=(mat.shape[0], len(target_barcodes)))

    # Align rows (genes)
    if len(src_genes) == len(target_gene_ids) and np.all(row_idx == np.arange(len(target_gene_ids))):
        sub = sub_c
    else:
        sub_r = sub_c.tocsr()
        valid_row_mask = row_idx >= 0
        if np.all(valid_row_mask):
            sub = sub_r[row_idx, :]
        else:
            tmp_r = sub_r[row_idx[valid_row_mask], :].tocoo()
            remap_r = np.flatnonzero(valid_row_mask)
            sub = sp.csr_matrix((tmp_r.data, (remap_r[tmp_r.row], tmp_r.col)), shape=(len(target_gene_ids), len(target_barcodes)))
        return sub.T.tocsr().astype(np.float32), n_bc_matched, n_g_matched

    return sub.T.tocsr().astype(np.float32), n_bc_matched, n_g_matched


def mad(x: np.ndarray) -> float:
    med = np.median(x)
    return float(np.median(np.abs(x - med)))


def main() -> None:
    QC_OUT_DIR.mkdir(parents=True, exist_ok=True)
    DOWNSTREAM_DIR.mkdir(parents=True, exist_ok=True)
    samples_df = pd.read_csv(SAMPLE_SHEET)
    sample_order = samples_df["sample_id"].astype(str).tolist()

    adatas = []
    ambient_gene_deltas = None
    ref_gene_names = None
    ref_gene_ids = None
    ambient_rows = []

    for _, rec in samples_df.iterrows():
        sid = str(rec["sample_id"])
        filt_h5 = CB_DIR / sid / f"{sid}_cb_filtered.h5"
        dbl_csv = CB_DIR / sid / "scdblfinder_results.csv"
        gf_raw_dir = UPSTREAM_DIR / sid / "Solo.out" / "GeneFull" / "raw"
        vel_raw_dir = UPSTREAM_DIR / sid / "Solo.out" / "Velocyto" / "raw"

        print(f"\n[LOAD] {sid}...", flush=True)
        cb_csc, barcodes, gene_ids, gene_names = read_cb_h5(filt_h5)
        if ref_gene_ids is None:
            ref_gene_ids = gene_ids
            ref_gene_names = gene_names
            ambient_gene_deltas = np.zeros(len(gene_ids), dtype=np.float64)
        else:
            assert np.array_equal(gene_ids, ref_gene_ids), f"Gene ID order mismatch in {sid}"

        # Load pre-CellBender raw counts + Velocyto spliced/unspliced/ambiguous
        raw_csr, raw_bc_m, raw_g_m = read_mtx_subset_by_bc_and_genes(gf_raw_dir, "matrix.mtx", barcodes, gene_ids)
        sp_csr, sp_bc_m, sp_g_m = read_mtx_subset_by_bc_and_genes(vel_raw_dir, "spliced.mtx", barcodes, gene_ids)
        un_csr, _, _ = read_mtx_subset_by_bc_and_genes(vel_raw_dir, "unspliced.mtx", barcodes, gene_ids)
        am_csr, _, _ = read_mtx_subset_by_bc_and_genes(vel_raw_dir, "ambiguous.mtx", barcodes, gene_ids)

        bc_pct = 100.0 * sp_bc_m / max(len(barcodes), 1)
        g_pct = 100.0 * sp_g_m / max(len(gene_ids), 1)
        print(
            f"  cells={len(barcodes):6d} | raw matched={raw_bc_m}/{len(barcodes)} ({raw_g_m} g) "
            f"| velocyto matched={bc_pct:.2f}% bc, {g_pct:.2f}% genes",
            flush=True,
        )
        assert bc_pct >= 99.0 and g_pct >= 99.0, f"Velocyto alignment <99% for {sid}!"

        cb_csr = cb_csc.T.tocsr().astype(np.float32)

        # Track CellBender ambient removal stats across barcodes in cb_filtered
        raw_sum_gene = np.asarray(raw_csr.sum(axis=0)).ravel()
        cb_sum_gene = np.asarray(cb_csr.sum(axis=0)).ravel()
        delta_gene = np.maximum(raw_sum_gene - cb_sum_gene, 0.0)
        ambient_gene_deltas += delta_gene
        raw_tot = float(raw_sum_gene.sum())
        cb_tot = float(cb_sum_gene.sum())
        ambient_rows.append({
            "sample_id": sid,
            "raw_total_umi_in_cb_cells": int(round(raw_tot)),
            "cb_total_umi_in_cb_cells": int(round(cb_tot)),
            "removed_umi": int(round(raw_tot - cb_tot)),
            "removed_pct": round(100.0 * (raw_tot - cb_tot) / max(raw_tot, 1.0), 2),
        })

        obs = pd.DataFrame(index=pd.Index([f"{sid}_{b}" for b in barcodes], name="cell_id"))
        obs["barcode"] = barcodes
        obs["sample_id"] = sid
        obs["group_clean"] = str(rec["group_clean"])
        obs["genotype"] = str(rec["genotype"])
        obs["sex"] = str(rec["sex"])
        obs["cre_status"] = str(rec["cre_status"])
        obs["lane_batch"] = str(rec["lane_batch"])
        obs["raw_total_counts"] = np.asarray(raw_csr.sum(axis=1)).ravel()

        # Attach scDblFinder results
        dbl_df = pd.read_csv(dbl_csv)
        dbl_df = dbl_df.set_index("barcode")
        obs["doublet_class"] = obs["barcode"].map(dbl_df["scDblFinder.class"]).fillna("unscored")
        obs["doublet_score"] = obs["barcode"].map(dbl_df["scDblFinder.score"]).fillna(np.nan).astype(float)
        obs["cxds_score"] = obs["barcode"].map(dbl_df["scDblFinder.cxds_score"]).fillna(np.nan).astype(float)

        var = pd.DataFrame(index=pd.Index(gene_names, name="gene_symbol"))
        var["gene_ids"] = gene_ids
        a = ad.AnnData(X=cb_csr.copy(), obs=obs, var=var)
        a.var_names_make_unique()
        a.layers["counts"] = cb_csr
        a.layers["raw_counts"] = raw_csr
        a.layers["spliced"] = sp_csr
        a.layers["unspliced"] = un_csr
        a.layers["ambiguous"] = am_csr
        adatas.append(a)

    adata = ad.concat(adatas, axis=0, join="inner", merge="same")
    adata.obs["sample_id"] = pd.Categorical(adata.obs["sample_id"], categories=sample_order, ordered=True)
    adata.var["mt"] = adata.var_names.str.startswith("mt-")
    adata.var["ribo"] = adata.var_names.str.match(r"^Rp[sl]\d")
    adata.var["hb"] = adata.var_names.str.match(r"^Hb[ab]-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt", "ribo", "hb"], percent_top=None, log1p=True, inplace=True)

    # Save ambient removal summary + plot
    amb_df = pd.DataFrame(ambient_rows)
    amb_df.to_csv(QC_OUT_DIR / "02_cellbender_ambient_stats.csv", index=False, encoding="utf-8-sig")
    top_idx = np.argsort(ambient_gene_deltas)[::-1][:20]
    top_amb = pd.DataFrame({
        "gene": adata.var_names[top_idx].tolist(),
        "gene_id": adata.var["gene_ids"].iloc[top_idx].tolist(),
        "removed_umi_total": ambient_gene_deltas[top_idx].astype(int),
    })
    top_amb.to_csv(QC_OUT_DIR / "02_top_ambient_removed_genes.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=200)
    axes[0].bar(amb_df["sample_id"], amb_df["removed_pct"], color="#2b6cb0", edgecolor="black", lw=0.6)
    for idx_b, v in enumerate(amb_df["removed_pct"]):
        axes[0].text(idx_b, v + 0.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    axes[0].set_title("CellBender Ambient UMI Removed per Sample", fontweight="bold")
    axes[0].set_ylabel("% of Pre-CellBender UMIs Removed")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].grid(axis="y", ls=":", alpha=0.4)

    axes[1].barh(top_amb["gene"][::-1], top_amb["removed_umi_total"][::-1] / 1e6, color="#c05621", edgecolor="black", lw=0.5)
    axes[1].set_title("Top 20 Removed Ambient Genes (Cohort Total)", fontweight="bold")
    axes[1].set_xlabel("Removed UMIs (Millions)")
    axes[1].grid(axis="x", ls=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(QC_OUT_DIR / "02_cellbender_ambient_comparison.png", dpi=200)
    fig.savefig(QC_OUT_DIR / "02_cellbender_ambient_comparison.pdf")
    plt.close(fig)

    # Compute per-sample adaptive upper thresholds & filter flags
    pass_low = (adata.obs["n_genes_by_counts"] >= MIN_GENES) & (adata.obs["total_counts"] >= MIN_UMI)
    pass_high = np.zeros(adata.n_obs, dtype=bool)
    thresh_info = {}
    for sid in sample_order:
        m = (adata.obs["sample_id"] == sid).to_numpy()
        m_ref = m & pass_low.to_numpy()
        lu = adata.obs.loc[m_ref, "log1p_total_counts"].to_numpy()
        lg = adata.obs.loc[m_ref, "log1p_n_genes_by_counts"].to_numpy()
        u_hi = min(np.expm1(np.median(lu) + MAD_N * mad(lu)), MAX_UMI_CAP)
        g_hi = min(np.expm1(np.median(lg) + MAD_N * mad(lg)), MAX_GENES_CAP)
        thresh_info[sid] = (u_hi, g_hi)
        pass_high[m] = (
            (adata.obs.loc[m, "total_counts"].to_numpy() <= u_hi)
            & (adata.obs.loc[m, "n_genes_by_counts"].to_numpy() <= g_hi)
        )

    pass_mt = adata.obs["pct_counts_mt"] < MAX_MT_PCT
    pass_qc_pre_dbl = pass_low & pass_high & pass_mt
    pass_singlet = adata.obs["doublet_class"] == "singlet"
    pass_all = pass_qc_pre_dbl & pass_singlet

    # Build filtering summary table
    sum_rows = []
    for sid in sample_order:
        m = (adata.obs["sample_id"] == sid).to_numpy()
        n_pre = int(m.sum())
        n_low_rm = int((m & (~pass_low.to_numpy())).sum())
        n_high_rm = int((m & pass_low.to_numpy() & (~pass_high)).sum())
        n_mt_rm = int((m & pass_low.to_numpy() & pass_high & (~pass_mt.to_numpy())).sum())
        n_pre_dbl = int((m & pass_qc_pre_dbl.to_numpy()).sum())
        n_dbl_rm = int((m & pass_qc_pre_dbl.to_numpy() & (~pass_singlet.to_numpy())).sum())
        n_post = int((m & pass_all.to_numpy()).sum())
        u_hi, g_hi = thresh_info[sid]
        sum_rows.append({
            "sample_id": sid,
            "group_clean": adata.obs.loc[m, "group_clean"].iloc[0],
            "sex": adata.obs.loc[m, "sex"].iloc[0],
            "n_cb_filtered_pre": n_pre,
            "removed_low_gene_umi": n_low_rm,
            "removed_high_outlier": n_high_rm,
            "removed_high_mt": n_mt_rm,
            "n_pre_doublet_qc": n_pre_dbl,
            "removed_doublets": n_dbl_rm,
            "doublet_rate_in_qc_pct": round(100.0 * n_dbl_rm / max(n_pre_dbl, 1), 2),
            "n_retained_post": n_post,
            "retained_pct": round(100.0 * n_post / max(n_pre, 1), 2),
            "umi_upper_thresh": int(round(u_hi)),
            "gene_upper_thresh": int(round(g_hi)),
            "median_umi_pre": int(round(adata.obs.loc[m, "total_counts"].median())),
            "median_umi_post": int(round(adata.obs.loc[m & pass_all.to_numpy(), "total_counts"].median())),
            "median_genes_pre": int(round(adata.obs.loc[m, "n_genes_by_counts"].median())),
            "median_genes_post": int(round(adata.obs.loc[m & pass_all.to_numpy(), "n_genes_by_counts"].median())),
            "median_mt_pre": round(float(adata.obs.loc[m, "pct_counts_mt"].median()), 3),
            "median_mt_post": round(float(adata.obs.loc[m & pass_all.to_numpy(), "pct_counts_mt"].median()), 3),
        })
    qc_sum = pd.DataFrame(sum_rows)
    qc_sum.to_csv(QC_OUT_DIR / "02_qc_filtering_summary.csv", index=False, encoding="utf-8-sig")
    print("\n=== Stage-2 QC Filtering Summary ===", flush=True)
    print(qc_sum[["sample_id", "n_cb_filtered_pre", "removed_low_gene_umi", "removed_high_outlier", "removed_high_mt", "removed_doublets", "doublet_rate_in_qc_pct", "n_retained_post", "retained_pct"]].to_string(index=False), flush=True)

    # Plot 1: Before vs After QC Violin Plots
    fig, axes = plt.subplots(4, 2, figsize=(15, 13), dpi=200)
    metrics_cfg = [
        ("n_genes_by_counts", "Genes per Nucleus", (0, 8000)),
        ("total_counts", "UMIs per Nucleus", (0, 30000)),
        ("pct_counts_mt", "Mitochondrial %", (0, 10)),
        ("pct_counts_ribo", "Ribosomal %", (0, 10)),
    ]
    adata_post_vis = adata[pass_all].copy()
    for r_idx, (col, ylabel, ylim) in enumerate(metrics_cfg):
        for c_idx, (title, obj) in enumerate([("Before Filtering", adata), ("After Filtering", adata_post_vis)]):
            ax = axes[r_idx, c_idx]
            data_list = [obj.obs.loc[obj.obs["sample_id"] == s, col].to_numpy() for s in sample_order]
            parts = ax.violinplot(data_list, showmedians=True, showextrema=False)
            color = "#718096" if c_idx == 0 else "#2f855a"
            for pc in parts["bodies"]:
                pc.set_facecolor(color)
                pc.set_alpha(0.7)
            parts["cmedians"].set_color("black")
            ax.set_xticks(range(1, len(sample_order) + 1))
            ax.set_xticklabels(sample_order, rotation=25, ha="right", fontsize=8)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.set_ylim(*ylim)
            if r_idx == 0:
                ax.set_title(title, fontweight="bold", fontsize=11)
            if col == "n_genes_by_counts":
                ax.axhline(MIN_GENES, color="red", ls="--", lw=0.8)
            elif col == "total_counts":
                ax.axhline(MIN_UMI, color="red", ls="--", lw=0.8)
            elif col == "pct_counts_mt":
                ax.axhline(MAX_MT_PCT, color="red", ls="--", lw=0.8)
            ax.grid(axis="y", ls=":", alpha=0.4)
    fig.suptitle("snRNA-seq QC Metrics Before vs After Filtering (All 7 Samples)", fontweight="bold", fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(QC_OUT_DIR / "02_qc_violin_before_after.png", dpi=200)
    fig.savefig(QC_OUT_DIR / "02_qc_violin_before_after.pdf")
    plt.close(fig)

    # Plot 2: QC Scatter Plot (UMI vs Genes colored by mt%)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.8), dpi=200)
    axes_flat = axes.ravel()
    for i, sid in enumerate(sample_order):
        ax = axes_flat[i]
        m = (adata.obs["sample_id"] == sid).to_numpy()
        sub = adata.obs.loc[m]
        sc_p = ax.scatter(
            sub["total_counts"],
            sub["n_genes_by_counts"],
            c=np.clip(sub["pct_counts_mt"], 0, 10),
            cmap="viridis",
            s=1.5,
            alpha=0.6,
            rasterized=True,
            vmin=0,
            vmax=10,
        )
        u_hi, g_hi = thresh_info[sid]
        ax.axvline(MIN_UMI, color="red", ls="--", lw=0.8)
        ax.axhline(MIN_GENES, color="red", ls="--", lw=0.8)
        ax.axvline(u_hi, color="orange", ls=":", lw=0.8)
        ax.axhline(g_hi, color="orange", ls=":", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{sid}\n(n={len(sub):,}, kept={int((m & pass_all.to_numpy()).sum()):,})", fontsize=9, fontweight="bold")
        ax.set_xlabel("Total UMIs (log)", fontsize=8)
        ax.set_ylabel("Genes Detected (log)", fontsize=8)
        ax.grid(ls=":", alpha=0.3)
    axes_flat[-1].axis("off")
    cbar = fig.colorbar(sc_p, ax=axes_flat[-1], fraction=0.25, aspect=14, location="left")
    cbar.set_label("Mitochondrial % (clipped 0–10%)", fontsize=9)
    fig.suptitle("QC Scatter: Total UMIs vs Genes Detected Colored by mt%", fontweight="bold", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(QC_OUT_DIR / "02_qc_scatter_umi_vs_genes.png", dpi=200)
    fig.savefig(QC_OUT_DIR / "02_qc_scatter_umi_vs_genes.pdf")
    plt.close(fig)

    # Plot 3: Pre-doublet-removal UMAP showing doublet score & predicted doublets + per-sample rate
    print("\n[UMAP] Computing quick pre-doublet-removal UMAP for doublet visualization...", flush=True)
    adata_dbl_vis = adata[pass_qc_pre_dbl].copy()
    sc.pp.normalize_total(adata_dbl_vis, target_sum=1e4)
    sc.pp.log1p(adata_dbl_vis)
    sc.pp.highly_variable_genes(adata_dbl_vis, n_top_genes=3000, flavor="seurat_v3", layer="counts", subset=False)
    adata_dbl_vis = adata_dbl_vis[:, adata_dbl_vis.var["highly_variable"]].copy()
    sc.pp.scale(adata_dbl_vis, max_value=10)
    sc.tl.pca(adata_dbl_vis, n_comps=30, svd_solver="arpack")
    sc.pp.neighbors(adata_dbl_vis, n_neighbors=15, n_pcs=30)
    sc.tl.umap(adata_dbl_vis, random_state=42)

    xy = adata_dbl_vis.obsm["X_umap"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=200)
    # Score UMAP
    ord_s = np.argsort(adata_dbl_vis.obs["doublet_score"].fillna(0).to_numpy())
    p1 = axes[0].scatter(
        xy[ord_s, 0], xy[ord_s, 1],
        c=adata_dbl_vis.obs["doublet_score"].fillna(0).to_numpy()[ord_s],
        cmap="magma_r", s=1.0, alpha=0.75, rasterized=True, vmin=0, vmax=1,
    )
    cbar1 = fig.colorbar(p1, ax=axes[0], shrink=0.8)
    cbar1.set_label("scDblFinder Score")
    axes[0].set_title(f"Doublet Score (n={adata_dbl_vis.n_obs:,})", fontweight="bold")
    axes[0].set_xlabel("UMAP 1")
    axes[0].set_ylabel("UMAP 2")
    axes[0].set_xticks([])
    axes[0].set_yticks([])

    # Class UMAP
    is_dbl = (adata_dbl_vis.obs["doublet_class"] == "doublet").to_numpy()
    axes[1].scatter(xy[~is_dbl, 0], xy[~is_dbl, 1], c="#cbd5e0", s=0.8, alpha=0.5, label=f"Singlet ({int((~is_dbl).sum()):,})", rasterized=True)
    axes[1].scatter(xy[is_dbl, 0], xy[is_dbl, 1], c="#e53e3e", s=2.2, alpha=0.8, label=f"Doublet ({int(is_dbl.sum()):,}, {100*is_dbl.mean():.1f}%)", rasterized=True)
    axes[1].set_title("Predicted Doublet Locations", fontweight="bold")
    axes[1].set_xlabel("UMAP 1")
    axes[1].set_ylabel("UMAP 2")
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    axes[1].legend(markerscale=4, frameon=False, loc="best", fontsize=8)

    # Barplot of doublet rates
    axes[2].bar(qc_sum["sample_id"], qc_sum["doublet_rate_in_qc_pct"], color="#e53e3e", edgecolor="black", lw=0.6)
    for idx_b, v in enumerate(qc_sum["doublet_rate_in_qc_pct"]):
        axes[2].text(idx_b, v + 0.25, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    axes[2].set_title("Doublet Rate per Sample (Post-QC, Pre-Doublet)", fontweight="bold")
    axes[2].set_ylabel("Doublet Rate (%)")
    axes[2].tick_params(axis="x", rotation=30)
    axes[2].grid(axis="y", ls=":", alpha=0.4)

    fig.tight_layout()
    fig.savefig(QC_OUT_DIR / "02_doublet_umap.png", dpi=200)
    fig.savefig(QC_OUT_DIR / "02_doublet_umap.pdf")
    plt.close(fig)
    del adata_dbl_vis, adata_post_vis

    # Final filtered clean object
    adata_clean = adata[pass_all].copy()
    gene_cells = np.asarray((adata_clean.layers["counts"] > 0).sum(axis=0)).ravel()
    keep_genes = (gene_cells >= MIN_CELLS_PER_GENE) | adata_clean.var_names.isin(FORCE_KEEP_GENES)
    n_genes_before = adata_clean.n_vars
    adata_clean = adata_clean[:, keep_genes].copy()

    # Keep X = raw integer-like CellBender counts for downstream scVI/normalization
    adata_clean.X = adata_clean.layers["counts"].copy()
    out_h5ad = DOWNSTREAM_DIR / "02_qc_clean_all7.h5ad"
    adata_clean.write_h5ad(out_h5ad, compression="gzip")
    print(
        f"\n[SAVED] {out_h5ad} | shape={adata_clean.shape} "
        f"(genes {n_genes_before} -> {adata_clean.n_vars}, size={out_h5ad.stat().st_size/1024**2:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
