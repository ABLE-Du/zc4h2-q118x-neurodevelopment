"""Stage 5D: Generate 6 publication-grade figures (PNG+PDF) and mechanistic/thesis
cross-check heatmap & CSV table (Stage 5C)."""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import spearmanr


IN_H5AD = Path(r"D:\ZC4H2_Analysis\downstream\04_annotated_all7.h5ad")
OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results\stage5_de_enrichment")
PB_DIR = OUT_DIR / "pseudobulk_inputs"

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

SAMPLE_ORDER = [
    "ZC4H2_WT_1", "WT_1", "ZC4H2_WT_2",
    "ZC4H2_hemi_2", "ZC4H2_hemi_3",
    "ZC4H2_hete_1", "ZC4H2_hete_2",
]
CTRL_SUB_STYLE = {
    "wt_y":     {"color": "#1d4ed8", "marker": "^", "label": "Control_M (wt/y: ZC4H2_WT_1)"},
    "fl_y_WT1": {"color": "#0284c7", "marker": "o", "label": "Control_M (fl/y: WT_1, exon5 peak)"},
    "fl_y_WT2": {"color": "#0d9488", "marker": "s", "label": "Control_M (fl/y: ZC4H2_WT_2)"},
    "Hemi_M":   {"color": "#dc2626", "marker": "D", "label": "Hemi_M (fl/y;Cre+)"},
    "Hete_F":   {"color": "#7c3aed", "marker": "P", "label": "Hete_F (fl/wt;Cre+)"},
}

MECH_GENES = [
    "Zc4h2", "Rnf220", "Gli1", "Gli2", "Gli3", "Shh", "Ptch1",
    "Smad1", "Smad5", "Smad9", "Id1", "Id2", "Id3",
    "Notch1", "Cend1", "Phox2a", "Phox2b",
    "Trpv4", "Gria1", "Gria2", "Tfeb", "Zkscan3",
]
THESIS_GENES = [
    "Neurog2", "Lgr6", "Gdf7", "Elfn1", "Cabp7", "Ccn4", "Pecam1",
    "Actb", "Actg1", "Tubb5", "Atp6v0c", "Bsg", "Igfbpl1",
]


def smart_repel_labels(ax, xs, ys, texts, fontsize=6.8, color="#111111"):
    """Place volcano labels cleanly using adjustText when available."""
    if not texts:
        return
    txt_objs = []
    for x, y, t in zip(xs, ys, texts):
        txt_objs.append(
            ax.text(x, y, t, fontsize=fontsize, color=color, fontweight="bold",
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.72))
        )
    try:
        from adjustText import adjust_text
        adjust_text(
            txt_objs, ax=ax,
            arrowprops=dict(arrowstyle="-", color="#6b7280", lw=0.55, alpha=0.8),
            expand=(1.18, 1.25), force_text=(0.45, 0.55), lim=200,
        )
    except Exception:
        pass


def plot_fig1_pca_and_sensitivity(
    pca_df: pd.DataFrame,
    sens_df: pd.DataFrame,
    edger_l1: pd.DataFrame,
    deseq_l1: pd.DataFrame,
) -> None:
    print("  [Fig 1] 05_pseudobulk_pca_and_control_sensitivity.png/.pdf...", flush=True)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.8), facecolor="white")

    # Panel A & B: WholeBrain & Cortical_ExN autosomal PCA
    for ax, panel_name, title_txt in [
        (axes[0, 0], "WholeBrain", "A. Whole-Brain Autosomal Pseudobulk PCA (top 1,500 HVGs)"),
        (axes[0, 1], "Cortical_ExN", "B. Cortical_ExN Autosomal Pseudobulk PCA (top 1,500 HVGs)"),
    ]:
        sub = pca_df[(pca_df["panel"] == panel_name) & (pca_df["gene_set"] == "Autosomal_top1500")].copy()
        pc1_v = float(sub["PC1_var_pct"].iloc[0])
        pc2_v = float(sub["PC2_var_pct"].iloc[0])
        for cs, st in CTRL_SUB_STYLE.items():
            ss = sub[sub["control_sub"] == cs]
            if ss.empty:
                continue
            ax.scatter(ss["PC1"], ss["PC2"], s=145, c=st["color"], marker=st["marker"],
                       edgecolors="#111111", linewidths=0.7, label=st["label"], zorder=4)
        ax.axhline(0, color="#d1d5db", lw=0.7, ls="--", zorder=1)
        ax.axvline(0, color="#d1d5db", lw=0.7, ls="--", zorder=1)
        short_names = {
            "ZC4H2_WT_1": "WT_1*\n(L3-5)", "WT_1": "WT_1(fl)\n(L3-5)", "ZC4H2_WT_2": "WT_2\n(L2-4)",
            "ZC4H2_hemi_2": "hemi_2\n(L2-4)", "ZC4H2_hemi_3": "hemi_3\n(L2-4)",
            "ZC4H2_hete_1": "hete_1\n(L3-5)", "ZC4H2_hete_2": "hete_2\n(L2-4)",
        }
        xvals, yvals = sub["PC1"].to_numpy(), sub["PC2"].to_numpy()
        xpad = (xvals.max() - xvals.min()) * 0.16 + 2.0
        ypad = (yvals.max() - yvals.min()) * 0.18 + 2.0
        ax.set_xlim(xvals.min() - xpad, xvals.max() + xpad)
        ax.set_ylim(yvals.min() - ypad, yvals.max() + ypad)
        smart_repel_labels(
            ax, xvals.tolist(), yvals.tolist(),
            [short_names.get(s, s) for s in sub["sample_id"].tolist()],
            fontsize=7.3, color="#1f2937",
        )
        ax.set_xlabel(f"PC1 ({pc1_v:.1f}% variance; separates L003-5 vs L002-4)", fontsize=9.8, fontweight="bold")
        ax.set_ylabel(f"PC2 ({pc2_v:.1f}% variance)", fontsize=10.5, fontweight="bold")
        ax.set_title(title_txt, fontsize=11.5, fontweight="bold", pad=8)
        ax.grid(alpha=0.22)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    axes[0, 0].legend(loc="best", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.9)

    # Panel C: Leave-one-control-out Spearman r across 12 L1 lineages
    ax_c = axes[1, 0]
    sdf = sens_df.set_index("celltype").loc[L1_ORDER[::-1]]
    y = np.arange(len(L1_ORDER))
    h = 0.21
    ax_c.barh(y + 1.5 * h, sdf["r_p05_noWT1_vs_full"], height=h, color="#0284c7", label="no_WT1 (P<0.05 genes)")
    ax_c.barh(y + 0.5 * h, sdf["r_p05_flOnly_vs_full"], height=h, color="#0d9488", label="fl_only (P<0.05 genes)")
    ax_c.barh(y - 0.5 * h, sdf["r_all_noWT1_vs_full"], height=h, color="#93c5fd", label="no_WT1 (all genes)")
    ax_c.barh(y - 1.5 * h, sdf["r_all_flOnly_vs_full"], height=h, color="#99f6e4", label="fl_only (all genes)")
    ax_c.axvline(0.80, color="#dc2626", ls="--", lw=1.0, alpha=0.8)
    ax_c.set_yticks(y)
    ax_c.set_yticklabels(sdf.index, fontsize=8.4, fontweight="bold")
    ax_c.set_xlim(0.7, 1.02)
    ax_c.set_xlabel("Spearman correlation (log2FC vs full 3-control model)", fontsize=9.8, fontweight="bold")
    ax_c.set_title("C. Leave-One-Control-Out Sensitivity Across 12 L1 Lineages", fontsize=11.5, fontweight="bold", pad=8)
    ax_c.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.92)
    ax_c.grid(axis="x", alpha=0.25)
    ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

    # Panel D: edgeR vs DESeq2 log2FC concordance in Cortical_ExN
    ax_d = axes[1, 1]
    e_c = edger_l1[edger_l1["celltype"] == "Cortical_ExN"][["gene", "logFC", "PValue", "FDR"]]
    d_c = deseq_l1[deseq_l1["celltype"] == "Cortical_ExN"][["gene", "log2FoldChange", "pvalue", "padj"]]
    mrg = e_c.merge(d_c, on="gene", how="inner").dropna(subset=["logFC", "log2FoldChange"])
    r_val, _ = spearmanr(mrg["logFC"], mrg["log2FoldChange"])
    # Clip extreme visualization outliers softly
    x_clip = np.clip(mrg["logFC"].to_numpy(), -6, 6)
    y_clip = np.clip(mrg["log2FoldChange"].to_numpy(), -6, 6)
    sig_mk = (mrg["PValue"] < 0.01) & (mrg["logFC"].abs() > 0.5)
    ax_d.scatter(x_clip[~sig_mk], y_clip[~sig_mk], s=5, c="#cbd5e1", alpha=0.45, linewidths=0, rasterized=True, label="Other genes")
    ax_d.scatter(x_clip[sig_mk], y_clip[sig_mk], s=14, c="#dc2626", alpha=0.80, linewidths=0, label="edgeR P<0.01 & |LFC|>0.5")
    ax_d.plot([-5.5, 5.5], [-5.5, 5.5], ls="--", color="#111111", lw=1.0)
    ax_d.text(0.04, 0.92, f"Spearman r = {r_val:.4f}\n(n = {len(mrg):,} genes)",
              transform=ax_d.transAxes, fontsize=9.8, fontweight="bold", va="top",
              bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#9ca3af"))
    ax_d.set_xlabel("edgeR-QLF log2FC (Hemi_M vs Control_M)", fontsize=10.0, fontweight="bold")
    ax_d.set_ylabel("DESeq2 log2FC (Hemi_M vs Control_M)", fontsize=10.0, fontweight="bold")
    ax_d.set_title("D. edgeR vs DESeq2 Concordance (Cortical_ExN)", fontsize=11.5, fontweight="bold", pad=8)
    ax_d.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white")
    ax_d.grid(alpha=0.22)
    ax_d.spines["top"].set_visible(False); ax_d.spines["right"].set_visible(False)

    fig.suptitle("Stage 5 Quality Control: Pseudobulk Autosomal PCA, Control Sensitivity & Method Concordance",
                 fontsize=14.5, fontweight="bold", y=0.975)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"05_pseudobulk_pca_and_control_sensitivity.{ext}",
                    dpi=260 if ext == "png" else 300, facecolor="white")
    plt.close(fig)


def plot_fig2_manhattan_L1(edger_l1: pd.DataFrame, sum_l1: pd.DataFrame) -> None:
    print("  [Fig 2] 05_multi_celltype_manhattan_L1.png/.pdf...", flush=True)
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(19.5, 8.6), facecolor="white")

    n_fdr05 = int((sum_l1["edgeR_FDR05_up"] + sum_l1["edgeR_FDR05_down"]).sum())
    n_canon_xy = int(sum_l1["n_canon_XY_FDR05"].sum())

    for i, ct in enumerate(L1_ORDER):
        sub = edger_l1[edger_l1["celltype"] == ct].copy()
        # Background shading bands
        ax.axvspan(i - 0.42, i + 0.42, color="#f3f4f6" if i % 2 == 0 else "#ffffff", zorder=0)
        lfc = np.clip(sub["logFC"].to_numpy(), -5.5, 5.5)
        jitter = rng.uniform(-0.34, 0.34, size=len(sub))
        fdr = sub["FDR"].to_numpy()
        pval = sub["PValue"].to_numpy()

        is_fdr_up = (fdr < 0.05) & (lfc > 0)
        is_fdr_dn = (fdr < 0.05) & (lfc < 0)
        is_nom_up = (~is_fdr_up) & (pval < 0.01) & (lfc > 0.5)
        is_nom_dn = (~is_fdr_dn) & (pval < 0.01) & (lfc < -0.5)
        is_ns = ~(is_fdr_up | is_fdr_dn | is_nom_up | is_nom_dn)

        ax.scatter(i + jitter[is_ns], lfc[is_ns], s=3.5, c="#d1d5db", alpha=0.45, linewidths=0, rasterized=True, zorder=1)
        ax.scatter(i + jitter[is_nom_up], lfc[is_nom_up], s=14, c="#fca5a5", alpha=0.80, linewidths=0, zorder=2)
        ax.scatter(i + jitter[is_nom_dn], lfc[is_nom_dn], s=14, c="#93c5fd", alpha=0.80, linewidths=0, zorder=2)
        if np.any(is_fdr_up):
            ax.scatter(i + jitter[is_fdr_up], lfc[is_fdr_up], s=26, c="#b91c1c", alpha=0.95, linewidths=0.3, edgecolors="#111111", zorder=4)
        if np.any(is_fdr_dn):
            ax.scatter(i + jitter[is_fdr_dn], lfc[is_fdr_dn], s=26, c="#1d4ed8", alpha=0.95, linewidths=0.3, edgecolors="#111111", zorder=4)

        # Annotate top 2 up and top 2 down nominal/FDR genes (named, skip ENSMUSG/Gm noise)
        clean_sub = sub[~sub["gene"].astype(str).str.match(r"^(ENSMUSG|Gm\d)|Rik$")]
        top_up = clean_sub[(clean_sub["PValue"] < 0.01) & (clean_sub["logFC"] > 0.5)].sort_values("PValue").head(2)
        top_dn = clean_sub[(clean_sub["PValue"] < 0.01) & (clean_sub["logFC"] < -0.5)].sort_values("PValue").head(2)
        for rank_k, (_, r) in enumerate(top_up.iterrows()):
            y_pos = min(float(r["logFC"]), 5.2) + rank_k * 0.42 + 0.16
            ax.text(i, min(y_pos, 5.75), str(r["gene"]), fontsize=6.5, fontweight="bold",
                    color="#991b1b", ha="center", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.72), zorder=5)
        for rank_k, (_, r) in enumerate(top_dn.iterrows()):
            y_pos = max(float(r["logFC"]), -5.2) - rank_k * 0.42 - 0.16
            ax.text(i, max(y_pos, -5.75), str(r["gene"]), fontsize=6.5, fontweight="bold",
                    color="#1e3a8a", ha="center", va="top",
                    bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.72), zorder=5)

    # Colored celltype boxes along y=0
    l1_colors = [
        "#1f77b4", "#17becf", "#98c1d9", "#d62728", "#ff7f0e", "#e377c2",
        "#9467bd", "#2ca02c", "#bcbd22", "#8c564b", "#ff1493", "#4d4d4d",
    ]
    for i, (ct, col) in enumerate(zip(L1_ORDER, l1_colors)):
        n_up = int(sum_l1.loc[sum_l1["celltype"] == ct, "edgeR_P01_LFC05_up"].iloc[0])
        n_dn = int(sum_l1.loc[sum_l1["celltype"] == ct, "edgeR_P01_LFC05_down"].iloc[0])
        ax.text(i, 0, ct.replace("_", "\n"), fontsize=6.6, fontweight="bold",
                color="white", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.28", fc=col, ec="#111111", lw=0.45, alpha=0.92), zorder=6)
        ax.text(i, 6.08, f"↑{n_up} / ↓{n_dn}", fontsize=6.8, color="#374151", ha="center", va="center", fontweight="bold")

    ax.axhline(0.5, ls=":", color="#9ca3af", lw=0.7)
    ax.axhline(-0.5, ls=":", color="#9ca3af", lw=0.7)
    ax.set_xlim(-0.55, len(L1_ORDER) - 0.45)
    ax.set_ylim(-6.1, 6.38)
    ax.set_xticks(range(len(L1_ORDER)))
    ax.set_xticklabels([""] * len(L1_ORDER))
    ax.set_ylabel("edgeR-QLF log2FC (Hemi_M vs Control_M, clipped ±5.5)", fontsize=10.8, fontweight="bold")

    handles = [
        Line2D([0], [0], marker="o", color="w", label="FDR<0.05 Up (0 in L1)", markerfacecolor="#b91c1c", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="FDR<0.05 Down (0 in L1)", markerfacecolor="#1d4ed8", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="Nominal P<0.01 & log2FC>0.5", markerfacecolor="#fca5a5", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="Nominal P<0.01 & log2FC<-0.5", markerfacecolor="#93c5fd", markersize=7),
    ]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, -0.09), ncol=4, fontsize=8.5, frameon=False)
    ax.set_title(
        f"Multi-Lineage Pseudobulk DE Manhattan Plot (Same-Sex: Hemi_M 2M vs Control_M 3M)\n"
        f"Total L1 edgeR FDR<0.05 = {n_fdr05}  |  Canonical X/Y False Positives (Xist/Tsix/Eif2s3y/Uty/Kdm5d/Ddx3y) = {n_canon_xy}  |  Top labels show P<0.01 & |LFC|>0.5 counts",
        fontsize=12.8, fontweight="bold", pad=12,
    )
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.spines["bottom"].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"05_multi_celltype_manhattan_L1.{ext}",
                    dpi=260 if ext == "png" else 300, facecolor="white")
    plt.close(fig)


def plot_fig3_volcanos(edger_l1: pd.DataFrame, edger_l2: pd.DataFrame) -> None:
    print("  [Fig 3] 05_volcano_panels_L1_and_L2.png/.pdf...", flush=True)
    panels = [
        ("L1", "Cortical_ExN"),
        ("L1", "Subcortical_ExN_Mod"),
        ("L1", "Telencephalic_GABA"),
        ("L1", "Striatal_MSN"),
        ("L1", "Radial_Glia_Astro"),
        ("L1", "OPC_Oligo"),
        ("L2", "ExN_L2_4_IT_Mef2c"),
        ("L2", "Thal_Relay_Rnf220"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(21.0, 10.6), facecolor="white")

    for ax, (lvl, ct) in zip(axes.flat, panels):
        df = (edger_l1 if lvl == "L1" else edger_l2)
        sub = df[df["celltype"] == ct].copy()
        sub["neglog10p"] = -np.log10(np.maximum(sub["PValue"].to_numpy(), 1e-15))
        lfc = sub["logFC"].to_numpy()
        y = sub["neglog10p"].to_numpy()
        fdr = sub["FDR"].to_numpy()
        pval = sub["PValue"].to_numpy()

        fdr_up = (fdr < 0.05) & (lfc > 0)
        fdr_dn = (fdr < 0.05) & (lfc < 0)
        nom_up = (~fdr_up) & (pval < 0.01) & (lfc > 0.5)
        nom_dn = (~fdr_dn) & (pval < 0.01) & (lfc < -0.5)
        ns = ~(fdr_up | fdr_dn | nom_up | nom_dn)

        ax.scatter(lfc[ns], y[ns], s=4.5, c="#d1d5db", alpha=0.45, linewidths=0, rasterized=True)
        ax.scatter(lfc[nom_up], y[nom_up], s=11, c="#fca5a5", alpha=0.80, linewidths=0)
        ax.scatter(lfc[nom_dn], y[nom_dn], s=11, c="#93c5fd", alpha=0.80, linewidths=0)
        if np.any(fdr_up):
            ax.scatter(lfc[fdr_up], y[fdr_up], s=16, c="#b91c1c", alpha=0.92, linewidths=0)
        if np.any(fdr_dn):
            ax.scatter(lfc[fdr_dn], y[fdr_dn], s=16, c="#1d4ed8", alpha=0.92, linewidths=0)

        ax.axvline(0.5, ls=":", color="#6b7280", lw=0.7)
        ax.axvline(-0.5, ls=":", color="#6b7280", lw=0.7)
        ax.axhline(2.0, ls=":", color="#6b7280", lw=0.7)

        # Pick clean top genes + highlight Zc4h2 and Rnf220 if present
        clean = sub[~sub["gene"].astype(str).str.match(r"^(ENSMUSG|Gm\d)|Rik$")]
        lbl_df_list = [
            clean[(clean["PValue"] < 0.01) & (clean["logFC"] > 0.5)].sort_values("PValue").head(5),
            clean[(clean["PValue"] < 0.01) & (clean["logFC"] < -0.5)].sort_values("PValue").head(5),
            sub[sub["gene"].isin(["Zc4h2", "Rnf220"])],
        ]
        lbl_df = pd.concat(lbl_df_list, axis=0).drop_duplicates(subset=["gene"])
        # Keep top ~10 labels max for readability
        lbl_df = lbl_df.sort_values("PValue").head(11)
        # Ensure Zc4h2 & Rnf220 always stay if present
        must = sub[sub["gene"].isin(["Zc4h2", "Rnf220"])]
        lbl_df = pd.concat([lbl_df, must], axis=0).drop_duplicates(subset=["gene"])

        smart_repel_labels(ax, lbl_df["logFC"].tolist(), lbl_df["neglog10p"].tolist(),
                           lbl_df["gene"].tolist(), fontsize=6.4)

        n_f05 = int((fdr < 0.05).sum())
        n_p01 = int(((pval < 0.01) & (np.abs(lfc) > 0.5)).sum())
        title_col = "#b91c1c" if n_f05 > 10 else "#111827"
        ax.set_title(f"{lvl}: {ct}\n(FDR<0.05: {n_f05}  |  P<0.01 & |LFC|>0.5: {n_p01})",
                     fontsize=9.8, fontweight="bold", color=title_col, pad=5)
        ax.set_xlabel("log2FC (Hemi_M / Control_M)", fontsize=8.5)
        ax.set_ylabel("-log10(P-value)", fontsize=8.5)
        ax.grid(alpha=0.18)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    handles = [
        Line2D([0], [0], marker="o", color="w", label="FDR<0.05 Up", markerfacecolor="#b91c1c", markersize=6.5),
        Line2D([0], [0], marker="o", color="w", label="FDR<0.05 Down", markerfacecolor="#1d4ed8", markersize=6.5),
        Line2D([0], [0], marker="o", color="w", label="P<0.01 & LFC>0.5", markerfacecolor="#fca5a5", markersize=6.5),
        Line2D([0], [0], marker="o", color="w", label="P<0.01 & LFC<-0.5", markerfacecolor="#93c5fd", markersize=6.5),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=4, fontsize=9.0, frameon=False)
    fig.suptitle("Same-Sex Pseudobulk Volcano Plots (edgeR-QLF: Hemi_M 2M vs Control_M 3M)",
                 fontsize=14.5, fontweight="bold", y=0.975)
    fig.tight_layout(rect=[0, 0.04, 1, 0.945])
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"05_volcano_panels_L1_and_L2.{ext}",
                    dpi=260 if ext == "png" else 300, facecolor="white")
    plt.close(fig)


def plot_fig4_enrichment(
    gsea_go_l1: pd.DataFrame,
    gsea_kegg_l1: pd.DataFrame,
    gsea_go_l2: pd.DataFrame,
    gsea_kegg_l2: pd.DataFrame,
) -> None:
    print("  [Fig 4] 05_enrichment_dotplot_and_gsea.png/.pdf...", flush=True)
    # Panel A: Top GO BP GSEA terms across active L1 lineages
    active_l1 = [
        "Cortical_ExN", "Subcortical_ExN_Mod", "Subcortical_Maturing_N",
        "Telencephalic_GABA", "Striatal_MSN", "Radial_Glia_Astro",
        "Choroid_Ependymal", "Vascular_Meningeal",
    ]
    go_l1_sig = gsea_go_l1[(gsea_go_l1["celltype"].isin(active_l1)) & (gsea_go_l1["p.adjust"] < 0.05)].copy()
    # Select up to 3 top distinct terms per active lineage (by p.adjust), deduplicated
    picked_terms = []
    for ct in active_l1:
        s = go_l1_sig[go_l1_sig["celltype"] == ct].sort_values("p.adjust")
        added = 0
        for d in s["Description"].tolist():
            if d not in picked_terms:
                picked_terms.append(d)
                added += 1
            if added >= 3:
                break
    go_terms = picked_terms[:22]

    # Panel B: Top KEGG GSEA terms across L1 + key L2 (Thal_Relay_Rnf220, Astrocyte_Glioblast)
    kg_cols_order = [
        ("L1", "Cortical_ExN"),
        ("L1", "Subcortical_ExN_Mod"),
        ("L1", "Subcortical_Maturing_N"),
        ("L1", "Telencephalic_GABA"),
        ("L1", "Striatal_MSN"),
        ("L1", "Radial_Glia_Astro"),
        ("L2", "Thal_Relay_Rnf220"),
        ("L2", "Astrocyte_Glioblast"),
        ("L2", "ExN_L6_CT"),
    ]
    kg1 = gsea_kegg_l1.copy(); kg1["col_key"] = "L1:" + kg1["celltype"]
    kg2 = gsea_kegg_l2.copy(); kg2["col_key"] = "L2:" + kg2["celltype"]
    kg_all = pd.concat([kg1, kg2], axis=0, ignore_index=True)
    kg_keys = [f"{lv}:{ct}" for lv, ct in kg_cols_order]
    kg_sig = kg_all[(kg_all["col_key"].isin(kg_keys)) & (kg_all["p.adjust"] < 0.05)].copy()
    # Exclude obviously irrelevant infectious/non-brain KEGG disease maps from the summary dotplot
    skip_pat = r"Coronavirus|Salmonella|trypanosomiasis|amoebiasis|leishmaniasis|malaria|hepatitis|influenza|HIV|measles|tuberculosis|pertussis|shigellosis|yersinia|staphylococcus|herpes|human papilloma|epstein|sarcoma|cancer|carcinoma|salivary"
    kg_sig_clean = kg_sig[~kg_sig["Description"].str.contains(skip_pat, case=False, regex=True)]
    picked_kg = []
    for ck in kg_keys:
        s = kg_sig_clean[kg_sig_clean["col_key"] == ck].sort_values("p.adjust")
        added = 0
        for d in s["Description"].tolist():
            if d not in picked_kg:
                picked_kg.append(d)
                added += 1
            if added >= 3:
                break
    kg_terms = picked_kg[:22]

    fig = plt.figure(figsize=(21.0, 10.6), facecolor="white")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.05], wspace=0.58,
                           left=0.22, right=0.96, top=0.87, bottom=0.16)

    def draw_dot_panel(ax, df_src, col_keys, col_labels, terms, title_str, key_col="celltype"):
        sub = df_src[df_src[key_col].isin(col_keys) & df_src["Description"].isin(terms)]
        xs, ys, nes_v, sz_v, sig_border = [], [], [], [], []
        for _, r in sub.iterrows():
            xi = col_keys.index(r[key_col])
            yi = terms.index(r["Description"])
            padj = max(float(r["p.adjust"]), 1e-12)
            xs.append(xi); ys.append(yi)
            nes_v.append(float(r["NES"]))
            sz_v.append(min(-np.log10(padj), 8.0) * 34 + 28)
            sig_border.append("#111111" if padj < 0.05 else "#9ca3af")
        sc_p = ax.scatter(xs, ys, c=nes_v, s=sz_v, cmap="RdBu_r", vmin=-2.4, vmax=2.4,
                          edgecolors=sig_border, linewidths=0.85, zorder=3)
        ax.set_xticks(range(len(col_keys)))
        ax.set_xticklabels(col_labels, rotation=42, ha="right", fontsize=8.2, fontweight="bold")
        ax.set_yticks(range(len(terms)))
        ax.set_yticklabels([t[:46] for t in terms], fontsize=7.9)
        ax.invert_yaxis()
        ax.grid(alpha=0.25, zorder=0)
        ax.set_title(title_str, fontsize=11.5, fontweight="bold", pad=10)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        return sc_p

    ax_a = fig.add_subplot(gs[0, 0])
    sc_a = draw_dot_panel(
        ax_a, gsea_go_l1, active_l1,
        [c.replace("_", " ") for c in active_l1],
        go_terms, "A. Preranked GSEA: GO Biological Process (L1 Lineages)",
        key_col="celltype",
    )

    ax_b = fig.add_subplot(gs[0, 1])
    sc_b = draw_dot_panel(
        ax_b, kg_all, kg_keys,
        [f"{ct}" + (" (L2)" if lv == "L2" else "") for lv, ct in kg_cols_order],
        kg_terms, "B. Preranked GSEA: KEGG Pathways (L1 & Key L2 Subtypes)",
        key_col="col_key",
    )

    cb = fig.colorbar(sc_b, ax=[ax_a, ax_b], fraction=0.018, pad=0.025, aspect=28)
    cb.set_label("NES (red = up in Hemi_M, blue = down)", fontsize=9.2, fontweight="bold")

    sz_handles = [
        Line2D([0], [0], marker="o", color="w", label="padj=0.25 (grey rim)", markerfacecolor="#9ca3af", markersize=5),
        Line2D([0], [0], marker="o", color="w", label="padj=0.05 (black rim)", markerfacecolor="#6b7280", markeredgecolor="#111111", markersize=7.5),
        Line2D([0], [0], marker="o", color="w", label="padj=1e-4", markerfacecolor="#6b7280", markeredgecolor="#111111", markersize=11),
        Line2D([0], [0], marker="o", color="w", label="padj≤1e-8", markerfacecolor="#6b7280", markeredgecolor="#111111", markersize=14),
    ]
    fig.legend(handles=sz_handles, loc="lower center", bbox_to_anchor=(0.56, 0.015), ncol=4, fontsize=8.8, frameon=False)
    fig.suptitle("Functional Enrichment Summary (clusterProfiler Preranked GSEA: Hemi_M vs Control_M)",
                 fontsize=14.8, fontweight="bold", y=0.955)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"05_enrichment_dotplot_and_gsea.{ext}",
                    dpi=260 if ext == "png" else 300, facecolor="white")
    plt.close(fig)


def plot_fig5_heteF_dosage_and_xci(
    adata: sc.AnnData,
    focus_df: pd.DataFrame,
    edger_l1_auto: pd.DataFrame,
    edger_l1: pd.DataFrame,
    edger_l2: pd.DataFrame,
    hf_sum: pd.DataFrame,
) -> None:
    print("  [Fig 5] 05_heteF_dosage_and_xci_mosaicism.png/.pdf...", flush=True)
    fig = plt.figure(figsize=(21.5, 7.6), facecolor="white")
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.02, 1.10, 1.18], wspace=0.42,
                           left=0.05, right=0.97, top=0.83, bottom=0.17)

    # Panel A: Per-sample WholeBrain Xist & Zc4h2 CPM + Rnf220
    ax_a = fig.add_subplot(gs[0, 0])
    wb_f = focus_df[(focus_df["level"] == "WholeBrain") & (focus_df["gene"].isin(["Zc4h2", "Xist", "Eif2s3y"]))].copy()
    piv = wb_f.pivot(index="sample_id", columns="gene", values="cpm").reindex(SAMPLE_ORDER)
    x = np.arange(len(SAMPLE_ORDER))
    ax_a2 = ax_a.twinx()
    b1 = ax_a.bar(x - 0.18, piv["Xist"], width=0.34, color="#9333ea", alpha=0.85, label="Xist (left axis)")
    b2 = ax_a.bar(x + 0.18, piv["Eif2s3y"], width=0.34, color="#0284c7", alpha=0.85, label="Eif2s3y (left axis)")
    l1 = ax_a2.plot(x, piv["Zc4h2"], color="#dc2626", marker="o", lw=2.0, markersize=7, label="Zc4h2 (right axis)")
    ax_a.set_yscale("symlog", linthresh=2.0)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(["WT_1\n(wt/y)", "WT_1\n(fl/y)", "WT_2\n(fl/y)", "hemi_2\n(M)", "hemi_3\n(M)", "hete_1\n(F)", "hete_2\n(F)"],
                         fontsize=7.7)
    ax_a.set_ylabel("Xist / Eif2s3y CPM (symlog)", fontsize=9.5, fontweight="bold")
    ax_a2.set_ylabel("Zc4h2 CPM (linear)", fontsize=9.5, fontweight="bold", color="#dc2626")
    ax_a2.set_ylim(0, max(piv["Zc4h2"].max() * 1.45, 25))
    ax_a2.tick_params(axis="y", colors="#dc2626")
    ax_a.axvline(2.5, ls="--", color="#374151", lw=0.9)
    ax_a.axvline(4.5, ls="--", color="#374151", lw=0.9)
    lines_h = [b1, b2, l1[0]]
    ax_a.legend(lines_h, [h.get_label() for h in lines_h], loc="upper left", fontsize=7.6, frameon=True, facecolor="white")
    ax_a.set_title("A. Sex & Zc4h2 Whole-Brain CPM\n(Clean male/female separation; 0 swap)", fontsize=10.8, fontweight="bold", pad=8)
    ax_a.spines["top"].set_visible(False); ax_a2.spines["top"].set_visible(False)

    # Panel B: Per-L1 Hete_F autosomal dosage slope & Spearman r (with shared-control null note)
    ax_b = fig.add_subplot(gs[0, 1])
    hs = hf_sum.set_index("celltype").loc[L1_ORDER[::-1]]
    yb = np.arange(len(L1_ORDER))
    ax_b.barh(yb + 0.19, hs["spearman_r_HemiP05"], height=0.36, color="#7c3aed", alpha=0.88, label="Spearman r (Hemi P<0.05)")
    ax_b.barh(yb - 0.19, hs["ols_slope_HeteF_on_HemiM"], height=0.36, color="#f59e0b", alpha=0.88, label="OLS dosage slope (Hete_F ~ Hemi_M)")
    ax_b.axvline(0.40, ls="--", color="#dc2626", lw=1.0, label="Shared-control null (r≈0.40)")
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([c.replace("_", " ") for c in hs.index], fontsize=8.0, fontweight="bold")
    ax_b.set_xlim(0, 0.92)
    ax_b.set_xlabel("Correlation / OLS slope (autosomes only)", fontsize=9.5, fontweight="bold")
    ax_b.set_title("B. Hete_F Autosomal Dosage Across 12 L1\n(78–86% direction concordant; note shared-ctrl null)", fontsize=10.6, fontweight="bold", pad=8)
    ax_b.legend(loc="lower right", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)
    ax_b.grid(axis="x", alpha=0.22)
    ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)

    # Panel C: Single-nucleus Thal_Relay_Rnf220 4-step allele-dose signature score!
    ax_c = fig.add_subplot(gs[0, 2])
    thal_de = edger_l2[(edger_l2["celltype"] == "Thal_Relay_Rnf220") & (edger_l2["is_autosome"].astype(str).str.lower() == "true")].copy()
    up_g = thal_de[(thal_de["FDR"] < 0.05) & (thal_de["logFC"] > 0.75)].sort_values("PValue")["gene"].head(40).tolist()
    dn_g = thal_de[(thal_de["FDR"] < 0.05) & (thal_de["logFC"] < -0.75)].sort_values("PValue")["gene"].head(40).tolist()
    up_g = [g for g in up_g if g in adata.var_names]
    dn_g = [g for g in dn_g if g in adata.var_names]

    sub_thal = adata[adata.obs["celltype_L2"].astype(str) == "Thal_Relay_Rnf220", :].copy()
    sc.tl.score_genes(sub_thal, gene_list=up_g, score_name="thal_up", use_raw=False, random_state=42)
    sc.tl.score_genes(sub_thal, gene_list=dn_g, score_name="thal_dn", use_raw=False, random_state=42)
    sub_thal.obs["thal_sig"] = sub_thal.obs["thal_up"] - sub_thal.obs["thal_dn"]

    # Map into 4 allele-dose bins ordered by Stage 1 q118x mutant %
    def dose_bin(s):
        if s in ("ZC4H2_WT_1", "WT_1", "ZC4H2_WT_2"):
            return "Control_M\n(0% mut, n=881)"
        if s == "ZC4H2_hete_2":
            return "hete_2 (F)\n(37.9% mut, n=188)"
        if s == "ZC4H2_hete_1":
            return "hete_1 (F)\n(54.6% mut, n=289)"
        return "Hemi_M\n(100% mut, n=509)"

    bin_order = [
        "Control_M\n(0% mut, n=881)",
        "hete_2 (F)\n(37.9% mut, n=188)",
        "hete_1 (F)\n(54.6% mut, n=289)",
        "Hemi_M\n(100% mut, n=509)",
    ]
    bin_cols = ["#2563eb", "#a78bfa", "#7c3aed", "#dc2626"]
    sub_thal.obs["dose_bin"] = sub_thal.obs["sample_id"].astype(str).map(dose_bin)

    data_bins = [sub_thal.obs.loc[sub_thal.obs["dose_bin"] == b, "thal_sig"].to_numpy() for b in bin_order]
    parts = ax_c.violinplot(data_bins, orientation="vertical", showmeans=False, showmedians=True, showextrema=False, widths=0.72)
    for body, col in zip(parts["bodies"], bin_cols):
        body.set_facecolor(col); body.set_edgecolor("#111111"); body.set_alpha(0.75); body.set_linewidth(0.7)
    parts["cmedians"].set_color("#111111"); parts["cmedians"].set_linewidth(1.8)
    # Overlay SD bars & median values
    for bi, arr in enumerate(data_bins, start=1):
        med = float(np.median(arr))
        sd = float(np.std(arr))
        ax_c.text(bi, float(np.max(arr)) + 0.05, f"med={med:+.2f}\nSD={sd:.2f}",
                  ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1f2937")
    ax_c.set_ylim(-1.45, 1.72)
    ax_c.set_xticks(range(1, 5))
    ax_c.set_xticklabels(bin_order, fontsize=7.7, fontweight="bold")
    ax_c.set_ylabel("Thal_Relay_Rnf220 Autosomal Signature\n(Top 40 Up - Top 40 Down score)", fontsize=9.2, fontweight="bold")
    ax_c.set_title("C. Single-Nucleus 4-Step XCI Dose Curve\n(Thal_Relay_Rnf220, n=1,867 nuclei)", fontsize=10.8, fontweight="bold", pad=8)
    ax_c.grid(axis="y", alpha=0.22)
    ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

    fig.suptitle("Hete_F Autosomal Gene Dosage & X-Inactivation Mosaicism Analysis",
                 fontsize=14.8, fontweight="bold", y=0.955)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"05_heteF_dosage_and_xci_mosaicism.{ext}",
                    dpi=260 if ext == "png" else 300, facecolor="white")
    plt.close(fig)


def plot_fig6_mechanistic_crosscheck(edger_l1: pd.DataFrame, edger_l2: pd.DataFrame) -> None:
    print("  [Fig 6] 05_mechanistic_and_thesis_crosscheck.png/.pdf & CSV...", flush=True)
    # Include all 12 L1 lineages PLUS Thal_Relay_Rnf220 (L2) for direct mechanistic view!
    cols = L1_ORDER + ["Thal_Relay_Rnf220"]
    col_labels = [c.replace("_", " ") for c in L1_ORDER] + ["Thal_Relay_Rnf220 (L2)"]
    gene_groups = [("ZC4H2-RNF220 & Developmental Axes", g) for g in MECH_GENES] + \
                  [("Prior Thesis Candidates (SH-SY5Y & snRNA)", g) for g in THESIS_GENES]

    lfc_mat = np.full((len(gene_groups), len(cols)), np.nan, dtype=np.float64)
    p_mat   = np.full((len(gene_groups), len(cols)), np.nan, dtype=np.float64)
    fdr_mat = np.full((len(gene_groups), len(cols)), np.nan, dtype=np.float64)

    csv_rows = []
    for ri, (blk, g) in enumerate(gene_groups):
        row = {"block": blk, "gene": g}
        for ci, ct in enumerate(cols):
            src = edger_l1 if ct in L1_ORDER else edger_l2
            hit = src[(src["celltype"] == ct) & (src["gene"] == g)]
            if not hit.empty:
                lfc = float(hit["logFC"].iloc[0])
                pv  = float(hit["PValue"].iloc[0])
                fv  = float(hit["FDR"].iloc[0])
                lfc_mat[ri, ci] = lfc
                p_mat[ri, ci] = pv
                fdr_mat[ri, ci] = fv
                row[f"{ct}_logFC"] = round(lfc, 4)
                row[f"{ct}_PValue"] = pv
                row[f"{ct}_FDR"] = fv
            else:
                row[f"{ct}_logFC"] = np.nan
                row[f"{ct}_PValue"] = np.nan
                row[f"{ct}_FDR"] = np.nan
        csv_rows.append(row)

    pd.DataFrame(csv_rows).to_csv(OUT_DIR / "05_mechanistic_and_thesis_crosscheck.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(15.5, 13.0), facecolor="white")
    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad(color="#e5e7eb")
    im = ax.imshow(np.clip(lfc_mat, -2.0, 2.0), aspect="auto", cmap=cmap, vmin=-2.0, vmax=2.0, interpolation="nearest")

    ax.set_yticks(range(len(gene_groups)))
    ylabels = [g for _, g in gene_groups]
    ax.set_yticklabels(ylabels, fontsize=8.8, fontweight="bold")
    # Color y-axis labels by block
    for ri, (tick_lbl, (blk, _)) in enumerate(zip(ax.get_yticklabels(), gene_groups)):
        tick_lbl.set_color("#1e3a8a" if blk.startswith("ZC4H2") else "#7c2d12")

    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(col_labels, rotation=42, ha="right", fontsize=8.6, fontweight="bold")
    # Divider between L1 and L2 Thal_Relay_Rnf220
    ax.axvline(len(L1_ORDER) - 0.5, color="#111111", lw=1.6)
    # Divider between mechanistic and thesis blocks
    split_y = len(MECH_GENES) - 0.5
    ax.axhline(split_y, color="#111111", lw=1.8)

    # Annotate stars (* P<0.05, ** FDR<0.05) + compact logFC on significant cells
    for r in range(lfc_mat.shape[0]):
        for c in range(lfc_mat.shape[1]):
            if np.isnan(lfc_mat[r, c]):
                continue
            v = lfc_mat[r, c]
            pv = p_mat[r, c]
            fv = fdr_mat[r, c]
            star = "**" if fv < 0.05 else ("*" if pv < 0.05 else "")
            if star:
                tcol = "white" if abs(v) >= 1.15 else "#111111"
                ax.text(c, r, f"{v:+.2f}\n{star}", ha="center", va="center",
                        fontsize=6.1, fontweight="bold", color=tcol)

    cb = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("edgeR-QLF log2FC (Hemi_M vs Control_M, clipped ±2.0)", fontsize=9.5, fontweight="bold")

    ax.text(-0.14, 0.72, "ZC4H2-RNF220 &\nDevelopmental Axes", transform=ax.transAxes,
            rotation=90, va="center", ha="center", fontsize=9.8, fontweight="bold", color="#1e3a8a")
    ax.text(-0.14, 0.19, "Prior Thesis\nCandidates (5C)", transform=ax.transAxes,
            rotation=90, va="center", ha="center", fontsize=9.8, fontweight="bold", color="#7c2d12")

    ax.set_title(
        "Mechanistic Axis & Prior Thesis Gene Cross-Check (Stage 5C)\n"
        "(* P < 0.05, ** FDR < 0.05; grey = filtered/low-expression in lineage; Ccn4 = mouse ortholog of WISP1)",
        fontsize=12.8, fontweight="bold", pad=12,
    )
    fig.tight_layout(rect=[0.06, 0.01, 0.99, 0.97])
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"05_mechanistic_and_thesis_crosscheck.{ext}",
                    dpi=260 if ext == "png" else 300, facecolor="white")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    print("[1/3] Loading Stage 5 R outputs & 04_annotated_all7.h5ad...", flush=True)
    edger_l1      = pd.read_csv(OUT_DIR / "05_pseudobulk_edgeR_L1_hemi_vs_ctrl.csv")
    edger_l2      = pd.read_csv(OUT_DIR / "05_pseudobulk_edgeR_L2_hemi_vs_ctrl.csv")
    deseq_l1      = pd.read_csv(OUT_DIR / "05_pseudobulk_DESeq2_L1_hemi_vs_ctrl.csv")
    sum_l1        = pd.read_csv(OUT_DIR / "05_de_summary_and_concordance_L1.csv")
    pca_df        = pd.read_csv(OUT_DIR / "05_pseudobulk_pca_coords.csv")
    sens_df       = pd.read_csv(OUT_DIR / "05_control_sensitivity_summary.csv")
    hf_sum        = pd.read_csv(OUT_DIR / "05_heteF_dosage_concordance_L1.csv")
    edger_l1_auto = pd.read_csv(OUT_DIR / "05_pseudobulk_edgeR_L1_heteF_vs_ctrlM_autosomal.csv")
    focus_df      = pd.read_csv(OUT_DIR / "05_zc4h2_xist_icre_by_sample_L1.csv")
    gsea_go_l1    = pd.read_csv(OUT_DIR / "05_gsea_GO_BP_L1.csv")
    gsea_kegg_l1  = pd.read_csv(OUT_DIR / "05_gsea_KEGG_L1.csv")
    gsea_go_l2    = pd.read_csv(OUT_DIR / "05_gsea_GO_BP_L2_key.csv")
    gsea_kegg_l2  = pd.read_csv(OUT_DIR / "05_gsea_KEGG_L2_key.csv")

    adata = sc.read_h5ad(IN_H5AD)
    assert adata.X is not None, "adata.X missing!"

    print("[2/3] Generating 6 publication-grade Stage 5 figures...", flush=True)
    plot_fig1_pca_and_sensitivity(pca_df, sens_df, edger_l1, deseq_l1)
    plot_fig2_manhattan_L1(edger_l1, sum_l1)
    plot_fig3_volcanos(edger_l1, edger_l2)
    plot_fig4_enrichment(gsea_go_l1, gsea_kegg_l1, gsea_go_l2, gsea_kegg_l2)
    plot_fig5_heteF_dosage_and_xci(adata, focus_df, edger_l1_auto, edger_l1, edger_l2, hf_sum)
    plot_fig6_mechanistic_crosscheck(edger_l1, edger_l2)

    print(f"[3/3] DONE Stage 5D figures & cross-check in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
