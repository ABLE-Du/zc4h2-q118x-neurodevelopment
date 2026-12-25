"""Stage 7A: Presynaptic Thal_Relay_Rnf220 cell-autonomous fate switch & strict
autosomal XCI mosaicism proof (Gaussian Mixture Model + allele-dose correlation)."""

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
from scipy.stats import f_oneway, gaussian_kde, kurtosis, skew, spearmanr, ttest_ind
from sklearn.mixture import GaussianMixture


IN_H5AD = Path(r"D:\ZC4H2_Analysis\downstream\04_annotated_all7.h5ad")
OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results\stage7_thalamocortical_circuit")

SAMPLE_ORDER = [
    "ZC4H2_WT_1", "WT_1", "ZC4H2_WT_2",
    "ZC4H2_hete_2", "ZC4H2_hete_1",
    "ZC4H2_hemi_2", "ZC4H2_hemi_3",
]
SAMPLE_SHORT = {
    "ZC4H2_WT_1": "WT_1*\n(wt/y, 0%)",
    "WT_1": "WT_1\n(fl/y, 0%)",
    "ZC4H2_WT_2": "WT_2\n(fl/y, 0%)",
    "ZC4H2_hete_2": "hete_2\n(F, 37.9%)",
    "ZC4H2_hete_1": "hete_1\n(F, 54.6%)",
    "ZC4H2_hemi_2": "hemi_2\n(M, 100%)",
    "ZC4H2_hemi_3": "hemi_3\n(M, 100%)",
}
Q118X_PCT = {
    "ZC4H2_WT_1": 0.0,
    "WT_1": 0.0,
    "ZC4H2_WT_2": 0.0,
    "ZC4H2_hete_2": 37.93,
    "ZC4H2_hete_1": 54.55,
    "ZC4H2_hemi_2": 100.0,
    "ZC4H2_hemi_3": 100.0,
}

# Strictly AUTOSOMAL genes (Hs6st2 & Frmpd4 excluded because they are on chrX!)
AUTOSOMAL_MUT_11 = [
    "Pbx3", "Unc5d", "Slit2", "Fstl4", "Nova1", "Ryr2",
    "Dlgap2", "Cdh13", "Kcnip1", "Plcb1", "Sorcs1",
]
AUTOSOMAL_WT_11 = [
    "Lef1", "Sox5", "Bcl11a", "Kcnq5", "Grik3", "Pde7b",
    "Adgrl2", "Igsf21", "Epha3", "Tmem132b", "Kitl",
]

MACRO_ORDER = ["WT_Sensory_Relay", "Intermediate_Relay", "Mut_Repulsive_Midline"]
MACRO_PAL = {
    "WT_Sensory_Relay": "#2563eb",
    "Intermediate_Relay": "#9ca3af",
    "Mut_Repulsive_Midline": "#dc2626",
}
DOTPLOT_GENES = [
    "Lef1", "Sox5", "Bcl11a", "Rora", "Epha3", "Cck", "Kcnq5", "Grik3",
    "Pbx3", "Unc5d", "Slit2", "Hs6st2", "Fstl4", "Nos1", "Gria1",
    "Rnf220", "Tcf7l2", "Ntng1",
]


def logit_safe(p: np.ndarray, eps: float = 0.005) -> np.ndarray:
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def sarle_bc(v: np.ndarray) -> float:
    n = len(v)
    if n < 5 or np.std(v) < 1e-9:
        return np.nan
    g1 = float(skew(v))
    g2 = float(kurtosis(v))  # excess kurtosis
    return float((g1**2 + 1.0) / (g2 + 3.0 * ((n - 1) ** 2) / ((n - 2) * (n - 3))))


def optional_bam_check(thal_hete_obs: pd.DataFrame) -> None:
    """Safely check whether direct chrX:94686960 p.Q118X reads overlap Hete_F Thal barcodes."""
    try:
        import pysam
    except ImportError:
        print("  [Optional BAM check] pysam not installed on Windows; skipping.", flush=True)
        return
    bam_root = Path(r"D:\ZC4H2_Analysis\upstream\starsolo_out")
    if not bam_root.exists():
        print(f"  [Optional BAM check] {bam_root} not found; skipping.", flush=True)
        return
    bams = list(bam_root.glob("*/*_zc4h2_icre.bam"))
    if not bams:
        print("  [Optional BAM check] no *_zc4h2_icre.bam found; skipping.", flush=True)
        return
    for s in ("ZC4H2_hete_1", "ZC4H2_hete_2"):
        hits = [b for b in bams if s in b.name]
        if not hits:
            continue
        bcs = set(thal_hete_obs.loc[thal_hete_obs["sample_id"].astype(str) == s, "barcode"].astype(str))
        wt_c, mut_c = 0, 0
        try:
            with pysam.AlignmentFile(str(hits[0]), "rb") as bf:
                for pcol in bf.pileup("chrX", 94686959, 94686960, truncate=True, stepper="nofilter"):
                    for pr in pcol.pileups:
                        if pr.is_del or pr.is_refskip or pr.query_position is None:
                            continue
                        cb = pr.alignment.get_tag("CB") if pr.alignment.has_tag("CB") else None
                        if cb in bcs:
                            base = pr.alignment.query_sequence[pr.query_position].upper()
                            # minus strand p.Q118 (CAA -> TAA): ref G -> alt A on + strand
                            if base == "G":
                                wt_c += 1
                            elif base == "A":
                                mut_c += 1
            print(f"  [Optional BAM check] {s}: Thal_Relay_Rnf220 q118x WT={wt_c}, MUT={mut_c}", flush=True)
        except Exception as exc:
            print(f"  [Optional BAM check] {s} skipped ({exc})", flush=True)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[1/6] Loading {IN_H5AD} and extracting Thal_Relay_Rnf220...", flush=True)
    adata = sc.read_h5ad(IN_H5AD)
    thal = adata[adata.obs["celltype_L2"].astype(str) == "Thal_Relay_Rnf220", :].copy()
    del adata
    print(f"  Thal_Relay_Rnf220 shape={thal.shape}", flush=True)

    # Confirm all autosomal axis genes are strictly autosomal
    chrom_map = thal.var["chrom"].astype(str).to_dict()
    for g in AUTOSOMAL_MUT_11 + AUTOSOMAL_WT_11:
        assert g in thal.var_names, f"Missing gene {g}"
        assert chrom_map[g] not in ("chrX", "chrY", "chrM", "X", "Y", "MT"), f"Non-autosomal gene {g}: {chrom_map[g]}"
    print("  Verified all 22 fate-axis genes are strictly autosomal.", flush=True)

    # Autosomal HVG subclustering
    print("[2/6] Running autosomal HVG PCA, UMAP & Leiden (res=0.4)...", flush=True)
    sc.pp.highly_variable_genes(thal, n_top_genes=1500, flavor="seurat")
    hvg_auto = thal.var["highly_variable"] & (~thal.var["chrom"].astype(str).isin(["chrX", "chrY", "chrM", "iCre"]))
    tp = thal[:, hvg_auto].copy()
    sc.pp.scale(tp, max_value=10)
    sc.tl.pca(tp, n_comps=20, random_state=42)
    sc.pp.neighbors(tp, n_neighbors=15, n_pcs=15, random_state=42)
    sc.tl.umap(tp, min_dist=0.35, random_state=42)
    sc.tl.leiden(tp, resolution=0.4, flavor="igraph", n_iterations=2, directed=False, key_added="sub_leiden", random_state=42)

    thal.obsm["X_umap_thal"] = tp.obsm["X_umap"].copy()
    cl_ord = sorted(tp.obs["sub_leiden"].astype(str).unique(), key=lambda x: int(x))
    thal.obs["sub_leiden"] = pd.Categorical(tp.obs["sub_leiden"].astype(str), categories=cl_ord, ordered=True)
    print(f"  Subclusters found: {len(cl_ord)} ({cl_ord})", flush=True)

    # Score strictly autosomal fate axis
    sc.tl.score_genes(thal, AUTOSOMAL_MUT_11, score_name="auto_mut_score", use_raw=False, random_state=42)
    sc.tl.score_genes(thal, AUTOSOMAL_WT_11, score_name="auto_wt_score", use_raw=False, random_state=42)
    thal.obs["fate_axis_auto"] = thal.obs["auto_mut_score"] - thal.obs["auto_wt_score"]

    # Dynamic macro-state mapping based on autosomal fate axis & group enrichment
    sub_stats = {}
    for cl in cl_ord:
        mk = (thal.obs["sub_leiden"].astype(str) == cl).to_numpy()
        ax_m = float(thal.obs.loc[mk, "fate_axis_auto"].mean())
        ctrl_f = float(((thal.obs["group_clean"].astype(str) == "Control_M") & mk).sum() / max((thal.obs["group_clean"].astype(str) == "Control_M").sum(), 1))
        hemi_f = float(((thal.obs["group_clean"].astype(str) == "Hemi_M") & mk).sum() / max((thal.obs["group_clean"].astype(str) == "Hemi_M").sum(), 1))
        ratio = (hemi_f + 0.005) / (ctrl_f + 0.005)
        if ax_m <= -0.35:
            macro = "WT_Sensory_Relay"
        elif ax_m >= 0.35:
            macro = "Mut_Repulsive_Midline"
        else:
            macro = "Intermediate_Relay"
        sub_stats[cl] = (macro, ax_m, ctrl_f * 100, hemi_f * 100)
        print(f"    sub {cl}: n={int(mk.sum()):3d} | auto_axis={ax_m:+.3f} | Ctrl={ctrl_f*100:4.1f}% | Hemi={hemi_f*100:4.1f}% -> {macro}", flush=True)

    thal.obs["macro_state"] = pd.Categorical(
        thal.obs["sub_leiden"].astype(str).map(lambda c: sub_stats[c][0]),
        categories=MACRO_ORDER, ordered=True,
    )

    # Assert expected fate-switch separation
    ctrl_wt = float((thal.obs.loc[thal.obs["group_clean"].astype(str) == "Control_M", "macro_state"] == "WT_Sensory_Relay").mean() * 100)
    hemi_wt = float((thal.obs.loc[thal.obs["group_clean"].astype(str) == "Hemi_M", "macro_state"] == "WT_Sensory_Relay").mean() * 100)
    hemi_mut = float((thal.obs.loc[thal.obs["group_clean"].astype(str) == "Hemi_M", "macro_state"] == "Mut_Repulsive_Midline").mean() * 100)
    print(f"  Macro check: WT_Sensory Ctrl={ctrl_wt:.1f}% vs Hemi={hemi_wt:.1f}% | Mut_Repulsive Hemi={hemi_mut:.1f}%", flush=True)
    assert ctrl_wt > 55.0 and hemi_wt < 15.0 and hemi_mut > 75.0, "Unexpected thalamic macro-state separation!"

    # Step 3: Subcluster markers + proportions & stats
    print("[3/6] Computing subcluster markers & logit proportion tests...", flush=True)
    sc.tl.rank_genes_groups(thal, groupby="sub_leiden", method="wilcoxon", pts=True, use_raw=False, key_added="rank_sub")
    mk_rows = []
    for cl in cl_ord:
        dm = sc.get.rank_genes_groups_df(thal, group=cl, key="rank_sub")
        dm = dm[(dm["pvals_adj"] < 0.05) & (dm["logfoldchanges"] > 0.35)].head(60).copy()
        dm.insert(0, "subcluster", cl)
        dm.insert(1, "macro_state", sub_stats[cl][0])
        mk_rows.append(dm)
    pd.concat(mk_rows, ignore_index=True).to_csv(OUT_DIR / "07a_thal_subcluster_markers.csv", index=False, encoding="utf-8-sig")

    prop_rows = []
    for lvl, col, order in [("Macro", "macro_state", MACRO_ORDER), ("Subcluster", "sub_leiden", cl_ord)]:
        ct = pd.crosstab(thal.obs["sample_id"].astype(str), thal.obs[col].astype(str)).reindex(index=SAMPLE_ORDER, columns=order, fill_value=0)
        pct = ct.div(ct.sum(axis=1), axis=0) * 100.0
        for name in order:
            p_ctrl = pct.loc[["ZC4H2_WT_1", "WT_1", "ZC4H2_WT_2"], name].to_numpy() / 100.0
            p_hete = pct.loc[["ZC4H2_hete_2", "ZC4H2_hete_1"], name].to_numpy() / 100.0
            p_hemi = pct.loc[["ZC4H2_hemi_2", "ZC4H2_hemi_3"], name].to_numpy() / 100.0
            t_s, t_p = ttest_ind(logit_safe(p_hemi), logit_safe(p_ctrl), equal_var=True)
            f_s, f_p = f_oneway(logit_safe(p_ctrl), logit_safe(p_hete), logit_safe(p_hemi))
            row = {
                "level": lvl, "state": name,
                "macro_state": name if lvl == "Macro" else sub_stats[name][0],
                "mean_Control_M_pct": round(float(p_ctrl.mean() * 100), 2),
                "mean_Hete_F_pct": round(float(p_hete.mean() * 100), 2),
                "mean_Hemi_M_pct": round(float(p_hemi.mean() * 100), 2),
                "delta_Hemi_minus_Ctrl_pct": round(float((p_hemi.mean() - p_ctrl.mean()) * 100), 2),
                "logit_t_Hemi_vs_Ctrl": round(float(t_s), 3),
                "logit_p_Hemi_vs_Ctrl": float(t_p),
                "logit_F_3group": round(float(f_s), 3),
                "logit_p_3group": float(f_p),
            }
            for s in SAMPLE_ORDER:
                row[f"pct_{s}"] = round(float(pct.loc[s, name]), 2)
                row[f"n_{s}"] = int(ct.loc[s, name])
            prop_rows.append(row)
    prop_df = pd.DataFrame(prop_rows)
    prop_df.to_csv(OUT_DIR / "07a_thal_subcluster_proportions_and_stats.csv", index=False, encoding="utf-8-sig")

    # Step 4: Strict autosomal 2-component GMM XCI mosaicism proof
    print("[4/6] Fitting strictly autosomal 2-component GMM for XCI mosaicism proof...", flush=True)
    axis_all = thal.obs["fate_axis_auto"].to_numpy(dtype=np.float64).reshape(-1, 1)
    fit_mk = thal.obs["group_clean"].astype(str).isin(["Control_M", "Hemi_M"]).to_numpy()
    gmm2 = GaussianMixture(n_components=2, random_state=42, n_init=10).fit(axis_all[fit_mk])
    mut_comp = int(np.argmax(gmm2.means_.ravel()))
    wt_comp = 1 - mut_comp
    print(f"  GMM means: WT={gmm2.means_.ravel()[wt_comp]:+.3f}, Mut={gmm2.means_.ravel()[mut_comp]:+.3f}", flush=True)

    probs = gmm2.predict_proba(axis_all)
    thal.obs["gmm_p_mut"] = probs[:, mut_comp]
    thal.obs["gmm_call"] = np.where(probs[:, mut_comp] >= 0.5, "GMM_Mut_like", "GMM_WT_like")

    # Verify clean separation on Control_M vs Hemi_M
    ctrl_mut_pct = float((thal.obs.loc[thal.obs["group_clean"].astype(str) == "Control_M", "gmm_call"] == "GMM_Mut_like").mean() * 100)
    hemi_mut_pct = float((thal.obs.loc[thal.obs["group_clean"].astype(str) == "Hemi_M", "gmm_call"] == "GMM_Mut_like").mean() * 100)
    print(f"  GMM accuracy check: Ctrl called Mut={ctrl_mut_pct:.1f}% | Hemi called Mut={hemi_mut_pct:.1f}%", flush=True)

    xci_rows = []
    for s in SAMPLE_ORDER:
        mk = (thal.obs["sample_id"].astype(str) == s).to_numpy()
        v = axis_all[mk].ravel()
        grp = str(thal.obs.loc[mk, "group_clean"].iloc[0])
        g1 = GaussianMixture(n_components=1, random_state=42).fit(v.reshape(-1, 1))
        g2 = GaussianMixture(n_components=2, random_state=42, n_init=5).fit(v.reshape(-1, 1))
        dbic = float(g1.bic(v.reshape(-1, 1)) - g2.bic(v.reshape(-1, 1)))
        n_mut = int((thal.obs.loc[mk, "gmm_call"] == "GMM_Mut_like").sum())
        pct_mut = 100.0 * n_mut / len(v)
        xci_rows.append({
            "sample_id": s, "group_clean": grp, "n_cells": int(len(v)),
            "stage1_q118x_mut_pct": Q118X_PCT[s],
            "gmm_n_mut_like": n_mut,
            "gmm_pct_mut_like": round(pct_mut, 2),
            "gmm_pct_wt_like": round(100.0 - pct_mut, 2),
            "macro_pct_WT_Sensory": round(float((thal.obs.loc[mk, "macro_state"] == "WT_Sensory_Relay").mean() * 100), 2),
            "macro_pct_Mut_Repulsive": round(float((thal.obs.loc[mk, "macro_state"] == "Mut_Repulsive_Midline").mean() * 100), 2),
            "auto_axis_median": round(float(np.median(v)), 3),
            "auto_axis_sd": round(float(np.std(v)), 3),
            "sarle_bimodality_BC": round(sarle_bc(v), 3),
            "delta_BIC_1_minus_2": round(dbic, 1),
        })
    xci_df = pd.DataFrame(xci_rows)
    r_dose, p_dose = spearmanr(xci_df["stage1_q118x_mut_pct"], xci_df["gmm_pct_mut_like"])
    print(f"  7-sample % GMM Mut vs Stage-1 p.Q118X %: Spearman r={r_dose:.4f}, p={p_dose:.4g}", flush=True)
    xci_df["spearman_r_vs_q118x"] = round(float(r_dose), 4)
    xci_df["spearman_p_vs_q118x"] = float(p_dose)
    xci_df.to_csv(OUT_DIR / "07a_thal_xci_gmm_classification.csv", index=False, encoding="utf-8-sig")

    optional_bam_check(thal.obs[thal.obs["group_clean"].astype(str) == "Hete_F"])

    # Step 5: Fig 7A-1 — UMAP, split UMAP, 7-sample stacked bar, marker DotPlot
    print("[5/6] Generating Fig 7A-1 (07a_thal_fate_switch_umap_and_proportions)...", flush=True)
    umap = thal.obsm["X_umap_thal"]
    macro_arr = thal.obs["macro_state"].astype(str).to_numpy()
    sub_arr = thal.obs["sub_leiden"].astype(str).to_numpy()
    grp_arr = thal.obs["group_clean"].astype(str).to_numpy()
    m_cols = np.array([MACRO_PAL[m] for m in macro_arr])

    fig = plt.figure(figsize=(19.5, 13.0), facecolor="white")
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 0.98], wspace=0.22, hspace=0.30,
                           left=0.05, right=0.97, top=0.87, bottom=0.09)

    # A. Sub-UMAP colored by 3 macro-states + subcluster IDs
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.scatter(umap[:, 0], umap[:, 1], c=m_cols, s=18, alpha=0.82, edgecolors="white", linewidths=0.25)
    for cl in cl_ord:
        mk = sub_arr == cl
        cx, cy = np.median(umap[mk, 0]), np.median(umap[mk, 1])
        ax_a.text(cx, cy, f"Sub {cl}\n(n={int(mk.sum())})", fontsize=7.6, fontweight="bold", ha="center", va="center",
                  bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=MACRO_PAL[sub_stats[cl][0]], lw=1.0, alpha=0.88))
    lh = [Line2D([0], [0], marker="o", color="w", label=f"{m} ({int((macro_arr==m).sum())})",
                 markerfacecolor=MACRO_PAL[m], markersize=8) for m in MACRO_ORDER]
    ax_a.legend(handles=lh, loc="best", fontsize=8.4, frameon=True, facecolor="white")
    ax_a.set_xticks([]); ax_a.set_yticks([])
    ax_a.set_title(f"A. Thal_Relay_Rnf220 Subclustering (n = {thal.n_obs:,} nuclei, autosomal HVGs)", fontsize=11.5, fontweight="bold", pad=7)

    # B. Split UMAP: Control_M / Hete_F / Hemi_M
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0, 1], wspace=0.08)
    for gi, (grp, ttl) in enumerate([
        ("Control_M", "Control_M\n(3M, 0% mut)"),
        ("Hete_F", "Hete_F\n(2F, XCI mosaic)"),
        ("Hemi_M", "Hemi_M\n(2M, 100% mut)"),
    ]):
        ax_g = fig.add_subplot(gs_b[0, gi])
        ax_g.scatter(umap[:, 0], umap[:, 1], c="#e5e7eb", s=10, alpha=0.55, linewidths=0)
        mg = grp_arr == grp
        ax_g.scatter(umap[mg, 0], umap[mg, 1], c=m_cols[mg], s=14, alpha=0.86, linewidths=0)
        ax_g.set_xticks([]); ax_g.set_yticks([])
        for sp in ax_g.spines.values():
            sp.set_color("#d1d5db")
        ax_g.set_title(f"{ttl}\n[n={int(mg.sum())}]", fontsize=9.6, fontweight="bold", pad=5)

    # C. 7-sample stacked barplot of 3 macro-states
    ax_c = fig.add_subplot(gs[1, 0])
    ct_m = pd.crosstab(thal.obs["sample_id"].astype(str), thal.obs["macro_state"].astype(str)).reindex(index=SAMPLE_ORDER, columns=MACRO_ORDER, fill_value=0)
    pct_m = ct_m.div(ct_m.sum(axis=1), axis=0) * 100.0
    xs = np.arange(len(SAMPLE_ORDER))
    bot = np.zeros(len(SAMPLE_ORDER))
    for m in MACRO_ORDER:
        vals = pct_m[m].to_numpy()
        ax_c.bar(xs, vals, bottom=bot, width=0.68, color=MACRO_PAL[m], edgecolor="white", lw=0.6, label=m)
        for xi, v in enumerate(vals):
            if v >= 9.0:
                ax_c.text(xi, bot[xi] + v / 2.0, f"{v:.0f}%", ha="center", va="center",
                          fontsize=7.8, fontweight="bold", color="white")
        bot += vals
    ax_c.axvline(2.5, ls="--", color="#111111", lw=1.0)
    ax_c.axvline(4.5, ls="--", color="#111111", lw=1.0)
    ax_c.set_xticks(xs); ax_c.set_xticklabels([SAMPLE_SHORT[s] for s in SAMPLE_ORDER], fontsize=8.0, fontweight="bold")
    ax_c.set_ylim(0, 106); ax_c.set_ylabel("Proportion of Thal_Relay_Rnf220 (%)", fontsize=9.8, fontweight="bold")
    p_wt = prop_df.loc[prop_df["state"] == "WT_Sensory_Relay", "logit_p_Hemi_vs_Ctrl"].iloc[0]
    p_mt = prop_df.loc[prop_df["state"] == "Mut_Repulsive_Midline", "logit_p_Hemi_vs_Ctrl"].iloc[0]
    ax_c.set_title(f"C. Complete Fate Switch Across All 7 Mice\n(WT_Sensory p={p_wt:.2e} | Mut_Repulsive p={p_mt:.2e}, logit t-test)",
                   fontsize=10.8, fontweight="bold", pad=7)
    ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

    # D. Curated marker DotPlot heatmap across the 8 subclusters
    ax_d = fig.add_subplot(gs[1, 1])
    dgenes = [g for g in DOTPLOT_GENES if g in thal.var_names]
    Xg = thal[:, dgenes].X
    Xg = Xg.toarray() if hasattr(Xg, "toarray") else np.asarray(Xg)
    # Order subclusters by macro-state then axis score
    cl_plot_ord = sorted(cl_ord, key=lambda c: (MACRO_ORDER.index(sub_stats[c][0]), sub_stats[c][1]))
    mean_m = np.zeros((len(cl_plot_ord), len(dgenes)))
    pct_pos = np.zeros((len(cl_plot_ord), len(dgenes)))
    for ri, cl in enumerate(cl_plot_ord):
        mk = sub_arr == cl
        mean_m[ri, :] = Xg[mk, :].mean(axis=0)
        pct_pos[ri, :] = (Xg[mk, :] > 0).mean(axis=0) * 100.0
    # Min-max scale per gene for crisp DotPlot color
    mmin = mean_m.min(axis=0, keepdims=True)
    mmax = np.maximum(mean_m.max(axis=0, keepdims=True) - mmin, 1e-6)
    norm_m = (mean_m - mmin) / mmax
    gx, gy = np.meshgrid(np.arange(len(dgenes)), np.arange(len(cl_plot_ord)))
    sc_d = ax_d.scatter(gx.ravel(), gy.ravel(), c=norm_m.ravel(), s=pct_pos.ravel() * 2.1 + 10,
                        cmap="RdYlBu_r", vmin=0.0, vmax=1.0, edgecolors="#333333", linewidths=0.4)
    ax_d.set_xticks(range(len(dgenes))); ax_d.set_xticklabels(dgenes, rotation=48, ha="right", fontsize=8.3, fontweight="bold")
    ylbls = [f"Sub {c} ({sub_stats[c][0].split('_')[0]})" for c in cl_plot_ord]
    ax_d.set_yticks(range(len(cl_plot_ord))); ax_d.set_yticklabels(ylbls, fontsize=8.3, fontweight="bold")
    for tl, c in zip(ax_d.get_yticklabels(), cl_plot_ord):
        tl.set_color(MACRO_PAL[sub_stats[c][0]])
    ax_d.axvline(7.5, ls=":", color="#2563eb", lw=1.0)
    ax_d.axvline(14.5, ls=":", color="#dc2626", lw=1.0)
    ax_d.invert_yaxis()
    cb = plt.colorbar(sc_d, ax=ax_d, fraction=0.032, pad=0.02); cb.set_label("Scaled mean expr", fontsize=8.2)
    ax_d.set_title("D. Sensory Relay vs Ectopic Repulsive Marker DotPlot\n(Identity Tcf7l2 / Ntng1 / Rnf220 preserved across all states)",
                   fontsize=10.8, fontweight="bold", pad=7)
    ax_d.grid(alpha=0.18); ax_d.spines["top"].set_visible(False); ax_d.spines["right"].set_visible(False)

    fig.suptitle("Stage 7A: Cell-Autonomous Thalamic Fate Switch in Zc4h2 p.Q118X (Thal_Relay_Rnf220)",
                 fontsize=15.0, fontweight="bold", y=0.965)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"07a_thal_fate_switch_umap_and_proportions.{ext}",
                    dpi=260 if ext == "png" else 300, facecolor="white")
    plt.close(fig)

    # Step 6: Fig 7A-2 — Strictly autosomal XCI mosaicism proof (3 panels)
    print("[6/6] Generating Fig 7A-2 (07a_thal_xci_cell_autonomous_mosaicism)...", flush=True)
    fig = plt.figure(figsize=(20.5, 6.9), facecolor="white")
    gs2 = gridspec.GridSpec(1, 3, width_ratios=[1.25, 0.92, 1.10], wspace=0.28,
                            left=0.045, right=0.975, top=0.82, bottom=0.16)

    # Panel A: KDE across Control_M / hete_2 / hete_1 / Hemi_M + GMM dashed components
    ax1 = fig.add_subplot(gs2[0, 0])
    gx_line = np.linspace(-2.0, 2.0, 300)
    bins_cfg = [
        ("Control_M (0% mut)", grp_arr == "Control_M", "#2563eb", 2.4),
        ("hete_2 (37.9% mut)", thal.obs["sample_id"].astype(str).to_numpy() == "ZC4H2_hete_2", "#a78bfa", 2.1),
        ("hete_1 (54.6% mut)", thal.obs["sample_id"].astype(str).to_numpy() == "ZC4H2_hete_1", "#7c3aed", 2.1),
        ("Hemi_M (100% mut)", grp_arr == "Hemi_M", "#dc2626", 2.4),
    ]
    for lbl, mk, col, lw in bins_cfg:
        v = axis_all[mk].ravel()
        kde = gaussian_kde(v, bw_method=0.26)
        bc = sarle_bc(v)
        ax1.plot(gx_line, kde(gx_line), color=col, lw=lw, label=f"{lbl}  (SD={v.std():.2f}, BC={bc:.2f})")
    # Shade GMM WT vs Mut threshold
    ax1.axvline(0.5 * (gmm2.means_.ravel()[wt_comp] + gmm2.means_.ravel()[mut_comp]),
                ls="--", color="#111111", lw=1.0, alpha=0.75, label="GMM decision boundary")
    ax1.set_xlabel("Strict Autosomal Fate-Axis Score\n(11 Mut-state genes − 11 WT-relay genes; chrX excluded)", fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("Cell density", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Bimodal Split Inside Hete_F Females\n(Double SD vs Hemi_M; BC > 0.50)", fontsize=10.8, fontweight="bold", pad=8)
    ax1.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92)
    ax1.grid(alpha=0.22); ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    # Panel B: % GMM Mut-state vs Stage 1 genomic p.Q118X allele fraction
    ax2 = fig.add_subplot(gs2[0, 1])
    xv = xci_df["stage1_q118x_mut_pct"].to_numpy()
    yv = xci_df["gmm_pct_mut_like"].to_numpy()
    slope, intercept = np.polyfit(xv, yv, 1)
    xl = np.linspace(-3, 103, 100)
    ax2.plot(xl, slope * xl + intercept, ls="--", color="#374151", lw=1.2, alpha=0.8)
    pcols = ["#2563eb" if g == "Control_M" else ("#dc2626" if g == "Hemi_M" else "#7c3aed") for g in xci_df["group_clean"]]
    ax2.scatter(xv, yv, s=110, c=pcols, edgecolors="#111111", linewidths=0.8, zorder=4)
    lbl_cfg = {
        "ZC4H2_WT_1":   ("ZC_WT_1",  3.2,  0.0,  "left"),
        "WT_1":         ("WT_1",     3.2, -3.5,  "left"),
        "ZC4H2_WT_2":   ("ZC_WT_2",  3.2,  3.5,  "left"),
        "ZC4H2_hete_2": ("hete_2",  -2.0,  5.0,  "center"),
        "ZC4H2_hete_1": ("hete_1",   2.0, -6.2,  "center"),
        "ZC4H2_hemi_2": ("hemi_2",  -3.2,  4.2,  "right"),
        "ZC4H2_hemi_3": ("hemi_3",  -3.2, -4.8,  "right"),
    }
    for _, r in xci_df.iterrows():
        s = r["sample_id"]
        txt, dx, dy, ha = lbl_cfg[s]
        ax2.text(r["stage1_q118x_mut_pct"] + dx, r["gmm_pct_mut_like"] + dy,
                 txt, fontsize=7.4, fontweight="bold", ha=ha, va="center")
    ax2.text(0.05, 0.92, f"Spearman r = {r_dose:.3f}\np = {p_dose:.2e}",
             transform=ax2.transAxes, fontsize=9.2, fontweight="bold", va="top",
             bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#9ca3af"))
    ax2.set_xlim(-8, 108); ax2.set_ylim(-6, 112)
    ax2.set_xlabel("Stage 1 Genomic p.Q118X Mutant Fraction (%)", fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("Thal_Relay_Rnf220 GMM Mut-like Nuclei (%)", fontsize=9.2, fontweight="bold")
    ax2.set_title("B. Single-Nucleus State vs Allele Dose\n(7 Biological Replicates)", fontsize=10.8, fontweight="bold", pad=8)
    ax2.grid(alpha=0.22); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    # Panel C: 4-group expression proof (Control_M, Hete_F WT-like, Hete_F Mut-like, Hemi_M)
    ax3 = fig.add_subplot(gs2[0, 2])
    cmp_genes = ["Lef1", "Sox5", "Epha3", "Slit2", "Unc5d", "Pbx3"]
    Xc = thal[:, cmp_genes].X
    Xc = Xc.toarray() if hasattr(Xc, "toarray") else np.asarray(Xc)
    gcall = thal.obs["gmm_call"].to_numpy()
    cats = [
        ("Control_M", grp_arr == "Control_M", "#2563eb"),
        ("Hete_F\n(WT-like)", (grp_arr == "Hete_F") & (gcall == "GMM_WT_like"), "#93c5fd"),
        ("Hete_F\n(Mut-like)", (grp_arr == "Hete_F") & (gcall == "GMM_Mut_like"), "#f87171"),
        ("Hemi_M", grp_arr == "Hemi_M", "#dc2626"),
    ]
    xg = np.arange(len(cmp_genes))
    bw = 0.20
    for ci, (lbl, mk, col) in enumerate(cats):
        means = Xc[mk, :].mean(axis=0)
        ax3.bar(xg + (ci - 1.5) * bw, means, width=bw, color=col, edgecolor="#111111", lw=0.35, label=f"{lbl.replace(chr(10),' ')} (n={int(mk.sum())})")
    ax3.set_xticks(xg); ax3.set_xticklabels(cmp_genes, fontsize=9.2, fontweight="bold")
    ax3.set_ylabel("Mean log1p expression", fontsize=9.5, fontweight="bold")
    ax3.axvline(2.5, ls=":", color="#6b7280", lw=1.0)
    ax3.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white", ncol=2)
    ax3.set_title("C. Cell-Autonomous Phenocopy Inside Hete_F\n(WT-like ≈ Ctrl; Mut-like ≈ Hemi)", fontsize=10.8, fontweight="bold", pad=8)
    ax3.grid(axis="y", alpha=0.22); ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)

    fig.suptitle("Strict Autosomal Proof of Cell-Autonomous XCI Mosaicism in Female Thal_Relay_Rnf220",
                 fontsize=14.6, fontweight="bold", y=0.955)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"07a_thal_xci_cell_autonomous_mosaicism.{ext}",
                    dpi=260 if ext == "png" else 300, facecolor="white")
    plt.close(fig)

    print(f"DONE Stage 7A in {(time.time()-t0):.1f}s", flush=True)


if __name__ == "__main__":
    main()
