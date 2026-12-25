"""Stage 7B: Presynaptic Thal_Relay_Rnf220 4-Module Decomposition &
Postsynaptic ExN_L2_4_IT_Mef2c Cortical Remodeling Deep Dive."""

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
from scipy.stats import spearmanr, ttest_ind


IN_H5AD = Path(r"D:\ZC4H2_Analysis\downstream\04_annotated_all7.h5ad")
S5_DIR = Path(r"F:\ZC4H2项目\analysis\results\stage5_de_enrichment")
OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results\stage7_thalamocortical_circuit")

SAMPLE_ORDER = [
    "ZC4H2_WT_1", "WT_1", "ZC4H2_WT_2",
    "ZC4H2_hete_2", "ZC4H2_hete_1",
    "ZC4H2_hemi_2", "ZC4H2_hemi_3",
]
SAMPLE_SHORT = {
    "ZC4H2_WT_1": "WT_1*\n(0%)", "WT_1": "WT_1\n(0%)", "ZC4H2_WT_2": "WT_2\n(0%)",
    "ZC4H2_hete_2": "hete_2\n(37.9%)", "ZC4H2_hete_1": "hete_1\n(54.6%)",
    "ZC4H2_hemi_2": "hemi_2\n(100%)", "ZC4H2_hemi_3": "hemi_3\n(100%)",
}
Q118X_VEC = np.array([0.0, 0.0, 0.0, 37.93, 54.55, 100.0, 100.0])

THAL_MODULES = [
    ("1. Wnt/TF Sensory Identity", ["Lef1", "Sox5", "Bcl11a", "Ebf1", "Zfhx3", "Rora", "Tcf7l2", "Foxp2", "Rnf220", "Pbx3", "Nova1"]),
    ("2. Axon Guidance & Mapping", ["Slit2", "Unc5d", "Hs6st2", "Fstl4", "Fstl5", "Cdh13", "Ntng2", "Epha3", "Adgrl2", "Igsf21", "Kitl", "Cntn4", "Efna5", "Igfbpl1"]),
    ("3. Excitability & Synaptic", ["Nos1", "Ryr2", "Dlgap2", "Kcnip1", "Plcb1", "Gria1", "Asic2", "Kcnq5", "Grik3", "Pde7b", "Slc18a2", "Cck"]),
    ("4. Autophagy & Cytoskeleton", ["Zkscan3", "Atp6v0c", "Bsg", "Actg1", "Tubb5"]),
]

CORTICAL_L2 = [
    "Radial_Glia_NSC", "ExN_IPC_Migrating", "ExN_Pallial_Immature",
    "ExN_Limbic_Migrating", "ExN_Subplate_Nts", "ExN_L6_CT",
    "ExN_L5_6_SCPN", "ExN_Callosal_IT", "ExN_L2_3_IT", "ExN_L2_4_IT_Mef2c",
]
TC_RECEPTORS = [
    "Robo1", "Robo2", "Cntn5", "Cntn6", "Chl1", "Lrrn3", "Kit", "Aplp1",
    "Efna5", "Nrxn3", "Rorb", "Mef2c", "Satb2", "Gria1", "Gria2", "Gria3",
    "Gria4", "Igfbpl1", "Zkscan3", "Rnf220", "Unc5d", "Slit2",
]


def logit_safe(p: np.ndarray, eps: float = 0.002) -> np.ndarray:
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/5] Loading Stage 5 pseudobulk tables & CPMs...", flush=True)
    pb_l2 = pd.read_csv(S5_DIR / "pseudobulk_inputs" / "pb_counts_L2.csv", index_col=0)
    u_l2 = pd.read_csv(S5_DIR / "05_pseudobulk_edgeR_L2_hemi_vs_ctrl.csv")
    b5_l2 = pd.read_csv(S5_DIR / "05_lane_batch_adjusted_L2_hemi_vs_ctrl.csv")
    rob = pd.read_csv(S5_DIR / "05_high_confidence_batch_robust_DEGs.csv")

    # Part A: Presynaptic Thal_Relay_Rnf220 4-Module Decomposition
    print("[2/5] Building Thal_Relay_Rnf220 4-module mechanistic table & heatmap...", flush=True)
    thal_cols = [f"{s}__Thal_Relay_Rnf220" for s in SAMPLE_ORDER]
    thal_cnt = pb_l2[thal_cols].copy()
    thal_cpm = thal_cnt.div(thal_cnt.sum(axis=0), axis=1) * 1e6
    thal_cpm.columns = SAMPLE_ORDER

    u_t = u_l2[u_l2["celltype"] == "Thal_Relay_Rnf220"].set_index("gene")
    b5_t = b5_l2[b5_l2["celltype"] == "Thal_Relay_Rnf220"].set_index("gene")
    r_t = rob[rob["celltype"] == "Thal_Relay_Rnf220"].set_index("gene")

    mod_rows = []
    ordered_genes = []
    ordered_blocks = []
    for blk_name, gs in THAL_MODULES:
        for g in gs:
            if g not in thal_cpm.index:
                continue
            vals = thal_cpm.loc[g, SAMPLE_ORDER].to_numpy(dtype=np.float64)
            r_d, p_d = spearmanr(vals, Q118X_VEC) if np.std(vals) > 1e-8 else (0.0, 1.0)
            row = {
                "module": blk_name, "gene": g,
                "unadj_logFC": round(float(u_t.loc[g, "logFC"]), 4) if g in u_t.index else np.nan,
                "unadj_FDR": float(u_t.loc[g, "FDR"]) if g in u_t.index else np.nan,
                "batch5_logFC": round(float(b5_t.loc[g, "logFC"]), 4) if g in b5_t.index else np.nan,
                "batch5_PValue": float(b5_t.loc[g, "PValue"]) if g in b5_t.index else np.nan,
                "batch5_FDR": float(b5_t.loc[g, "FDR"]) if g in b5_t.index else np.nan,
                "batch7_auto_FDR": float(r_t.loc[g, "batch7_auto_FDR"]) if g in r_t.index else np.nan,
                "spearman_r_vs_q118x": round(float(r_d), 4),
                "spearman_p_vs_q118x": float(p_d),
            }
            for s, v in zip(SAMPLE_ORDER, vals):
                row[f"cpm_{s}"] = round(float(v), 2)
            mod_rows.append(row)
            ordered_genes.append(g)
            ordered_blocks.append(blk_name)

    mod_df = pd.DataFrame(mod_rows)
    mod_df.to_csv(OUT_DIR / "07b_thal_mechanistic_gene_modules.csv", index=False, encoding="utf-8-sig")

    # Fig 7B-1: Z-scored 7-sample CPM heatmap + aligned batch5 log2FC barplot
    cpm_mat = mod_df[[f"cpm_{s}" for s in SAMPLE_ORDER]].to_numpy(dtype=np.float64)
    mu = cpm_mat.mean(axis=1, keepdims=True)
    sd = np.maximum(cpm_mat.std(axis=1, keepdims=True), 1e-6)
    z_mat = np.clip((cpm_mat - mu) / sd, -2.0, 2.0)

    fig = plt.figure(figsize=(15.8, 13.8), facecolor="white")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.35, 0.90], wspace=0.06,
                           left=0.22, right=0.96, top=0.91, bottom=0.08)

    ax_hm = fig.add_subplot(gs[0, 0])
    im = ax_hm.imshow(z_mat, aspect="auto", cmap="RdBu_r", vmin=-1.9, vmax=1.9, interpolation="nearest")
    ax_hm.set_yticks(range(len(ordered_genes)))
    ax_hm.set_yticklabels(ordered_genes, fontsize=8.3, fontweight="bold")
    ax_hm.set_xticks(range(len(SAMPLE_ORDER)))
    ax_hm.set_xticklabels([SAMPLE_SHORT[s] for s in SAMPLE_ORDER], fontsize=8.2, fontweight="bold")
    ax_hm.axvline(2.5, color="#111111", lw=1.4, ls="--")
    ax_hm.axvline(4.5, color="#111111", lw=1.4, ls="--")

    # Block dividers & side annotations
    prev_blk = ordered_blocks[0]
    blk_start = 0
    for ri, blk in enumerate(ordered_blocks + ["__END__"]):
        if blk != prev_blk:
            if ri < len(ordered_blocks):
                ax_hm.axhline(ri - 0.5, color="#111111", lw=1.6)
            mid_y = 0.5 * (blk_start + ri - 1)
            wrapped_blk = prev_blk.replace(" & ", "\n& ").replace(" / ", "\n/ ")
            ax_hm.text(-1.18, mid_y, wrapped_blk, fontsize=8.2, fontweight="bold",
                       ha="right", va="center", color="#1e3a8a", clip_on=False)
            blk_start = ri
            prev_blk = blk

    cb = plt.colorbar(im, ax=ax_hm, orientation="horizontal", fraction=0.025, pad=0.075, aspect=32)
    cb.set_label("Row Z-scored CPM across 7 samples (ordered by p.Q118X %)", fontsize=8.6, fontweight="bold")
    ax_hm.set_title("A. 7-Sample Expression Dose Gradient\n(Ctrl 0%  |  Hete_F 38%–55%  |  Hemi_M 100%)", fontsize=11.0, fontweight="bold", pad=8)

    # Panel B: Aligned batch5 log2FC bars + FDR stars + allele-dose r
    ax_b = fig.add_subplot(gs[0, 1])
    y = np.arange(len(ordered_genes))
    b5_lfc = np.nan_to_num(mod_df["batch5_logFC"].to_numpy(dtype=np.float64), nan=0.0)
    b5_p = np.nan_to_num(mod_df["batch5_PValue"].to_numpy(dtype=np.float64), nan=1.0)
    b5_f = np.nan_to_num(mod_df["batch5_FDR"].to_numpy(dtype=np.float64), nan=1.0)
    r_vals = mod_df["spearman_r_vs_q118x"].to_numpy(dtype=np.float64)
    bar_cols = ["#b91c1c" if (f < 0.05 and v > 0) else ("#1d4ed8" if (f < 0.05 and v < 0) else ("#fca5a5" if v > 0 else "#93c5fd"))
                for v, f in zip(b5_lfc, b5_f)]
    ax_b.barh(y, np.clip(b5_lfc, -4.0, 4.0), color=bar_cols, edgecolor="#333333", lw=0.35, height=0.72)
    ax_b.axvline(0, color="#111111", lw=0.9)
    for ri in range(len(ordered_genes)):
        if ri > 0 and ordered_blocks[ri] != ordered_blocks[ri - 1]:
            ax_b.axhline(ri - 0.5, color="#111111", lw=1.6)
        star = "**" if b5_f[ri] < 0.05 else ("*" if b5_p[ri] < 0.05 else "")
        xv = float(np.clip(b5_lfc[ri], -4.0, 4.0))
        ha = "left" if xv >= 0 else "right"
        pad = 0.09 if xv >= 0 else -0.09
        ax_b.text(xv + pad, ri, f"{star} r={r_vals[ri]:+.2f}", ha=ha, va="center", fontsize=6.4, fontweight="bold", color="#111827")
    ax_b.set_ylim(len(ordered_genes) - 0.5, -0.5)
    ax_b.set_xlim(-5.2, 5.2)
    ax_b.set_yticks([]); ax_b.set_xlabel("lane_batch-adjusted edgeR log2FC (clipped ±4.0)", fontsize=9.2, fontweight="bold")
    ax_b.set_title("B. Batch-Adjusted Effect Size & Dose r\n(** batch5 FDR<0.05, * P<0.05)", fontsize=11.0, fontweight="bold", pad=8)
    ax_b.grid(axis="x", alpha=0.22); ax_b.spines["top"].set_visible(False); ax_b.spines["right"].set_visible(False)

    fig.suptitle("Stage 7B: Four Mechanistic Modules in Presynaptic Thal_Relay_Rnf220",
                 fontsize=14.6, fontweight="bold", y=0.96)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"07b_thal_mechanistic_modules_heatmap.{ext}",
                    dpi=260 if ext == "png" else 300, facecolor="white")
    plt.close(fig)

    # Part B: Postsynaptic ExN_L2_4_IT_Mef2c Cortical Deep Dive
    print("[3/5] Loading 04_annotated_all7.h5ad for cortical normalization & Mef2c subclustering...", flush=True)
    adata = sc.read_h5ad(IN_H5AD)
    ctx = adata[adata.obs["celltype_L1"].astype(str) == "Cortical_ExN", :]
    ct_ctx = pd.crosstab(ctx.obs["celltype_L2"].astype(str), ctx.obs["sample_id"].astype(str)).reindex(index=CORTICAL_L2, columns=SAMPLE_ORDER, fill_value=0)
    pct_ctx = ct_ctx.div(ct_ctx.sum(axis=0), axis=1) * 100.0

    # Save dissection-normalized within-Cortical_ExN proportions & tests
    ctx_rows = []
    for l2 in CORTICAL_L2:
        pc = pct_ctx.loc[l2, ["ZC4H2_WT_1", "WT_1", "ZC4H2_WT_2"]].to_numpy() / 100.0
        ph = pct_ctx.loc[l2, ["ZC4H2_hemi_2", "ZC4H2_hemi_3"]].to_numpy() / 100.0
        pf = pct_ctx.loc[l2, ["ZC4H2_hete_2", "ZC4H2_hete_1"]].to_numpy() / 100.0
        pm = np.concatenate([ph, pf])
        _, p_hm = ttest_ind(logit_safe(ph), logit_safe(pc), equal_var=True)
        _, p_all = ttest_ind(logit_safe(pm), logit_safe(pc), equal_var=True)
        row = {
            "celltype_L2": l2,
            "mean_Control_M_pct_of_Ctx": round(float(pc.mean() * 100), 2),
            "mean_Hemi_M_pct_of_Ctx": round(float(ph.mean() * 100), 2),
            "mean_Hete_F_pct_of_Ctx": round(float(pf.mean() * 100), 2),
            "mean_AllMut_pct_of_Ctx": round(float(pm.mean() * 100), 2),
            "logit_p_Hemi_vs_Ctrl": float(p_hm),
            "logit_p_AllMut_vs_Ctrl": float(p_all),
        }
        for s in SAMPLE_ORDER:
            row[f"pct_{s}"] = round(float(pct_ctx.loc[l2, s]), 2)
        ctx_rows.append(row)
    ctx_df = pd.DataFrame(ctx_rows).sort_values("logit_p_AllMut_vs_Ctrl")
    ctx_df.to_csv(OUT_DIR / "07b_cortical_within_lineage_proportions.csv", index=False, encoding="utf-8-sig")

    # Subcluster ExN_L2_4_IT_Mef2c
    mef = adata[adata.obs["celltype_L2"].astype(str) == "ExN_L2_4_IT_Mef2c", :].copy()
    del adata
    sc.pp.highly_variable_genes(mef, n_top_genes=1500, flavor="seurat")
    hvg_m = mef.var["highly_variable"] & (~mef.var["chrom"].astype(str).isin(["chrX", "chrY", "chrM", "iCre"]))
    mp = mef[:, hvg_m].copy()
    sc.pp.scale(mp, max_value=10)
    sc.tl.pca(mp, n_comps=20, random_state=42)
    sc.pp.neighbors(mp, n_neighbors=15, n_pcs=15, random_state=42)
    sc.tl.umap(mp, min_dist=0.35, random_state=42)
    sc.tl.leiden(mp, resolution=0.4, flavor="igraph", n_iterations=2, directed=False, key_added="sub_leiden", random_state=42)
    mef.obsm["X_umap_mef"] = mp.obsm["X_umap"].copy()
    cl_m = sorted(mp.obs["sub_leiden"].astype(str).unique(), key=lambda x: int(x))
    mef.obs["sub_leiden"] = pd.Categorical(mp.obs["sub_leiden"].astype(str), categories=cl_m, ordered=True)

    # Dynamically find the Efna5++/Robo2++/Mef2c++/Lrrn3+ subcluster
    sig_gs = [g for g in ["Efna5", "Robo2", "Mef2c", "Lrrn3"] if g in mef.var_names]
    Xs = mef[:, sig_gs].X; Xs = Xs.toarray() if hasattr(Xs, "toarray") else np.asarray(Xs)
    sub_scores = {}
    for cl in cl_m:
        mk = (mef.obs["sub_leiden"].astype(str) == cl).to_numpy()
        sub_scores[cl] = float(Xs[mk, :].mean())
    target_cl = max(sub_scores, key=sub_scores.get)
    print(f"  Highlighted Efna5++/Robo2++/Mef2c++/Lrrn3+ subcluster: Sub {target_cl} (score={sub_scores[target_cl]:.2f})", flush=True)

    sc.tl.rank_genes_groups(mef, groupby="sub_leiden", method="wilcoxon", pts=True, use_raw=False, key_added="rank_mef")
    ct_mef = pd.crosstab(mef.obs["sub_leiden"].astype(str), mef.obs["sample_id"].astype(str)).reindex(index=cl_m, columns=SAMPLE_ORDER, fill_value=0)
    pct_mef = ct_mef.div(ct_mef.sum(axis=0), axis=1) * 100.0
    mef_rows = []
    for cl in cl_m:
        dm = sc.get.rank_genes_groups_df(mef, group=cl, key="rank_mef")
        top5 = ",".join(dm["names"].head(5).astype(str).tolist())
        pc = pct_mef.loc[cl, ["ZC4H2_WT_1", "WT_1", "ZC4H2_WT_2"]].to_numpy() / 100.0
        ph = pct_mef.loc[cl, ["ZC4H2_hemi_2", "ZC4H2_hemi_3"]].to_numpy() / 100.0
        pf = pct_mef.loc[cl, ["ZC4H2_hete_2", "ZC4H2_hete_1"]].to_numpy() / 100.0
        pm = np.concatenate([ph, pf])
        _, p_all = ttest_ind(logit_safe(pm), logit_safe(pc), equal_var=True)
        row = {
            "subcluster": cl, "is_Efna5_Robo2_high": (cl == target_cl),
            "tc_recipient_score": round(sub_scores[cl], 3),
            "top5_markers": top5,
            "mean_Ctrl_pct": round(float(pc.mean() * 100), 2),
            "mean_Hete_pct": round(float(pf.mean() * 100), 2),
            "mean_Hemi_pct": round(float(ph.mean() * 100), 2),
            "logit_p_AllMut_vs_Ctrl": float(p_all),
        }
        for s in SAMPLE_ORDER:
            row[f"pct_{s}"] = round(float(pct_mef.loc[cl, s]), 2)
        mef_rows.append(row)
    mef_sub_df = pd.DataFrame(mef_rows)
    mef_sub_df.to_csv(OUT_DIR / "07b_mef2c_subcluster_markers_and_proportions.csv", index=False, encoding="utf-8-sig")

    # Export ExN_L2_4_IT_Mef2c TC receptors & batch-robust DEGs
    print("[4/5] Exporting ExN_L2_4_IT_Mef2c receptor & batch-robust DEGs...", flush=True)
    m_cols = [f"{s}__ExN_L2_4_IT_Mef2c" for s in SAMPLE_ORDER]
    mcnt = pb_l2[m_cols].copy()
    mcpm = mcnt.div(mcnt.sum(axis=0), axis=1) * 1e6; mcpm.columns = SAMPLE_ORDER
    u_m = u_l2[u_l2["celltype"] == "ExN_L2_4_IT_Mef2c"][["gene", "logFC", "PValue", "FDR"]]
    b_m = b5_l2[b5_l2["celltype"] == "ExN_L2_4_IT_Mef2c"][["gene", "logFC", "PValue", "FDR"]]
    mm = u_m.merge(b_m, on="gene", suffixes=("_unadj", "_batch5"))
    mm["is_batch_robust_P05"] = (mm["PValue_unadj"] < 0.05) & (mm["PValue_batch5"] < 0.05) & (np.sign(mm["logFC_unadj"]) == np.sign(mm["logFC_batch5"]))
    mm["is_tc_receptor_or_key"] = mm["gene"].isin(TC_RECEPTORS)
    keep_m = mm[mm["is_batch_robust_P05"] | mm["is_tc_receptor_or_key"]].copy()
    for s in SAMPLE_ORDER:
        keep_m[f"cpm_{s}"] = [round(float(mcpm.loc[g, s]), 2) if g in mcpm.index else np.nan for g in keep_m["gene"]]
    keep_m = keep_m.sort_values(["is_batch_robust_P05", "PValue_batch5"], ascending=[False, True])
    keep_m.to_csv(OUT_DIR / "07b_mef2c_tc_receptor_and_batch_robust_degs.csv", index=False, encoding="utf-8-sig")

    # Fig 7B-2: 2x2 cortical remodeling figure
    print("[5/5] Generating Fig 7B-2 (07b_mef2c_cortical_remodeling)...", flush=True)
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 12.2), facecolor="white")

    # Panel A: Dissection-normalized % within Cortical_ExN across key layers
    ax_a = axes[0, 0]
    show_l = ["ExN_L2_4_IT_Mef2c", "ExN_L2_3_IT", "ExN_L6_CT", "ExN_L5_6_SCPN", "ExN_IPC_Migrating"]
    y_a = np.arange(len(show_l))
    off = {"Control_M": -0.22, "Hete_F": 0.0, "Hemi_M": 0.22}
    gcol = {"Control_M": "#2563eb", "Hete_F": "#7c3aed", "Hemi_M": "#dc2626"}
    gmk  = {"Control_M": "o", "Hete_F": "D", "Hemi_M": "s"}
    s_grp = {"ZC4H2_WT_1": "Control_M", "WT_1": "Control_M", "ZC4H2_WT_2": "Control_M",
             "ZC4H2_hete_1": "Hete_F", "ZC4H2_hete_2": "Hete_F",
             "ZC4H2_hemi_2": "Hemi_M", "ZC4H2_hemi_3": "Hemi_M"}
    for yi, l2 in enumerate(show_l):
        p_all = float(ctx_df.loc[ctx_df["celltype_L2"] == l2, "logit_p_AllMut_vs_Ctrl"].iloc[0])
        for grp in ["Control_M", "Hete_F", "Hemi_M"]:
            ss = [s for s in SAMPLE_ORDER if s_grp[s] == grp]
            vals = pct_ctx.loc[l2, ss].to_numpy()
            ax_a.scatter(vals, np.full_like(vals, yi + off[grp], dtype=float), c=gcol[grp], marker=gmk[grp],
                         s=58, edgecolors="#111111", lw=0.5, zorder=3)
            ax_a.plot([vals.mean(), vals.mean()], [yi + off[grp] - 0.08, yi + off[grp] + 0.08], color=gcol[grp], lw=2.5, zorder=4)
        ax_a.text(31.2, yi, f"AllMut vs Ctrl\np={p_all:.3f}", fontsize=7.2, va="center", ha="right",
                  fontweight="bold" if p_all < 0.05 else "normal", color="#b91c1c" if p_all < 0.05 else "#4b5563")
    lh = [Line2D([0], [0], marker=gmk[g], color="w", label=g, markerfacecolor=gcol[g], markeredgecolor="#111111", markersize=7.5) for g in ["Control_M", "Hete_F", "Hemi_M"]]
    ax_a.legend(handles=lh, loc="lower right", fontsize=8.0, frameon=True, facecolor="white")
    ax_a.set_yticks(y_a); ax_a.set_yticklabels(show_l, fontsize=8.8, fontweight="bold")
    ax_a.invert_yaxis(); ax_a.set_xlim(0, 32.5)
    ax_a.set_xlabel("% within Cortical_ExN (dissection-normalized)", fontsize=9.5, fontweight="bold")
    ax_a.set_title("A. Dissection-Normalized Cortical Layer Proportions\n(ExN_L2_4_IT_Mef2c expanded in all 4 mutants vs all 3 Ctrl)", fontsize=10.8, fontweight="bold", pad=7)
    ax_a.grid(axis="x", alpha=0.22); ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)

    # Panel B: ExN_L2_4_IT_Mef2c sub-UMAP highlighting target subcluster
    ax_b = axes[0, 1]
    um = mef.obsm["X_umap_mef"]
    sa = mef.obs["sub_leiden"].astype(str).to_numpy()
    pal_m = plt.cm.tab10.colors
    for ci, cl in enumerate(cl_m):
        mk = sa == cl
        is_t = (cl == target_cl)
        ax_b.scatter(um[mk, 0], um[mk, 1], s=32 if is_t else 16,
                     c="#dc2626" if is_t else pal_m[ci % 10],
                     edgecolors="#111111" if is_t else "none", linewidths=0.5, alpha=0.88 if is_t else 0.58)
        cx, cy = np.median(um[mk, 0]), np.median(um[mk, 1])
        lbl = f"Sub {cl}*\n(Efna5++/Robo2++)" if is_t else f"Sub {cl}"
        ax_b.text(cx, cy, lbl, fontsize=7.6, fontweight="bold", ha="center", va="center",
                  bbox=dict(boxstyle="round,pad=0.18", fc="#fee2e2" if is_t else "white", ec="#dc2626" if is_t else "#9ca3af", alpha=0.90))
    ax_b.set_xticks([]); ax_b.set_yticks([])
    ax_b.set_title(f"B. ExN_L2_4_IT_Mef2c Subclusters (n = {mef.n_obs:,} nuclei)\n(*Sub {target_cl} highest Efna5/Robo2/Mef2c/Lrrn3)", fontsize=10.8, fontweight="bold", pad=7)

    # Panel C: Per-sample proportion of Efna5++/Robo2++ subcluster
    ax_c = axes[1, 0]
    vals_t = pct_mef.loc[target_cl, SAMPLE_ORDER].to_numpy()
    bcols = ["#2563eb"] * 3 + ["#7c3aed"] * 2 + ["#dc2626"] * 2
    ax_c.bar(range(len(SAMPLE_ORDER)), vals_t, color=bcols, edgecolor="#111111", lw=0.6, width=0.66)
    for xi, v in enumerate(vals_t):
        ax_c.text(xi, v + 0.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    p_t = float(mef_sub_df.loc[mef_sub_df["subcluster"] == target_cl, "logit_p_AllMut_vs_Ctrl"].iloc[0])
    ax_c.axvline(2.5, ls="--", color="#111111", lw=0.9)
    ax_c.axvline(4.5, ls="--", color="#111111", lw=0.9)
    ax_c.set_xticks(range(len(SAMPLE_ORDER))); ax_c.set_xticklabels([SAMPLE_SHORT[s] for s in SAMPLE_ORDER], fontsize=8.0, fontweight="bold")
    ax_c.set_ylim(0, max(vals_t) * 1.25)
    ax_c.set_ylabel(f"Sub {target_cl} within ExN_L2_4_IT_Mef2c (%)", fontsize=9.2, fontweight="bold")
    ax_c.set_title(f"C. Expansion of Efna5++/Robo2++ Sub {target_cl}\n(Ctrl {vals_t[:3].mean():.1f}% -> Mut {vals_t[3:].mean():.1f}%, logit p={p_t:.3f})", fontsize=10.8, fontweight="bold", pad=7)
    ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

    # Panel D: Lollipop of key batch-robust DEGs & TC-recipient markers in ExN_L2_4_IT_Mef2c
    ax_d = axes[1, 1]
    pick_d = ["Igfbpl1", "Zkscan3", "Gria4", "Sin3a", "Prkci", "Slit2", "Rorb", "Efna5", "Nrxn3", "Cntn6", "Syne1", "Maml2", "Agbl4", "Chtop"]
    dp = keep_m[keep_m["gene"].isin(pick_d)].drop_duplicates("gene").sort_values("logFC_batch5")
    yd = np.arange(len(dp))
    lfc_d = dp["logFC_batch5"].to_numpy()
    pv_d = dp["PValue_batch5"].to_numpy()
    dcols = ["#b91c1c" if (v > 0 and p < 0.05) else ("#1d4ed8" if (v < 0 and p < 0.05) else ("#fca5a5" if v > 0 else "#93c5fd")) for v, p in zip(lfc_d, pv_d)]
    ax_d.axvline(0, ls="--", color="#374151", lw=0.8)
    ax_d.hlines(yd, 0, lfc_d, color=dcols, lw=2.2)
    ax_d.scatter(lfc_d, yd, c=dcols, s=55, edgecolors="#111111", lw=0.45, zorder=4)
    for ri, (_, rr) in enumerate(dp.iterrows()):
        xv = float(rr["logFC_batch5"])
        st = "*" if rr["PValue_batch5"] < 0.05 else ""
        ax_d.text(xv + (0.06 if xv >= 0 else -0.06), ri, f"{xv:+.2f}{st}", va="center",
                  ha="left" if xv >= 0 else "right", fontsize=7.0, fontweight="bold")
    ax_d.set_yticks(yd); ax_d.set_yticklabels(dp["gene"].tolist(), fontsize=8.8, fontweight="bold")
    ax_d.set_xlim(-1.65, 2.05)
    ax_d.set_xlabel("batch5 edgeR log2FC (Hemi_M vs Control_M)", fontsize=9.2, fontweight="bold")
    ax_d.set_title("D. ExN_L2_4_IT_Mef2c Key Remodeling DEGs\n(Batch-robust P<0.05 highlighted; * batch5 P<0.05)", fontsize=10.8, fontweight="bold", pad=7)
    ax_d.grid(axis="x", alpha=0.22); ax_d.spines["top"].set_visible(False); ax_d.spines["right"].set_visible(False)

    fig.suptitle("Stage 7B: Postsynaptic ExN_L2_4_IT_Mef2c Cortical Remodeling",
                 fontsize=14.8, fontweight="bold", y=0.97)
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"07b_mef2c_cortical_remodeling.{ext}",
                    dpi=260 if ext == "png" else 300, facecolor="white")
    plt.close(fig)

    print(f"DONE Stage 7B in {(time.time()-t0):.1f}s", flush=True)


if __name__ == "__main__":
    main()
