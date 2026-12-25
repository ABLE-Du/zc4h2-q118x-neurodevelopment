"""Stage 4B: Apply locked 49-cluster Level-1 & Level-2 E18.5 mouse brain annotations,
compute Level-1 Wilcoxon markers, Ro/e preference matrices, proportion tables,
5 publication-grade figures (PNG+PDF), cell_metadata_annotated.csv, and 04_annotated_all7.h5ad."""

from __future__ import annotations

import re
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
from scipy.stats import chi2_contingency


IN_H5AD = Path(r"D:\ZC4H2_Analysis\downstream\03_integrated_all7.h5ad")
IN_SUMMARY_CSV = Path(r"F:\ZC4H2项目\analysis\results\stage4_annotation\04_cluster_marker_summary.csv")
OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results\stage4_annotation")
OUT_H5AD = Path(r"D:\ZC4H2_Analysis\downstream\04_annotated_all7.h5ad")

# Locked 49-cluster annotation map: cluster_str -> (celltype_L1, celltype_L2, canonical_evidence)
CLUSTER_MAP: dict[str, tuple[str, str, str]] = {
    # Cortical_ExN (11 clusters)
    "13": ("Cortical_ExN", "ExN_IPC_Migrating", "Igfbpl1,Unc5d,Sema3c,Satb2,Cux2"),
    "28": ("Cortical_ExN", "ExN_L2_3_IT", "Satb2,Cux2,Itpr1,Neurod6"),
    "27": ("Cortical_ExN", "ExN_L2_4_IT_Mef2c", "Satb2,Mef2c,Rgs6,Rorb,Neurod6"),
    "17": ("Cortical_ExN", "ExN_Callosal_IT", "Satb2,Neurod6,Foxp1,Plxna4"),
    "15": ("Cortical_ExN", "ExN_L6_CT", "Tle4,Hs3st4,Sox5,Foxp2,Bcl11b,Tbr1"),
    "29": ("Cortical_ExN", "ExN_L5_6_SCPN", "Bcl11b,Ldb2,Sox5,Foxp2,Fezf2"),
    "10": ("Cortical_ExN", "ExN_Pallial_Immature", "Tafa1,Tafa2,Slit3,Nrp2,Bcl11b,Meis2"),
    "11": ("Cortical_ExN", "ExN_Pallial_Immature", "Meis2,Bcl11b,Nrp2,Neurod2,Tbr1"),
    "26": ("Cortical_ExN", "ExN_Limbic_Migrating", "Slit3,Nrp1,Zfp385b,Neurod6,Foxp1"),
    "1": ("Cortical_ExN", "ExN_Subplate_Nts", "Tmem163,Nts,Bcl11b,Reln,Slc17a6,Eomes"),
    "5": ("Cortical_ExN", "ExN_Cajal_Retzius", "Reln,Trp73,Ndnf,Ebf3,Slc17a6"),
    # Subcortical_ExN_Mod (11 clusters)
    "19": ("Subcortical_ExN_Mod", "Thal_Relay_Rnf220", "Tcf7l2,Ntng1,Rnf220,Foxp2,Slc17a6,Lhx9"),
    "8": ("Subcortical_ExN_Mod", "Thal_Pretectal_ExN", "Tcf7l2,Zfhx3,Tfap2d,Lhx9,Slc17a6,Shox2"),
    "16": ("Subcortical_ExN_Mod", "Thal_Pretectal_ExN", "Nr2f2,Tcf7l2,Ebf3,Slc17a6,Car10"),
    "30": ("Subcortical_ExN_Mod", "Midbrain_ExN_Ebf", "Lef1,Ebf1,Ebf3,Lhx9,Pou4f1,Slc17a6"),
    "35": ("Subcortical_ExN_Mod", "Midbrain_ExN_Ebf", "Ebf1,Ebf2,Ebf3,Lmx1b,Slc17a6"),
    "34": ("Subcortical_ExN_Mod", "Dienceph_Midbrain_Prog", "Zic1,Zic4,Otx2,Tcf7l2,Slc17a6"),
    "12": ("Subcortical_ExN_Mod", "Hypothal_Sim1_Avp", "Sim1,Nr2f2,Bcl11b,Slc17a6"),
    "24": ("Subcortical_ExN_Mod", "Hypothal_Sim1_Avp", "Sim1,Nkx2-1,Slc17a6,Kctd16"),
    "32": ("Subcortical_ExN_Mod", "Hypothal_Sim1_Avp", "Avp,Sim1,Otp,Gal,Slc17a6"),
    "45": ("Subcortical_ExN_Mod", "Subthal_Pitx2_Lmx1a", "Lmx1a,Pitx2,Lmx1b,Htr2c,Ntng2"),
    "3": ("Subcortical_ExN_Mod", "Monoaminergic_DA_5HT", "Slc18a2,Ddc,En1,Lmx1b,Slc6a3,Tph2,Th"),
    # Subcortical_Maturing_N (1 cluster)
    "0": ("Subcortical_Maturing_N", "Subcortical_Maturing_N", "Snhg11,Meg3,Rian,Nova1,Rmst"),
    # Telencephalic_GABA (5 clusters)
    "18": ("Telencephalic_GABA", "IN_MGE_Lhx6_Sst", "Maf,Lhx6,Sox6,Nxph1,Sst,Gad2"),
    "2": ("Telencephalic_GABA", "IN_CGE_Prox1_Nr2f2", "Prox1,Nr2f2,Adarb2,Erbb4,Gad2"),
    "20": ("Telencephalic_GABA", "GABA_LGE_OB_Neuroblast", "Meis2,Dlx6os1,Pbx3,Tshz1,Gad2"),
    "6": ("Telencephalic_GABA", "GABA_Septal_Zic", "Zic1,Zic4,Trpc4,Meis2,Gad2"),
    "7": ("Telencephalic_GABA", "GABA_BasalForebrain_Lhx8", "Lhx8,Lhx6,Nkx2-1,Gad2"),
    # Striatal_MSN (3 clusters)
    "14": ("Striatal_MSN", "MSN_Striatal_D2", "Meis2,Foxp1,Bcl11b,Drd2,Rarb,Sp9,Penk"),
    "25": ("Striatal_MSN", "MSN_Striatal_D1", "Ebf1,Meis2,Foxp1,Bcl11b,Foxp2,Isl1,Rarb"),
    "36": ("Striatal_MSN", "MSN_Striatal_Patch", "Bcl11b,Foxp2,Isl1,Foxp1,Rarb,Gad2"),
    # Subcortical_GABA (5 clusters)
    "9": ("Subcortical_GABA", "GABA_Midbrain_Otx2_Tfap2b", "Tfap2b,Otx2,Lef1,Foxp2,Gad2"),
    "41": ("Subcortical_GABA", "GABA_Midbrain_Otx2_Tfap2b", "Otx2,Zfhx3,Zfhx4,Adarb2,Gad2"),
    "33": ("Subcortical_GABA", "GABA_Hypothal_Amyg_Sst_Npy", "Npy,Sst,Isl1,Nr2f2,Rnf220,Gad2"),
    "4": ("Subcortical_GABA", "GABA_Hypothal_Amyg_Sst_Npy", "Npy,Six3,Sst,Nxph1,Gad2"),
    "31": ("Subcortical_GABA", "GABA_Hypothal_Amyg_Sst_Npy", "Pou6f2,Pax6,Isl1,Gfra1,Gad2"),
    # Cerebellar_Lineage (4 clusters)
    "22": ("Cerebellar_Lineage", "Cereb_Purkinje", "Car8,Skor2,Calb1,Ebf1,Ebf3,Foxp2,Rora"),
    "43": ("Cerebellar_Lineage", "Cereb_Granule_RL", "Reln,Pax6,Dach1,Zic1,Barhl1"),
    "44": ("Cerebellar_Lineage", "Cereb_Granule_RL", "Meis1,Dach1,Zfp521,Ebf1,Slc17a6"),
    "37": ("Cerebellar_Lineage", "Cereb_GABA_Prog", "Pax3,Pax2,Tfap2b,Zic1,Gad1"),
    # Radial_Glia_Astro (2 clusters)
    "21": ("Radial_Glia_Astro", "Radial_Glia_NSC", "Slc1a3,Fabp7,Pax6,Gli3,Tnc,Top2a"),
    "38": ("Radial_Glia_Astro", "Astrocyte_Glioblast", "Slc1a3,Fabp7,Fgfr3,Aqp4,Aldh1l1,Gja1,Hes5"),
    # OPC_Oligo (1 cluster)
    "39": ("OPC_Oligo", "OPC", "Pdgfra,Olig1,Sox10,Bcas1,Cspg4,Olig2"),
    # Choroid_Ependymal (1 cluster)
    "40": ("Choroid_Ependymal", "Choroid_Ependymal", "Ttr,Folr1,Pacrg,Adgrv1,Glis3,Gja1"),
    # Microglia_Immune (1 cluster)
    "23": ("Microglia_Immune", "Microglia_BAM", "C1qa,C1qb,Csf1r,Cx3cr1,P2ry12,Mrc1,F13a1"),
    # Vascular_Meningeal (4 clusters)
    "42": ("Vascular_Meningeal", "VLMC_Meningeal", "Col1a1,Col1a2,Col3a1,Dcn,Slc6a13,Ptgds,Lum"),
    "47": ("Vascular_Meningeal", "Endothelial_Pericyte", "Flt1,Cldn5,Pecam1,Pdgfrb,Rgs5,Vtn"),
    "46": ("Vascular_Meningeal", "NeuralCrest_Schwann", "Plp1,Fabp7,Npy,Nr2f2,Sox10,Bnc2"),
    "48": ("Vascular_Meningeal", "Epithelial_Cranial", "Epcam,Tshz2,Sdk1,Dlk1"),
}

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

# Distinct, colorblind-friendly-leaning qualitative palette for 12 L1 lineages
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

GROUP_ORDER = ["Control_M", "Hemi_M", "Hete_F"]
SAMPLE_ORDER = [
    "ZC4H2_WT_1",
    "WT_1",
    "ZC4H2_WT_2",
    "ZC4H2_hemi_2",
    "ZC4H2_hemi_3",
    "ZC4H2_hete_1",
    "ZC4H2_hete_2",
]
SAMPLE_LABELS = {
    "ZC4H2_WT_1": "ZC4H2_WT_1\n(wt/y, M)",
    "WT_1": "WT_1\n(fl/y, M)",
    "ZC4H2_WT_2": "ZC4H2_WT_2\n(fl/y, M)",
    "ZC4H2_hemi_2": "ZC4H2_hemi_2\n(Hemi, M)",
    "ZC4H2_hemi_3": "ZC4H2_hemi_3\n(Hemi, M)",
    "ZC4H2_hete_1": "ZC4H2_hete_1\n(Hete, F)",
    "ZC4H2_hete_2": "ZC4H2_hete_2\n(Hete, F)",
}

FEATURE_GENES = [
    "Satb2", "Bcl11b", "Tcf7l2", "Slc17a6",
    "Gad2", "Lhx6", "Drd2", "Ebf1",
    "Car8", "Slc1a3", "Aqp4", "Pdgfra",
    "C1qa", "Cldn5", "Zc4h2", "Rnf220",
]

DOTPLOT_MARKERS = {
    "CortExN": ["Satb2", "Cux2", "Neurod6", "Tbr1"],
    "SubExN": ["Tcf7l2", "Slc17a6", "Lhx9", "Rnf220"],
    "Maturing": ["Snhg11", "Meg3", "Nova1"],
    "TelGABA": ["Gad2", "Gad1", "Lhx6", "Prox1", "Meis2"],
    "MSN": ["Foxp1", "Bcl11b", "Drd2", "Ebf1", "Isl1"],
    "SubGABA": ["Tfap2b", "Otx2", "Sst", "Npy"],
    "Cereb": ["Car8", "Skor2", "Pax6", "Zic1", "Pax2"],
    "RG/Astro": ["Slc1a3", "Fabp7", "Aqp4", "Aldh1l1"],
    "OPC": ["Pdgfra", "Olig1", "Sox10"],
    "Choroid": ["Ttr", "Folr1", "Pacrg"],
    "Micro": ["C1qa", "Csf1r", "P2ry12"],
    "Vasc/Men": ["Col1a1", "Dcn", "Cldn5", "Flt1", "Plp1"],
}

STACKED_VIOLIN_GENES = [
    "Satb2", "Bcl11b", "Tcf7l2", "Slc17a6", "Snhg11",
    "Gad2", "Lhx6", "Drd2", "Ebf1", "Tfap2b",
    "Car8", "Pax6", "Slc1a3", "Aqp4", "Pdgfra",
    "Ttr", "C1qa", "Col1a1", "Cldn5", "Zc4h2",
]

NOISE_PAT = re.compile(r"^(Gm\d|mt-|Rp[sl]\d|ENSMUSG)|Rik$")


def compute_roe(ct_table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute Ro/e = Observed / Expected from a celltype x group contingency table."""
    chi2, pval, _, expected = chi2_contingency(ct_table.values)
    exp_df = pd.DataFrame(expected, index=ct_table.index, columns=ct_table.columns)
    roe = ct_table / np.maximum(exp_df, 1e-12)
    # Per-celltype binary chi-square p-value (celltype vs rest across groups)
    per_p: dict[str, float] = {}
    col_sums = ct_table.sum(axis=0).values
    for ct in ct_table.index:
        row_in = ct_table.loc[ct].values
        row_out = col_sums - row_in
        if row_in.sum() > 0 and row_out.sum() > 0:
            _, p_ct, _, _ = chi2_contingency(np.vstack([row_in, row_out]))
            per_p[ct] = float(p_ct)
        else:
            per_p[ct] = 1.0
    roe["n_total"] = ct_table.sum(axis=1)
    roe["pval_chisq_vs_rest"] = [per_p[ct] for ct in roe.index]
    roe.attrs["global_chi2"] = float(chi2)
    roe.attrs["global_pval"] = float(pval)
    return roe, per_p


def roe_symbol(val: float) -> str:
    if val >= 1.5:
        return "+++"
    if val >= 1.2:
        return "++"
    if val >= 1.0:
        return "+"
    if val >= 0.8:
        return "±"
    return "-"


def build_l2_order() -> list[str]:
    seen = []
    cl_by_l1: dict[str, list[str]] = {l1: [] for l1 in L1_ORDER}
    for cl, (l1, l2, _) in CLUSTER_MAP.items():
        if l2 not in cl_by_l1[l1]:
            cl_by_l1[l1].append(l2)
    for l1 in L1_ORDER:
        seen.extend(cl_by_l1[l1])
    return seen


def build_l2_palette(l2_order: list[str]) -> dict[str, str]:
    """Generate distinct shades per L2 subtype grouped under its L1 family."""
    import matplotlib.colors as mcolors
    l2_to_l1 = {l2: l1 for (l1, l2, _) in CLUSTER_MAP.values()}
    family_members: dict[str, list[str]] = {l1: [] for l1 in L1_ORDER}
    for l2 in l2_order:
        family_members[l2_to_l1[l2]].append(l2)

    pal: dict[str, str] = {}
    extra_cmaps = [
        plt.cm.tab20, plt.cm.tab20b, plt.cm.tab20c,
    ]
    all_colors = []
    for cm in extra_cmaps:
        all_colors.extend([mcolors.to_hex(cm(i)) for i in range(cm.N)])
    # Use family tint variations for clarity, supplemented by distinct hues
    idx_global = 0
    for l1 in L1_ORDER:
        members = family_members[l1]
        base_rgb = np.array(mcolors.to_rgb(L1_PALETTE[l1]))
        n = len(members)
        if n == 1:
            pal[members[0]] = L1_PALETTE[l1]
        else:
            # Blend from darker to lighter around base hue
            for j, l2 in enumerate(members):
                frac = j / max(n - 1, 1)
                if frac < 0.5:
                    t = (0.5 - frac) * 0.72
                    rgb = base_rgb * (1 - t)
                else:
                    t = (frac - 0.5) * 1.15
                    rgb = base_rgb + (1.0 - base_rgb) * min(t, 0.72)
                # Slightly nudge hue using cyclic offset when many subtypes share a family
                if n >= 6:
                    hsv = mcolors.rgb_to_hsv(np.clip(rgb, 0, 1))
                    hsv[0] = (hsv[0] + (j - n / 2.0) * 0.018) % 1.0
                    rgb = mcolors.hsv_to_rgb(hsv)
                pal[l2] = mcolors.to_hex(np.clip(rgb, 0, 1))
        idx_global += n
    return pal


def plot_fig1_umap(adata: sc.AnnData, l2_order: list[str], l2_pal: dict[str, str]) -> None:
    print("  [Fig 1] Plotting 04_annotated_umap_fig1.png/.pdf...", flush=True)
    umap = adata.obsm["X_umap"]
    rng = np.random.default_rng(42)
    rand_order = rng.permutation(adata.n_obs)

    fig = plt.figure(figsize=(22, 13.5), facecolor="white")
    gs = gridspec.GridSpec(2, 6, height_ratios=[1.22, 0.85], hspace=0.44, wspace=0.18,
                           left=0.03, right=0.98, top=0.92, bottom=0.04)

    # Panel A: L1 UMAP (randomized z-order!)
    ax_l1 = fig.add_subplot(gs[0, 0:3])
    l1_arr = adata.obs["celltype_L1"].astype(str).to_numpy()
    l1_colors = np.array([L1_PALETTE[c] for c in l1_arr])
    ax_l1.scatter(umap[rand_order, 0], umap[rand_order, 1],
                  c=l1_colors[rand_order], s=1.4, linewidths=0, alpha=0.82, rasterized=True)
    # Place crisp centroid labels
    for l1 in L1_ORDER:
        mk = l1_arr == l1
        cx, cy = np.median(umap[mk, 0]), np.median(umap[mk, 1])
        ax_l1.text(cx, cy, l1.replace("_", " "), fontsize=7.6, fontweight="bold",
                   ha="center", va="center", color="#111111",
                   bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=L1_PALETTE[l1], alpha=0.80, lw=0.8))
    ax_l1.set_title(f"A. Level-1 Major Lineages (n = 12, {adata.n_obs:,} nuclei)", fontsize=12.5, fontweight="bold", pad=8)
    ax_l1.set_xlabel("scVI UMAP-1", fontsize=9.5)
    ax_l1.set_ylabel("scVI UMAP-2", fontsize=9.5)
    ax_l1.set_xticks([]); ax_l1.set_yticks([])
    for sp in ax_l1.spines.values():
        sp.set_color("#cccccc")
    l1_handles = [
        Line2D([0], [0], marker="o", color="w", label=f"{l1} ({int((l1_arr==l1).sum()):,})",
               markerfacecolor=L1_PALETTE[l1], markersize=7)
        for l1 in L1_ORDER
    ]
    ax_l1.legend(handles=l1_handles, loc="upper left", bbox_to_anchor=(0.0, -0.02),
                 ncol=3, fontsize=7.3, frameon=False, handletextpad=0.35, columnspacing=0.9)

    # Panel B: L2 UMAP (randomized z-order!)
    ax_l2 = fig.add_subplot(gs[0, 3:6])
    l2_arr = adata.obs["celltype_L2"].astype(str).to_numpy()
    l2_colors = np.array([l2_pal[c] for c in l2_arr])
    ax_l2.scatter(umap[rand_order, 0], umap[rand_order, 1],
                  c=l2_colors[rand_order], s=1.4, linewidths=0, alpha=0.82, rasterized=True)
    # Numeric index labels on L2 centroids matching legend
    l2_idx_map = {l2: i + 1 for i, l2 in enumerate(l2_order)}
    for l2 in l2_order:
        mk = l2_arr == l2
        if mk.sum() == 0:
            continue
        cx, cy = np.median(umap[mk, 0]), np.median(umap[mk, 1])
        ax_l2.text(cx, cy, str(l2_idx_map[l2]), fontsize=6.8, fontweight="bold",
                   ha="center", va="center", color="#111111",
                   bbox=dict(boxstyle="circle,pad=0.14", facecolor="white", edgecolor=l2_pal[l2], alpha=0.84, lw=0.8))
    ax_l2.set_title(f"B. Level-2 Refined Subtypes (n = {len(l2_order)}, 49 Leiden clusters)", fontsize=12.5, fontweight="bold", pad=8)
    ax_l2.set_xlabel("scVI UMAP-1", fontsize=9.5)
    ax_l2.set_ylabel("scVI UMAP-2", fontsize=9.5)
    ax_l2.set_xticks([]); ax_l2.set_yticks([])
    for sp in ax_l2.spines.values():
        sp.set_color("#cccccc")
    l2_handles = [
        Line2D([0], [0], marker="o", color="w", label=f"{l2_idx_map[l2]}. {l2}",
               markerfacecolor=l2_pal[l2], markersize=5.8)
        for l2 in l2_order
    ]
    ax_l2.legend(handles=l2_handles, loc="upper left", bbox_to_anchor=(0.0, -0.02),
                 ncol=4, fontsize=6.2, frameon=False, handletextpad=0.25, columnspacing=0.65, labelspacing=0.28)

    # Bottom row: Split-by-Group UMAP (global randomized z-order)
    grp_arr = adata.obs["group_clean"].astype(str).to_numpy()
    grp_titles = {
        "Control_M": "C1. Control_M (n=3♂: 1 wt/y, 2 fl/y)",
        "Hemi_M": "C2. Hemi_M (n=2♂: fl/y;Cre+)",
        "Hete_F": "C3. Hete_F (n=2♀: fl/wt;Cre+)",
    }
    for gi, grp in enumerate(GROUP_ORDER):
        ax_g = fig.add_subplot(gs[1, gi * 2:(gi + 1) * 2])
        # Subtle grey background of all cells
        ax_g.scatter(umap[:, 0], umap[:, 1], c="#e8e8e8", s=0.9, linewidths=0, alpha=0.6, rasterized=True)
        # Subset randomized order
        idx_g = np.flatnonzero(grp_arr == grp)
        rng.shuffle(idx_g)
        ax_g.scatter(umap[idx_g, 0], umap[idx_g, 1],
                     c=l1_colors[idx_g], s=1.5, linewidths=0, alpha=0.82, rasterized=True)
        ax_g.set_title(f"{grp_titles[grp]}  [{len(idx_g):,} nuclei]", fontsize=10.5, fontweight="bold", pad=6)
        ax_g.set_xticks([]); ax_g.set_yticks([])
        for sp in ax_g.spines.values():
            sp.set_color("#cccccc")

    fig.suptitle("ZC4H2 E18.5 Mouse Fetal Brain snRNA-seq Atlas (scVI Integration, 7 Samples)",
                 fontsize=15.5, fontweight="bold", y=0.97)
    for ext in ("png", "pdf"):
        out_p = OUT_DIR / f"04_annotated_umap_fig1.{ext}"
        fig.savefig(out_p, dpi=280 if ext == "png" else 300, facecolor="white")
    plt.close(fig)


def plot_fig2_dotplot(adata: sc.AnnData) -> None:
    print("  [Fig 2] Plotting 04_marker_dotplot.png/.pdf...", flush=True)
    var_dict = {
        k: [g for g in genes if g in adata.var_names]
        for k, genes in DOTPLOT_MARKERS.items()
    }
    var_dict = {k: v for k, v in var_dict.items() if v}
    dp = sc.pl.dotplot(
        adata,
        var_names=var_dict,
        groupby="celltype_L1",
        standard_scale="var",
        cmap="RdBu_r",
        dot_max=0.95,
        figsize=(18.5, 7.0),
        show=False,
        return_fig=True,
    )
    dp.style(cmap="RdYlBu_r", dot_edge_color="#555555", dot_edge_lw=0.35)
    dp.make_figure()
    dp.fig.suptitle(
        "Canonical Lineage Marker Expression Across 12 Level-1 Cell Types (scaled per gene)",
        fontsize=13.5, fontweight="bold", y=1.18,
    )
    for ext in ("png", "pdf"):
        out_p = OUT_DIR / f"04_marker_dotplot.{ext}"
        dp.fig.savefig(out_p, dpi=280 if ext == "png" else 300, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close("all")


def plot_fig3_featureplots(adata: sc.AnnData) -> None:
    print("  [Fig 3] Plotting 04_marker_featureplots.png/.pdf...", flush=True)
    genes = [g for g in FEATURE_GENES if g in adata.var_names]
    umap = adata.obsm["X_umap"]
    X_sub = adata[:, genes].X
    X_sub = X_sub.toarray() if hasattr(X_sub, "toarray") else np.asarray(X_sub)

    fig, axes = plt.subplots(4, 4, figsize=(16.5, 15.5), facecolor="white")
    cmap = plt.cm.viridis
    for i, gene in enumerate(genes):
        ax = axes.flat[i]
        vals = X_sub[:, i].astype(np.float32)
        vmax = float(np.percentile(vals[vals > 0], 99)) if np.any(vals > 0) else 1.0
        vmax = max(vmax, 0.5)
        pct_pos = 100.0 * float((vals > 0).mean())
        z_mk = vals <= 0
        p_mk = ~z_mk
        ax.scatter(umap[z_mk, 0], umap[z_mk, 1], c="#e5e7eb", s=0.8, linewidths=0, alpha=0.55, rasterized=True)
        p_idx = np.flatnonzero(p_mk)
        p_idx = p_idx[np.argsort(vals[p_idx])]
        sc_obj = ax.scatter(
            umap[p_idx, 0], umap[p_idx, 1],
            c=vals[p_idx], cmap="magma_r", vmin=0.0, vmax=vmax,
            s=1.6, linewidths=0, alpha=0.92, rasterized=True,
        )
        ax.set_title(f"{gene}  ({pct_pos:.1f}% >0)", fontsize=11.0, fontweight="bold", pad=4)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#d1d5db")
        cb = plt.colorbar(sc_obj, ax=ax, fraction=0.042, pad=0.02, aspect=22)
        cb.ax.tick_params(labelsize=7.5)

    for j in range(len(genes), 16):
        axes.flat[j].axis("off")

    fig.suptitle("Canonical & ZC4H2-Axis Marker FeaturePlots (log1p-normalized expression)",
                 fontsize=15.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    for ext in ("png", "pdf"):
        out_p = OUT_DIR / f"04_marker_featureplots.{ext}"
        fig.savefig(out_p, dpi=260 if ext == "png" else 300, facecolor="white")
    plt.close(fig)


def plot_fig4_heatmap_and_violin(adata: sc.AnnData, l1_markers_df: pd.DataFrame) -> None:
    print("  [Fig 4] Plotting 04_marker_heatmap_and_stacked_violin.png/.pdf...", flush=True)
    # Pick top 3 distinct named specific markers per L1 lineage
    chosen_genes: list[str] = []
    chosen_owner: list[str] = []
    for l1 in L1_ORDER:
        df_c = l1_markers_df[l1_markers_df["cluster"] == l1].copy()
        df_c = df_c[
            (~df_c["gene"].astype(str).apply(lambda g: bool(NOISE_PAT.search(g))))
            & (df_c["p_val_adj"] < 0.01)
            & (df_c["avg_log2FC"] > 0.5)
        ]
        df_c["rk"] = df_c["score"] * np.maximum(df_c["pct_diff"], 0.05)
        df_c = df_c.sort_values("rk", ascending=False)
        added = 0
        for g in df_c["gene"].tolist():
            if g not in chosen_genes and g in adata.var_names:
                chosen_genes.append(g)
                chosen_owner.append(l1)
                added += 1
            if added >= 3:
                break

    # Compute L1 x gene mean expression matrix and z-score per gene
    X_hm = adata[:, chosen_genes].X
    X_hm = X_hm.toarray() if hasattr(X_hm, "toarray") else np.asarray(X_hm)
    l1_arr = adata.obs["celltype_L1"].astype(str).to_numpy()
    mean_mat = np.zeros((len(L1_ORDER), len(chosen_genes)), dtype=np.float64)
    for i, l1 in enumerate(L1_ORDER):
        mk = l1_arr == l1
        mean_mat[i, :] = X_hm[mk, :].mean(axis=0)
    mu = mean_mat.mean(axis=0, keepdims=True)
    sd = np.maximum(mean_mat.std(axis=0, keepdims=True), 1e-6)
    z_mat = np.clip((mean_mat - mu) / sd, -2.2, 2.5)

    # Extract stacked violin genes
    vgenes = [g for g in STACKED_VIOLIN_GENES if g in adata.var_names]
    X_vl = adata[:, vgenes].X
    X_vl = X_vl.toarray() if hasattr(X_vl, "toarray") else np.asarray(X_vl)

    fig = plt.figure(figsize=(19.5, 13.5), facecolor="white")
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[1.05, 1.35], hspace=0.30,
                                 left=0.14, right=0.97, top=0.93, bottom=0.07)

    # Top panel: Z-scored average expression heatmap (L1 x top-3 specific markers)
    ax_hm = fig.add_subplot(gs_outer[0, 0])
    im = ax_hm.imshow(z_mat, aspect="auto", cmap="RdBu_r", vmin=-2.0, vmax=2.5, interpolation="nearest")
    ax_hm.set_yticks(range(len(L1_ORDER)))
    ax_hm.set_yticklabels(L1_ORDER, fontsize=9.0, fontweight="bold")
    ax_hm.set_xticks(range(len(chosen_genes)))
    ax_hm.set_xticklabels(chosen_genes, fontsize=8.0, rotation=55, ha="right", rotation_mode="anchor")
    # Thin dividers every 3 markers
    for k in range(3, len(chosen_genes), 3):
        ax_hm.axvline(k - 0.5, color="#ffffff", lw=0.9, alpha=0.85)
    # Color bar strip on left spine via colored ytick labels
    for tick_lbl, l1 in zip(ax_hm.get_yticklabels(), L1_ORDER):
        tick_lbl.set_color(L1_PALETTE[l1])
    cb = plt.colorbar(im, ax=ax_hm, fraction=0.018, pad=0.012, aspect=20)
    cb.set_label("Row-scaled Z-score", fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5)
    ax_hm.set_title("A. Top-3 Specific Markers per Level-1 Lineage (mean log1p expression, z-scored per gene)",
                    fontsize=12.0, fontweight="bold", pad=8)

    # Bottom panel: Stacked violin grid (n_L1 rows x n_vgenes cols)
    gs_v = gridspec.GridSpecFromSubplotSpec(
        len(L1_ORDER), len(vgenes), subplot_spec=gs_outer[1, 0], wspace=0.06, hspace=0.08
    )
    rng = np.random.default_rng(42)
    # Pre-sample up to 1500 cells per L1 for fast smooth violins
    idx_per_l1 = {}
    for l1 in L1_ORDER:
        idx = np.flatnonzero(l1_arr == l1)
        if len(idx) > 1500:
            idx = rng.choice(idx, size=1500, replace=False)
        idx_per_l1[l1] = idx
    gene_vmax = np.maximum(np.percentile(X_vl, 99.5, axis=0), 1.0)

    for ri, l1 in enumerate(L1_ORDER):
        idx = idx_per_l1[l1]
        col_hex = L1_PALETTE[l1]
        for ci, gene in enumerate(vgenes):
            ax = fig.add_subplot(gs_v[ri, ci])
            vals = X_vl[idx, ci]
            # Plot horizontal violin only if variance > 0, else thin line
            if np.std(vals) > 1e-4:
                parts = ax.violinplot([vals], orientation="vertical", widths=0.82, showmeans=False,
                                      showmedians=True, showextrema=False)
                for b in parts["bodies"]:
                    b.set_facecolor(col_hex)
                    b.set_edgecolor("#333333")
                    b.set_linewidth(0.35)
                    b.set_alpha(0.85)
                parts["cmedians"].set_color("#111111")
                parts["cmedians"].set_linewidth(0.8)
            else:
                ax.axhline(float(np.median(vals)), color="#333333", lw=0.7)
            ax.set_ylim(-0.08, gene_vmax[ci] * 1.05)
            ax.set_xlim(0.5, 1.5)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#e5e7eb")
                sp.set_linewidth(0.5)
            if ci == 0:
                ax.set_ylabel(l1, fontsize=7.6, fontweight="bold", color=col_hex,
                              rotation=0, ha="right", va="center", labelpad=5)
            if ri == len(L1_ORDER) - 1:
                ax.set_xlabel(gene, fontsize=8.0, rotation=50, ha="right", labelpad=3)
            if ri == 0 and ci == len(vgenes) // 2:
                ax.set_title("B. Canonical & Zc4h2 Marker Stacked Violin Plot (log1p expression)",
                             fontsize=12.0, fontweight="bold", pad=10)

    fig.suptitle("Level-1 Lineage Marker Specificity & Validation", fontsize=15.0, fontweight="bold", y=0.97)
    for ext in ("png", "pdf"):
        out_p = OUT_DIR / f"04_marker_heatmap_and_stacked_violin.{ext}"
        fig.savefig(out_p, dpi=260 if ext == "png" else 300, facecolor="white")
    plt.close(fig)


def plot_fig5_proportions_and_roe(
    adata: sc.AnnData,
    roe_l1: pd.DataFrame,
) -> None:
    print("  [Fig 5] Plotting 04_celltype_proportions_and_roe.png/.pdf...", flush=True)
    obs = adata.obs
    # Sample-level percentages
    ct_samp = pd.crosstab(obs["sample_id"].astype(str), obs["celltype_L1"].astype(str))
    ct_samp = ct_samp.reindex(index=SAMPLE_ORDER, columns=L1_ORDER, fill_value=0)
    pct_samp = ct_samp.div(ct_samp.sum(axis=1), axis=0) * 100.0

    # Group-level percentages
    ct_grp = pd.crosstab(obs["group_clean"].astype(str), obs["celltype_L1"].astype(str))
    ct_grp = ct_grp.reindex(index=GROUP_ORDER, columns=L1_ORDER, fill_value=0)
    pct_grp = ct_grp.div(ct_grp.sum(axis=1), axis=0) * 100.0

    fig = plt.figure(figsize=(21.0, 7.8), facecolor="white")
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.42, 0.72, 1.12], wspace=0.44,
                           left=0.045, right=0.965, top=0.84, bottom=0.17)

    # Panel A: Per-sample stacked bar
    ax_s = fig.add_subplot(gs[0, 0])
    x_s = np.arange(len(SAMPLE_ORDER))
    bottom = np.zeros(len(SAMPLE_ORDER))
    for l1 in L1_ORDER:
        vals = pct_samp[l1].values
        ax_s.bar(x_s, vals, bottom=bottom, width=0.72, color=L1_PALETTE[l1],
                 edgecolor="white", linewidth=0.35, label=l1)
        bottom += vals
    ax_s.axvline(2.5, color="#111111", linestyle="--", lw=1.1, alpha=0.75)
    ax_s.axvline(4.5, color="#111111", linestyle="--", lw=1.1, alpha=0.75)
    ax_s.text(1.0, 102.0, "Control_M (n=3♂)", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax_s.text(3.5, 102.0, "Hemi_M (n=2♂)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#b91c1c")
    ax_s.text(5.5, 102.0, "Hete_F (n=2♀)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#6d28d9")
    ax_s.set_xticks(x_s)
    ax_s.set_xticklabels([SAMPLE_LABELS[s] for s in SAMPLE_ORDER], fontsize=7.6, rotation=0)
    ax_s.set_ylim(0, 109)
    ax_s.set_ylabel("Cell type proportion (%)", fontsize=10.0, fontweight="bold")
    ax_s.set_title("A. Per-Sample Composition\n(wt/y vs fl/y controls explicitly labeled)", fontsize=11.0, fontweight="bold", pad=10)
    ax_s.spines["top"].set_visible(False)
    ax_s.spines["right"].set_visible(False)

    # Panel B: Per-group stacked bar
    ax_g = fig.add_subplot(gs[0, 1])
    x_g = np.arange(len(GROUP_ORDER))
    bottom_g = np.zeros(len(GROUP_ORDER))
    for l1 in L1_ORDER:
        vals = pct_grp[l1].values
        ax_g.bar(x_g, vals, bottom=bottom_g, width=0.66, color=L1_PALETTE[l1],
                 edgecolor="white", linewidth=0.35, label=l1)
        bottom_g += vals
    ax_g.set_xticks(x_g)
    grp_xlbls = [f"{g}\n(n={int(ct_grp.loc[g].sum()):,})" for g in GROUP_ORDER]
    ax_g.set_xticklabels(grp_xlbls, fontsize=8.8, fontweight="bold")
    ax_g.set_ylim(0, 104)
    ax_g.set_title("B. Per-Group Composition", fontsize=11.0, fontweight="bold", pad=10)
    ax_g.spines["top"].set_visible(False)
    ax_g.spines["right"].set_visible(False)
    handles, labels = ax_g.get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower center", bbox_to_anchor=(0.38, 0.01),
               ncol=6, fontsize=8.0, frameon=False, handlelength=1.1, columnspacing=1.1)

    # Panel C: Ro/e preference heatmap
    ax_r = fig.add_subplot(gs[0, 2])
    rmat = roe_l1.loc[L1_ORDER, GROUP_ORDER].values.astype(np.float64)
    im = ax_r.imshow(rmat, aspect="auto", cmap="RdBu_r", vmin=0.55, vmax=1.45, interpolation="nearest")
    ax_r.set_yticks(range(len(L1_ORDER)))
    ax_r.set_yticklabels(L1_ORDER, fontsize=8.6, fontweight="bold")
    for tick_lbl, l1 in zip(ax_r.get_yticklabels(), L1_ORDER):
        tick_lbl.set_color(L1_PALETTE[l1])
    ax_r.set_xticks(range(len(GROUP_ORDER)))
    ax_r.set_xticklabels(GROUP_ORDER, fontsize=9.2, fontweight="bold")
    for r in range(rmat.shape[0]):
        for c in range(rmat.shape[1]):
            v = rmat[r, c]
            sym = roe_symbol(v)
            txt_col = "white" if (v >= 1.32 or v <= 0.68) else "#111111"
            ax_r.text(c, r, f"{v:.2f}\n({sym})", ha="center", va="center",
                      fontsize=7.3, fontweight="bold", color=txt_col)
    cb = plt.colorbar(im, ax=ax_r, fraction=0.046, pad=0.03)
    cb.set_label("Ro/e (Observed / Expected)", fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5)
    gp = roe_l1.attrs.get("global_pval", np.nan)
    ax_r.set_title(f"C. Group Tissue/Cell Preference (Ro/e)\n(+++ ≥1.5, ++ ≥1.2, + ≥1.0, ± ≥0.8, - <0.8; χ² p={gp:.1e})",
                   fontsize=10.3, fontweight="bold", pad=10)

    fig.suptitle("Level-1 Cell-Type Proportions & Group Preference Across 7 E18.5 Brain Samples",
                 fontsize=14.5, fontweight="bold", y=0.955)
    for ext in ("png", "pdf"):
        out_p = OUT_DIR / f"04_celltype_proportions_and_roe.{ext}"
        fig.savefig(out_p, dpi=280 if ext == "png" else 300, facecolor="white")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[1/6] Loading {IN_H5AD}...", flush=True)
    adata = sc.read_h5ad(IN_H5AD)
    print(f"  shape={adata.shape}", flush=True)
    print("  layers:", [(k, type(k).__name__, getattr(adata.layers[k], "shape", None)) for k in adata.layers.keys()], flush=True)

    # Verify exact 49-cluster coverage
    cl_series = adata.obs["leiden_primary"].astype(str)
    obs_clusters = sorted(cl_series.unique().tolist(), key=lambda x: int(x))
    map_clusters = sorted(CLUSTER_MAP.keys(), key=lambda x: int(x))
    assert obs_clusters == map_clusters, (
        f"Cluster mismatch! Only in adata: {set(obs_clusters)-set(map_clusters)}, "
        f"Only in map: {set(map_clusters)-set(obs_clusters)}"
    )
    print(f"  Verified {len(obs_clusters)}/49 leiden_primary clusters mapped cleanly (0 unmapped).", flush=True)

    l2_order = build_l2_order()
    l2_pal = build_l2_palette(l2_order)
    l1_map = {k: v[0] for k, v in CLUSTER_MAP.items()}
    l2_map = {k: v[1] for k, v in CLUSTER_MAP.items()}

    adata.obs["celltype_L1"] = pd.Categorical(cl_series.map(l1_map), categories=L1_ORDER, ordered=True)
    adata.obs["celltype_L2"] = pd.Categorical(cl_series.map(l2_map), categories=l2_order, ordered=True)
    assert adata.obs["celltype_L1"].isna().sum() == 0, "NaN found in celltype_L1!"
    assert adata.obs["celltype_L2"].isna().sum() == 0, "NaN found in celltype_L2!"
    adata.uns["celltype_L1_colors"] = [L1_PALETTE[c] for c in L1_ORDER]
    adata.uns["celltype_L2_colors"] = [l2_pal[c] for c in l2_order]
    print(f"  Annotated {len(L1_ORDER)} L1 lineages & {len(l2_order)} L2 subtypes.", flush=True)

    # Step 2: Level-1 Wilcoxon marker discovery
    print("[2/6] Computing Level-1 Wilcoxon markers (pts=True)...", flush=True)
    sc.tl.rank_genes_groups(
        adata,
        groupby="celltype_L1",
        method="wilcoxon",
        pts=True,
        use_raw=False,
        key_added="rank_genes_L1",
    )
    l1_rows = []
    for l1 in L1_ORDER:
        df_c = sc.get.rank_genes_groups_df(adata, group=l1, key="rank_genes_L1")
        df_c = df_c.rename(columns={
            "names": "gene",
            "scores": "score",
            "logfoldchanges": "avg_log2FC",
            "pvals": "p_val",
            "pvals_adj": "p_val_adj",
            "pct_nz_group": "pct.1",
            "pct_nz_reference": "pct.2",
        })
        df_c["cluster"] = l1
        df_c["pct_diff"] = df_c["pct.1"] - df_c["pct.2"]
        df_pos = df_c[(df_c["p_val_adj"] < 0.05) & (df_c["avg_log2FC"] > 0.25)].copy()
        l1_rows.append(df_pos[["cluster", "gene", "avg_log2FC", "pct.1", "pct.2", "pct_diff", "score", "p_val", "p_val_adj"]])
    l1_markers_df = pd.concat(l1_rows, axis=0, ignore_index=True)
    l1_csv = OUT_DIR / "all_markers_L1.csv"
    l1_markers_df.to_csv(l1_csv, index=False, encoding="utf-8-sig")
    print(f"  Saved {l1_csv} ({len(l1_markers_df):,} positive marker rows)", flush=True)

    # Step 3: Evidence table, counts/proportions, Ro/e matrices, metadata CSV
    print("[3/6] Exporting evidence table, proportions, Ro/e & metadata CSVs...", flush=True)
    sum_df = pd.read_csv(IN_SUMMARY_CSV)
    sum_df["cluster_str"] = sum_df["cluster"].astype(str)
    ev_rows = []
    for _, r in sum_df.sort_values("cluster").iterrows():
        cl = r["cluster_str"]
        l1, l2, canon_ev = CLUSTER_MAP[cl]
        top5_named = ",".join(str(r["top10_named_specific"]).split(",")[:5])
        top5_score = ",".join(str(r["top10_score_markers"]).split(",")[:5])
        ev_rows.append({
            "cluster": int(cl),
            "n_cells": int(r["n_cells"]),
            "pct_total": float(r["pct_total"]),
            "celltype_L1": l1,
            "celltype_L2": l2,
            "top5_markers_specific": top5_named,
            "top5_markers_score": top5_score,
            "canonical_genes_verified": canon_ev,
            "n_Control_M": int(r["n_Control_M"]),
            "n_Hemi_M": int(r["n_Hemi_M"]),
            "n_Hete_F": int(r["n_Hete_F"]),
            "median_umi": int(r["median_umi"]),
            "median_genes": int(r["median_genes"]),
            "median_mt_pct": float(r["median_mt_pct"]),
            "pct_prolif_S_G2M": float(r["pct_prolif_S_G2M"]),
            "Zc4h2_pct": float(r["Zc4h2_pct"]),
        })
    ev_df = pd.DataFrame(ev_rows)
    ev_csv = OUT_DIR / "04_annotation_evidence_table.csv"
    ev_df.to_csv(ev_csv, index=False, encoding="utf-8-sig")

    # Counts & proportions (sample-level tidy long)
    sample_meta = adata.obs[["sample_id", "group_clean", "genotype", "sex", "cre_status"]].drop_duplicates().set_index("sample_id")
    for lvl_name, col, order in [("L1", "celltype_L1", L1_ORDER), ("L2", "celltype_L2", l2_order)]:
        ct_s = pd.crosstab(adata.obs["sample_id"].astype(str), adata.obs[col].astype(str))
        ct_s = ct_s.reindex(index=SAMPLE_ORDER, columns=order, fill_value=0)
        tot_s = ct_s.sum(axis=1)
        rows_p = []
        for s in SAMPLE_ORDER:
            sm = sample_meta.loc[s]
            for c in order:
                n_c = int(ct_s.loc[s, c])
                t_s = int(tot_s.loc[s])
                rows_p.append({
                    "sample_id": s,
                    "group_clean": sm["group_clean"],
                    "genotype": sm["genotype"],
                    "sex": sm["sex"],
                    "cre_status": sm["cre_status"],
                    col: c,
                    "n_cells": n_c,
                    "total_cells": t_s,
                    "pct_cells": round(100.0 * n_c / t_s, 4),
                })
        # Append group summary rows with sample_id prefixed GROUP::
        ct_g = pd.crosstab(adata.obs["group_clean"].astype(str), adata.obs[col].astype(str))
        ct_g = ct_g.reindex(index=GROUP_ORDER, columns=order, fill_value=0)
        tot_g = ct_g.sum(axis=1)
        for g in GROUP_ORDER:
            for c in order:
                n_c = int(ct_g.loc[g, c])
                t_g = int(tot_g.loc[g])
                rows_p.append({
                    "sample_id": f"GROUP::{g}",
                    "group_clean": g,
                    "genotype": "pooled",
                    "sex": "M" if g in ("Control_M", "Hemi_M") else "F",
                    "cre_status": "pooled",
                    col: c,
                    "n_cells": n_c,
                    "total_cells": t_g,
                    "pct_cells": round(100.0 * n_c / t_g, 4),
                })
        out_p_csv = OUT_DIR / f"04_celltype_counts_and_proportions_{lvl_name}.csv"
        pd.DataFrame(rows_p).to_csv(out_p_csv, index=False, encoding="utf-8-sig")

    # Ro/e matrices
    ct_g_l1 = pd.crosstab(adata.obs["celltype_L1"].astype(str), adata.obs["group_clean"].astype(str)).reindex(index=L1_ORDER, columns=GROUP_ORDER, fill_value=0)
    roe_l1, _ = compute_roe(ct_g_l1)
    roe_l1.to_csv(OUT_DIR / "04_roe_matrix_L1.csv", encoding="utf-8-sig")

    ct_g_l2 = pd.crosstab(adata.obs["celltype_L2"].astype(str), adata.obs["group_clean"].astype(str)).reindex(index=l2_order, columns=GROUP_ORDER, fill_value=0)
    roe_l2, _ = compute_roe(ct_g_l2)
    roe_l2.to_csv(OUT_DIR / "04_roe_matrix_L2.csv", encoding="utf-8-sig")

    # Export annotated metadata CSV
    meta = adata.obs.copy()
    meta.insert(0, "cell_id", meta.index.astype(str))
    meta["umap_1"] = adata.obsm["X_umap"][:, 0]
    meta["umap_2"] = adata.obsm["X_umap"][:, 1]
    meta["umap_uncorr_1"] = adata.obsm["X_umap_uncorrected"][:, 0]
    meta["umap_uncorr_2"] = adata.obsm["X_umap_uncorrected"][:, 1]
    meta["umap_harmony_1"] = adata.obsm["X_umap_harmony"][:, 0]
    meta["umap_harmony_2"] = adata.obsm["X_umap_harmony"][:, 1]
    meta["umap_scvi_1"] = adata.obsm["X_umap_scvi"][:, 0]
    meta["umap_scvi_2"] = adata.obsm["X_umap_scvi"][:, 1]
    meta_csv = OUT_DIR / "cell_metadata_annotated.csv"
    meta.to_csv(meta_csv, index=False, encoding="utf-8-sig")
    print(f"  Saved {meta_csv} ({len(meta):,} rows)", flush=True)

    # Step 4: Generate 5 publication-grade figures
    print("[4/6] Generating 5 Stage-4 figures (PNG + PDF)...", flush=True)
    plot_fig1_umap(adata, l2_order, l2_pal)
    plot_fig2_dotplot(adata)
    plot_fig3_featureplots(adata)
    plot_fig4_heatmap_and_violin(adata, l1_markers_df)
    plot_fig5_proportions_and_roe(adata, roe_l1)

    # Step 5: Save annotated h5ad and verify X & required layers intact
    # Note: in AnnData 0.13+, `None in adata.layers` is an alias for `adata.X`; NEVER delete it!
    print(f"[5/6] Saving {OUT_H5AD}...", flush=True)
    required_layers = ["counts", "raw_counts", "spliced", "unspliced", "ambiguous"]
    assert adata.X is not None and adata.X.shape == adata.shape, "adata.X missing before write!"
    for lr in required_layers:
        assert lr in adata.layers, f"Missing required layer: {lr}"
    adata.write_h5ad(OUT_H5AD, compression="gzip")

    # Step 6: Re-open backed to verify written object integrity
    print("[6/6] Verifying written h5ad X, layers & obs...", flush=True)
    chk = sc.read_h5ad(OUT_H5AD, backed="r")
    chk_layers = list(chk.layers.keys())
    print(f"  Verified shape={chk.shape}, X={type(chk.X).__name__}, layers={chk_layers}", flush=True)
    assert chk.X is not None and chk.X.shape == adata.shape, "adata.X lost after write!"
    for lr in required_layers:
        assert lr in chk_layers, f"Layer {lr} lost after write!"
    assert "celltype_L1" in chk.obs.columns and "celltype_L2" in chk.obs.columns
    chk.file.close()

    size_mb = OUT_H5AD.stat().st_size / (1024 * 1024)
    print(f"DONE Stage 4B Python in {(time.time()-t0):.1f}s | {OUT_H5AD.name} = {size_mb:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
