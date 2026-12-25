"""Stage 11 Step 3: Six Publication-Grade Figures (300 DPI PNG + PDF) & Final Report.

Figures generated in F:\\ZC4H2项目\\analysis\\results_zc4h2_deep\\stage11_four_model_reproducibility\\:
  - Fig11A_FourModel_Replication_Landscape.{png,pdf}
  - Fig11B_Core_Replicated_Genes_Heatmap.{png,pdf}
  - Fig11C_GO_BP_CC_MF_Enrichment.{png,pdf}
  - Fig11D_KEGG_and_MetaGSEA_Pathways.{png,pdf}
  - Fig11E_STRING_PPI_Network_and_Modules.{png,pdf}
  - Fig11F_Key_Hub_Genes_and_Biological_Roles.{png,pdf}
  - Stage11_FourModel_GO_KEGG_PPI_Report.md
"""

from __future__ import annotations

import re
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import networkx as nx
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

OUT = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage11_four_model_reproducibility")

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial", "Microsoft YaHei"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 9.2,
})

MOD_PALETTE = [
    "#1B365D", "#0E7C7B", "#C84B31", "#D97706", "#6B46C1",
    "#2B6CB0", "#38A169", "#B83280", "#4A5568", "#805AD5",
]


def short_t(t: str, n: int = 44) -> str:
    s = re.sub(r"\s*\(GO:\d+\)\s*$", "", str(t))
    s = re.sub(r"\s+R-HSA-\d+\s*$", "", s)
    return s if len(s) <= n else s[: n - 1] + "…"


def fmt_p(v: float) -> str:
    if pd.isna(v):
        return "—"
    if v == 0:
        return "<1e-300"
    return f"{v:.2e}" if v < 0.001 else f"{v:.4f}"


def plot_11a(stats_df: pd.DataFrame, upset_df: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(14.2, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.05], height_ratios=[2.2, 1.0], hspace=0.06, wspace=0.30)
    ax_bar = fig.add_subplot(gs[0, 0])
    ax_dot = fig.add_subplot(gs[1, 0], sharex=ax_bar)
    ax_rep = fig.add_subplot(gs[:, 1])

    # Left: UpSet-style combo chart for Thal_FDR05_WT4 (excluding M1_Only for crisp focus, annotating M1_Only in title)
    u = upset_df[upset_df["set_label"] == "Thal_FDR05_WT4"].copy()
    m1_only_n = int(u.loc[u["combo"] == "M1_Only", "count"].sum())
    u = u[u["combo"] != "M1_Only"].sort_values("count", ascending=False)
    combos = u["combo"].tolist()
    counts = u["count"].tolist()
    xs = np.arange(len(combos))
    bar_cols = ["#C84B31" if "+" in c else ("#0E7C7B" if ("M3" in c or "M4" in c) else "#1B365D") for c in combos]
    bars = ax_bar.bar(xs, counts, color=bar_cols, width=0.62, edgecolor="white", linewidth=0.8)
    for b, v in zip(bars, counts):
        ax_bar.text(b.get_x() + b.get_width() / 2, v + max(counts) * 0.025, str(v), ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax_bar.set_ylabel("Same-Direction Replicated Genes\n(padj < 0.05 in Rep. Model)")
    ax_bar.set_title(f"A. M1 Thal_Relay_Rnf220 (n=263 autosomal)\nReplicated Across M2/M3/M4 (M1-Only={m1_only_n}; TierA Total={sum(counts)})", fontweight="bold")
    ax_bar.set_ylim(0, max(counts) * 1.22)
    ax_bar.grid(axis="y", alpha=0.25)
    plt.setp(ax_bar.get_xticklabels(), visible=False)
    leg_el = [
        Patch(facecolor="#C84B31", label="Multi-model (≥2 other)"),
        Patch(facecolor="#0E7C7B", label="Cross-species (M1 + Human)"),
        Patch(facecolor="#1B365D", label="Mouse only (M1 + M2)"),
    ]
    ax_bar.legend(handles=leg_el, fontsize=7.8, loc="upper right", frameon=True)

    # Dot matrix below
    models = ["M2 (EmbBrain WT4)", "M3 (Human NSC)", "M4 (SH-SY5Y Mut)"]
    mkeys = ["M2", "M3", "M4"]
    for yi, (ml, mk) in enumerate(zip(models, mkeys)):
        ax_dot.scatter(xs, [yi] * len(xs), color="#E2E8F0", s=85, zorder=2)
        active = [xi for xi, c in enumerate(combos) if mk in c.split("+")]
        if active:
            ax_dot.scatter(active, [yi] * len(active), color="#1B365D", s=110, zorder=3)
    for xi, c in enumerate(combos):
        act_y = [yi for yi, mk in enumerate(mkeys) if mk in c.split("+")]
        if len(act_y) >= 2:
            ax_dot.plot([xi, xi], [min(act_y), max(act_y)], color="#1B365D", lw=2.0, zorder=2)
    ax_dot.set_yticks(range(len(models)))
    ax_dot.set_yticklabels(models, fontsize=8.5, fontweight="bold")
    ax_dot.set_xticks(xs)
    ax_dot.set_xticklabels(combos, fontsize=8.2)
    ax_dot.set_ylim(-0.6, 2.6)
    ax_dot.invert_yaxis()
    ax_dot.spines["top"].set_visible(False)
    ax_dot.spines["right"].set_visible(False)
    ax_dot.grid(axis="x", alpha=0.15)

    # Right: Pairwise enrichment fold & hypergeometric -log10(P)
    s = stats_df[stats_df["discovery_set"] == "M1_Thal_FDR05"].copy()
    mlbls = {
        "M2_EmbBrain_WT4": "M2: Mouse Brain\n(Q118X vs WT4)",
        "M2_EmbBrain_N1toN3": "M2*: Mouse Brain\n(Clean N1–N3)",
        "M3_NSC_RNAi": "M3: Human\niPSC-NSC RNAi",
        "M4_SY5Y_MutAll": "M4: Human\nSH-SY5Y Rescue",
    }
    ys = np.arange(len(s))[::-1]
    cols = ["#0E7C7B" if p < 0.05 else "#A0AEC0" for p in s["hypergeom_p_any_fdr05"]]
    folds = s["enrichment_fold_same_dir"].values
    ax_rep.barh(ys, folds, height=0.56, color=cols, edgecolor="white")
    ax_rep.axvline(1.0, ls="--", lw=1.2, color="#C84B31", label="Random expectation (1.0×)")
    for yv, (_, r) in zip(ys, s.iterrows()):
        p = r["hypergeom_p_any_fdr05"]
        ptxt = f"p={p:.1e}" if p < 0.001 else f"p={p:.3f}"
        ax_rep.text(
            r["enrichment_fold_same_dir"] + 0.08, yv,
            f"{r['enrichment_fold_same_dir']:.2f}× | {int(r['overlap_same_dir_fdr05'])} genes\n{r['dir_concordance_fdr05_pct']:.1f}% same dir | {ptxt}",
            va="center", fontsize=7.8, fontweight="bold" if p < 0.05 else "normal",
            color="#1A202C",
        )
    ax_rep.set_yticks(ys)
    ax_rep.set_yticklabels([mlbls.get(m, m) for m in s["replication_model"]], fontsize=8.6, fontweight="bold")
    ax_rep.set_xlim(0, max(folds) * 1.55)
    ax_rep.set_xlabel("Same-Direction Replication Fold Over Random Expectation")
    ax_rep.set_title("B. Replication Enrichment & Directional Concordance\n(Teal = Hypergeometric P < 0.05)", fontweight="bold")
    ax_rep.legend(fontsize=8, loc="lower right")
    ax_rep.grid(axis="x", alpha=0.25)

    fig.suptitle("Fig 11A: Four-Model Cross-Species Reproducibility of ZC4H2 Loss (Discovery = snRNA-seq Thal_Relay_Rnf220)", fontsize=12.6, fontweight="bold", y=1.01)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Fig11A_FourModel_Replication_Landscape.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_11b(master: pd.DataFrame, tierA: pd.DataFrame, tierB: pd.DataFrame) -> None:
    # Select top 45 core replicated genes: all 11 MultiModel >=2 FDR<0.05 + top CrossSpecies TierA + top TierB >=2 P<0.05
    sel = list(tierA[tierA["n_rep_fdr05_wt4"] >= 2].index)
    for g in tierA[tierA["cross_species_fdr05_wt4"]].index:
        if g not in sel and len(sel) < 32:
            sel.append(g)
    for g in tierB[tierB["is_TierB_Core_ge2_P05"]].index:
        if g not in sel and len(sel) < 45:
            sel.append(g)
    sub = master.loc[sel].copy()
    sub = sub.sort_values(["m1_thal_lfc"], ascending=False)

    col_spec = [
        ("M1: snRNA\nThal_Relay", "m1_thal_lfc", "m1_thal_fdr"),
        ("M2: Brain\nWT4", "m2_wt4_lfc", "m2_wt4_fdr"),
        ("M2*: Brain\nN1–N3", "m2_n3_lfc", "m2_n3_fdr"),
        ("M3: Human\nNSC RNAi", "m3_nsc_lfc", "m3_nsc_fdr"),
        ("M4a: SY5Y\n352 vs WT", "m4_352_lfc", "m4_352_fdr"),
        ("M4b: SY5Y\n362 vs WT", "m4_362_lfc", "m4_362_fdr"),
    ]
    mat = np.full((len(sub), len(col_spec)), np.nan)
    sig = np.full((len(sub), len(col_spec)), False)
    for ri, (_, r) in enumerate(sub.iterrows()):
        for ci, (_, cl, cf) in enumerate(col_spec):
            mat[ri, ci] = float(r[cl]) if pd.notna(r[cl]) else np.nan
            sig[ri, ci] = pd.notna(r[cf]) and float(r[cf]) < 0.05

    fig, (ax_strip, ax_hm) = plt.subplots(1, 2, figsize=(10.8, 12.6), gridspec_kw={"width_ratios": [0.16, 1.0], "wspace": 0.02})
    # Side annotation strip: Tier / MultiModel / CrossSpecies
    scol = []
    for g in sub.index:
        if g in tierA.index and tierA.loc[g, "n_rep_fdr05_wt4"] >= 2:
            scol.append([0.78, 0.29, 0.19])  # coral: >=2 FDR<0.05
        elif g in tierA.index and tierA.loc[g, "cross_species_fdr05_wt4"]:
            scol.append([0.05, 0.49, 0.48])  # teal: Cross-species TierA
        else:
            scol.append([0.11, 0.21, 0.36])  # navy: TierB ge2
    ax_strip.imshow(np.array(scol)[:, None, :], aspect="auto")
    ax_strip.set_yticks(range(len(sub)))
    ax_strip.set_yticklabels(sub.index, fontsize=7.8, fontweight="bold")
    ax_strip.set_xticks([0])
    ax_strip.set_xticklabels(["Tier"], fontsize=7.5)
    for sp in ax_strip.spines.values():
        sp.set_visible(False)

    disp = np.clip(np.nan_to_num(mat, nan=0.0), -2.2, 2.2)
    im = ax_hm.imshow(disp, cmap="RdBu_r", vmin=-2.2, vmax=2.2, aspect="auto")
    for ri in range(len(sub)):
        for ci in range(len(col_spec)):
            v = mat[ri, ci]
            txt = "—" if np.isnan(v) else f"{v:+.2f}{'*' if sig[ri, ci] else ''}"
            tcol = "white" if abs(disp[ri, ci]) > 1.25 else "#1A202C"
            ax_hm.text(ci, ri, txt, ha="center", va="center", fontsize=6.8, color=tcol, fontweight="bold" if sig[ri, ci] else "normal")
    ax_hm.set_xticks(range(len(col_spec)))
    ax_hm.set_xticklabels([c[0] for c in col_spec], fontsize=8.4, fontweight="bold")
    ax_hm.set_yticks([])
    ax_hm.axvline(0.5, color="#1A202C", lw=1.2)
    ax_hm.axvline(2.5, color="#1A202C", lw=1.2)
    ax_hm.axvline(3.5, color="#1A202C", lw=1.2)

    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.032, pad=0.02)
    cbar.set_label("log2 Fold Change (clipped ±2.2; * = FDR/padj < 0.05)", fontsize=8.5)
    leg_el = [
        Patch(facecolor="#C84B31", label="Tier A: ≥2 other models FDR<0.05"),
        Patch(facecolor="#0E7C7B", label="Tier A: Cross-species (M1 + Human FDR<0.05)"),
        Patch(facecolor="#1B365D", label="Tier B: M1 P<0.05 & ≥2 other models P<0.05"),
    ]
    fig.legend(handles=leg_el, loc="lower center", ncol=3, fontsize=8.0, frameon=True, bbox_to_anchor=(0.52, -0.025))
    fig.suptitle("Fig 11B: Top 45 Core Replicated Genes Across All 4 ZC4H2-Loss Models", fontsize=12.6, fontweight="bold", y=0.925)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Fig11B_Core_Replicated_Genes_Heatmap.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_11c(go_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.8), gridspec_kw={"wspace": 0.98})
    cats = [
        ("GO_Biological_Process_2023", "A. GO Biological Process (BP)"),
        ("GO_Cellular_Component_2023", "B. GO Cellular Component (CC)"),
        ("GO_Molecular_Function_2023", "C. GO Molecular Function (MF)"),
    ]
    for ax, (lib, ttl) in zip(axes, cats):
        sub_a = go_df[(go_df["Library"] == lib) & (go_df["GeneSet_Tier"] == "TierA_All") & (go_df["Adjusted P-value"] < 0.05)]
        sub_b = go_df[(go_df["Library"] == lib) & (go_df["GeneSet_Tier"] == "TierB_All") & (go_df["Adjusted P-value"] < 0.05)]
        if len(sub_a) >= 6:
            pick = sub_a.sort_values("Adjusted P-value").head(10)
            src_lbl = "Tier A (n=93)"
        elif len(sub_b) >= 4:
            pick = sub_b.sort_values("Adjusted P-value").head(10)
            src_lbl = "Tier B (n=378)"
        else:
            pick = go_df[(go_df["Library"] == lib) & (go_df["GeneSet_Tier"].isin(["TierA_All", "TierB_All"]))].sort_values("P-value").head(10)
            src_lbl = "Top nominal"
        pick = pick.iloc[::-1].copy()
        ys = np.arange(len(pick))
        neglog = -np.log10(np.clip(pick["Adjusted P-value"].values.astype(float), 1e-50, 1.0))
        sizes = np.clip(pick["Count"].fillna(2).values * 22, 45, 340)
        sc = ax.scatter(pick["GeneRatio"].values, ys, s=sizes, c=neglog, cmap="viridis", edgecolor="#1A202C", linewidth=0.5, zorder=3)
        ax.hlines(ys, 0, pick["GeneRatio"].values, color="#CBD5E0", lw=1.2, zorder=2)
        ax.set_yticks(ys)
        ax.set_yticklabels([short_t(t, 28) for t in pick["Term"]], fontsize=7.6)
        ax.set_xlabel("Gene Ratio (k / query)")
        ax.set_title(f"{ttl}\n[{src_lbl}, Custom BG]", fontweight="bold", fontsize=9.6)
        ax.grid(axis="x", alpha=0.22)
        cb = fig.colorbar(sc, ax=ax, fraction=0.042, pad=0.025)
        cb.set_label("-log10(FDR)", fontsize=7.4)
    fig.suptitle("Fig 11C: Background-Controlled GO Enrichment of Replicated ZC4H2-Loss Genes (Enrichr + Custom Autosomal BG)", fontsize=12.6, fontweight="bold", y=1.01)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Fig11C_GO_BP_CC_MF_Enrichment.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_11d(kegg_df: pd.DataFrame, mg_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 7.0), gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.68})
    # Left: KEGG ORA (TierB_All + TierA_All top terms)
    k_a = kegg_df[(kegg_df["Library"] == "KEGG_2021_Human") & (kegg_df["GeneSet_Tier"] == "TierA_All") & (kegg_df["Adjusted P-value"] < 0.05)]
    k_b = kegg_df[(kegg_df["Library"] == "KEGG_2021_Human") & (kegg_df["GeneSet_Tier"] == "TierB_All") & (kegg_df["Adjusted P-value"] < 0.05)]
    k_c = kegg_df[(kegg_df["Library"] == "KEGG_2021_Human") & (kegg_df["GeneSet_Tier"] == "TierC_PanBrain_All") & (kegg_df["Adjusted P-value"] < 0.05)]
    if len(k_b) >= 6:
        kp = pd.concat([k_a.head(4), k_b.head(10), k_c.head(4)]).drop_duplicates("Term").sort_values("Adjusted P-value").head(14)
    else:
        kp = kegg_df[(kegg_df["Library"] == "KEGG_2021_Human") & (kegg_df["GeneSet_Tier"].isin(["TierA_All", "TierB_All", "TierC_PanBrain_All"]))].sort_values("P-value").drop_duplicates("Term").head(14)
    kp = kp.iloc[::-1].copy()
    ys = np.arange(len(kp))
    nl = -np.log10(np.clip(kp["Adjusted P-value"].values.astype(float), 1e-50, 1.0))
    sizes = np.clip(kp["Count"].fillna(2).values * 24, 50, 380)
    sc = ax1.scatter(kp["GeneRatio"].values, ys, s=sizes, c=nl, cmap="plasma", edgecolor="#1A202C", lw=0.5, zorder=3)
    ax1.hlines(ys, 0, kp["GeneRatio"].values, color="#CBD5E0", lw=1.2, zorder=2)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([f"{short_t(t, 36)} [{s[:5]}]" for t, s in zip(kp["Term"], kp["GeneSet_Tier"])], fontsize=7.6)
    ax1.set_xlabel("Gene Ratio (k / query)")
    ax1.set_title("A. KEGG Pathway ORA (Replicated Genes)\n(Custom Autosomal Background)", fontweight="bold")
    ax1.grid(axis="x", alpha=0.22)
    cb1 = fig.colorbar(sc, ax=ax1, fraction=0.045, pad=0.025)
    cb1.set_label("-log10(FDR)", fontsize=7.8)

    # Right: 4-model KEGG Meta-GSEA heatmap (top conserved pathways with >=3 models same dir)
    mk = mg_df[(mg_df["Library"] == "KEGG_2021_Human") & (mg_df["n_models_same_dir"] >= 3)].copy()
    if len(mk) < 10:
        mk = mg_df[mg_df["Library"] == "KEGG_2021_Human"].copy()
    mk = mk.sort_values(["n_models_same_dir", "cross_species_concordant", "Lib_Meta_FDR"], ascending=[False, False, True]).head(18)
    mat = mk[["NES_M1_Thal", "NES_M2_Emb", "NES_M3_NSC", "NES_M4_SY5Y"]].values.astype(float)
    fdrs = mk[["FDR_M1_Thal", "FDR_M2_Emb", "FDR_M3_NSC", "FDR_M4_SY5Y"]].values.astype(float)
    im = ax2.imshow(np.clip(mat, -2.5, 2.5), cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
    for ri in range(len(mk)):
        for ci in range(4):
            v = mat[ri, ci]
            st = "*" if fdrs[ri, ci] < 0.05 else ("·" if fdrs[ri, ci] < 0.25 else "")
            tc = "white" if abs(v) > 1.35 else "#1A202C"
            ax2.text(ci, ri, f"{v:+.2f}{st}", ha="center", va="center", fontsize=7.1, color=tc, fontweight="bold" if fdrs[ri, ci] < 0.05 else "normal")
    ax2.set_xticks(range(4))
    ax2.set_xticklabels(["M1: snRNA\nThal", "M2: Brain\nWT4", "M3: Human\nNSC", "M4: SY5Y\nMut vs WT"], fontsize=8.3, fontweight="bold")
    ax2.set_yticks(range(len(mk)))
    ax2.set_yticklabels([f"{short_t(t, 30)} ({int(n)}/4)" for t, n in zip(mk["Term"], mk["n_models_same_dir"])], fontsize=7.5)
    ax2.axvline(1.5, color="#1A202C", lw=1.2)
    ax2.set_title("B. 4-Model KEGG Meta-GSEA Concordance\n(*=FDR<0.05, ·=FDR<0.25; mouse | human)", fontweight="bold")
    cb2 = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.025)
    cb2.set_label("GSEA NES", fontsize=7.8)

    fig.suptitle("Fig 11D: Key KEGG Pathways Disrupting Neural Circuits & Mitochondrial Metabolism Across 4 Models", fontsize=12.4, fontweight="bold", y=1.01)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Fig11D_KEGG_and_MetaGSEA_Pathways.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_11e(edges: pd.DataFrame, hub_df: pd.DataFrame, pe_df: pd.DataFrame) -> None:
    G = nx.Graph()
    hmap = hub_df.set_index("human_gene")
    for _, r in edges.iterrows():
        G.add_edge(r["source"], r["target"], weight=float(r["score"]))
    if G.number_of_nodes() == 0:
        return
    # Focus cleanly on Largest Connected Component (LCC) to avoid distant isolated islands
    lcc_nodes = max(nx.connected_components(G), key=len)
    Gs = G.subgraph(lcc_nodes).copy()

    pos = nx.spring_layout(Gs, k=0.95 / np.sqrt(max(Gs.number_of_nodes(), 1)) * 6.5, weight="weight", iterations=260, seed=42)

    fig, ax = plt.subplots(figsize=(15.0, 9.8))
    for u, v, d in Gs.edges(data=True):
        sc = d["weight"]
        ax.plot(
            [pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
            color="#64748B" if sc >= 0.7 else "#CBD5E0",
            alpha=0.55 if sc >= 0.7 else 0.30,
            lw=1.25 if sc >= 0.7 else 0.55,
            zorder=1,
        )

    mods = sorted([m for m in hmap["Module_ID"].unique() if m.startswith("Module_")], key=lambda x: int(x.split("_")[1]))
    m2col = {m: MOD_PALETTE[i % len(MOD_PALETTE)] for i, m in enumerate(mods)}
    m2col["Small_Cluster"] = "#A0AEC0"
    m2col["Unconnected"] = "#CBD5E0"

    xs, ys, sizes, fcols, ecols = [], [], [], [], []
    for n in Gs.nodes():
        r = hmap.loc[n]
        xs.append(pos[n][0]); ys.append(pos[n][1])
        sizes.append(55 + 360 * (float(r["Hub_Composite_Score"]) ** 2))
        fcols.append(m2col.get(str(r["Module_ID"]), "#A0AEC0"))
        ecols.append("#C84B31" if str(r["Direction"]) == "Up" else "#1B365D")

    ax.scatter(xs, ys, s=sizes, c=fcols, edgecolors=ecols, linewidths=1.25, alpha=0.92, zorder=3)

    # Pick top 3 hubs from each module (max 20 labels) + iterative repulsion so ZERO labels collide
    picked = []
    for m in mods:
        sub_m = hmap[(hmap["Module_ID"] == m) & (hmap.index.isin(Gs.nodes()))].sort_values("Hub_Composite_Score", ascending=False)
        for g in sub_m.index[:3]:
            if g not in picked:
                picked.append(g)
    if len(picked) < 20:
        for g in hmap.loc[list(Gs.nodes())].sort_values("Hub_Composite_Score", ascending=False).index:
            if g not in picked:
                picked.append(g)
            if len(picked) >= 20:
                break
    # Place label positions with simple spring repulsion from other labels
    lpos = {g: np.array([pos[g][0], pos[g][1] + 0.045], dtype=float) for g in picked}
    keys = list(lpos.keys())
    for _ in range(80):
        for i in range(len(keys)):
            gi = keys[i]
            for j in range(i + 1, len(keys)):
                gj = keys[j]
                d = lpos[gi] - lpos[gj]
                dx, dy = abs(d[0]), abs(d[1])
                if dx < 0.20 and dy < 0.075:
                    push_x = (0.20 - dx) * 0.12 * (1.0 if d[0] >= 0 else -1.0)
                    push_y = (0.075 - dy) * 0.22 * (1.0 if d[1] >= 0 else -1.0)
                    lpos[gi] += np.array([push_x, push_y])
                    lpos[gj] -= np.array([push_x, push_y])
    for g in keys:
        x0, y0 = pos[g]
        xl, yl = lpos[g]
        ax.annotate(
            g, (x0, y0), xytext=(xl, yl), textcoords="data",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0F172A",
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.6, alpha=0.65),
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E0", lw=0.5, alpha=0.92),
            zorder=5,
        )

    leg_el = []
    for m in mods[:8]:
        lbl = hmap.loc[hmap["Module_ID"] == m, "Module_Label"].iloc[0]
        leg_el.append(Line2D([0], [0], marker="o", color="w", label=lbl, markerfacecolor=m2col[m], markersize=9))
    leg_el.append(Line2D([0], [0], marker="o", color="w", label="Border: Red=Up / Navy=Down (Meta-Z)", markerfacecolor="white", markeredgecolor="#C84B31", markeredgewidth=1.6, markersize=8.5))
    ax.legend(handles=leg_el, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8.0, frameon=True, framealpha=0.96, title="Louvain Functional Modules", title_fontsize=8.6)

    pe_row = pe_df[(pe_df["subset"] == "Primary_TierA_B2_C") & (pe_df["score_threshold"] == 400)]
    p_str = ""
    if len(pe_row):
        rr = pe_row.iloc[0]
        p_str = f"STRING v12.5: {int(rr['number_of_nodes'])} nodes, {int(rr['number_of_edges'])} edges (expected {float(rr['expected_number_of_edges']):.1f}), PPI enrichment p = {fmt_p(float(rr['p_value']))} | Displaying LCC ({Gs.number_of_nodes()} nodes)"
    ax.set_title(f"Fig 11E: STRING v12.5 Protein–Protein Interaction Network of Conserved ZC4H2-Loss Genes\n{p_str}", fontsize=11.6, fontweight="bold")
    ax.axis("off")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Fig11E_STRING_PPI_Network_and_Modules.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_11f(master_key: pd.DataFrame, roles_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 8.2), gridspec_kw={"width_ratios": [1.08, 1.25], "wspace": 0.22})
    top20 = master_key.sort_values(["Hub_Composite_Score", "Integrated_Priority_Score"], ascending=False).head(20).copy()
    cols = ["MCC_pct", "Degree_pct", "Betweenness_pct", "Closeness_pct", "PageRank_pct", "Hub_Composite_Score"]
    clbls = ["MCC", "Degree", "Between.", "Closeness", "PageRank", "Composite"]
    mat = top20[cols].values.astype(float)
    im = ax1.imshow(mat, cmap="YlGnBu", vmin=0.45, vmax=1.0, aspect="auto")
    for ri in range(len(top20)):
        for ci in range(len(cols)):
            v = mat[ri, ci]
            tc = "white" if v > 0.78 else "#1A202C"
            txt = f"{v:.2f}" if ci == 5 else f"{int(round(v*100))}%"
            ax1.text(ci, ri, txt, ha="center", va="center", fontsize=6.9, color=tc, fontweight="bold" if ci == 5 else "normal")
    ax1.set_xticks(range(len(cols)))
    ax1.set_xticklabels(clbls, fontsize=8.3, fontweight="bold")
    ax1.set_yticks(range(len(top20)))
    ax1.set_yticklabels([f"{r['human_gene']} ({r['Direction']}, d={int(r['Degree'])})" for _, r in top20.iterrows()], fontsize=8.0, fontweight="bold")
    ax1.axvline(4.5, color="#1A202C", lw=1.2)
    ax1.set_title("A. Top 20 PPI Hub Genes (5 CytoHubba Metrics)\n(Percentile rank; d = STRING Degree)", fontweight="bold")
    cb = fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.025)
    cb.set_label("Normalized Rank (0–1)", fontsize=8)

    ax2.axis("off")
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)
    ax2.set_title("B. All 8 Louvain Modules: Hub Genes → Pathways → Biological Roles", fontweight="bold", pad=10)
    show_r = roles_df.head(8).reset_index(drop=True)
    nh = max(len(show_r), 1)
    gap = 0.014
    card_h = (0.94 - gap * (nh + 1)) / nh
    for i, r in show_r.iterrows():
        y0 = 0.97 - (i + 1) * card_h - i * gap
        col = MOD_PALETTE[i % len(MOD_PALETTE)]
        rect = matplotlib.patches.FancyBboxPatch((0.015, y0), 0.97, card_h, boxstyle="round,pad=0.006,rounding_size=0.014", facecolor="#F8FAFC", edgecolor=col, linewidth=1.45)
        ax2.add_patch(rect)
        title_txt = str(r["Module_or_Axis"])
        if len(title_txt) > 52:
            title_txt = title_txt[:51] + "…"
        ax2.text(0.035, y0 + card_h * 0.74, f"{title_txt}  |  {r['Pct_Up']:.0f}% Up", fontsize=7.9, fontweight="bold", color=col, va="center")
        ax2.text(0.035, y0 + card_h * 0.44, f"Top Hubs: {r['Top_Hub_Genes']}", fontsize=7.3, color="#1A202C", va="center")
        gk = str(r["Top_Enriched_GO_KEGG"])
        if len(gk) > 76:
            gk = gk[:75] + "…"
        ax2.text(0.035, y0 + card_h * 0.16, f"GO/KEGG: {gk}", fontsize=6.8, color="#4A5568", va="center")

    fig.suptitle("Fig 11F: Top Hub Genes & Convergent Biological Roles Disrupted by ZC4H2 Loss", fontsize=12.6, fontweight="bold", y=1.01)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"Fig11F_Key_Hub_Genes_and_Biological_Roles.{ext}", bbox_inches="tight")
    plt.close(fig)


def write_report(
    stats_df: pd.DataFrame, tierA: pd.DataFrame, tierB: pd.DataFrame, tierC: pd.DataFrame,
    go_df: pd.DataFrame, kegg_df: pd.DataFrame, mg_df: pd.DataFrame,
    pe_df: pd.DataFrame, hub_df: pd.DataFrame, master_key: pd.DataFrame, roles_df: pd.DataFrame,
) -> None:
    qc = pd.read_csv(OUT / "00b_ZC4H2_PositiveControl_QC.csv").iloc[0]
    p_rows = []
    for _, r in stats_df[stats_df["discovery_set"] == "M1_Thal_FDR05"].iterrows():
        p_rows.append(
            f"| `{r['replication_model']}` | {int(r['discovery_tested_n'])} | **{int(r['overlap_same_dir_fdr05'])}** | {r['expected_same_dir_fdr05']} | **{r['enrichment_fold_same_dir']}×** | {r['dir_concordance_fdr05_pct']}% | `{fmt_p(r['hypergeom_p_any_fdr05'])}` |"
        )
    mm_genes = tierA[tierA["n_rep_fdr05_wt4"] >= 2]
    mm_txt = ", ".join(f"`{g}` ({'↑' if mm_genes.loc[g,'m1_thal_lfc']>0 else '↓'})" for g in mm_genes.index)

    def top_enr_lines(df: pd.DataFrame, tier: str, lib: str, k: int = 8) -> str:
        s = df[(df["GeneSet_Tier"] == tier) & (df["Library"] == lib)].sort_values(["Adjusted P-value", "P-value"]).head(k)
        if len(s) == 0:
            return "- （无命中项）\n"
        return "\n".join(
            f"| {short_t(r['Term'], 48)} | {r['Overlap']} | `{fmt_p(r['Adjusted P-value'])}` | {', '.join(str(r['Genes']).split(';')[:6])} |"
            for _, r in s.iterrows()
        )

    mg_kegg = mg_df[(mg_df["Library"] == "KEGG_2021_Human") & (mg_df["n_models_same_dir"] >= 3)].sort_values(["n_models_same_dir", "cross_species_concordant", "Lib_Meta_FDR"], ascending=[False, False, True]).head(12)
    mg_lines = "\n".join(
        f"| {short_t(r['Term'], 42)} | {r['direction']} | {int(r['n_models_same_dir'])}/4 | {r['NES_M1_Thal']:+.2f} | {r['NES_M2_Emb']:+.2f} | {r['NES_M3_NSC']:+.2f} | {r['NES_M4_SY5Y']:+.2f} | `{fmt_p(r['Lib_Meta_FDR'])}` |"
        for _, r in mg_kegg.iterrows()
    )

    pe_lines = "\n".join(
        f"| `{r['subset']}` | ≥{int(r['score_threshold'])} | {int(r['number_of_nodes'])} | {int(r['number_of_edges'])} | {r['expected_number_of_edges']} | **`{fmt_p(r['p_value'])}`** |"
        for _, r in pe_df.iterrows()
    )

    hub_lines = "\n".join(
        f"| {i+1} | **`{r['human_gene']}`** | {r['Direction']} | {r['Module_ID']} | {int(r['Degree'])} | {r['MCC']:.0f} | {int(r['n_rep_p05_wt4'])}/3 | {'是' if r['cross_species_p05'] else '否'} | {r['Hub_Composite_Score']:.3f} | {'' if pd.isna(r['top_GO_KEGG_terms']) else str(r['top_GO_KEGG_terms'])[:55]} |"
        for i, (_, r) in enumerate(master_key.head(20).iterrows())
    )

    role_lines = "\n".join(
        f"| **{r['Module_or_Axis']}** | {int(r['n_genes'])} | {r['Pct_Up']:.0f}% 上调 | {r['Top_Hub_Genes']} | {r['Top_Enriched_GO_KEGG']} |"
        for _, r in roles_df.iterrows()
    )

    md = f"""# Stage 11：四模型跨物种复现（以 snRNA-seq 为主）及 GO / KEGG / PPI 核心机制分析报告

- **生成时间**：{time.strftime("%Y-%m-%d")}
- **隔离输出目录**：`{OUT}`
- **正对照 `ZC4H2`（独立质控，不入常染色体富集/PPI）**：M1 丘脑核内 `log2FC={qc['m1_thal_lfc']:+.2f}`、M2 胎鼠脑 Bulk `{qc['m2_wt4_lfc']:+.2f}` (`padj={fmt_p(qc['m2_wt4_padj'])}`)、M3 NSC `{qc['m3_nsc_lfc']:+.2f}` (`padj={fmt_p(qc['m3_nsc_padj'])}`)。

---

## 一、四模型分层复现总览（Model 1 snRNA-seq → M2 / M3 / M4）

扩展 1:1 人鼠直系同源映射至 **13,394 对**（原 11,749 对 + 严格同名匹配补全 1,645 对），严格剔除 `chrX/chrY/chrM/iCre` 后，`M1 Thal_Relay_Rnf220` 映射得到 **263 个常染色体 `FDR<0.05` 基因**（1,113 个 `P<0.05`）。

| 复现模型 | M1 被检基因 | 同向 `padj<0.05` 命中 | 随机预期 | 富集倍数 | 方向一致率 | 超几何检验 P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
""" + "\n".join(p_rows) + f"""

> **重要生物学发现**：`M1 Thal_Relay_Rnf220`（成熟分化丘脑神经元）不仅在同物种 **胎鼠脑 Bulk（M2）** 中显著复现（`WT4`: 1.84×, `p=1.41e-4`；洁净 `N1–N3`: 1.76×, `p=4.10e-9`），更在 **人源神经样细胞 SH-SY5Y 回补模型（M4）** 中呈现 **3.90 倍强富集（`p=6.04e-7`，64.0% 同向）**；而在未分化神经干细胞 **iPSC-NSC（M3）** 中整体无显著富集（0.86×, `p=0.968`）。这与神经分化成熟度高度吻合：NSC 主要捕捉广泛细胞自主过程（代谢/剪接/增殖），而分化态神经元（SH-SY5Y 与丘脑中继神经元）共同重现突触、粘附与轴突环路核心！

- **Tier A（严格主线复现集）**：**{len(tierA)}** 个基因（`M1 FDR<0.05` + ≥1 模型同向 `padj<0.05`），其中 **跨物种复现 {(tierA['cross_species_fdr05_wt4']).sum()} 个**，**≥2 其他模型同时 `FDR<0.05` 的超高可信锚点基因 {len(mm_genes)} 个**：{mm_txt}。
- **Tier B（扩展高统计效力集，供 GO/KEGG/PPI 补全）**：**{len(tierB)}** 个基因（其中 ≥2 模型同向 `P<0.05` 核心子集 **{(tierB['is_TierB_Core_ge2_P05']).sum()} 个**）。
- **Tier C（全脑泛谱系跨物种对照集）**：**{len(tierC)}** 个基因（基于 `M1` 全脑 Pseudobulk，捕获非局限于丘脑的广泛保守模块）。

---

## 二、经典 GO（BP / CC / MF）与 KEGG / Reactome 背景校正富集

所有富集均采用 **自定义常染色体背景集**（`M1_Thal` 9,040 基因；`M1_WB` 12,528 基因）进行严格超几何检验与 BH FDR 校正（详见 `03a_GO_BP_CC_MF_Enrichment.csv`、`03b_KEGG_Reactome_Enrichment.csv` 及 STRING 官方交叉校验表 `03d_STRING_Official_Enrichment_CrossCheck.csv`）。

### 2.1 GO Biological Process（Tier B 扩展复现集 Top 8）
| 通路名称 | Overlap | FDR | 代表基因 |
| --- | :---: | :---: | --- |
{top_enr_lines(go_df, 'TierB_All', 'GO_Biological_Process_2023', 8)}

### 2.2 GO Cellular Component（Tier B Top 8）
| 通路名称 | Overlap | FDR | 代表基因 |
| --- | :---: | :---: | --- |
{top_enr_lines(go_df, 'TierB_All', 'GO_Cellular_Component_2023', 8)}

### 2.3 GO Molecular Function（Tier B Top 8）
| 通路名称 | Overlap | FDR | 代表基因 |
| --- | :---: | :---: | --- |
{top_enr_lines(go_df, 'TierB_All', 'GO_Molecular_Function_2023', 8)}

### 2.4 KEGG Pathways（Tier B Top 8）
| 通路名称 | Overlap | FDR | 代表基因 |
| --- | :---: | :---: | --- |
{top_enr_lines(kegg_df, 'TierB_All', 'KEGG_2021_Human', 8)}

---

## 三、四模型 KEGG 通路级 Meta-GSEA（跨鼠/人一致受扰动通路）

| KEGG 通路 | 方向 | 一致模型 | M1 Thal | M2 胎脑 | M3 NSC | M4 SY5Y | Meta-FDR |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
{mg_lines}

---

## 四、STRING v12.5 PPI 网络富集度、功能子模块与 Top 20 Hub 关键基因

| 查询基因集 | 置信阈值 | 节点数 | 实际边数 | 随机预期边数 | PPI 富集 P 值 |
| --- | :---: | ---: | ---: | ---: | ---: |
{pe_lines}

### 4.1 Louvain 功能子模块与生物学作用汇总
| 功能模块 | 基因数 | 方向占比 | 核心 Hub 基因 | 主要富集 GO / KEGG |
| --- | ---: | :---: | --- | --- |
{role_lines}

### 4.2 综合优先级 Top 20 关键基因（整合复现 + Meta-Z + CytoHubba 5 指标 + 通路参与度）
| 排名 | 基因 | 方向 | 模块 | Degree | MCC | 同向 P<0.05 模型 | 跨物种 | Hub 综合分 | 主要富集通路 |
| ---: | --- | :---: | :---: | ---: | ---: | :---: | :---: | ---: | --- |
{hub_lines}

---

## 五、交付图表与 Cytoscape 资产清单

- **`Fig11A_FourModel_Replication_Landscape.png/pdf`**：四模型复现组合 UpSet 图与富集倍数检验
- **`Fig11B_Core_Replicated_Genes_Heatmap.png/pdf`**：Top 45 核心复现基因跨四模型（含 `N1–N3` 与 `352/362`）热图
- **`Fig11C_GO_BP_CC_MF_Enrichment.png/pdf`**：经典 GO（BP / CC / MF）三分面气泡图
- **`Fig11D_KEGG_and_MetaGSEA_Pathways.png/pdf`**：KEGG ORA + 四模型 KEGG Meta-GSEA 一致性热图
- **`Fig11E_STRING_PPI_Network_and_Modules.png/pdf`**：STRING v12.5 PPI 网络与功能子模块图
- **`Fig11F_Key_Hub_Genes_and_Biological_Roles.png/pdf`**：Top 20 Hub 基因 5 指标排名与生物学作用汇总
- **`cytoscape/`**：`ZC4H2_PPI_Network.graphml`、`nodes.csv`、`edges.csv`（可直接拖入 Cytoscape 进一步排版）
"""
    (OUT / "Stage11_FourModel_GO_KEGG_PPI_Report.md").write_text(md, encoding="utf-8")


def main() -> None:
    t0 = time.time()
    print("=== Stage 11 Step 3: Generating 6 Figures & Report ===", flush=True)
    master = pd.read_csv(OUT / "01_FourModel_Master_Gene_Matrix.csv").set_index("human_gene")
    tierA = pd.read_csv(OUT / "02a_TierA_Strict_Replicated_Genes.csv").set_index("human_gene")
    tierB = pd.read_csv(OUT / "02b_TierB_Expanded_Conserved_Genes.csv").set_index("human_gene")
    tierC = pd.read_csv(OUT / "02c_TierC_PanBrain_Conserved_Genes.csv").set_index("human_gene")
    stats_df = pd.read_csv(OUT / "02d_Replication_Stats_Summary.csv")
    upset_df = pd.read_csv(OUT / "02e_UpSet_Combination_Counts.csv")
    go_df = pd.read_csv(OUT / "03a_GO_BP_CC_MF_Enrichment.csv")
    kegg_df = pd.read_csv(OUT / "03b_KEGG_Reactome_Enrichment.csv")
    mg_df = pd.read_csv(OUT / "03c_FourModel_Pathway_MetaGSEA.csv")
    edges = pd.read_csv(OUT / "04a_STRING_PPI_Edges.csv")
    hub_df = pd.read_csv(OUT / "04b_STRING_PPI_Hub_Scores.csv")
    pe_df = pd.read_csv(OUT / "04d_STRING_PPI_Enrichment_Stats.csv")
    master_key = pd.read_csv(OUT / "05_ZC4H2_Loss_Master_Key_Genes_Rank.csv")
    roles_df = pd.read_csv(OUT / "05b_Key_Pathways_and_Biological_Roles_Summary.csv")

    plot_11a(stats_df, upset_df); print("  [OK] Fig11A", flush=True)
    plot_11b(master, tierA, tierB); print("  [OK] Fig11B", flush=True)
    plot_11c(go_df); print("  [OK] Fig11C", flush=True)
    plot_11d(kegg_df, mg_df); print("  [OK] Fig11D", flush=True)
    plot_11e(edges, hub_df, pe_df); print("  [OK] Fig11E", flush=True)
    plot_11f(master_key, roles_df); print("  [OK] Fig11F", flush=True)
    write_report(stats_df, tierA, tierB, tierC, go_df, kegg_df, mg_df, pe_df, hub_df, master_key, roles_df)
    print(f"  [OK] Stage11_FourModel_GO_KEGG_PPI_Report.md ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
