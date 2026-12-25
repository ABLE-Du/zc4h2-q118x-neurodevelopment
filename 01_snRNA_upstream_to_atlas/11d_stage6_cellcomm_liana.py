"""Stage 6D: Cell-Cell Communication (LIANA 2.1.2 mouseconsensus rank_aggregate)
on Whole-Brain L1 (12 lineages) & Targeted Thalamocortical + NVU L2 Sub-Atlas (11 subtypes),
comparing Control_M vs Hemi_M."""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import scanpy as sc
import liana as li


IN_H5AD = Path(r"D:\ZC4H2_Analysis\downstream\04_annotated_all7.h5ad")
OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results\stage6_advanced")
RES_DIR = OUT_DIR / "resources"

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
L2_NVU_THAL = [
    "Thal_Relay_Rnf220", "ExN_L2_3_IT", "ExN_L2_4_IT_Mef2c", "ExN_L6_CT",
    "IN_MGE_Lhx6_Sst", "Radial_Glia_NSC", "Astrocyte_Glioblast", "OPC",
    "Microglia_BAM", "Endothelial_Pericyte", "VLMC_Meningeal",
]


def load_or_fetch_lr() -> pd.DataFrame:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    p = RES_DIR / "liana_mouseconsensus.csv"
    if p.exists():
        print(f"  Loading cached {p}", flush=True)
        return pd.read_csv(p)
    print("  Fetching LIANA mouseconsensus resource...", flush=True)
    df = li.resource.select_resource("mouseconsensus")
    df.to_csv(p, index=False, encoding="utf-8")
    return df


def run_liana(adata_sub: sc.AnnData, groupby: str, lr_res: pd.DataFrame, tag: str) -> pd.DataFrame:
    t_s = time.time()
    print(f"  Running LIANA rank_aggregate [{tag}] shape={adata_sub.shape}...", flush=True)
    res = li.mt.rank_aggregate(
        adata_sub,
        groupby=groupby,
        resource=lr_res,
        expr_prop=0.10,
        min_cells=20,
        use_raw=False,
        n_perms=200,
        seed=42,
        inplace=False,
        verbose=False,
    )
    print(f"    [{tag}] done in {time.time()-t_s:.1f}s | {len(res):,} LR rows | cols={list(res.columns)[:10]}", flush=True)
    return res


def draw_chord_panel(ax, delta_mat: np.ndarray, labels: list[str], palette: dict[str, str], title_str: str) -> None:
    """Clean matplotlib circular chord diagram of differential signaling deltas."""
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    radius = 1.0
    xs = radius * np.cos(angles)
    ys = radius * np.sin(angles)

    # Draw edges sorted by |delta| ascending so strongest render on top
    edges = []
    max_abs = max(float(np.max(np.abs(delta_mat))), 1.0)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = float(delta_mat[i, j])
            if abs(d) < max(1.0, max_abs * 0.12):
                continue
            edges.append((abs(d), d, i, j))
    edges.sort(key=lambda t: t[0])

    # Keep top 55 strongest differential links for visual clarity
    for ab, d, i, j in edges[-55:]:
        p0 = (xs[i], ys[i])
        p2 = (xs[j], ys[j])
        ctrl = (0.0, 0.0)
        verts = [p0, ctrl, p2]
        codes = [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3]
        col = "#dc2626" if d > 0 else "#2563eb"
        lw = 0.6 + 3.8 * (ab / max_abs)
        alpha = 0.25 + 0.58 * (ab / max_abs)
        ax.add_patch(PathPatch(MplPath(verts, codes), facecolor="none", edgecolor=col, lw=lw, alpha=alpha, zorder=2))

    # Draw node dots & outward labels
    node_flux = np.abs(delta_mat).sum(axis=1) + np.abs(delta_mat).sum(axis=0)
    nf_max = max(float(node_flux.max()), 1.0)
    for i, lbl in enumerate(labels):
        sz = 120 + 280 * (node_flux[i] / nf_max)
        ax.scatter(xs[i], ys[i], s=sz, c=palette[lbl], edgecolors="#111111", linewidths=1.0, zorder=4)
        ang_deg = np.degrees(angles[i])
        lx, ly = 1.15 * np.cos(angles[i]), 1.15 * np.sin(angles[i])
        ha = "left" if xs[i] >= -0.05 else "right"
        rot = ang_deg if (ang_deg <= 90 or ang_deg >= 270) else ang_deg + 180
        ax.text(lx, ly, lbl.replace("_", " "), fontsize=7.0, fontweight="bold",
                ha=ha, va="center", rotation=rot, rotation_mode="anchor", color=palette[lbl])

    ax.set_xlim(-1.72, 1.72); ax.set_ylim(-1.68, 1.68)
    ax.set_aspect("equal")
    ax.axis("off")
    lh = [
        Line2D([0], [0], color="#dc2626", lw=2.5, label="Increased in Hemi_M"),
        Line2D([0], [0], color="#2563eb", lw=2.5, label="Decreased in Hemi_M"),
    ]
    ax.legend(handles=lh, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=2, fontsize=7.8, frameon=False)
    ax.set_title(title_str, fontsize=11.0, fontweight="bold", pad=22)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/4] Loading LIANA mouseconsensus & 04_annotated_all7.h5ad...", flush=True)
    lr_res = load_or_fetch_lr()
    print(f"  mouseconsensus pairs: {len(lr_res):,}", flush=True)

    adata = sc.read_h5ad(IN_H5AD)
    assert adata.X is not None, "adata.X missing!"

    # Step 2: Whole-Brain L1 (Control_M vs Hemi_M)
    print("[2/4] Running Whole-Brain L1 cell-cell communication (Control_M vs Hemi_M)...", flush=True)
    l1_ctrl = adata[adata.obs["group_clean"].astype(str) == "Control_M", :].copy()
    l1_hemi = adata[adata.obs["group_clean"].astype(str) == "Hemi_M", :].copy()
    l1_ctrl.obs["celltype_L1"] = l1_ctrl.obs["celltype_L1"].astype(str)
    l1_hemi.obs["celltype_L1"] = l1_hemi.obs["celltype_L1"].astype(str)

    res_l1_ctrl = run_liana(l1_ctrl, "celltype_L1", lr_res, "L1_Control_M")
    res_l1_hemi = run_liana(l1_hemi, "celltype_L1", lr_res, "L1_Hemi_M")
    res_l1_ctrl.to_csv(OUT_DIR / "06d_liana_lr_L1_Control_M.csv", index=False, encoding="utf-8-sig")
    res_l1_hemi.to_csv(OUT_DIR / "06d_liana_lr_L1_Hemi_M.csv", index=False, encoding="utf-8-sig")

    # Compute differential L1 summary
    sig_col = "specificity_rank" if "specificity_rank" in res_l1_ctrl.columns else "magnitude_rank"
    str_col = "lr_means" if "lr_means" in res_l1_ctrl.columns else "expr_prod"
    sc_c = res_l1_ctrl[res_l1_ctrl[sig_col] < 0.05]
    sc_h = res_l1_hemi[res_l1_hemi[sig_col] < 0.05]

    cnt_c = pd.crosstab(sc_c["source"], sc_c["target"]).reindex(index=L1_ORDER, columns=L1_ORDER, fill_value=0)
    cnt_h = pd.crosstab(sc_h["source"], sc_h["target"]).reindex(index=L1_ORDER, columns=L1_ORDER, fill_value=0)
    delta_cnt = cnt_h - cnt_c

    str_c = sc_c.pivot_table(index="source", columns="target", values=str_col, aggfunc="sum", fill_value=0.0).reindex(index=L1_ORDER, columns=L1_ORDER, fill_value=0.0)
    str_h = sc_h.pivot_table(index="source", columns="target", values=str_col, aggfunc="sum", fill_value=0.0).reindex(index=L1_ORDER, columns=L1_ORDER, fill_value=0.0)
    delta_str = str_h - str_c

    diff_rows = []
    for s in L1_ORDER:
        for t in L1_ORDER:
            diff_rows.append({
                "source": s, "target": t,
                "n_sig_Ctrl": int(cnt_c.loc[s, t]),
                "n_sig_Hemi": int(cnt_h.loc[s, t]),
                "delta_count": int(delta_cnt.loc[s, t]),
                "sum_strength_Ctrl": round(float(str_c.loc[s, t]), 3),
                "sum_strength_Hemi": round(float(str_h.loc[s, t]), 3),
                "delta_strength": round(float(delta_str.loc[s, t]), 3),
            })
    diff_l1_df = pd.DataFrame(diff_rows)
    diff_l1_df.to_csv(OUT_DIR / "06d_liana_differential_L1_summary.csv", index=False, encoding="utf-8-sig")

    # Step 3: Targeted Thalamocortical + NVU L2 sub-atlas
    print("[3/4] Running Targeted Thalamocortical + NVU L2 communication...", flush=True)
    l2_mask = adata.obs["celltype_L2"].astype(str).isin(L2_NVU_THAL)
    sub_l2_c = adata[l2_mask & (adata.obs["group_clean"].astype(str) == "Control_M"), :].copy()
    sub_l2_h = adata[l2_mask & (adata.obs["group_clean"].astype(str) == "Hemi_M"), :].copy()
    sub_l2_c.obs["celltype_L2"] = sub_l2_c.obs["celltype_L2"].astype(str)
    sub_l2_h.obs["celltype_L2"] = sub_l2_h.obs["celltype_L2"].astype(str)
    del adata, l1_ctrl, l1_hemi

    res_l2_c = run_liana(sub_l2_c, "celltype_L2", lr_res, "L2_NVU_Thal_Ctrl")
    res_l2_h = run_liana(sub_l2_h, "celltype_L2", lr_res, "L2_NVU_Thal_Hemi")

    key_cols = ["source", "target", "ligand_complex", "receptor_complex"]
    m_l2 = res_l2_c[key_cols + [str_col, sig_col, "magnitude_rank"]].merge(
        res_l2_h[key_cols + [str_col, sig_col, "magnitude_rank"]],
        on=key_cols, how="outer", suffixes=("_Ctrl", "_Hemi"),
    )
    m_l2[f"{str_col}_Ctrl"] = m_l2[f"{str_col}_Ctrl"].fillna(0.0)
    m_l2[f"{str_col}_Hemi"] = m_l2[f"{str_col}_Hemi"].fillna(0.0)
    m_l2[f"{sig_col}_Ctrl"] = m_l2[f"{sig_col}_Ctrl"].fillna(1.0)
    m_l2[f"{sig_col}_Hemi"] = m_l2[f"{sig_col}_Hemi"].fillna(1.0)
    m_l2["delta_strength"] = m_l2[f"{str_col}_Hemi"] - m_l2[f"{str_col}_Ctrl"]
    m_l2["log2FC_lr"] = np.log2((m_l2[f"{str_col}_Hemi"] + 1e-3) / (m_l2[f"{str_col}_Ctrl"] + 1e-3))
    m_l2["lr_pair"] = m_l2["ligand_complex"] + " -> " + m_l2["receptor_complex"]
    m_l2["pair_dir"] = m_l2["source"] + " -> " + m_l2["target"]
    m_l2["min_spec"] = np.minimum(m_l2[f"{sig_col}_Ctrl"], m_l2[f"{sig_col}_Hemi"])
    m_l2 = m_l2.sort_values(["min_spec", "delta_strength"], ascending=[True, False])
    m_l2.to_csv(OUT_DIR / "06d_liana_lr_thalamocortical_NVU_diff.csv", index=False, encoding="utf-8-sig")

    # Step 4: Generate Fig 6D-1 & Fig 6D-2
    print("[4/4] Generating Fig 6D-1 & Fig 6D-2...", flush=True)
    # Fig 6D-1: Chord + 12x12 heatmap + Outgoing vs Incoming scatter
    fig = plt.figure(figsize=(21.5, 7.6), facecolor="white")
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.12, 1.15, 0.92], wspace=0.34,
                           left=0.03, right=0.97, top=0.84, bottom=0.18)
    ax_a = fig.add_subplot(gs[0, 0])
    draw_chord_panel(ax_a, delta_cnt.to_numpy(dtype=float), L1_ORDER, L1_PALETTE,
                     "A. Differential Signaling Chord (L1)\n(Hemi_M - Control_M, specificity_rank < 0.05)")

    ax_b = fig.add_subplot(gs[0, 1])
    dm = delta_cnt.to_numpy(dtype=float)
    vmax = max(float(np.max(np.abs(dm))), 5.0)
    im = ax_b.imshow(dm, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax_b.set_xticks(range(len(L1_ORDER))); ax_b.set_xticklabels([c.replace("_", " ") for c in L1_ORDER], rotation=48, ha="right", fontsize=7.0, fontweight="bold")
    ax_b.set_yticks(range(len(L1_ORDER))); ax_b.set_yticklabels([c.replace("_", " ") for c in L1_ORDER], fontsize=7.2, fontweight="bold")
    for r in range(dm.shape[0]):
        for c in range(dm.shape[1]):
            v = int(dm[r, c])
            if v != 0:
                ax_b.text(c, r, f"{v:+d}", ha="center", va="center", fontsize=5.8,
                          fontweight="bold", color="white" if abs(v) >= vmax * 0.58 else "#111111")
    cb = plt.colorbar(im, ax=ax_b, fraction=0.044, pad=0.025)
    cb.set_label("Δ significant LR count", fontsize=8.5)
    ax_b.set_xlabel("Target (Receptor)", fontsize=9.0, fontweight="bold")
    ax_b.set_ylabel("Source (Ligand)", fontsize=9.0, fontweight="bold")
    ax_b.set_title("B. Differential LR Count Matrix\n(Hemi_M - Control_M)", fontsize=11.2, fontweight="bold", pad=8)

    ax_c = fig.add_subplot(gs[0, 2])
    out_d = delta_cnt.sum(axis=1)
    in_d  = delta_cnt.sum(axis=0)
    for ct in L1_ORDER:
        ax_c.scatter(out_d[ct], in_d[ct], s=135, c=L1_PALETTE[ct], edgecolors="#111111", linewidths=0.8, zorder=4)
        ax_c.text(out_d[ct], in_d[ct] + max(abs(in_d.max() - in_d.min()) * 0.035, 1.5),
                  ct.replace("_", " "), fontsize=6.6, fontweight="bold", ha="center", va="bottom", color=L1_PALETTE[ct])
    ax_c.axhline(0, ls="--", color="#6b7280", lw=0.8)
    ax_c.axvline(0, ls="--", color="#6b7280", lw=0.8)
    ax_c.set_xlabel("Δ Outgoing significant LRs (Ligand)", fontsize=9.0, fontweight="bold")
    ax_c.set_ylabel("Δ Incoming significant LRs (Receptor)", fontsize=9.0, fontweight="bold")
    ax_c.set_title("C. Outgoing vs Incoming Flux Shift", fontsize=11.2, fontweight="bold", pad=8)
    ax_c.grid(alpha=0.22); ax_c.spines["top"].set_visible(False); ax_c.spines["right"].set_visible(False)

    fig.suptitle("Stage 6D: Whole-Brain Level-1 Cell-Cell Communication Shift (LIANA mouseconsensus)",
                 fontsize=14.8, fontweight="bold", y=0.955)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"06d_cellcomm_chord_and_heatmap_L1.{ext}", dpi=260 if ext == "png" else 300, facecolor="white")
    plt.close(fig)

    # Fig 6D-2: Side-by-side Thalamocortical & NVU LR dotplot
    thal_nodes = {"Thal_Relay_Rnf220"}
    ctx_nodes  = {"ExN_L2_3_IT", "ExN_L2_4_IT_Mef2c", "ExN_L6_CT"}
    nvu_vasc   = {"Endothelial_Pericyte", "VLMC_Meningeal"}
    nvu_glia   = {"Astrocyte_Glioblast", "Radial_Glia_NSC", "Microglia_BAM", "OPC"}

    df_thal = m_l2[
        ((m_l2["source"].isin(thal_nodes) & m_l2["target"].isin(ctx_nodes))
         | (m_l2["source"].isin(ctx_nodes) & m_l2["target"].isin(thal_nodes)))
        & (m_l2["min_spec"] < 0.05)
    ].copy()
    df_thal["abs_d"] = df_thal["delta_strength"].abs()
    top_thal = df_thal.sort_values("abs_d", ascending=False).head(18)

    df_nvu = m_l2[
        ((m_l2["source"].isin(nvu_vasc) & m_l2["target"].isin(nvu_glia))
         | (m_l2["source"].isin(nvu_glia) & m_l2["target"].isin(nvu_vasc)))
        & (m_l2["min_spec"] < 0.05)
    ].copy()
    df_nvu["abs_d"] = df_nvu["delta_strength"].abs()
    top_nvu = df_nvu.sort_values("abs_d", ascending=False).head(18)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(23.5, 9.5), facecolor="white", gridspec_kw={"wspace": 1.15})
    for ax, df_p, ttl in [
        (ax1, top_thal, "A. Thalamocortical Differential LR Pairs\n(Thal_Relay_Rnf220 <-> L2/3, L2/4 Mef2c, L6 CT)"),
        (ax2, top_nvu,  "B. Neurovascular Unit (NVU) Differential LR Pairs\n(Endo/VLMC <-> Astro/RGC/Micro/OPC)"),
    ]:
        if df_p.empty:
            ax.text(0.5, 0.5, "No LR pairs passed specificity_rank < 0.05", ha="center", va="center")
            ax.set_title(ttl); continue
        df_p = df_p.sort_values("delta_strength", ascending=False).reset_index(drop=True)
        ylbls = [f"{r['pair_dir']}  |  {r['lr_pair']}" for _, r in df_p.iterrows()]
        y = np.arange(len(df_p))
        for xi, grp_s, mk in [(0, "Ctrl", "o"), (1, "Hemi", "s")]:
            vals = df_p[f"{str_col}_{grp_s}"].to_numpy()
            specs = np.maximum(df_p[f"{sig_col}_{grp_s}"].to_numpy(), 1e-4)
            szs = np.clip(-np.log10(specs), 0.2, 4.0) * 58 + 20
            sc_h = ax.scatter(np.full_like(y, xi, dtype=float), y, s=szs, c=vals,
                              cmap="magma_r", vmin=0.0, vmax=max(float(df_p[[f"{str_col}_Ctrl", f"{str_col}_Hemi"]].to_numpy().max()), 0.5),
                              edgecolors="#111111", linewidths=0.6, marker=mk, zorder=3)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Control_M", "Hemi_M"], fontsize=9.8, fontweight="bold")
        ax.set_xlim(-0.5, 1.5)
        ax.set_yticks(y); ax.set_yticklabels(ylbls, fontsize=7.4, fontweight="bold")
        ax.invert_yaxis()
        ax.grid(axis="y", alpha=0.25)
        ax.set_title(ttl, fontsize=11.0, fontweight="bold", pad=8)
        cb = plt.colorbar(sc_h, ax=ax, fraction=0.045, pad=0.03)
        cb.set_label(str_col, fontsize=8.2)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    fig.suptitle("Stage 6D: Targeted Thalamocortical & NVU Signaling Alterations (Control_M vs Hemi_M)",
                 fontsize=14.4, fontweight="bold", y=0.97)
    fig.subplots_adjust(left=0.22, right=0.95, top=0.87, bottom=0.06, wspace=1.18)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"06d_cellcomm_nvu_and_thalamocortical_dotplot.{ext}", dpi=260 if ext == "png" else 300, facecolor="white")
    plt.close(fig)

    print(f"DONE Stage 6D LIANA in {(time.time()-t0):.1f}s", flush=True)


if __name__ == "__main__":
    main()
