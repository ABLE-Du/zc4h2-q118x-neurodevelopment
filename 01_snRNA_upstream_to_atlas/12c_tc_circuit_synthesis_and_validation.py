"""Stage 7C: Cross-sample Presynaptic-Postsynaptic Circuit Coupling, Bidirectional
Thalamocortical LR Rewiring Table, Wet-Lab Validation Panel & Master Synthesis Figure."""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


S5_DIR = Path(r"F:\ZC4H2项目\analysis\results\stage5_de_enrichment")
S6_DIR = Path(r"F:\ZC4H2项目\analysis\results\stage6_advanced")
OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results\stage7_thalamocortical_circuit")

SAMPLE_ORDER = [
    "ZC4H2_WT_1", "WT_1", "ZC4H2_WT_2",
    "ZC4H2_hete_2", "ZC4H2_hete_1",
    "ZC4H2_hemi_2", "ZC4H2_hemi_3",
]


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/4] Loading Stage 5, 6D, 7A & 7B results...", flush=True)
    thal_prop = pd.read_csv(OUT_DIR / "07a_thal_subcluster_proportions_and_stats.csv")
    thal_mod  = pd.read_csv(OUT_DIR / "07b_thal_mechanistic_gene_modules.csv").set_index("gene")
    ctx_prop  = pd.read_csv(OUT_DIR / "07b_cortical_within_lineage_proportions.csv").set_index("celltype_L2")
    mef_sub   = pd.read_csv(OUT_DIR / "07b_mef2c_subcluster_markers_and_proportions.csv")
    mef_de    = pd.read_csv(OUT_DIR / "07b_mef2c_tc_receptor_and_batch_robust_degs.csv").set_index("gene")
    b5_l2     = pd.read_csv(S5_DIR / "05_lane_batch_adjusted_L2_hemi_vs_ctrl.csv")
    liana_l2  = pd.read_csv(S6_DIR / "06d_liana_lr_thalamocortical_NVU_diff.csv")

    # Step 1: Cross-sample presynaptic-postsynaptic coupling (all 7 mice)
    print("[2/4] Computing cross-sample pre-postsynaptic coupling (n=7 mice)...", flush=True)
    pre_vecs = {
        "Thal_Mut_Repulsive_pct": np.array([float(thal_prop.loc[thal_prop["state"] == "Mut_Repulsive_Midline", f"pct_{s}"].iloc[0]) for s in SAMPLE_ORDER]),
        "Thal_WT_Sensory_pct":    np.array([float(thal_prop.loc[thal_prop["state"] == "WT_Sensory_Relay", f"pct_{s}"].iloc[0]) for s in SAMPLE_ORDER]),
    }
    for g in ["Slit2", "Lef1", "Sox5", "Epha3", "Kitl", "Hs6st2"]:
        if g in thal_mod.index:
            pre_vecs[f"Thal_{g}_CPM"] = np.array([float(thal_mod.loc[g, f"cpm_{s}"]) for s in SAMPLE_ORDER])

    tgt_cl = str(mef_sub.loc[mef_sub["is_Efna5_Robo2_high"] == True, "subcluster"].iloc[0])
    post_vecs = {
        "Mef2c_pct_of_Cortical_ExN": np.array([float(ctx_prop.loc["ExN_L2_4_IT_Mef2c", f"pct_{s}"]) for s in SAMPLE_ORDER]),
        f"Mef2c_Sub{tgt_cl}_Efna5_Robo2_pct": np.array([float(mef_sub.loc[mef_sub["subcluster"].astype(str) == tgt_cl, f"pct_{s}"].iloc[0]) for s in SAMPLE_ORDER]),
    }
    for g in ["Efna5", "Nrxn3", "Igfbpl1", "Zkscan3"]:
        if g in mef_de.index:
            post_vecs[f"Mef2c_{g}_CPM"] = np.array([float(mef_de.loc[g, f"cpm_{s}"]) for s in SAMPLE_ORDER])

    coup_rows = []
    for pk, pv in pre_vecs.items():
        for qk, qv in post_vecs.items():
            if np.any(np.isnan(pv)) or np.any(np.isnan(qv)):
                continue
            r, p = spearmanr(pv, qv)
            coup_rows.append({
                "presynaptic_metric": pk,
                "postsynaptic_metric": qk,
                "n_samples": len(SAMPLE_ORDER),
                "spearman_r": round(float(r), 4),
                "spearman_p": float(p),
            })
    coup_df = pd.DataFrame(coup_rows).sort_values("spearman_p")
    coup_df.to_csv(OUT_DIR / "07c_tc_circuit_sample_coupling.csv", index=False, encoding="utf-8-sig")
    print("  Top 6 coupling pairs:", flush=True)
    print(coup_df.head(6).to_string(index=False), flush=True)

    # Step 2: Bidirectional pseudobulk-verified thalamocortical LR table
    print("[3/4] Building bidirectional pseudobulk-verified LR rewiring table...", flush=True)
    tc_nodes = {"ExN_L2_4_IT_Mef2c", "ExN_L2_3_IT", "ExN_L6_CT"}
    sub_lr = liana_l2[
        ((liana_l2["source"] == "Thal_Relay_Rnf220") & (liana_l2["target"].isin(tc_nodes)))
        | ((liana_l2["source"].isin(tc_nodes)) & (liana_l2["target"] == "Thal_Relay_Rnf220"))
    ].copy()
    sub_lr = sub_lr[sub_lr["min_spec"] < 0.05].copy()

    b5_idx = b5_l2.set_index(["celltype", "gene"])
    def lookup(ct, g, col):
        return b5_idx.loc[(ct, g), col] if (ct, g) in b5_idx.index else np.nan

    sub_lr["ligand_batch5_logFC"]   = [lookup(r["source"], r["ligand_complex"], "logFC") for _, r in sub_lr.iterrows()]
    sub_lr["ligand_batch5_PValue"]  = [lookup(r["source"], r["ligand_complex"], "PValue") for _, r in sub_lr.iterrows()]
    sub_lr["ligand_batch5_FDR"]     = [lookup(r["source"], r["ligand_complex"], "FDR") for _, r in sub_lr.iterrows()]
    sub_lr["receptor_batch5_logFC"] = [lookup(r["target"], r["receptor_complex"], "logFC") for _, r in sub_lr.iterrows()]
    sub_lr["receptor_batch5_PValue"]= [lookup(r["target"], r["receptor_complex"], "PValue") for _, r in sub_lr.iterrows()]
    sub_lr["receptor_batch5_FDR"]   = [lookup(r["target"], r["receptor_complex"], "FDR") for _, r in sub_lr.iterrows()]
    sub_lr["pseudobulk_verified"]   = (
        (sub_lr["ligand_batch5_FDR"] < 0.05) | (sub_lr["receptor_batch5_FDR"] < 0.05)
        | (sub_lr["ligand_batch5_PValue"] < 0.01) | (sub_lr["receptor_batch5_PValue"] < 0.01)
    )
    sub_lr = sub_lr.sort_values(["pseudobulk_verified", "ligand_batch5_PValue"], ascending=[False, True])
    sub_lr.to_csv(OUT_DIR / "07c_tc_bidirectional_lr_pseudobulk_verified.csv", index=False, encoding="utf-8-sig")

    # Step 3: Wet-lab experimental validation panel table
    val_rows = [
        ("RNAscope / Multiplex FISH", "E18.5 Coronal Dorsal Thalamus (VB / dLGN / midline)", "Lef1, Sox5 vs Slit2, Pbx3, Unc5d",
         "Ctrl: 62.0% WT_Sensory_Relay [Sub 3+6: 46.1%]; Hemi_M: 11.3% WT / 79.1% Mut_Repulsive_Midline [Sub 3+6: 1.6%]; Hete_F: 35.4% WT / 48.1% Mut mosaic",
         "Thal_Relay_Rnf220 batch5 FDR: Lef1=7.5e-7 (-2.21), Sox5=1.1e-6 (-1.85), Pbx3=2.6e-7 (+2.79), Slit2=8.0e-6 (+2.23), Unc5d=1.0e-6 (+1.74)"),
        ("IF / IHC Brain Sections", "E18.5 Dorsal Thalamus (Rnf220+ domain)", "RNF220 + LEF1 + SOX5 + PBX3 (+ DAPI)",
         "Loss of nuclear LEF1/SOX5 and ectopic PBX3 inside RNF220+ relay nuclei; bimodal mutual exclusivity in Hete_F females",
         "Confirms protein-level cell-autonomous fate switch in exact ZC4H2–RNF220 expression domain"),
        ("IF / IHC + RNAscope", "E18.5 Somatosensory / Visual Cortex L2–L4", "MEF2C, SATB2, RORB, EFNA5, ROBO2, ZC4H2",
         "Increased density/band of MEF2C+/SATB2+/EFNA5+/ROBO2+ L2/4 recipient neurons across both Hemi_M and Hete_F",
         "ExN_L2_4_IT_Mef2c % of Cortical_ExN: 4.23% Ctrl -> 6.57% Hemi / 6.47% Hete (AllMut vs Ctrl logit p=0.0054); Sub 4 Efna5++/Robo2++: 5.8% -> 11.1% (logit p=0.025)"),
        ("DiI / Fluorescent Axon Tracing", "E18.5 Internal Capsule -> Cortical Plate (Thalamocortical Tracts)", "DiI crystal in dorsal thalamus (VB/dLGN) + L1CAM/NTNG1 immunostaining",
         "Misrouted, defasciculated, or repelled TC axon bundles failing to form normal L4 barrel/recipient arbors (excess Slit2/Hs6st2 repulsion)",
         "Slit2 (+2.23, FDR=8.0e-6), Hs6st2 (+2.44, FDR=2.6e-7), Unc5d (+1.74, FDR=1.0e-6), Epha3 (-0.92, FDR=2.0e-4), Kitl (-0.90, FDR=1.4e-4)"),
        ("Microdissected Thalamic / Cortical qPCR & WB", "E18.5 Dorsal Thalamus & Cortex", "Lef1, Sox5, Slit2, Pbx3, Hs6st2, Kcnq5, Grik3, Zkscan3, Igfbpl1, Gria1",
         "Monotonic 4-step allele-dose shift across Control_M -> Hete_F -> Hemi_M matching snRNA-seq",
         "Top 7-sample batch-adjusted FDR<1e-4 hits + cross-lineage Zkscan3/Igfbpl1"),
        ("Slice Patch-Clamp / Ca2+ Imaging", "E18.5–P0 Thalamocortical Acute Slices (or organoid co-culture)", "M-current (Kcnq5), AMPA/kainate EPSCs (Gria1/Grik3), Nos1/Ryr2 Ca2+ transients",
         "Hyperexcitability / altered burst-firing and synaptic gain in mutant thalamic relay neurons (Kcnq5↓, Gria1↑, Ryr2↑, Nos1↑↑)",
         "Kcnq5 (-1.32, FDR=8.3e-6), Grik3 (-1.54, FDR=2.6e-5), Gria1 (+1.10, FDR=3.3e-4), Ryr2 (+1.39, FDR=3.6e-5), Nos1 (+5.84, FDR=4.4e-5)"),
    ]
    pd.DataFrame(val_rows, columns=["assay_type", "anatomical_region", "targets", "expected_phenotype", "snrna_evidence"]).to_csv(
        OUT_DIR / "07c_wetlab_validation_panel.csv", index=False, encoding="utf-8-sig"
    )

    # Step 4: Master 3-Panel Synthesis Figure
    print("[4/4] Generating Master Synthesis Figure (07c_thalamocortical_circuit_synthesis)...", flush=True)
    fig = plt.figure(figsize=(21.5, 7.6), facecolor="white")
    gs = gridspec.GridSpec(1, 3, width_ratios=[0.95, 1.15, 1.05], wspace=0.18,
                           left=0.045, right=0.98, top=0.82, bottom=0.14)

    # Panel A: Cross-sample coupling scatter
    ax_a = fig.add_subplot(gs[0, 0])
    xv = pre_vecs["Thal_Mut_Repulsive_pct"]
    yv = post_vecs["Mef2c_pct_of_Cortical_ExN"]
    rc, pc = spearmanr(xv, yv)
    m_sl, m_ic = np.polyfit(xv, yv, 1)
    xl = np.linspace(10, 92, 100)
    ax_a.plot(xl, m_sl * xl + m_ic, ls="--", color="#374151", lw=1.4, alpha=0.8)
    cols_s = ["#2563eb", "#0284c7", "#0d9488", "#a78bfa", "#7c3aed", "#dc2626", "#b91c1c"]
    mks_s  = ["^", "o", "s", "P", "P", "D", "D"]
    lbl_a = {
        "ZC4H2_WT_1":   ("ZC_WT_1",  0.0,  0.28, "center"),
        "WT_1":         ("WT_1",     0.0, -0.34, "center"),
        "ZC4H2_WT_2":   ("ZC_WT_2",  2.4, -0.22, "left"),
        "ZC4H2_hete_2": ("hete_2",   0.0,  0.28, "center"),
        "ZC4H2_hete_1": ("hete_1",   0.0, -0.34, "center"),
        "ZC4H2_hemi_2": ("hemi_2",   0.0, -0.34, "center"),
        "ZC4H2_hemi_3": ("hemi_3",   0.0,  0.28, "center"),
    }
    for xi, yi, s, col, mk in zip(xv, yv, SAMPLE_ORDER, cols_s, mks_s):
        ax_a.scatter(xi, yi, s=135, c=col, marker=mk, edgecolors="#111111", lw=0.8, zorder=4)
        txt, dx, dy, ha = lbl_a[s]
        ax_a.text(xi + dx, yi + dy, txt, fontsize=7.6, fontweight="bold", ha=ha, va="center")
    ax_a.text(0.05, 0.93, f"Spearman r = {rc:+.3f}\np = {pc:.4f}\n(n = 7 mice)",
              transform=ax_a.transAxes, fontsize=9.2, fontweight="bold", va="top",
              bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#9ca3af"))
    ax_a.set_xlim(8, 96); ax_a.set_ylim(3.0, 8.2)
    ax_a.set_xlabel("Presynaptic Thal_Relay_Rnf220\nMut_Repulsive_Midline State (%)", fontsize=9.4, fontweight="bold")
    ax_a.set_ylabel("Postsynaptic ExN_L2_4_IT_Mef2c\n(% within Cortical_ExN)", fontsize=9.4, fontweight="bold")
    ax_a.set_title("A. Pre- vs Postsynaptic Circuit Coupling\n(Across All 7 Biological Replicates)", fontsize=11.0, fontweight="bold", pad=9)
    ax_a.grid(alpha=0.22); ax_a.spines["top"].set_visible(False); ax_a.spines["right"].set_visible(False)

    # Panel B: Bidirectional Thalamocortical LR Rewiring Diagram
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_xlim(0, 10); ax_b.set_ylim(0, 10); ax_b.axis("off")
    # Left box: Presynaptic Thal_Relay_Rnf220
    ax_b.add_patch(FancyBboxPatch((0.2, 0.75), 3.3, 8.45, boxstyle="round,pad=0.18", fc="#f8fafc", ec="#0f766e", lw=2.0))
    ax_b.text(1.85, 8.85, "Presynaptic\nThal_Relay_Rnf220", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0f766e")
    # Right box: Postsynaptic ExN_L2_4_IT_Mef2c
    ax_b.add_patch(FancyBboxPatch((6.5, 0.75), 3.3, 8.45, boxstyle="round,pad=0.18", fc="#f8fafc", ec="#1e3a8a", lw=2.0))
    ax_b.text(8.15, 8.85, "Postsynaptic\nExN_L2_4_IT_Mef2c", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1e3a8a")

    links = [
        (7.5, "Slit2 (+2.23**)\n[+Hs6st2 +2.44**]", "Robo2 / Robo1\n(High in Sub 4)", "#dc2626", "Repulsive\nUP"),
        (6.0, "Fstl5 (+1.29**)", "Cntn5 / Chl1", "#dc2626", "Guidance\nUP"),
        (4.6, "Unc5d (+1.74**)", "Netrin /FLRT\nAxis", "#ef4444", "Ectopic\nUP"),
        (3.1, "Kitl (-0.90**)", "Lrrn3 / Kit", "#2563eb", "Trophic\nDOWN"),
        (1.8, "Cntn4 (-0.55**)\nEfna5 (-0.36*)", "Aplp1 / Ephb1\n(Efna5 +0.55*)", "#2563eb", "Topographic\nDOWN"),
    ]
    for y_l, l_txt, r_txt, col, tag in links:
        ax_b.add_patch(FancyBboxPatch((0.45, y_l - 0.45), 2.8, 0.90, boxstyle="round,pad=0.08",
                                      fc="#fee2e2" if col.startswith("#d") or col.startswith("#e") else "#dbeafe", ec=col, lw=1.1))
        ax_b.text(1.85, y_l, l_txt, ha="center", va="center", fontsize=7.0, fontweight="bold", color="#111827")

        ax_b.add_patch(FancyBboxPatch((6.75, y_l - 0.45), 2.8, 0.90, boxstyle="round,pad=0.08",
                                      fc="#eff6ff" if col.startswith("#2") else "#fef2f2", ec=col, lw=1.1))
        ax_b.text(8.15, y_l, r_txt, ha="center", va="center", fontsize=7.0, fontweight="bold", color="#111827")

        ax_b.add_patch(FancyArrowPatch((3.35, y_l), (6.65, y_l), arrowstyle="-|>,head_width=5,head_length=7",
                                       color=col, lw=2.4))
        ax_b.text(5.0, y_l + 0.34, tag, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=col)

    ax_b.text(5.0, 0.18, "Red = Gained/Repulsive (** batch5 FDR<0.05)  |  Blue = Lost Sensory/Trophic", ha="center", fontsize=7.0, fontweight="bold", color="#374151")
    ax_b.set_title("B. Bidirectional Thalamocortical LR Rewiring\n(LIANA + Pseudobulk Verified)", fontsize=11.0, fontweight="bold", pad=9)

    # Panel C: Mechanistic Pathway Schematic
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.set_xlim(0, 10); ax_c.set_ylim(0, 10); ax_c.axis("off")
    boxes = [
        (8.6, "1. Zc4h2 c.352C>T (p.Q118X)", "Loss of ZC4H2–RNF220 E3 Ligase Complex\nin Rnf220-high Thalamic Relay Neurons", "#fef2f2", "#b91c1c"),
        (6.6, "2. Cell-Autonomous Fate Switch", "WT Sensory Relay (Lef1/Sox5/Rora): 62.0% → 11.3%\nMut Repulsive State (Pbx3/Slit2/Unc5d): 16.3% → 79.1%\n(Hete_F XCI Mosaic: 35.4% WT / 48.1% Mut; ΔBIC=+18/+26)", "#fff7ed", "#c2410c"),
        (4.5, "3. Excitability & Axon-Guidance Shift", "↑ Hs6st2 / Slit2 / Nos1 / Ryr2 / Gria1 / Dlgap2\n↓ Kcnq5 / Grik3 / Epha3 / Kitl / Cntn4", "#f0f9ff", "#0369a1"),
        (2.4, "4. Postsynaptic Cortical Remodeling", "ExN_L2_4_IT_Mef2c: 4.2% → 6.5% of Cortex\nEfna5++/Robo2++ Substate ↑ (~2x in Mut)\nCross-lineage: Zkscan3 ↓, Igfbpl1 ↓, Atp6v0c ↓", "#eef2ff", "#1e3a8a"),
    ]
    for yb, ttl, body, fc, ec in boxes:
        ax_c.add_patch(FancyBboxPatch((0.4, yb - 0.72), 9.2, 1.48, boxstyle="round,pad=0.14", fc=fc, ec=ec, lw=1.7))
        ax_c.text(5.0, yb + 0.36, ttl, ha="center", va="center", fontsize=8.6, fontweight="bold", color=ec)
        ax_c.text(5.0, yb - 0.22, body, ha="center", va="center", fontsize=7.0, color="#1f2937")
    for y_top in (7.86, 5.86, 3.76):
        ax_c.add_patch(FancyArrowPatch((5.0, y_top), (5.0, y_top - 0.56), arrowstyle="-|>,head_width=5,head_length=7",
                                       color="#374151", lw=2.0))
    ax_c.text(5.0, 0.75, "Proposed Model: ZARD Thalamocortical\nDysconnectivity & Sensory-Motor Deficit",
              ha="center", va="center", fontsize=8.2, fontweight="bold", color="#374151",
              bbox=dict(boxstyle="round,pad=0.25", fc="#f3f4f6", ec="#9ca3af"))
    ax_c.set_title("C. Integrated Mechanistic Model\n(ZC4H2–RNF220 Thalamocortical Axis)", fontsize=11.0, fontweight="bold", pad=9)

    fig.suptitle("Stage 7C: Integrated Model of Thalamocortical Circuit Rewiring in Zc4h2 p.Q118X E18.5 Brain",
                 fontsize=15.0, fontweight="bold", y=0.955)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"07c_thalamocortical_circuit_synthesis.{ext}",
                    dpi=260 if ext == "png" else 300, facecolor="white")
    plt.close(fig)

    print(f"DONE Stage 7C in {(time.time()-t0):.1f}s", flush=True)


if __name__ == "__main__":
    main()
