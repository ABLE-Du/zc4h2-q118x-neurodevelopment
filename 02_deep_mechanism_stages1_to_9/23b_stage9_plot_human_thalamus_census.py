r"""Plot Publication-Grade Fig9F: Human Fetal Thalamus/Diencephalon ZC4H2 & RNF220 Conservation
from live CZ CELLxGENE Census (2025-11-08; 1,676,155 cells, 163,428 thalamus/diencephalon).

Outputs:
  F:\ZC4H2项目\analysis\results_zc4h2_deep\stage9_final_integration\Fig9F_Human_Fetal_Thalamus_Conservation.{png,pdf}
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})

S9_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage9_final_integration")
reg = pd.read_csv(S9_DIR / "04c_Human_Fetal_Brain_Region_Coexp.csv")
thal = pd.read_csv(S9_DIR / "04c_Human_Fetal_Thalamus_Coexp.csv")

# Select 12 clean anatomical regions (excluding generic "brain") for Panel A
keep_regs = [
    "dorsal plus ventral thalamus", "diencephalon", "basal forebrain", "hindbrain", "midbrain",
    "entorhinal cortex", "upper layers of the cortex", "lower layers of the cortex",
    "frontal cortex", "occipital cortex", "hippocampal formation", "cerebellum",
]
rp = reg[reg["tissue"].isin(keep_regs)].sort_values("RNF220_pct_within_ZC4H2_pos", ascending=True).reset_index(drop=True)

# Select 12 clean cell types inside thalamus/diencephalon (exclude generic "cell"/"unknown") for Panel B
drop_cts = {"cell", "unknown", "erythrocyte", "neuroblast (sensu Nematoda and Protostomia)"}
tp = thal[~thal["cell_type"].isin(drop_cts)].copy()
tp = pd.concat([
    tp.head(10),
    tp[tp["cell_type"].isin(["microglial cell", "endothelial cell"])],
]).drop_duplicates("cell_type").sort_values("Double_Pos_pct", ascending=True).reset_index(drop=True)

fig = plt.figure(figsize=(16.8, 7.0), facecolor="white")
gs = gridspec.GridSpec(1, 2, width_ratios=[1.02, 1.15], wspace=0.44, left=0.165, right=0.97, top=0.81, bottom=0.14)

# ── Panel A: Conditional RNF220+ | ZC4H2+ rate across developing human brain regions ──
ax1 = fig.add_subplot(gs[0, 0])
ya = np.arange(len(rp))
cols_a = [
    "#C84B31" if ("thalamus" in t) else ("#E07A5F" if "diencephalon" in t else ("#0E7C7B" if "cortex" in t or "hippocampal" in t else "#64748B"))
    for t in rp["tissue"]
]
ax1.barh(ya, rp["RNF220_pct_within_ZC4H2_pos"], color=cols_a, edgecolor="#1F2937", lw=0.5, alpha=0.88)
for i, r in rp.iterrows():
    ax1.text(r["RNF220_pct_within_ZC4H2_pos"] + 0.55, i, f"{r['RNF220_pct_within_ZC4H2_pos']:.1f}% (n={int(r['n_cells']):,})",
             va="center", fontsize=6.7, fontweight="bold", color="#1A202C")
ax1.set_yticks(ya)
ax1.set_yticklabels([t.replace("dorsal plus ventral thalamus", "Thalamus (dorsal+ventral)") for t in rp["tissue"]], fontsize=7.8, fontweight="bold")
ax1.set_xlim(0, 44.5)
ax1.set_xlabel("RNF220+ Fraction Among ZC4H2+ Cells (%)")
ax1.set_title("A. Regional RNF220 Coupling in Human Fetal Brain\nThalamus (31.4%) ≈ 1.8× Cortex (17.5%)", pad=9)
ax1.grid(axis="x", alpha=0.22)
ax1.legend(handles=[
    Patch(fc="#C84B31", ec="#1F2937", label="Thalamus / Diencephalon"),
    Patch(fc="#0E7C7B", ec="#1F2937", label="Cortical / Hippocampal"),
    Patch(fc="#64748B", ec="#1F2937", label="Other Regions"),
], loc="lower right", fontsize=7.0, frameon=True, facecolor="#F8FAFC")

# ── Panel B: Human fetal thalamus/diencephalon cell types (stacked Double_Pos vs ZC4H2_only) ──
ax2 = fig.add_subplot(gs[0, 1])
yb = np.arange(len(tp))
ax2.barh(yb, tp["Double_Pos_pct"], color="#0E7C7B", edgecolor="#1F2937", lw=0.5, label="ZC4H2+ RNF220+")
ax2.barh(yb, tp["ZC4H2_only_pct"], left=tp["Double_Pos_pct"], color="#94A3B8", edgecolor="#1F2937", lw=0.5, label="ZC4H2+ RNF220-")
for i, r in tp.iterrows():
    tot_zc = r["Double_Pos_pct"] + r["ZC4H2_only_pct"]
    cond = f"{r['RNF220_pct_within_ZC4H2_pos']:.0f}%" if pd.notna(r["RNF220_pct_within_ZC4H2_pos"]) else "0%"
    tag = f" {tot_zc:.1f}% (RNF220|ZC={cond}, TCF7L2={r['TCF7L2_pct']:.0f}%)"
    ax2.text(tot_zc + 0.6, i, tag, va="center", fontsize=6.5, fontweight="bold", color="#1A202C")
ax2.set_yticks(yb)
ax2.set_yticklabels([c.replace("neuroblast (sensu Vertebrata)", "neuroblast (Vertebrata)") for c in tp["cell_type"]], fontsize=7.8, fontweight="bold")
ax2.set_xlim(0, 77.0)
ax2.set_xlabel("Proportion of Cells (%)")
ax2.set_title("B. Human Fetal Thalamus / Diencephalon Cell Types (n=163,428)\nNeurons High Co-exp (38–55%) vs Microglia (ZC4H2=2.1%)", pad=9)
ax2.grid(axis="x", alpha=0.22)
ax2.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="#F8FAFC")

fig.suptitle(
    "Fig 9F: Cross-Species Conservation in Human First-Trimester Brain (CZ CELLxGENE Census 2025-11-08)\n"
    "Braun et al., Science 2023 (144,362 thal/dienceph cells) + Mannens et al., Nature 2024 (19,066 dienceph cells)",
    fontsize=12.4, fontweight="bold", y=0.945,
)
for ext in ("png", "pdf"):
    fig.savefig(S9_DIR / f"Fig9F_Human_Fetal_Thalamus_Conservation.{ext}", dpi=300, facecolor="white")
plt.close(fig)
print("Saved Fig9F_Human_Fetal_Thalamus_Conservation.{png,pdf}")
