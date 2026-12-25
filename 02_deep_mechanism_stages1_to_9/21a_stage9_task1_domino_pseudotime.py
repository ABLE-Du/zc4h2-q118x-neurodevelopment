"""Stage 9 Task 1: Two-Layer Domino Pseudotime Analysis (Layer 1 vs Layer 2 Causal Ordering)
in Thal_Relay_Rnf220 across Control_M, Hete_F, and Hemi_M (and Control_F if present).

Includes:
- Autosomal-only (excl. chrX/chrY/chrM/iCre) ZC4H2_Loss_Score & Scanpy DPT cross-validation
- Single-cell decoupleR ULM TF activities (Myc, Srsf2, E2f4, Tcf7l2, Gli1, Hdac5, Sp4, Sfpq)
- Layer 1 (OXPHOS, RNA Splicing, Rhot1), Layer 2A (Camk2a/b, Prkd2, Csnk2a1, Prkaa1, 14-3-3),
  and Layer 2B (Sin3/Hdac + separate unspliced/spliced Slit2, Sox5, Gria1, Epha4, Fstl5)
- LOWESS smoothing (frac=0.35) + 200x bootstrap 95% CI for t_25 / t_50 & pairwise P(t25_A < t25_B)
- Leave-Feature-Out (LFO) circularity audit for every single feature
- 300 DPI Fig9A (domino curves) & Fig9B (sorted pseudotime heatmap)

Run with: D:\\ZC4H2_Analysis\\venv_sc\\Scripts\\python.exe
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import anndata as ad
import decoupler as dc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})

H5AD_PATH = Path(r"D:\ZC4H2_Analysis\downstream\04_annotated_all7.h5ad")
BATCH5_CSV = Path(r"F:\ZC4H2项目\analysis\results\stage5_de_enrichment\05_lane_batch_adjusted_L2_hemi_vs_ctrl.csv")
S2C_EPI_CSV = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage2_ptm_epigenetic\Stage2C_Epigenetic_Module_Scores.csv")
OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage9_final_integration")

AUTOSOMES = {f"chr{i}" for i in range(1, 20)}
OXPHOS_PREFIXES = (
    "Ndufa", "Ndufb", "Ndufs", "Ndufv", "Cox4i", "Cox5", "Cox6", "Cox7", "Cox8",
    "Uqcr", "Atp5", "Sdha", "Sdhb", "Sdhc", "Sdhd",
)  # mt- genes strictly excluded!
SPLICING_GENES = [
    "Srsf1", "Srsf2", "Srsf3", "Srsf4", "Srsf5", "Srsf6", "Srsf7", "Srsf9", "Srsf10", "Srsf11",
    "Sfpq", "Nono", "Ptbp1", "Ptbp2", "Rbfox1", "Rbfox2", "Rbfox3", "Nova1", "Nova2",
    "Hnrnpa1", "Hnrnpa2b1", "Hnrnpc", "Hnrnpf", "Hnrnph1", "Hnrnpk", "Hnrnpl", "Hnrnpm", "Hnrnpu",
    "Sf3b1", "Sf3b2", "Sf3b3", "Sf3a1", "U2af1", "U2af2", "Snrnp70", "Snrpa", "Snrpb", "Snrpd1",
    "Snrpd2", "Snrpd3", "Prpf3", "Prpf4", "Prpf6", "Prpf8", "Prpf19", "Prpf31", "Prpf40a",
    "Tra2a", "Tra2b", "Clk1", "Clk2", "Clk3", "Clk4", "Srpk1", "Srpk2", "Rbm5", "Rbm10", "Rbm25", "Rbm39",
    "Ddx5", "Ddx17", "Ddx23", "Ddx46", "Dhx9", "Dhx15", "Dhx38", "Eftud2", "Cdc5l",
]
YWHA_GENES = ["Ywhab", "Ywhae", "Ywhag", "Ywhah", "Ywhaq", "Ywhaz"]
LAYER2A_GENES = ["Camk2a", "Camk2b", "Prkd2", "Csnk2a1", "Prkaa1"]
LAYER2B_RNA_GENES = ["Slit2", "Sox5", "Gria1", "Epha4", "Fstl5"]

GRID_T = np.linspace(0.0, 1.0, 101)


def log1p_cp10k_sparse(mat: sp.spmatrix) -> sp.csr_matrix:
    m = mat.tocsr().astype(np.float32)
    row_sums = np.asarray(m.sum(axis=1)).ravel()
    inv = np.where(row_sums > 0, 1e4 / np.maximum(row_sums, 1.0), 0.0).astype(np.float32)
    m = sp.diags(inv) @ m
    m.data = np.log1p(m.data)
    return m.tocsr()


def mean_expr_of_genes(X_csr: sp.csr_matrix, gene_to_idx: dict[str, int], genes: list[str]) -> np.ndarray:
    idxs = [gene_to_idx[g] for g in genes if g in gene_to_idx]
    if not idxs:
        return np.zeros(X_csr.shape[0], dtype=np.float64)
    return np.asarray(X_csr[:, idxs].mean(axis=1)).ravel().astype(np.float64)


def fit_lowess_curve(t: np.ndarray, y: np.ndarray, frac: float = 0.35) -> np.ndarray:
    sm = lowess(y, t, frac=frac, it=1, return_sorted=True)
    # Deduplicate x if ties exist before interpolation
    xu, inv = np.unique(sm[:, 0], return_inverse=True)
    if len(xu) < len(sm[:, 0]):
        yu = np.zeros_like(xu)
        counts = np.bincount(inv)
        np.add.at(yu, inv, sm[:, 1])
        yu /= counts
    else:
        yu = sm[:, 1]
    return np.interp(GRID_T, xu, yu)


def extract_onsets(curve: np.ndarray) -> tuple[float, float, str, float]:
    """Return (t_25, t_50, direction, total_amp) from 101-point LOWESS curve on [0, 1]."""
    y0 = float(np.mean(curve[:6]))
    y1 = float(np.mean(curve[-6:]))
    diff = y1 - y0
    amp = abs(diff)
    if amp < 1e-8:
        return np.nan, np.nan, "Flat", 0.0
    direction = "Up" if diff > 0 else "Down"
    prog = (curve - y0) / diff  # goes ~0 -> ~1 along net direction

    def first_cross(thr: float) -> float:
        idx = np.where(prog >= thr)[0]
        if len(idx) == 0:
            return np.nan
        k = int(idx[0])
        if k == 0:
            return float(GRID_T[0])
        p0, p1 = prog[k - 1], prog[k]
        if p1 == p0:
            return float(GRID_T[k])
        return float(GRID_T[k - 1] + (thr - p0) / (p1 - p0) * (GRID_T[k] - GRID_T[k - 1]))

    return first_cross(0.25), first_cross(0.50), direction, float(amp)


def rank_norm_01(vals: np.ndarray) -> np.ndarray:
    r = stats.rankdata(vals, method="average")
    return (r - r.min()) / max(r.max() - r.min(), 1e-9)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading 04_annotated_all7.h5ad (sparse) & subsetting Thal_Relay_Rnf220...", flush=True)
    adata_all = ad.read_h5ad(H5AD_PATH)
    mask_th = (adata_all.obs["celltype_L2"].astype(str) == "Thal_Relay_Rnf220").values
    ad_th = adata_all[mask_th].copy()
    del adata_all

    grp_counts = ad_th.obs["group_clean"].astype(str).value_counts().to_dict()
    print(f"  Thal_Relay_Rnf220 n={ad_th.n_obs} cells | groups={grp_counts}", flush=True)

    # Autosomal-only non-MT, non-iCre mask (strictly removes chrX/chrY/chrM/iCre!)
    auto_mask = (
        ad_th.var["chrom"].astype(str).isin(AUTOSOMES)
        & (~ad_th.var["mt"].astype(bool))
        & (~ad_th.var_names.str.lower().str.contains("icre"))
    ).values
    ad_auto = ad_th[:, auto_mask].copy()
    gene_names = ad_auto.var_names.tolist()
    g2i = {g: i for i, g in enumerate(gene_names)}

    X_log = log1p_cp10k_sparse(ad_auto.layers["counts"])
    S_log = log1p_cp10k_sparse(ad_auto.layers["spliced"])
    U_log = log1p_cp10k_sparse(ad_auto.layers["unspliced"])
    print(f"  Autosomal genes kept: {len(gene_names):,} (chrX/chrY/chrM/iCre strictly excluded)", flush=True)

    # ── 2. Build continuous state axis: ZC4H2_Loss_Score & Scanpy DPT ────────
    print("[2/5] Computing ZC4H2_Loss_Score, Scanpy DPT & per-cell validation...", flush=True)
    b5 = pd.read_csv(BATCH5_CSV)
    th_b5 = b5[(b5["celltype"] == "Thal_Relay_Rnf220") & (b5["is_autosome"] == True) & (b5["FDR"] < 0.05)].copy()
    up_genes = sorted([g for g in th_b5[th_b5["logFC"] > 0]["gene"] if g in g2i])
    dn_genes = sorted([g for g in th_b5[th_b5["logFC"] < 0]["gene"] if g in g2i])
    print(f"  Autosomal Thal400 DEGs in matrix: Up={len(up_genes)}, Down={len(dn_genes)}", flush=True)

    def calc_loss_score(up_list: list[str], dn_list: list[str]) -> np.ndarray:
        return mean_expr_of_genes(X_log, g2i, up_list) - mean_expr_of_genes(X_log, g2i, dn_list)

    loss_score = calc_loss_score(up_genes, dn_genes)
    # Cross-check with sc.tl.score_genes
    ad_tmp = ad.AnnData(X=X_log, obs=ad_auto.obs.copy(), var=ad_auto.var.copy())
    sc.tl.score_genes(ad_tmp, up_genes, score_name="sc_up", random_state=42)
    sc.tl.score_genes(ad_tmp, dn_genes, score_name="sc_dn", random_state=42)
    sc_loss = (ad_tmp.obs["sc_up"] - ad_tmp.obs["sc_dn"]).values
    r_sc_loss = float(stats.spearmanr(loss_score, sc_loss)[0])

    # Compute Scanpy DPT strictly on autosomal Thal400 DEGs
    deg_idxs = [g2i[g] for g in up_genes + dn_genes]
    ad_dpt = ad.AnnData(X=X_log[:, deg_idxs].toarray(), obs=ad_auto.obs.copy(), var=ad_auto.var.iloc[deg_idxs].copy())
    sc.pp.scale(ad_dpt, max_value=10)
    sc.pp.pca(ad_dpt, n_comps=min(20, ad_dpt.n_vars - 1))
    sc.pp.neighbors(ad_dpt, n_neighbors=30, n_pcs=min(15, ad_dpt.obsm["X_pca"].shape[1]), random_state=42)
    sc.tl.diffmap(ad_dpt, n_comps=10)
    ctrl_mask = (ad_auto.obs["group_clean"].astype(str) == "Control_M").values
    root_idx = int(np.where(ctrl_mask)[0][np.argmin(loss_score[ctrl_mask])])
    ad_dpt.uns["iroot"] = root_idx
    sc.tl.dpt(ad_dpt)
    dpt_raw = ad_dpt.obs["dpt_pseudotime"].values
    finite_dpt = np.isfinite(dpt_raw)
    rho_dpt = float(stats.spearmanr(loss_score[finite_dpt], dpt_raw[finite_dpt])[0])
    print(f"  Loss_Score vs sc.tl.score_genes Spearman rho = {r_sc_loss:.4f}", flush=True)
    print(f"  Loss_Score vs Scanpy DPT Spearman rho = {rho_dpt:.4f} (n_finite={finite_dpt.sum()}/{len(dpt_raw)})", flush=True)

    loss_pt = rank_norm_01(loss_score)
    groups = ad_auto.obs["group_clean"].astype(str).values
    for g in ["Control_M", "Hete_F", "Hemi_M", "Control_F"]:
        m = groups == g
        if m.sum() > 0:
            print(f"    {g} (n={m.sum()}): loss_pt median={np.median(loss_pt[m]):.3f} (IQR {np.percentile(loss_pt[m],25):.3f}-{np.percentile(loss_pt[m],75):.3f}), dpt median={np.nanmedian(dpt_raw[m][np.isfinite(dpt_raw[m])]):.3f}", flush=True)

    # ── 3. Compute all Layer 1, Layer 2A, and Layer 2B features ──────────────
    print("[3/5] Computing single-cell Layer 1 / 2A / 2B features (ULM + modules + spliced/unspliced)...", flush=True)
    col_mm = dc.op.collectri(organism="mouse")
    # Restrict CollecTRI strictly to autosomal target genes present in matrix
    col_auto = col_mm[col_mm["target"].isin(g2i)].copy()
    tf_list = ["Myc", "Srsf2", "E2f4", "Tcf7l2", "Gli1", "Hdac5", "Sp4", "Sfpq"]
    col_sub = col_auto[col_auto["source"].isin(tf_list)].copy()
    tf_targets = {tf: sorted(col_sub[col_sub["source"] == tf]["target"].unique().tolist()) for tf in tf_list}
    print("  CollecTRI autosomal target counts:", {k: len(v) for k, v in tf_targets.items()}, flush=True)

    # Subset matrix only to union of CollecTRI targets (~few hundred cols) for fast dense ULM
    t_union = sorted(set().union(*tf_targets.values()))
    t_df = pd.DataFrame(X_log[:, [g2i[g] for g in t_union]].toarray(), index=ad_auto.obs_names, columns=t_union)
    ulm_res = dc.mt.ulm(data=t_df, net=col_sub, tmin=3, verbose=False)
    ulm_scores = ulm_res[0]

    oxphos_genes = sorted([g for g in gene_names if g.startswith(OXPHOS_PREFIXES)])
    splice_genes = sorted([g for g in SPLICING_GENES if g in g2i])
    ywha_genes = sorted([g for g in YWHA_GENES if g in g2i])
    epi_df = pd.read_csv(S2C_EPI_CSV)
    sin3_hdac_genes = sorted([
        x.strip() for x in str(epi_df[epi_df["module"].str.contains("Histone Deacetylation")]["genes"].iloc[0]).split(",")
        if x.strip() in g2i
    ])

    features: list[tuple[str, str, np.ndarray, set[str]]] = []
    # Layer 1
    for tf in ["Myc", "Srsf2", "E2f4", "Tcf7l2", "Gli1"]:
        if tf in ulm_scores.columns:
            features.append((f"{tf}_ULM", "Layer1_Core", ulm_scores[tf].values.astype(np.float64), set(tf_targets[tf]) | {tf}))
    features.append(("OXPHOS_CpxI_IV_Mod", "Layer1_Core", mean_expr_of_genes(X_log, g2i, oxphos_genes), set(oxphos_genes)))
    features.append(("RNA_Splicing_Core_Mod", "Layer1_Core", mean_expr_of_genes(X_log, g2i, splice_genes), set(splice_genes)))
    if "Rhot1" in g2i:
        features.append(("Rhot1_expr", "Layer1_Core", mean_expr_of_genes(X_log, g2i, ["Rhot1"]), {"Rhot1"}))

    # Layer 2A
    for g in LAYER2A_GENES:
        if g in g2i:
            features.append((f"{g}_expr", "Layer2A_Kinase_14_3_3", mean_expr_of_genes(X_log, g2i, [g]), {g}))
    features.append(("YWHA_14_3_3_Mod", "Layer2A_Kinase_14_3_3", mean_expr_of_genes(X_log, g2i, ywha_genes), set(ywha_genes)))

    # Layer 2B
    for tf in ["Hdac5", "Sp4", "Sfpq"]:
        if tf in ulm_scores.columns:
            features.append((f"{tf}_ULM", "Layer2B_Epigen_Target", ulm_scores[tf].values.astype(np.float64), set(tf_targets[tf]) | {tf}))
    features.append(("Sin3_Hdac_Mod", "Layer2B_Epigen_Target", mean_expr_of_genes(X_log, g2i, sin3_hdac_genes), set(sin3_hdac_genes)))
    for g in LAYER2B_RNA_GENES:
        if g in g2i:
            features.append((f"{g}_unspliced", "Layer2B_Epigen_Target", mean_expr_of_genes(U_log, g2i, [g]), {g}))
            features.append((f"{g}_spliced", "Layer2B_Epigen_Target", mean_expr_of_genes(S_log, g2i, [g]), {g}))

    # ── 4. LOWESS + 200x Bootstrap + LFO Validation ──────────────────────────
    print(f"[4/5] Fitting LOWESS + 200x bootstrap + LFO for {len(features)} features...", flush=True)
    n_cells = len(loss_pt)
    n_boot = 200
    rng = np.random.default_rng(42)
    boot_indices = [rng.integers(0, n_cells, size=n_cells) for _ in range(n_boot)]

    rows = []
    curves_main: dict[str, np.ndarray] = {}
    curves_boot_ci: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    boot_t25_store: dict[str, np.ndarray] = {}

    for fname, layer, y_vals, drop_set in features:
        rho, pval = stats.spearmanr(loss_pt, y_vals)
        c_main = fit_lowess_curve(loss_pt, y_vals, frac=0.35)
        t25, t50, direction, amp = extract_onsets(c_main)

        # Leave-Feature-Out (LFO): remove feature's genes/targets from 400-DEG loss score
        up_lfo = [g for g in up_genes if g not in drop_set]
        dn_lfo = [g for g in dn_genes if g not in drop_set]
        n_dropped = (len(up_genes) - len(up_lfo)) + (len(dn_genes) - len(dn_lfo))
        if len(up_lfo) >= 10 and len(dn_lfo) >= 10:
            pt_lfo = rank_norm_01(calc_loss_score(up_lfo, dn_lfo))
            c_lfo = fit_lowess_curve(pt_lfo, y_vals, frac=0.35)
            lfo_t25, lfo_t50, _, _ = extract_onsets(c_lfo)
            lfo_delta = (lfo_t25 - t25) if (np.isfinite(lfo_t25) and np.isfinite(t25)) else np.nan
        else:
            lfo_t25, lfo_t50, lfo_delta = np.nan, np.nan, np.nan

        # 200x bootstrap (subsample 100% with replacement, keep frac=0.35)
        b_curves = np.zeros((n_boot, len(GRID_T)), dtype=np.float64)
        b_t25 = np.full(n_boot, np.nan)
        b_t50 = np.full(n_boot, np.nan)
        for bi, bidx in enumerate(boot_indices):
            cb = fit_lowess_curve(loss_pt[bidx], y_vals[bidx], frac=0.35)
            b_curves[bi] = cb
            bt25, bt50, _, _ = extract_onsets(cb)
            b_t25[bi] = bt25
            b_t50[bi] = bt50

        lo25, hi25 = np.nanpercentile(b_t25, [2.5, 97.5]) if np.isfinite(b_t25).sum() >= 10 else (np.nan, np.nan)
        lo50, hi50 = np.nanpercentile(b_t50, [2.5, 97.5]) if np.isfinite(b_t50).sum() >= 10 else (np.nan, np.nan)
        c_lo, c_hi = np.percentile(b_curves, [2.5, 97.5], axis=0)

        curves_main[fname] = c_main
        curves_boot_ci[fname] = (c_lo, c_hi)
        boot_t25_store[fname] = b_t25

        rows.append({
            "feature": fname,
            "Layer": layer,
            "Direction": direction,
            "curve_amp": round(amp, 4),
            "t_25": round(t25, 3) if np.isfinite(t25) else np.nan,
            "t_25_CI95": f"[{lo25:.3f}, {hi25:.3f}]" if np.isfinite(lo25) else "NA",
            "t_50": round(t50, 3) if np.isfinite(t50) else np.nan,
            "t_50_CI95": f"[{lo50:.3f}, {hi50:.3f}]" if np.isfinite(lo50) else "NA",
            "Spearman_rho": round(float(rho), 4),
            "Spearman_p": float(pval),
            "n_genes_dropped_LFO": n_dropped,
            "LFO_t_25": round(lfo_t25, 3) if np.isfinite(lfo_t25) else np.nan,
            "LFO_Delta": round(lfo_delta, 3) if np.isfinite(lfo_delta) else np.nan,
            "LossScore_vs_DPT_rho": round(rho_dpt, 4),
            "LossScore_vs_scScoreGenes_rho": round(r_sc_loss, 4),
        })

    df_onset = pd.DataFrame(rows).sort_values(["t_25", "t_50"], na_position="last")
    df_onset.to_csv(OUT_DIR / "01a_TwoLayer_Domino_Onset.csv", index=False)
    print("\n" + df_onset[["feature", "Layer", "Direction", "t_25", "t_25_CI95", "t_50", "Spearman_rho", "LFO_t_25", "LFO_Delta"]].to_string(index=False), flush=True)

    # Pairwise ordering probabilities P(t25_A < t25_B) across key nodes
    key_nodes = [
        "Myc_ULM", "Srsf2_ULM", "OXPHOS_CpxI_IV_Mod", "RNA_Splicing_Core_Mod",
        "E2f4_ULM", "Tcf7l2_ULM", "Gli1_ULM", "Rhot1_expr",
        "Camk2a_expr", "Camk2b_expr", "YWHA_14_3_3_Mod",
        "Hdac5_ULM", "Sp4_ULM", "Sin3_Hdac_Mod",
        "Slit2_unspliced", "Slit2_spliced", "Gria1_unspliced", "Sox5_unspliced",
    ]
    key_nodes = [k for k in key_nodes if k in boot_t25_store]
    ord_rows = []
    for i in range(len(key_nodes)):
        for j in range(len(key_nodes)):
            if i == j:
                continue
            a, b = key_nodes[i], key_nodes[j]
            va, vb = boot_t25_store[a], boot_t25_store[b]
            valid = np.isfinite(va) & np.isfinite(vb)
            if valid.sum() >= 20:
                p_lt = float(np.mean(va[valid] < vb[valid]))
                med_diff = float(np.median(vb[valid] - va[valid]))
                ord_rows.append({
                    "Node_A": a, "Node_B": b,
                    "P_t25_A_before_B": round(p_lt, 3),
                    "median_t25_B_minus_A": round(med_diff, 3),
                    "n_valid_boot": int(valid.sum()),
                })
    pd.DataFrame(ord_rows).to_csv(OUT_DIR / "01b_Layer1_vs_Layer2_Ordering_Prob.csv", index=False)

    # ── 5. Publication Figures Fig9A & Fig9B (300 DPI PNG + PDF) ─────────────
    print("[5/5] Generating Fig9A_TwoLayer_Domino_Curves & Fig9B_TwoLayer_Domino_Heatmap...", flush=True)
    plot_fig9a(curves_main, curves_boot_ci, df_onset, loss_pt, groups, rho_dpt)
    plot_fig9b(curves_main, df_onset, loss_pt, groups)
    print(f"DONE 21a_stage9_task1_domino_pseudotime.py in {time.time() - t0:.1f}s!", flush=True)


def norm_curve_01(c: np.ndarray) -> np.ndarray:
    y0, y1 = float(np.mean(c[:6])), float(np.mean(c[-6:]))
    diff = y1 - y0
    if abs(diff) < 1e-8:
        return np.zeros_like(c)
    return (c - y0) / diff


def plot_fig9a(curves_main: dict, curves_ci: dict, df_onset: pd.DataFrame, loss_pt: np.ndarray, groups: np.ndarray, rho_dpt: float) -> None:
    fig = plt.figure(figsize=(18.4, 6.9), facecolor="white")
    gs = gridspec.GridSpec(1, 3, wspace=0.25, left=0.05, right=0.98, top=0.81, bottom=0.18)

    panels = [
        ("Layer1_Core", "A. Layer 1: Cell-Autonomous Core", ["#dc2626", "#ea580c", "#d97706", "#2563eb", "#7c3aed", "#059669", "#0891b2", "#475569"]),
        ("Layer2A_Kinase_14_3_3", "B. Layer 2A: Kinases & 14-3-3 Axis", ["#dc2626", "#2563eb", "#7c3aed", "#059669", "#d97706", "#0891b2"]),
        ("Layer2B_Epigen_Target", "C. Layer 2B: Epigenetics & Nascent RNA", ["#dc2626", "#ea580c", "#7c3aed", "#059669", "#2563eb", "#0891b2", "#be185d", "#65a30d"]),
    ]
    on_idx = df_onset.set_index("feature")
    for pi, (layer_key, ttl, palette) in enumerate(panels):
        ax = fig.add_subplot(gs[0, pi])
        sub = df_onset[df_onset["Layer"] == layer_key].copy()
        # Keep top 7-8 strongest |rho| curves so legend stays crisp and readable
        sub["abs_rho"] = sub["Spearman_rho"].abs()
        sub = sub.sort_values("abs_rho", ascending=False).head(7 if layer_key != "Layer2B_Epigen_Target" else 8)
        sub = sub.sort_values("t_25", na_position="last")
        for idx_c, r in enumerate(sub.itertuples()):
            col = palette[idx_c % len(palette)]
            cm = curves_main[r.feature]
            y0, y1 = float(np.mean(cm[:6])), float(np.mean(cm[-6:]))
            diff = y1 - y0
            if abs(diff) < 1e-8:
                continue
            pn = np.clip((cm - y0) / diff, -0.35, 1.35)
            lo_raw, hi_raw = curves_ci[r.feature]
            p_lo = np.clip((lo_raw - y0) / diff, -0.35, 1.35)
            p_hi = np.clip((hi_raw - y0) / diff, -0.35, 1.35)
            if diff < 0:
                p_lo, p_hi = p_hi, p_lo
            t25_s = f"{r.t_25:.2f}" if pd.notna(r.t_25) else "NA"
            arr = "↑" if r.Direction == "Up" else "↓"
            ax.plot(GRID_T, pn, color=col, lw=2.1, label=f"{r.feature} ({arr}, t25={t25_s})")
            ax.fill_between(GRID_T, p_lo, p_hi, color=col, alpha=0.10)
        ax.axhline(0.25, color="#374151", ls=":", lw=1.0)
        ax.axhline(0.50, color="#6b7280", ls="--", lw=0.9)
        ax.text(0.02, 0.27, "t_25", fontsize=7.5, color="#374151")
        ax.text(0.02, 0.52, "t_50", fontsize=7.5, color="#6b7280")
        ax.set_xlim(0, 1); ax.set_ylim(-0.22, 1.25)
        ax.set_xlabel("loss_pseudotime (WT-like → KO-like)")
        ax.set_ylabel("Normalized Transition Progress (0→1)")
        ax.set_title(ttl, pad=10)
        ax.legend(fontsize=7.3, frameon=True, loc="lower right", facecolor="white", framealpha=0.92)
        ax.grid(alpha=0.18)

    # Bottom mini genotype rug bar showing distribution across pseudotime
    rug_ax = fig.add_axes([0.15, 0.04, 0.70, 0.05])
    for g, col in [("Control_M", "#2563eb"), ("Hete_F", "#eab308"), ("Hemi_M", "#dc2626")]:
        m = groups == g
        if m.sum() > 0:
            rug_ax.hist(loss_pt[m], bins=30, range=(0, 1), density=True, alpha=0.45, color=col, label=f"{g} (n={m.sum()})")
    rug_ax.set_xlim(0, 1); rug_ax.set_yticks([])
    rug_ax.set_xlabel(f"Genotype Density Along Autosomal loss_pseudotime  (Spearman vs Scanpy DPT: ρ = {rho_dpt:.3f})", fontsize=8.4)
    rug_ax.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.48), frameon=False)

    fig.suptitle("Fig 9A: Two-Layer Domino Kinetics Along Thal_Relay_Rnf220 Loss Pseudotime (LOWESS + 200× Bootstrap)", fontsize=14.0, fontweight="bold", y=0.945)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig9A_TwoLayer_Domino_Curves.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def plot_fig9b(curves_main: dict, df_onset: pd.DataFrame, loss_pt: np.ndarray, groups: np.ndarray) -> None:
    df_s = df_onset.dropna(subset=["t_25"]).sort_values(["t_25", "t_50"]).reset_index(drop=True)
    # Build Z-scored smoothed curve matrix
    mat = np.zeros((len(df_s), len(GRID_T)), dtype=np.float64)
    for i, r in df_s.iterrows():
        c = curves_main[r["feature"]]
        sd = np.std(c)
        mat[i] = (c - np.mean(c)) / sd if sd > 1e-8 else 0.0

    fig = plt.figure(figsize=(13.2, max(8.6, len(df_s) * 0.34 + 2.4)), facecolor="white")
    gs = gridspec.GridSpec(2, 2, width_ratios=[0.20, 4.4], height_ratios=[0.55, len(df_s)],
                           wspace=0.03, hspace=0.04, left=0.23, right=0.88, top=0.89, bottom=0.08)

    # Top genotype majority composition strip across 101 bins
    ax_top = fig.add_subplot(gs[0, 1])
    g_col = {"Control_M": np.array([37, 99, 235]) / 255, "Hete_F": np.array([234, 179, 8]) / 255, "Hemi_M": np.array([220, 38, 38]) / 255}
    strip = np.zeros((1, len(GRID_T), 3))
    for k, tk in enumerate(GRID_T):
        win = np.abs(loss_pt - tk) <= 0.05
        if win.sum() == 0:
            strip[0, k] = 0.85
            continue
        rgb = np.zeros(3)
        for gn, gc in g_col.items():
            rgb += (groups[win] == gn).mean() * gc
        strip[0, k] = np.clip(rgb, 0, 1)
    ax_top.imshow(strip, aspect="auto")
    ax_top.set_xticks([]); ax_top.set_yticks([])
    ax_top.set_ylabel("Geno.", fontsize=7.5, rotation=0, labelpad=20, va="center")
    for sp_ in ax_top.spines.values():
        sp_.set_visible(False)

    # Left layer color strip
    layer_col = {"Layer1_Core": "#dc2626", "Layer2A_Kinase_14_3_3": "#d97706", "Layer2B_Epigen_Target": "#2563eb"}
    ax_l = fig.add_subplot(gs[1, 0])
    for i, r in df_s.iterrows():
        ax_l.add_patch(plt.Rectangle((0, i - 0.5), 1, 1, color=layer_col.get(r["Layer"], "#94a3b8"), ec="white", lw=0.6))
    ax_l.set_xlim(0, 1); ax_l.set_ylim(len(df_s) - 0.5, -0.5)
    ax_l.set_xticks([]); ax_l.set_yticks(np.arange(len(df_s)))
    ylabels = [f"{r['feature']} ({'↑' if r['Direction']=='Up' else '↓'}, ρ={r['Spearman_rho']:+.2f})" for _, r in df_s.iterrows()]
    ax_l.set_yticklabels(ylabels, fontsize=8.0, fontweight="bold")
    for sp_ in ax_l.spines.values():
        sp_.set_visible(False)

    # Heatmap sorted by t_25
    ax_hm = fig.add_subplot(gs[1, 1])
    im = ax_hm.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-1.8, vmax=1.8)
    for i, r in df_s.iterrows():
        t25_x = r["t_25"] * (len(GRID_T) - 1)
        ax_hm.scatter([t25_x], [i], marker="D", s=26, color="#facc15", edgecolor="#111827", lw=0.7, zorder=5)
    ax_hm.set_xticks(np.linspace(0, 100, 6))
    ax_hm.set_xticklabels([f"{x:.1f}" for x in np.linspace(0, 1, 6)], fontsize=8.5)
    ax_hm.set_yticks([])
    ax_hm.set_xlabel("loss_pseudotime (0 = WT-like → 1 = KO-like)")

    cax = fig.add_axes([0.90, 0.30, 0.018, 0.36])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Row Z-score\n(Smoothed LOWESS)", fontsize=8.3)

    fig.legend(handles=[
        Patch(fc="#dc2626", label="Layer 1: Cell-Autonomous Core"),
        Patch(fc="#d97706", label="Layer 2A: Kinases / 14-3-3"),
        Patch(fc="#2563eb", label="Layer 2B: Epigenetics / Nascent RNA"),
        plt.Line2D([0], [0], marker="D", color="w", mfc="#facc15", mec="#111827", ms=7, label="t_25 onset"),
        Patch(fc="#2563eb", alpha=0.7, label="Top bar: Ctrl_M"),
        Patch(fc="#eab308", alpha=0.7, label="Hete_F"),
        Patch(fc="#dc2626", alpha=0.7, label="Hemi_M"),
    ], loc="lower center", bbox_to_anchor=(0.54, 0.008), ncol=4, fontsize=7.6, frameon=True, facecolor="#f9fafb")

    fig.suptitle("Fig 9B: Domino Onset Heatmap Sorted by t_25 (Thal_Relay_Rnf220, Autosomal-Only)", fontsize=13.4, fontweight="bold", y=0.95)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig9B_TwoLayer_Domino_Heatmap.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
