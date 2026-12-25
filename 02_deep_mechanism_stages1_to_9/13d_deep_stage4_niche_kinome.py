"""Deep Mechanistic Pipeline — Stage 4:
Part A: Microenvironment Signaling (LIANA mouseconsensus + batch5 Pseudobulk + Receiver
        Intracellular TF/PROGENy/DEG Cascade — NicheNet-style)
Part B: Live EMBL-EBI AlphaFold Kinome Closed-Loop (372 active Ser/Thr kinases;
        High/Very High Site Trust Score + snRNA-seq expression filter)."""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import scanpy as sc
import liana as li
from scipy import sparse

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

IN_H5AD = Path(r"D:\ZC4H2_Analysis\downstream\04_annotated_all7.h5ad")
GATE1_JSON = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage1_decoupling\Stage1_Gate1_Selected_Targets.json")
S2_TF_CSV = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage2_ptm_epigenetic\Stage2A_Core_TF_PTM_Quadrant.csv")
S2_PW_CSV = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage2_ptm_epigenetic\Stage2A_Core_PROGENy_Pathways.csv")
COLLECTRI_CSV = Path(r"F:\ZC4H2项目\analysis\results\stage6_advanced\resources\collectri_mouse.csv")
S5_B5_L2 = Path(r"F:\ZC4H2项目\analysis\results\stage5_de_enrichment\05_lane_batch_adjusted_L2_hemi_vs_ctrl.csv")
OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage4_niche_kinome")

AFK_API = "https://alphafold.ebi.ac.uk/api"
UNIPROT_API = "https://rest.uniprot.org/uniprotkb/search"

# Baseline canonical reviewed human UniProt IDs for core ZC4H2/RNF220/epigenetic anchors
FIXED_SUBSTRATES = {
    "ZC4H2":  "Q9NQZ6",
    "RNF220": "Q5VTB9",
    "SIN3B":  "O75182",
    "CTNNB1": "P35222",
    "LEF1":   "Q9UJU2",
    "SOX5":   "P35711",
}
PHOSPHODEGRON_KINASES = {"GSK3B", "CSNK1A1", "CSNK1D", "CSNK1E", "CSNK1G1", "CSNK1G2", "CSNK1G3", "CSNK2A1", "CDK1", "CDK5", "MAPK1", "MAPK3"}


def http_get_json(url: str, timeout: int = 25) -> dict | list | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ZC4H2-research-pipeline)"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        print(f"    HTTP {e.code} on {url}", flush=True)
        return None
    except Exception as e:
        print(f"    ERR on {url}: {e}", flush=True)
        return None


def http_post_json(url: str, payload: object, timeout: int = 25) -> dict | None:
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0 (ZC4H2-research-pipeline)"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"    POST ERR on {url}: {e}", flush=True)
        return None


def map_symbol_to_human_uniprot(symbol: str) -> str | None:
    q = urllib.parse.quote(f"gene_exact:{symbol.upper()} AND organism_id:9606 AND reviewed:true")
    url = f"{UNIPROT_API}?query={q}&fields=accession,gene_names,protein_name&size=1&format=json"
    res = http_get_json(url, timeout=15)
    if res and res.get("results"):
        return str(res["results"][0]["primaryAccession"])
    return None


def human_to_mouse_symbol(h_sym: str, var_set: set[str]) -> str | None:
    # Exact title case (e.g. GSK3B -> Gsk3b, CSNK1A1 -> Csnk1a1)
    cand = h_sym.capitalize()
    if cand in var_set:
        return cand
    if h_sym in var_set:
        return h_sym
    # Common kinase symbol aliases (case-insensitive fallback)
    low_map = {v.lower(): v for v in var_set}
    return low_map.get(h_sym.lower(), None)


def run_part_a_microenv(
    adata: sc.AnnData,
    gate1: dict,
    b5_l2: pd.DataFrame,
    tf_all: pd.DataFrame,
    pw_all: pd.DataFrame,
    collectri: pd.DataFrame,
) -> pd.DataFrame:
    print("\n[Part A] Running LIANA NicheNet-style microenvironment cascade...", flush=True)
    top_dep = gate1["top_core_rnf220_dep"]
    top_indep = gate1["top_core_rnf220_indep"]
    top_micro = gate1.get("top_microenv_low_zc4h2", "")
    niche_cts = list(dict.fromkeys([
        top_dep, top_indep, top_micro,
        "ExN_L2_4_IT_Mef2c", "Thal_Relay_Rnf220", "ExN_L2_3_IT", "ExN_L6_CT",
        "Radial_Glia_NSC", "VLMC_Meningeal", "Endothelial_Pericyte", "Microglia_BAM",
    ]))
    niche_cts = [c for c in niche_cts if c and c in adata.obs["celltype_L2"].astype(str).values]
    print(f"  Niche cell types ({len(niche_cts)}): {niche_cts}", flush=True)

    m_mask = adata.obs["group_clean"].isin(["Control_M", "Hemi_M"]).to_numpy()
    ad_n = adata[m_mask & adata.obs["celltype_L2"].astype(str).isin(niche_cts).to_numpy(), :].copy()
    # Keep genes expressed in >= 20 cells for fast LIANA
    n_det = np.asarray((ad_n.X > 0).sum(axis=0)).ravel()
    ad_n = ad_n[:, n_det >= 20].copy()

    res_grp = {}
    for grp in ("Control_M", "Hemi_M"):
        sub = ad_n[ad_n.obs["group_clean"].astype(str) == grp, :].copy()
        print(f"  LIANA rank_aggregate ({grp}, {sub.shape})...", flush=True)
        li.mt.rank_aggregate(
            sub, groupby="celltype_L2", resource_name="mouseconsensus",
            expr_prop=0.10, use_raw=False, verbose=False, n_jobs=4,
        )
        df = sub.uns["liana_res"].copy()
        res_grp[grp] = df

    c_df = res_grp["Control_M"][["source", "target", "ligand_complex", "receptor_complex", "lr_means", "specificity_rank", "magnitude_rank"]].copy()
    h_df = res_grp["Hemi_M"][["source", "target", "ligand_complex", "receptor_complex", "lr_means", "specificity_rank", "magnitude_rank"]].copy()
    mg = c_df.merge(h_df, on=["source", "target", "ligand_complex", "receptor_complex"], how="outer", suffixes=("_Ctrl", "_Hemi"))
    mg["lr_means_Ctrl"] = mg["lr_means_Ctrl"].fillna(0.0)
    mg["lr_means_Hemi"] = mg["lr_means_Hemi"].fillna(0.0)
    mg["delta_lr"] = mg["lr_means_Hemi"] - mg["lr_means_Ctrl"]
    mg["log2FC_lr"] = np.log2((mg["lr_means_Hemi"] + 0.05) / (mg["lr_means_Ctrl"] + 0.05))
    mg["min_spec"] = np.nanmin(np.column_stack([mg["specificity_rank_Ctrl"].fillna(1.0), mg["specificity_rank_Hemi"].fillna(1.0)]), axis=1)

    # Focus on pairs involving top_dep or top_indep as Sender OR Receiver
    core_set = {top_dep, top_indep}
    mg_core = mg[(mg["source"].isin(core_set) | mg["target"].isin(core_set)) & (mg["min_spec"] < 0.05)].copy()

    # Cross-check ligand & receptor against batch5 Pseudobulk edgeR
    b5_idx = b5_l2.drop_duplicates(["celltype", "gene"]).set_index(["celltype", "gene"])
    def b5_look(ct: str, g: str, col: str) -> float:
        g1 = g.split("_")[0]
        return float(b5_idx.loc[(ct, g1), col]) if (ct, g1) in b5_idx.index else np.nan

    mg_core["lig_batch5_logFC"] = [b5_look(r["source"], r["ligand_complex"], "logFC") for _, r in mg_core.iterrows()]
    mg_core["lig_batch5_PValue"] = [b5_look(r["source"], r["ligand_complex"], "PValue") for _, r in mg_core.iterrows()]
    mg_core["lig_batch5_FDR"] = [b5_look(r["source"], r["ligand_complex"], "FDR") for _, r in mg_core.iterrows()]
    mg_core["rec_batch5_logFC"] = [b5_look(r["target"], r["receptor_complex"], "logFC") for _, r in mg_core.iterrows()]
    mg_core["rec_batch5_PValue"] = [b5_look(r["target"], r["receptor_complex"], "PValue") for _, r in mg_core.iterrows()]
    mg_core["rec_batch5_FDR"] = [b5_look(r["target"], r["receptor_complex"], "FDR") for _, r in mg_core.iterrows()]

    mg_core["pseudobulk_verified"] = (
        (mg_core["lig_batch5_FDR"] < 0.05) | (mg_core["rec_batch5_FDR"] < 0.05)
        | (mg_core["lig_batch5_PValue"] < 0.01) | (mg_core["rec_batch5_PValue"] < 0.01)
    )
    mg_core["direction_role"] = np.where(mg_core["source"].isin(core_set), "Core_as_Sender", "Core_as_Receiver")

    # Link to receiver intracellular PTM/top altered TF & top batch5 DEG targets (NicheNet-style proxy)
    top_tfs_map = {}
    tf_clean = tf_all[~tf_all.get("is_collinear_artifact", pd.Series(False, index=tf_all.index)).fillna(False)].copy()
    for ct in core_set:
        t_cand = tf_clean[(tf_clean["cell_type"] == ct) & (tf_clean["mlm_FDR"] < 0.05)].copy()
        t_cand = t_cand.reindex(t_cand["mlm_activity_diff"].abs().sort_values(ascending=False).index)
        top_tfs_map[ct] = t_cand["TF"].head(6).tolist()

    def link_receiver_targets(tgt_ct: str) -> str:
        b5_t = b5_l2[(b5_l2["celltype"] == tgt_ct) & (b5_l2["PValue"] < 0.01)].sort_values("PValue")
        if len(b5_t) == 0:
            return ""
        tfs = top_tfs_map.get(tgt_ct, [])
        if tfs:
            net_tg = set(collectri.loc[collectri["source"].isin(tfs), "target"].astype(str).tolist())
            hits = b5_t[b5_t["gene"].isin(net_tg)]["gene"].head(4).tolist()
            if hits:
                return ";".join(hits)
        return ";".join(b5_t["gene"].head(4).tolist())

    # Cache per target
    rec_cache = {ct: link_receiver_targets(ct) for ct in niche_cts}
    mg_core["receiver_top_DE_targets"] = [rec_cache.get(ct, "") for ct in mg_core["target"]]
    mg_core["receiver_top_altered_TFs"] = [";".join(top_tfs_map.get(ct, [])[:3]) for ct in mg_core["target"]]

    mg_core = mg_core.sort_values(["pseudobulk_verified", "delta_lr"], ascending=[False, True], key=lambda s: s.abs() if s.name == "delta_lr" else s)
    mg_core = mg_core.sort_values(["pseudobulk_verified", "min_spec"], ascending=[False, True]).reset_index(drop=True)
    mg_core.to_csv(OUT_DIR / "Stage4A_LR_to_Target_Microenvironment.csv", index=False, encoding="utf-8-sig")
    print(f"  Saved {len(mg_core)} core L-R pairs ({int(mg_core['pseudobulk_verified'].sum())} Pseudobulk-verified).", flush=True)

    # Render Fig 4: Microenvironment Signaling Bubble Plot + Receiver Intracellular Cascade
    ver = mg_core[mg_core["pseudobulk_verified"]].copy()
    if len(ver) < 12:
        ver = mg_core.head(24).copy()
    # Select top 18 UP/DOWN by |log2FC_lr| * (1 if verified) keeping balance of Sender & Receiver
    ver["abs_eff"] = ver[["lig_batch5_logFC", "rec_batch5_logFC"]].abs().max(axis=1).fillna(0) + ver["delta_lr"].abs()
    top_send = ver[ver["direction_role"] == "Core_as_Sender"].sort_values("abs_eff", ascending=False).head(12)
    top_recv = ver[ver["direction_role"] == "Core_as_Receiver"].sort_values("abs_eff", ascending=False).head(12)
    plot_df = pd.concat([top_send, top_recv], ignore_index=True).drop_duplicates(["source", "target", "ligand_complex", "receptor_complex"])
    plot_df["label"] = plot_df["source"].str[:16] + " → " + plot_df["target"].str[:16] + "  |  " + plot_df["ligand_complex"] + "→" + plot_df["receptor_complex"]
    plot_df = plot_df.sort_values("delta_lr", ascending=True).reset_index(drop=True)

    fig = plt.figure(figsize=(18.5, max(8.6, len(plot_df) * 0.40 + 2.6)), facecolor="white")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.25, 0.90], wspace=0.08,
                           left=0.33, right=0.97, top=0.87, bottom=0.10)

    ax1 = fig.add_subplot(gs[0, 0])
    y = np.arange(len(plot_df))
    dlr = plot_df["delta_lr"].to_numpy()
    cols = ["#dc2626" if v > 0 else "#2563eb" for v in dlr]
    ax1.axvline(0, color="#111111", lw=0.9)
    ax1.barh(y, dlr, height=0.66, color=cols, alpha=0.85, edgecolor="#111111", lw=0.35)
    for ri, r in plot_df.iterrows():
        v = float(r["delta_lr"])
        lf = r["lig_batch5_logFC"]
        tag = f"  L:{lf:+.2f}" if pd.notna(lf) else ""
        rf = r["rec_batch5_logFC"]
        if pd.notna(rf) and (pd.isna(lf) or abs(rf) > abs(lf)):
            tag = f"  R:{rf:+.2f}"
        ax1.text(v + (0.018 if v >= 0 else -0.018), ri, tag, va="center",
                 ha="left" if v >= 0 else "right", fontsize=6.9, fontweight="bold", color="#111827")
    ax1.set_yticks(y); ax1.set_yticklabels(plot_df["label"].tolist(), fontsize=7.6, fontweight="bold")
    xlim = max(float(np.abs(dlr).max()) * 1.42, 0.45)
    ax1.set_xlim(-xlim, xlim)
    ax1.set_xlabel("Δ L–R Interaction Strength (Hemi_M − Control_M, LIANA)", fontsize=9.5, fontweight="bold")
    ax1.set_title("A. Pseudobulk-Verified Microenvironment L–R Rewiring\n(Labels show batch5 ligand/receptor log2FC)", fontsize=11.0, fontweight="bold", pad=8)
    ax1.grid(axis="x", alpha=0.22); ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    # Panel B: Receiver intracellular cascade table graphic (TFs + DE targets)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_ylim(-0.5, len(plot_df) + 0.55); ax2.set_xlim(0, 10); ax2.axis("off")
    ax2.text(0.15, len(plot_df) - 0.15, "Receiver Top Altered TFs  →  Downstream DE Targets (batch5 P<0.01)",
             fontsize=7.6, fontweight="bold", color="#1e3a8a", va="bottom")
    for ri, r in plot_df.iterrows():
        tfs = r["receiver_top_altered_TFs"]
        tgs = r["receiver_top_DE_targets"]
        txt = f"[{tfs}] → {tgs}" if tfs else f"DE targets: {tgs}"
        fc = "#fef2f2" if r["delta_lr"] > 0 else "#eff6ff"
        ax2.add_patch(plt.Rectangle((0.05, ri - 0.34), 9.9, 0.68, facecolor=fc, edgecolor="#cbd5e1", lw=0.5))
        ax2.text(0.22, ri, txt[:68], fontsize=6.7, color="#111827", va="center", ha="left", fontweight="bold")
    ax2.set_title("B. NicheNet-Style Intracellular Cascade\n(CollecTRI TFs → batch5-Verified Targets)", fontsize=11.0, fontweight="bold", pad=8)

    fig.suptitle(f"Fig 4: Microenvironment Signaling & Intracellular Cascade ({top_dep} / {top_indep} Niche)",
                 fontsize=13.8, fontweight="bold", y=0.955)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig4_Microenvironment_Signaling.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    return mg_core


def run_part_b_kinome(adata: sc.AnnData, gate1: dict, tf_all: pd.DataFrame, b5_l2: pd.DataFrame) -> None:
    print("\n[Part B] Running Live EMBL-EBI AlphaFold Kinome Closed-Loop (372 active Ser/Thr kinases)...", flush=True)
    top_dep = gate1["top_core_rnf220_dep"]
    top_indep = gate1["top_core_rnf220_indep"]

    # Build substrate list: fixed anchors + Top 4 PTM TFs from Stage 2 dynamically mapped to human reviewed UniProt
    substrates = dict(FIXED_SUBSTRATES)
    ptm_df = tf_all[tf_all["is_PTM_candidate"] == True].copy()
    ptm_df = ptm_df.reindex(ptm_df["mlm_activity_diff"].abs().sort_values(ascending=False).index)
    for sym in ptm_df["TF"].drop_duplicates().head(10).tolist():
        hs = sym.upper()
        if hs in substrates:
            continue
        acc = map_symbol_to_human_uniprot(hs)
        if acc:
            substrates[hs] = acc
            print(f"  Mapped PTM TF {sym} -> Human Reviewed UniProt {acc}", flush=True)
        if len(substrates) >= 10:
            break

    # Step B1: POST /api/phosphorylation-sites batch query to check coverage
    acc_list = list(substrates.values()) + ["Q68FG0"]  # also check mouse Zc4h2
    post_res = http_post_json(f"{AFK_API}/phosphorylation-sites", acc_list)
    site_counts = {}
    if post_res and "results" in post_res:
        for item in post_res["results"]:
            site_counts[item["accession"]] = int(item.get("count", 0))
    print("  AFK phosphosite coverage:", site_counts, flush=True)

    # Step B2: GET /api/kinase-annotations/{acc}?confidence_threshold=high per substrate
    raw_rows = []
    for sym, acc in substrates.items():
        if site_counts.get(acc, 0) == 0:
            raw_rows.append({
                "substrate_gene": sym, "substrate_uniprot": acc,
                "residue_number": np.nan, "residue_name": "",
                "site_trust_confidence": np.nan, "confidence_classification": "NOT_IN_AFK_V1",
                "kinase_name": "", "kinase_accession": "", "kinase_group": "", "kinase_family": "",
                "afk_score": np.nan, "kinase_rank_at_site": np.nan,
                "note": "No coverage in AlphaFold Kinome v1 API (S131/T173 literature sites noted externally)" if sym == "ZC4H2" else "0 sites in AFK v1",
            })
            continue
        url = f"{AFK_API}/kinase-annotations/{acc}?confidence_threshold=high"
        res = http_get_json(url, timeout=40)
        if not res or "results" not in res:
            continue
        n_hi_sites = 0
        for site_obj in res["results"]:
            conf_cls = str(site_obj.get("confidence_classification", "")).lower()
            if conf_cls not in ("high", "very high"):
                continue
            n_hi_sites += 1
            res_num = site_obj.get("unp_residue_number")
            res_aa = site_obj.get("unp_residue_name", "")
            site_sc = site_obj.get("site_prediction_confidence", np.nan)
            kinases = sorted(site_obj.get("kinases", []), key=lambda k: k.get("score", 0.0), reverse=True)
            for rk, kin in enumerate(kinases[:10], start=1):
                raw_rows.append({
                    "substrate_gene": sym, "substrate_uniprot": acc,
                    "residue_number": res_num, "residue_name": res_aa,
                    "site_trust_confidence": site_sc, "confidence_classification": conf_cls,
                    "kinase_name": str(kin.get("kinase_name", "")),
                    "kinase_accession": str(kin.get("kinase_accession", "")),
                    "kinase_group": str(kin.get("kinase_group", "")),
                    "kinase_family": str(kin.get("kinase_family", "")),
                    "afk_score": float(kin.get("score", np.nan)),
                    "kinase_rank_at_site": rk,
                    "note": "Phosphodegron switch kinase" if str(kin.get("kinase_name", "")).upper() in PHOSPHODEGRON_KINASES else "",
                })
        print(f"  [{sym}/{acc}] kept {n_hi_sites} high/very-high trust sites.", flush=True)
        time.sleep(0.25)

    raw_df = pd.DataFrame(raw_rows)

    # Step B3: Biological Expression Filter in core subtypes (Control_M & Hemi_M)
    var_set = set(adata.var_names.tolist())
    m_dep = (adata.obs["group_clean"].isin(["Control_M", "Hemi_M"]) & (adata.obs["celltype_L2"].astype(str) == top_dep)).to_numpy()
    m_ind = (adata.obs["group_clean"].isin(["Control_M", "Hemi_M"]) & (adata.obs["celltype_L2"].astype(str) == top_indep)).to_numpy()
    m_ctrl_dep = ((adata.obs["group_clean"].astype(str) == "Control_M") & (adata.obs["celltype_L2"].astype(str) == top_dep)).to_numpy()
    m_hemi_dep = ((adata.obs["group_clean"].astype(str) == "Hemi_M") & (adata.obs["celltype_L2"].astype(str) == top_dep)).to_numpy()

    b5_dep = b5_l2[b5_l2["celltype"] == top_dep].drop_duplicates("gene").set_index("gene")
    b5_ind = b5_l2[b5_l2["celltype"] == top_indep].drop_duplicates("gene").set_index("gene")

    uniq_kin = sorted([k for k in raw_df["kinase_name"].dropna().unique() if k])
    kexpr_rows = []
    kexpr_map = {}
    for hk in uniq_kin:
        mg_sym = human_to_mouse_symbol(hk, var_set)
        if mg_sym is None:
            pct_dep, pct_ind, mean_dep_c, mean_dep_h = 0.0, 0.0, 0.0, 0.0
            b5_lfc_d, b5_p_d = np.nan, np.nan
            b5_lfc_i, b5_p_i = np.nan, np.nan
        else:
            gi = adata.var_names.get_loc(mg_sym)
            col = adata.X[:, gi]
            vec = np.asarray(col.todense()).ravel().astype(np.float64) if sparse.issparse(col) else np.asarray(col).ravel().astype(np.float64)
            pct_dep = float((vec[m_dep] > 0).mean() * 100.0)
            pct_ind = float((vec[m_ind] > 0).mean() * 100.0)
            mean_dep_c = float(vec[m_ctrl_dep].mean())
            mean_dep_h = float(vec[m_hemi_dep].mean())
            b5_lfc_d = float(b5_dep.loc[mg_sym, "logFC"]) if mg_sym in b5_dep.index else np.nan
            b5_p_d = float(b5_dep.loc[mg_sym, "PValue"]) if mg_sym in b5_dep.index else np.nan
            b5_lfc_i = float(b5_ind.loc[mg_sym, "logFC"]) if mg_sym in b5_ind.index else np.nan
            b5_p_i = float(b5_ind.loc[mg_sym, "PValue"]) if mg_sym in b5_ind.index else np.nan
        expressed = (pct_dep >= 5.0) or (pct_ind >= 5.0)
        kexpr_map[hk] = (mg_sym or "", pct_dep, pct_ind, expressed)
        kexpr_rows.append({
            "human_kinase": hk, "mouse_ortholog": mg_sym or "NOT_FOUND",
            "pct_expr_dep": round(pct_dep, 2), "pct_expr_indep": round(pct_ind, 2),
            "mean_log1p_dep_Ctrl": round(mean_dep_c, 4), "mean_log1p_dep_Hemi": round(mean_dep_h, 4),
            "batch5_logFC_dep": round(b5_lfc_d, 4) if pd.notna(b5_lfc_d) else np.nan,
            "batch5_PValue_dep": b5_p_d,
            "batch5_logFC_indep": round(b5_lfc_i, 4) if pd.notna(b5_lfc_i) else np.nan,
            "batch5_PValue_indep": b5_p_i,
            "is_phosphodegron_switch": hk.upper() in PHOSPHODEGRON_KINASES,
            "passed_expr_filter_5pct": expressed,
        })

    kexpr_df = pd.DataFrame(kexpr_rows).sort_values("pct_expr_dep", ascending=False)
    kexpr_df.to_csv(OUT_DIR / "Stage4B_Kinase_Expression_Summary.csv", index=False, encoding="utf-8-sig")

    raw_df["mouse_ortholog"] = [kexpr_map.get(k, ("", 0.0, 0.0, False))[0] if k else "" for k in raw_df["kinase_name"]]
    raw_df["pct_expr_dep"] = [round(kexpr_map.get(k, ("", 0.0, 0.0, False))[1], 2) if k else np.nan for k in raw_df["kinase_name"]]
    raw_df["pct_expr_indep"] = [round(kexpr_map.get(k, ("", 0.0, 0.0, False))[2], 2) if k else np.nan for k in raw_df["kinase_name"]]
    raw_df["passed_expr_filter_5pct"] = [kexpr_map.get(k, ("", 0.0, 0.0, False))[3] if k else False for k in raw_df["kinase_name"]]
    raw_df["coverage_note"] = "AlphaFold Kinome v1 covers 372 active Ser/Thr kinases; does NOT cover Tyrosine (Tyr) kinases. CC BY-NC 4.0."
    raw_df.to_csv(OUT_DIR / "Stage4B_AlphaFold_Kinome_Raw_and_Filtered.csv", index=False, encoding="utf-8-sig")

    n_all_k = len(uniq_kin)
    n_pass_k = int(kexpr_df["passed_expr_filter_5pct"].sum()) if len(kexpr_df) else 0
    print(f"  Kinase expression filter: {n_pass_k}/{n_all_k} predicted Ser/Thr kinases expressed >=5% in core subtypes.", flush=True)

    # Render Fig 4B: Substrate x Filtered Expressed Ser/Thr Kinase Heatmap
    flt = raw_df[raw_df["passed_expr_filter_5pct"] == True].copy()
    if len(flt):
        # Aggregate max AFK score & count of high/very-high sites per (substrate, kinase)
        agg = flt.groupby(["substrate_gene", "kinase_name"]).agg(
            max_score=("afk_score", "max"),
            n_sites=("residue_number", "nunique"),
            pct_dep=("pct_expr_dep", "first"),
        ).reset_index()
        # Pick top 22 expressed kinases by total hit count + max_score (always include GSK3B & CSNK1* if present)
        k_rank = agg.groupby("kinase_name").agg(tot_sites=("n_sites", "sum"), best_sc=("max_score", "max")).reset_index()
        k_rank["prio"] = k_rank["kinase_name"].isin(["GSK3B", "CSNK1A1", "CSNK1D", "CSNK1E", "CDK5", "MAPK1", "MAPK3"]).astype(int)
        top_k = k_rank.sort_values(["prio", "tot_sites", "best_sc"], ascending=[False, False, False])["kinase_name"].head(22).tolist()
        sub_ord = [s for s in substrates.keys() if s in agg["substrate_gene"].values]
        mat = agg.pivot_table(index="kinase_name", columns="substrate_gene", values="max_score", aggfunc="max").reindex(index=top_k, columns=sub_ord).fillna(0.0)
        nmat = agg.pivot_table(index="kinase_name", columns="substrate_gene", values="n_sites", aggfunc="sum").reindex(index=top_k, columns=sub_ord).fillna(0).astype(int)

        fig, ax = plt.subplots(figsize=(12.8, 9.6), facecolor="white")
        im = ax.imshow(mat.to_numpy(), aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=max(float(mat.to_numpy().max()), 0.4))
        for ri in range(len(top_k)):
            for ci in range(len(sub_ord)):
                val = float(mat.iat[ri, ci])
                ns = int(nmat.iat[ri, ci])
                if ns > 0:
                    tc = "white" if val > 0.58 * max(float(mat.to_numpy().max()), 0.4) else "#111111"
                    ax.text(ci, ri, f"{val:.2f}\n({ns}s)", ha="center", va="center", fontsize=6.9, fontweight="bold", color=tc)
        ax.set_xticks(range(len(sub_ord))); ax.set_xticklabels([f"{s}\n({substrates[s]})" for s in sub_ord], fontsize=8.5, fontweight="bold", rotation=25, ha="right")
        yl = [f"{k}  [{kexpr_map[k][1]:.0f}% / {kexpr_map[k][2]:.0f}%]" for k in top_k]
        ax.set_yticks(range(len(top_k))); ax.set_yticklabels(yl, fontsize=8.2, fontweight="bold")
        for tl, k in zip(ax.get_yticklabels(), top_k):
            if k in PHOSPHODEGRON_KINASES:
                tl.set_color("#b91c1c")
        cb = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
        cb.set_label("Max AlphaFold Kinome Score (High/Very High Sites)", fontsize=9.0, fontweight="bold")
        ax.set_title(f"Fig 4B: AlphaFold Kinome Ser/Thr Kinase–Substrate Matrix (Expressed ≥5% in Core Subtypes)\n"
                     f"Left labels: [%{top_dep} / %{top_indep}] | Red = Phosphodegron switch kinase | (ns) = High-trust sites",
                     fontsize=11.0, fontweight="bold", pad=12)
        fig.text(0.5, 0.015, "Boundary: AlphaFold Kinome v1 covers 372 active Ser/Thr kinases only (NO Tyrosine kinases). ZC4H2 (Q9NQZ6/Q68FG0) has count=0 in AFK v1 API; literature S131/T173 noted separately.",
                 ha="center", fontsize=7.9, color="#374151")
        fig.tight_layout(rect=[0, 0.03, 1, 0.98])
        for ext in ("png", "pdf"):
            fig.savefig(OUT_DIR / f"Fig4B_AlphaFold_Kinome_ClosedLoop.{ext}", dpi=300, facecolor="white")
        plt.close(fig)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(GATE1_JSON, encoding="utf-8") as fh:
        gate1 = json.load(fh)
    b5_l2 = pd.read_csv(S5_B5_L2)
    tf_all = pd.read_csv(S2_TF_CSV)
    pw_all = pd.read_csv(S2_PW_CSV)
    collectri = pd.read_csv(COLLECTRI_CSV)
    adata = sc.read_h5ad(IN_H5AD)
    assert sparse.issparse(adata.X), "adata.X must remain sparse!"

    run_part_a_microenv(adata, gate1, b5_l2, tf_all, pw_all, collectri)
    run_part_b_kinome(adata, gate1, tf_all, b5_l2)
    print(f"DONE Stage 4 in {(time.time() - t0):.1f}s", flush=True)


if __name__ == "__main__":
    main()
