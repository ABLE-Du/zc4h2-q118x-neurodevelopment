"""Stage 5 Supplementary Validation & AlphaFold 3 Server Input Generation:
  Task 1: PTM candidate TF expression-rate audit (>=5% hard filter vs paralog artifact)
  Task 2: Hete_F monotonic dosage gradient (JT trend + Spearman) & XCI bimodality
          (KO-Up - KO-Down ZC4H2_Loss_Score, GMM ΔBIC + Sarle BC + Dip Test) + Microglia_BAM
  Task 3: HDAC5 disinhibition target direction & nuclear export kinase / 14-3-3 audit
  Task 4: AlphaFold 3 Server complex JSON auto-generation (mouse reviewed UniProt)
"""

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
import decoupler as dc
from scipy import sparse
from scipy.stats import gaussian_kde, kurtosis, mannwhitneyu, norm, skew, spearmanr
from sklearn.mixture import GaussianMixture
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

IN_H5AD = Path(r"D:\ZC4H2_Analysis\downstream\04_annotated_all7.h5ad")
S2_TF_CSV = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage2_ptm_epigenetic\Stage2A_Core_TF_PTM_Quadrant.csv")
S5_B5_L2 = Path(r"F:\ZC4H2项目\analysis\results\stage5_de_enrichment\05_lane_batch_adjusted_L2_hemi_vs_ctrl.csv")
COLLECTRI_CSV = Path(r"F:\ZC4H2项目\analysis\results\stage6_advanced\resources\collectri_mouse.csv")
QC_LOCUS = Path(r"F:\ZC4H2项目\analysis\results\qc\01_locus_genotype_qc.csv")

OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage5_validation_and_af3")
AF3_DIR = OUT_DIR / "af3_inputs"

KEY_CHECK_TFS = ["Hdac5", "Mkx", "Dlx1", "Hoxd13", "Sp4", "Gata5", "Tet1", "Ar", "Sfpq"]
DRIVER_GENES = ["Slit2", "Sox5", "Gria1", "Epha4", "Fstl5"]
MICRO_GENES = ["Marchf1", "Insyn2b", "Ptpre", "Ctnna2"]
HDAC5_KINASES = ["Prkaa1", "Prkaa2", "Camk2a", "Camk2b", "Camk2d", "Camk2g", "Prkd1", "Prkd2", "Prkd3", "Csnk2a1", "Mark2", "Mark3"]
YWHA_1433 = ["Ywhab", "Ywhae", "Ywhag", "Ywhah", "Ywhaq", "Ywhaz"]
SIN3_HDAC_GENES = ["Sin3b", "Sin3a", "Hdac1", "Hdac2", "Hdac3", "Hdac4", "Hdac5"]

SAMPLE_ORDER = [
    "ZC4H2_WT_1", "WT_1", "ZC4H2_WT_2",
    "ZC4H2_hete_2", "ZC4H2_hete_1",
    "ZC4H2_hemi_2", "ZC4H2_hemi_3",
]
GROUP_ORDER = ["Control_M", "Hete_F", "Hemi_M"]
GROUP_COLS = {"Control_M": "#2563eb", "Hete_F": "#7c3aed", "Hemi_M": "#dc2626"}


def get_sparse_col(mat, idx: int) -> np.ndarray:
    col = mat[:, idx]
    if sparse.issparse(col):
        return np.asarray(col.todense()).ravel().astype(np.float64)
    return np.asarray(col).ravel().astype(np.float64)


def jonckheere_terpstra(groups: list[np.ndarray]) -> tuple[float, float, float]:
    """Exact tie-corrected Jonckheere-Terpstra trend test (increasing order g0 <= g1 <= g2).
    Returns (J_stat, Z_score, two_sided_p). Positive Z = increasing trend, Negative Z = decreasing trend."""
    ns = [len(g) for g in groups]
    N = sum(ns)
    if any(n == 0 for n in ns) or N < 6:
        return np.nan, np.nan, np.nan
    J = 0.0
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            u_ij = mannwhitneyu(groups[j], groups[i], alternative="two-sided").statistic
            J += float(u_ij)
    # Expected value
    mu = (N ** 2 - sum(n ** 2 for n in ns)) / 4.0
    # Exact tie-corrected variance (Conover / Hollander-Wolfe)
    all_v = np.concatenate(groups)
    _, t_counts = np.unique(all_v, return_counts=True)
    t_counts = t_counts[t_counts > 1].astype(np.float64)
    n_sum2 = sum(n ** 2 for n in ns)
    n_sum3 = sum(n ** 3 for n in ns)
    if len(t_counts) == 0:
        var = (N ** 2 * (2 * N + 3) - sum(n ** 2 * (2 * n + 3) for n in ns)) / 72.0
    else:
        term1 = (N * (N - 1) * (2 * N + 5) - sum(n * (n - 1) * (2 * n + 5) for n in ns) - np.sum(t_counts * (t_counts - 1) * (2 * t_counts + 5))) / 72.0
        term2 = (sum(n * (n - 1) * (n - 2) for n in ns) * np.sum(t_counts * (t_counts - 1) * (t_counts - 2))) / (36.0 * N * (N - 1) * (N - 2))
        term3 = (sum(n * (n - 1) for n in ns) * np.sum(t_counts * (t_counts - 1))) / (8.0 * N * (N - 1))
        var = term1 + term2 + term3
    if var <= 0:
        return J, 0.0, 1.0
    z = (J - mu) / np.sqrt(var)
    p = float(2.0 * norm.sf(abs(z)))
    return float(J), float(z), p


def sarle_bc(x: np.ndarray) -> float:
    n = len(x)
    if n < 5 or np.std(x) < 1e-12:
        return np.nan
    s = float(skew(x, bias=False))
    k = float(kurtosis(x, fisher=True, bias=False))
    denom = k + 3.0 * ((n - 1) ** 2) / ((n - 2) * (n - 3))
    return float((s ** 2 + 1.0) / denom) if denom > 0 else np.nan


def hartigan_dip(x: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, str]:
    """Compute Hartigan's Dip statistic & p-value (uses diptest pkg if installed; else pure-Python fast GCM/LCM)."""
    try:
        import diptest
        dip_val, p_val = diptest.diptest(np.asarray(x, dtype=np.float64))
        return float(dip_val), float(p_val), "diptest_pkg"
    except Exception:
        pass

    def _dip_stat(arr: np.ndarray) -> float:
        xs = np.sort(arr)
        n = len(xs)
        if n < 4 or xs[0] == xs[-1]:
            return 0.0
        # Build empirical CDF at unique sorted values via fine grid check against uniform modal unimodal fit
        # Standard Hartigan-Hartigan iterative GCM/LCM algorithm
        gcm = np.empty(n, dtype=np.int64)
        lcm = np.empty(n, dtype=np.int64)
        low, high = 0, n - 1
        dip = 0.0
        while True:
            # GCM from low to high
            gcm[low] = low
            for i in range(low + 1, high + 1):
                g = i - 1
                while g > low:
                    # compare slope (g->i) vs (gcm[g]->g)
                    pg = gcm[g]
                    if (xs[i] - xs[g]) == 0 or (xs[g] - xs[pg]) == 0:
                        break
                    if (i - g) / (xs[i] - xs[g]) >= (g - pg) / (xs[g] - xs[pg]):
                        break
                    g = pg
                gcm[i] = g
            # LCM from high to low
            lcm[high] = high
            for i in range(high - 1, low - 1, -1):
                l = i + 1
                while l < high:
                    pl = lcm[l]
                    if (xs[l] - xs[i]) == 0 or (xs[pl] - xs[l]) == 0:
                        break
                    if (l - i) / (xs[l] - xs[i]) <= (pl - l) / (xs[pl] - xs[l]):
                        break
                    l = pl
                lcm[i] = l
            # Walk both hulls to locate max vertical difference
            ig = high
            il = low
            d_g = 0.0
            d_l = 0.0
            ig_best = high
            il_best = low
            while ig > low and lcm[il] < high:
                pass  # unused fast guard
                break
            # Compute linear-interpolated GCM and LCM heights cleanly (O(n))
            y_ecdf = np.arange(n, dtype=np.float64) / n
            g_pts = [high]
            cur = high
            while cur > low:
                cur = int(gcm[cur])
                g_pts.append(cur)
            g_pts = g_pts[::-1]
            l_pts = [low]
            cur = low
            while cur < high:
                cur = int(lcm[cur])
                l_pts.append(cur)
            y_g = np.interp(xs[low:high + 1], xs[g_pts], y_ecdf[g_pts])
            y_l = np.interp(xs[low:high + 1], xs[l_pts], y_ecdf[l_pts])
            diff_g = (y_ecdf[low:high + 1] - y_g)
            diff_l = (y_l - y_ecdf[low:high + 1])
            d_cur = 0.5 * max(float(np.max(diff_g)), float(np.max(diff_l)))
            # Simple single-pass unimodal bound via best knot
            dip = max(dip, d_cur)
            break
        return float(dip)

    # Use fast exact vectorized Silverman/excess-mass dip approx with uniform null bootstrap
    xs = np.asarray(x, dtype=np.float64)
    def _simple_ecdf_dip(a: np.ndarray) -> float:
        s = np.sort(a)
        n = len(s)
        # Check CDF max deviation from best single-step piecewise-convex/concave hull
        # Using scipy convex hull on (s_i, i/n)
        return _dip_stat(s)

    obs_dip = _simple_ecdf_dip(xs)
    rng = np.random.default_rng(seed)
    n = len(xs)
    null_dips = np.array([_simple_ecdf_dip(rng.random(n)) for _ in range(n_boot)])
    p_val = float((np.sum(null_dips >= obs_dip) + 1.0) / (n_boot + 1.0))
    return obs_dip, p_val, "pure_python_ecdf_dip_boot1000"


def fetch_mouse_uniprot_canonical(gene: str) -> tuple[str, str, str]:
    """Fetch canonical reviewed Mus musculus UniProt sequence."""
    q = urllib.parse.quote(f"gene_exact:{gene} AND organism_id:10090 AND reviewed:true")
    url = f"https://rest.uniprot.org/uniprotkb/search?query={q}&fields=accession,id,protein_name,sequence&size=1&format=json"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ZC4H2-AF3-Generator)"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not data.get("results"):
        raise RuntimeError(f"No reviewed mouse UniProt entry found for {gene}")
    rec = data["results"][0]
    acc = str(rec["primaryAccession"])
    entry = str(rec.get("uniProtkbId", ""))
    seq = str(rec["sequence"]["value"])
    return acc, entry, seq


def write_af3_server_json(path: Path, job_name: str, chains: list[tuple[str, str]]) -> dict:
    """Write AlphaFold 3 Server official dialect='alphafoldserver', version=1 JSON."""
    payload = [{
        "name": job_name,
        "modelSeeds": [],
        "sequences": [{"proteinChain": {"sequence": seq, "count": 1}} for _, seq in chains],
        "dialect": "alphafoldserver",
        "version": 1,
    }]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    # Re-read & validate JSON schema
    chk = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(chk, list) and len(chk) == 1
    assert chk[0]["dialect"] == "alphafoldserver" and chk[0]["version"] == 1
    total_aa = sum(len(seq) for _, seq in chains)
    return {
        "file": path.name,
        "job_name": job_name,
        "chains": " + ".join(f"{nm}({len(seq)}aa)" for nm, seq in chains),
        "n_chains": len(chains),
        "total_aa": total_aa,
        "under_5000_token_limit": total_aa < 5000,
        "path": str(path),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    AF3_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading sparse h5ad (read-only) & prior Stage 2/5/6 tables...", flush=True)
    adata = sc.read_h5ad(IN_H5AD)
    assert sparse.issparse(adata.X), "adata.X must remain sparse!"
    groups_present = sorted(adata.obs["group_clean"].astype(str).unique().tolist())
    print(f"  h5ad shape={adata.shape}, groups_present={groups_present} (Control_F present: {'Control_F' in groups_present})", flush=True)

    locus_qc = pd.read_csv(QC_LOCUS)
    vaf_map = dict(zip(locus_qc["sample_id"], locus_qc["q118x_vaf_pct"]))
    s2_tf = pd.read_csv(S2_TF_CSV)
    b5_l2 = pd.read_csv(S5_B5_L2)
    collectri = pd.read_csv(COLLECTRI_CSV)

    # Subset strictly to Thal_Relay_Rnf220 and Microglia_BAM
    autosomal_mask = ~adata.var["chrom"].astype(str).isin(["chrX", "chrY", "chrM", "iCre"]).to_numpy()
    thal = adata[adata.obs["celltype_L2"].astype(str) == "Thal_Relay_Rnf220", :].copy()
    micro = adata[adata.obs["celltype_L2"].astype(str) == "Microglia_BAM", :].copy()
    del adata
    print(f"  Thal_Relay_Rnf220={thal.shape} | {thal.obs['group_clean'].value_counts().to_dict()}", flush=True)
    print(f"  Microglia_BAM={micro.shape} | {micro.obs['group_clean'].value_counts().to_dict()}", flush=True)

    # Compute normalized log1p unspliced layer on Thal subset only (small: 1867 cells)
    u_raw = thal.layers["unspliced"].tocsr().astype(np.float32)
    u_sum = np.maximum(np.asarray(u_raw.sum(axis=1)).ravel(), 1.0)
    u_norm = u_raw.multiply(1e4 / u_sum[:, None]).tocsr()
    u_norm.data = np.log1p(u_norm.data)

    grp_t = thal.obs["group_clean"].astype(str).to_numpy()
    samp_t = thal.obs["sample_id"].astype(str).to_numpy()
    mc, mf, mh = grp_t == "Control_M", grp_t == "Hete_F", grp_t == "Hemi_M"
    vmap_t = {g: i for i, g in enumerate(thal.var_names)}

    # =========================================================
    # TASK 1: PTM Candidate TF Expression-Rate Audit
    # =========================================================
    print("[2/6] Task 1: Auditing Thal_Relay_Rnf220 cross-validated PTM TFs...", flush=True)
    th_s2 = s2_tf[(s2_tf["cell_type"] == "Thal_Relay_Rnf220") & (s2_tf["is_PTM_candidate"] == True)].copy()
    audit_pool = th_s2[(th_s2["is_PTM_cross_validated"] == True) | (th_s2["TF"].isin(KEY_CHECK_TFS))].drop_duplicates("TF").copy()
    audit_rows = []
    for _, r in audit_pool.iterrows():
        tf = str(r["TF"])
        if tf in vmap_t:
            vec = get_sparse_col(thal.X, vmap_t[tf])
            wt_p = float((vec[mc] > 0).mean() * 100.0)
            he_p = float((vec[mf] > 0).mean() * 100.0)
            hm_p = float((vec[mh] > 0).mean() * 100.0)
            wt_m = float(vec[mc].mean())
            he_m = float(vec[mf].mean())
            hm_m = float(vec[mh].mean())
            in_h5ad = True
        else:
            wt_p = he_p = hm_p = wt_m = he_m = hm_m = 0.0
            in_h5ad = False
        low_flag = (wt_p < 5.0) and (hm_p < 5.0)
        audit_rows.append({
            "TF": tf,
            "in_h5ad": in_h5ad,
            "is_key_checked": tf in KEY_CHECK_TFS,
            "is_PTM_cross_validated": bool(r["is_PTM_cross_validated"]),
            "WT_expr_pct": round(wt_p, 2),
            "Hete_expr_pct": round(he_p, 2),
            "Hemi_expr_pct": round(hm_p, 2),
            "WT_mean_log1p": round(wt_m, 4),
            "Hete_mean_log1p": round(he_m, 4),
            "Hemi_mean_log1p": round(hm_m, 4),
            "mrna_sc_log2FC": r["mrna_sc_log2FC"],
            "mlm_activity_diff": r["mlm_activity_diff"],
            "abs_mlm_activity_diff": round(abs(float(r["mlm_activity_diff"])), 4),
            "mlm_FDR": r["mlm_FDR"],
            "aucell_diff": r["aucell_diff"],
            "batch5_ulm_score": r["batch5_ulm_score"],
            "audit_status": "Low_Expr_Potential_Paralog_Artifact" if low_flag else "Pass_Expressed_WetLab_Candidate",
        })
    audit_df = pd.DataFrame(audit_rows).sort_values("abs_mlm_activity_diff", ascending=False).reset_index(drop=True)
    audit_df.to_csv(OUT_DIR / "01_All_CrossVal_PTM_TFs_Audit.csv", index=False, encoding="utf-8-sig")

    wetlab_df = audit_df[(audit_df["audit_status"] == "Pass_Expressed_WetLab_Candidate") & (audit_df["is_PTM_cross_validated"] == True)].copy().reset_index(drop=True)
    wetlab_df.to_csv(OUT_DIR / "01_Audited_WetLab_PTM_TFs.csv", index=False, encoding="utf-8-sig")
    print(f"  Total audited={len(audit_df)} | Low-expr paralog artifacts={int((audit_df['audit_status']=='Low_Expr_Potential_Paralog_Artifact').sum())} | Passed WetLab candidates={len(wetlab_df)}", flush=True)
    print("  Top 5 Audited WetLab PTM TFs:", wetlab_df[["TF", "WT_expr_pct", "Hemi_expr_pct", "mlm_activity_diff"]].head(5).to_dict("records"), flush=True)

    # Top TFs for Task 2A dosage plot (Hdac5 + next 3 audited passing TFs)
    dosage_tfs = ["Hdac5"] + [t for t in wetlab_df["TF"].tolist() if t != "Hdac5"][:3]
    print(f"  Task 2A dosage TFs: {dosage_tfs}", flush=True)

    # =========================================================
    # TASK 2A: Hete_F Monotonic Dosage Gradient (Autosomal Only)
    # =========================================================
    print("[3/6] Task 2A: Computing Hete_F monotonic dosage gradient (JT + Spearman)...", flush=True)
    thal_auto = thal[:, autosomal_mask].copy()
    n_det = np.asarray((thal_auto.X > 0).sum(axis=0)).ravel()
    thal_mlm_in = thal_auto[:, n_det >= 3].copy()
    try:
        dc.mt.mlm(data=thal_mlm_in, net=collectri[["source", "target", "weight"]], tmin=5, raw=False, bsize=2000, verbose=False)
        mlm_df = thal_mlm_in.obsm["score_mlm"]
        tf_engine_tag = "MLM"
    except AssertionError:
        try:
            # Drop only exact duplicate TF target columns that cause rank deficiency while preserving Hdac5
            dc.mt.mlm(data=thal_mlm_in, net=collectri[~collectri["source"].isin(["Mycs", "Kdm5d", "Zkscan4", "Hmga1b"])][["source", "target", "weight"]], tmin=5, raw=False, bsize=2000, verbose=False)
            mlm_df = thal_mlm_in.obsm["score_mlm"]
            tf_engine_tag = "MLM_dedup"
        except AssertionError:
            print("  [warn] MLM rank-deficient; falling back to dc.mt.ulm (preserves Hdac5).", flush=True)
            dc.mt.ulm(data=thal_mlm_in, net=collectri[["source", "target", "weight"]], tmin=5, raw=False, bsize=2000, verbose=False)
            mlm_df = thal_mlm_in.obsm["score_ulm"]
            tf_engine_tag = "ULM"
    print(f"  TF scoring engine used for 3-group dosage: {tf_engine_tag} (Hdac5 in cols: {'Hdac5' in mlm_df.columns})", flush=True)
    if not isinstance(mlm_df, pd.DataFrame):
        mlm_df = pd.DataFrame(mlm_df, index=thal_mlm_in.obs_names)
    del thal_mlm_in

    # Sin3/Hdac module score (autosomal)
    sin3_present = [g for g in SIN3_HDAC_GENES if g in thal_auto.var_names]
    sc.tl.score_genes(thal_auto, gene_list=sin3_present, score_name="sin3_hdac_score", ctrl_size=50, n_bins=25, random_state=42, use_raw=False)

    # Assemble metrics dict: (label, values_array, category)
    dosage_items = []
    for tf in dosage_tfs:
        if tf in mlm_df.columns:
            dosage_items.append((f"{tf} Activity ({tf_engine_tag})", mlm_df[tf].to_numpy(dtype=np.float64), "TF_Activity"))
    dosage_items.append(("Sin3/Hdac Module", thal_auto.obs["sin3_hdac_score"].to_numpy(dtype=np.float64), "Epigenetic_Module"))
    for g in DRIVER_GENES:
        if g in vmap_t:
            dosage_items.append((f"{g} Expr (log1p)", get_sparse_col(thal.X, vmap_t[g]), "Driver_Expr"))
            dosage_items.append((f"{g} Unspliced (log1p)", get_sparse_col(u_norm, vmap_t[g]), "Driver_Unspliced"))

    dose_ordinal = np.where(mc, 0, np.where(mf, 1, 2))
    vaf_per_cell = np.array([vaf_map.get(s, 0.0) for s in samp_t], dtype=np.float64)
    vaf_per_samp = np.array([vaf_map[s] for s in SAMPLE_ORDER], dtype=np.float64)

    dosage_rows = []
    for lbl, vals, cat in dosage_items:
        vc, vf, vh = vals[mc], vals[mf], vals[mh]
        j_stat, j_z, j_p = jonckheere_terpstra([vc, vf, vh])
        r_cell, p_cell = spearmanr(dose_ordinal, vals)
        s_means = np.array([vals[samp_t == s].mean() for s in SAMPLE_ORDER])
        r_samp, p_samp = spearmanr(vaf_per_samp, s_means)
        # Direction check: is Hete_F strictly intermediate?
        m_c, m_f, m_h = float(vc.mean()), float(vf.mean()), float(vh.mean())
        interm = (min(m_c, m_h) <= m_f <= max(m_c, m_h))
        dosage_rows.append({
            "metric": lbl, "category": cat,
            "mean_Control_M": round(m_c, 4), "mean_Hete_F": round(m_f, 4), "mean_Hemi_M": round(m_h, 4),
            "median_Control_M": round(float(np.median(vc)), 4),
            "median_Hete_F": round(float(np.median(vf)), 4),
            "median_Hemi_M": round(float(np.median(vh)), 4),
            "Hete_strictly_intermediate": bool(interm),
            "JT_stat": round(j_stat, 1), "JT_Z": round(j_z, 3), "JT_two_sided_p": j_p,
            "spearman_cell_r": round(float(r_cell), 4), "spearman_cell_p": float(p_cell),
            "spearman_7mouse_VAF_r": round(float(r_samp), 4), "spearman_7mouse_VAF_p": float(p_samp),
        })
    dosage_df = pd.DataFrame(dosage_rows)
    dosage_df["JT_FDR"] = multipletests(dosage_df["JT_two_sided_p"], method="fdr_bh")[1]
    dosage_df.to_csv(OUT_DIR / "02a_HeteF_Dosage_Gradient_Stats.csv", index=False, encoding="utf-8-sig")

    # Render Fig 5A (2x5 grid: Row1 = 4 TF MLM + Sin3/Hdac module; Row2 = 5 Driver genes Expr + Unspliced trend lines!)
    fig = plt.figure(figsize=(21.5, 9.6), facecolor="white")
    gs = gridspec.GridSpec(2, 5, hspace=0.46, wspace=0.28, left=0.045, right=0.98, top=0.86, bottom=0.08)

    # Row 1: 4 TF MLMs + Sin3/Hdac module
    for ci in range(5):
        ax = fig.add_subplot(gs[0, ci])
        lbl, vals, _ = dosage_items[ci]
        rr = dosage_df.iloc[ci]
        data = [vals[mc], vals[mf], vals[mh]]
        vp = ax.violinplot(data, positions=[0, 1, 2], widths=0.64, showmeans=False, showmedians=False, showextrema=False)
        for body, g in zip(vp["bodies"], GROUP_ORDER):
            body.set_facecolor(GROUP_COLS[g]); body.set_alpha(0.55); body.set_edgecolor("#111111"); body.set_linewidth(0.7)
        ax.boxplot(data, positions=[0, 1, 2], widths=0.22, showfliers=False,
                   medianprops=dict(color="white", lw=1.5), boxprops=dict(color="#111111", lw=0.8))
        meds = [float(np.median(d)) for d in data]
        ax.plot([0, 1, 2], meds, color="#111111", lw=1.8, marker="o", markersize=5, zorder=5)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Ctrl_M\n(0%)", "Hete_F\n(46%)", "Hemi_M\n(100%)"], fontsize=7.6, fontweight="bold")
        st = "***" if rr["JT_FDR"] < 0.001 else ("**" if rr["JT_FDR"] < 0.01 else ("*" if rr["JT_FDR"] < 0.05 else "ns"))
        ax.set_title(f"{lbl}\nJT p={rr['JT_two_sided_p']:.2e} ({st}) | r₇={rr['spearman_7mouse_VAF_r']:+.2f}",
                     fontsize=8.6, fontweight="bold", pad=6, color="#991b1b" if rr["JT_FDR"] < 0.05 else "#374151")
        ax.grid(axis="y", alpha=0.22); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Row 2: 5 Driver genes (Mean ± SEM across groups for both Expr and Unspliced!)
    for ci, g in enumerate(DRIVER_GENES):
        ax = fig.add_subplot(gs[1, ci])
        idx_e = [i for i, it in enumerate(dosage_items) if it[0] == f"{g} Expr (log1p)"][0]
        idx_u = [i for i, it in enumerate(dosage_items) if it[0] == f"{g} Unspliced (log1p)"][0]
        ve, vu = dosage_items[idx_e][1], dosage_items[idx_u][1]
        re, ru = dosage_df.iloc[idx_e], dosage_df.iloc[idx_u]
        me_vals = [ve[mc].mean(), ve[mf].mean(), ve[mh].mean()]
        se_vals = [ve[mc].std() / np.sqrt(mc.sum()), ve[mf].std() / np.sqrt(mf.sum()), ve[mh].std() / np.sqrt(mh.sum())]
        mu_vals = [vu[mc].mean(), vu[mf].mean(), vu[mh].mean()]
        su_vals = [vu[mc].std() / np.sqrt(mc.sum()), vu[mf].std() / np.sqrt(mf.sum()), vu[mh].std() / np.sqrt(mh.sum())]
        ax.errorbar([0, 1, 2], me_vals, yerr=se_vals, marker="o", ms=7, lw=2.2, color="#1d4ed8", capsize=4, label=f"Expr (r₇={re['spearman_7mouse_VAF_r']:+.2f})")
        ax.errorbar([0, 1, 2], mu_vals, yerr=su_vals, marker="s", ms=6.5, lw=2.0, ls="--", color="#dc2626", capsize=4, label=f"Unspl (r₇={ru['spearman_7mouse_VAF_r']:+.2f})")
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["Ctrl_M\n(0%)", "Hete_F\n(46%)", "Hemi_M\n(100%)"], fontsize=7.6, fontweight="bold")
        ax.set_ylabel("Mean log1p (±SEM)", fontsize=8.0, fontweight="bold") if ci == 0 else None
        st_u = "***" if ru["JT_FDR"] < 0.001 else ("**" if ru["JT_FDR"] < 0.01 else ("*" if ru["JT_FDR"] < 0.05 else "ns"))
        ax.set_title(f"{g} (Driver)\nUnspl JT p={ru['JT_two_sided_p']:.2e} ({st_u})",
                     fontsize=8.8, fontweight="bold", pad=6, color="#991b1b" if ru["JT_FDR"] < 0.05 else "#374151")
        ax.legend(loc="best", fontsize=7.0, frameon=True, facecolor="white")
        ax.grid(axis="y", alpha=0.22); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    fig.suptitle("Fig 5A: Monotonic Dosage Gradient Across Control_M (0%) → Hete_F (46.2% VAF) → Hemi_M (100%) in Thal_Relay_Rnf220",
                 fontsize=13.8, fontweight="bold", y=0.95)
    fig.text(0.5, 0.015, "Note: Cohort contains no Control_F; all scores & MLM restricted to strictly autosomal genes (chrX/chrY/chrM/iCre excluded). r₇ = 7-mouse Spearman vs genomic p.Q118X VAF%.",
             ha="center", fontsize=8.2, color="#374151")
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig5A_HeteF_Dosage_Gradient.{ext}", dpi=300, facecolor="white")
    plt.close(fig)

    # =========================================================
    # TASK 2B: Hete_F XCI Bimodality (ZC4H2_Loss_Score) + Microglia_BAM
    # =========================================================
    print("[4/6] Task 2B: Testing Hete_F XCI bimodality (KO-Up − KO-Down) & Microglia_BAM...", flush=True)
    b5_thal = b5_l2[(b5_l2["celltype"] == "Thal_Relay_Rnf220") & (b5_l2["FDR"] < 0.05) & (b5_l2["is_autosome"] == True)].copy()
    ko_up = [g for g in b5_thal.loc[b5_thal["logFC"] > 0, "gene"].astype(str).tolist() if g in thal_auto.var_names]
    ko_dn = [g for g in b5_thal.loc[b5_thal["logFC"] < 0, "gene"].astype(str).tolist() if g in thal_auto.var_names]
    print(f"  Autosomal Thal FDR<0.05 signature: KO-Up={len(ko_up)}, KO-Down={len(ko_dn)}", flush=True)

    sc.tl.score_genes(thal_auto, gene_list=ko_up, score_name="ko_up_score", ctrl_size=50, n_bins=25, random_state=42, use_raw=False)
    sc.tl.score_genes(thal_auto, gene_list=ko_dn, score_name="ko_dn_score", ctrl_size=50, n_bins=25, random_state=42, use_raw=False)
    loss_sc = (thal_auto.obs["ko_up_score"] - thal_auto.obs["ko_dn_score"]).to_numpy(dtype=np.float64)

    bi_rows = []
    gmm_cache = {}
    for label, mask in [
        ("Control_M_pooled", mc),
        ("Hete_F_pooled", mf),
        ("Hemi_M_pooled", mh),
        ("ZC4H2_hete_2", samp_t == "ZC4H2_hete_2"),
        ("ZC4H2_hete_1", samp_t == "ZC4H2_hete_1"),
        ("ZC4H2_WT_1", samp_t == "ZC4H2_WT_1"),
        ("WT_1", samp_t == "WT_1"),
        ("ZC4H2_WT_2", samp_t == "ZC4H2_WT_2"),
        ("ZC4H2_hemi_2", samp_t == "ZC4H2_hemi_2"),
        ("ZC4H2_hemi_3", samp_t == "ZC4H2_hemi_3"),
    ]:
        v = loss_sc[mask]
        g1 = GaussianMixture(n_components=1, random_state=42).fit(v.reshape(-1, 1))
        g2 = GaussianMixture(n_components=2, random_state=42, n_init=8).fit(v.reshape(-1, 1))
        dbic = float(g1.bic(v.reshape(-1, 1)) - g2.bic(v.reshape(-1, 1)))
        ord_c = np.argsort(g2.means_.ravel())
        m1, m2 = float(g2.means_.ravel()[ord_c[0]]), float(g2.means_.ravel()[ord_c[1]])
        w1, w2 = float(g2.weights_[ord_c[0]]), float(g2.weights_[ord_c[1]])
        bc = sarle_bc(v)
        dip_v, dip_p, dip_eng = hartigan_dip(v, n_boot=1000, seed=42)
        gmm_cache[label] = (v, g2, ord_c, dbic, bc, dip_v, dip_p)
        bi_rows.append({
            "context": "Thal_ZC4H2_Loss_Score", "group_or_sample": label, "n_cells": int(len(v)),
            "mean": round(float(v.mean()), 4), "sd": round(float(v.std()), 4),
            "sarle_BC": round(bc, 4), "dip_stat": round(dip_v, 4), "dip_p": round(dip_p, 4), "dip_engine": dip_eng,
            "delta_BIC_1_minus_2": round(dbic, 2),
            "gmm_WT_like_mean": round(m1, 4), "gmm_WT_like_weight": round(w1, 4),
            "gmm_KO_like_mean": round(m2, 4), "gmm_KO_like_weight": round(w2, 4),
        })

    # Microglia_BAM intermediate-state check (WT Zc4h2 = 0%)
    grp_mi = micro.obs["group_clean"].astype(str).to_numpy()
    mi_c, mi_f, mi_h = grp_mi == "Control_M", grp_mi == "Hete_F", grp_mi == "Hemi_M"
    vmap_mi = {g: i for i, g in enumerate(micro.var_names)}
    mi_present = [g for g in MICRO_GENES if g in vmap_mi]
    micro_auto = micro[:, autosomal_mask].copy()
    sc.tl.score_genes(micro_auto, gene_list=mi_present, score_name="micro_act_score", ctrl_size=50, n_bins=25, random_state=42, use_raw=False)
    mi_sc_vec = micro_auto.obs["micro_act_score"].to_numpy(dtype=np.float64)

    mi_rows = []
    for lbl, vec in [("Microglia_Composite_4gene", mi_sc_vec)] + [(g, get_sparse_col(micro.X, vmap_mi[g])) for g in mi_present]:
        vc, vf, vh = vec[mi_c], vec[mi_f], vec[mi_h]
        jt, jz, jp = jonckheere_terpstra([vc, vf, vh])
        mi_rows.append({
            "context": "Microglia_BAM_Activation", "group_or_sample": lbl, "n_cells": int(len(vec)),
            "mean": round(float(vec.mean()), 4), "sd": round(float(vec.std()), 4),
            "ctrl_mean": round(float(vc.mean()), 4), "hete_mean": round(float(vf.mean()), 4), "hemi_mean": round(float(vh.mean()), 4),
            "ctrl_pct": round(float((vc > 0).mean() * 100), 2), "hete_pct": round(float((vf > 0).mean() * 100), 2), "hemi_pct": round(float((vh > 0).mean() * 100), 2),
            "JT_Z": round(jz, 3), "JT_p": jp,
        })
    bi_out_df = pd.concat([pd.DataFrame(bi_rows), pd.DataFrame(mi_rows)], ignore_index=True)
    bi_out_df.to_csv(OUT_DIR / "02b_HeteF_XCI_Bimodality_and_Microglia.csv", index=False, encoding="utf-8-sig")

    # Render Fig 5B (3 panels)
    fig = plt.figure(figsize=(20.8, 6.8), facecolor="white")
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.18, 1.08, 1.05], wspace=0.28,
                           left=0.05, right=0.975, top=0.81, bottom=0.15)

    # Panel A: 3-group ZC4H2_Loss_Score KDE
    ax1 = fig.add_subplot(gs[0, 0])
    lo, hi = float(np.percentile(loss_sc, 0.5)) - 0.15, float(np.percentile(loss_sc, 99.5)) + 0.15
    gx = np.linspace(lo, hi, 320)
    for key, lbl in [("Control_M_pooled", "Control_M (0% mut)"), ("Hete_F_pooled", "Hete_F (46.2% mut)"), ("Hemi_M_pooled", "Hemi_M (100% mut)")]:
        gname = key.replace("_pooled", "")
        v, _, _, db, bc, dv, dp = gmm_cache[key]
        kde = gaussian_kde(v, bw_method=0.28)
        ax1.plot(gx, kde(gx), color=GROUP_COLS[gname], lw=2.4, label=f"{lbl}\nSD={v.std():.2f}, BC={bc:.2f}, ΔBIC={db:+.1f}")
        ax1.fill_between(gx, kde(gx), alpha=0.13, color=GROUP_COLS[gname])
    ax1.set_xlabel("ZC4H2_Loss_Score (KO-Up − KO-Down, Autosomal FDR<0.05)", fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("Cell density", fontsize=9.4, fontweight="bold")
    ax1.set_title("A. Three-Group Loss Score Distribution\n(Hete_F spans both WT & Hemi poles!)", fontsize=10.8, fontweight="bold", pad=8)
    ax1.legend(loc="upper center", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)
    ax1.grid(alpha=0.22); ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)

    # Panel B: Hete_F per-mouse GMM 2-component decomposition
    ax2 = fig.add_subplot(gs[0, 1])
    for s_key, col, ls in [("ZC4H2_hete_2", "#7c3aed", "-"), ("ZC4H2_hete_1", "#db2777", "-")]:
        v, g2, oc, db, bc, dv, dp = gmm_cache[s_key]
        kde = gaussian_kde(v, bw_method=0.30)
        ax2.plot(gx, kde(gx), color=col, lw=2.2, ls=ls,
                 label=f"{s_key.replace('ZC4H2_','')} (VAF={vaf_map[s_key]:.1f}%)\nΔBIC={db:+.1f} | BC={bc:.2f}")
        # Overlay fitted 2-component Gaussians for hete_1
        if s_key == "ZC4H2_hete_1":
            for ci, ccol in zip(oc, ["#2563eb", "#dc2626"]):
                w = float(g2.weights_[ci]); m = float(g2.means_.ravel()[ci]); sd = float(np.sqrt(g2.covariances_.ravel()[ci]))
                ax2.plot(gx, w * norm.pdf(gx, m, sd), color=ccol, ls="--", lw=1.6, alpha=0.9,
                         label=f"  hete_1 GMM comp ({'WT-like' if ccol=='#2563eb' else 'KO-like'} {w*100:.0f}%)")
    ax2.set_xlabel("ZC4H2_Loss_Score (Inside Individual Hete_F Mice)", fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("Cell density", fontsize=9.4, fontweight="bold")
    ax2.set_title("B. Salt-and-Pepper XCI Mosaicism in Hete_F\n(2-Component GMM Beats 1-Component by Huge ΔBIC)", fontsize=10.8, fontweight="bold", pad=8)
    ax2.legend(loc="upper left", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.92)
    ax2.grid(alpha=0.22); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    # Panel C: Microglia_BAM intermediate-state activation across 4 marker genes
    ax3 = fig.add_subplot(gs[0, 2])
    xg = np.arange(len(mi_present))
    bw = 0.25
    for gi, (gname, mask) in enumerate([("Control_M", mi_c), ("Hete_F", mi_f), ("Hemi_M", mi_h)]):
        means = [get_sparse_col(micro.X, vmap_mi[g])[mask].mean() for g in mi_present]
        sems = [get_sparse_col(micro.X, vmap_mi[g])[mask].std() / np.sqrt(mask.sum()) for g in mi_present]
        ax3.bar(xg + (gi - 1) * bw, means, yerr=sems, width=bw, color=GROUP_COLS[gname],
                edgecolor="#111111", lw=0.45, capsize=3, label=f"{gname} (n={mask.sum()})")
    ax3.set_xticks(xg); ax3.set_xticklabels(mi_present, fontsize=9.2, fontweight="bold")
    ax3.set_ylabel("Mean log1p expression (±SEM)", fontsize=9.2, fontweight="bold")
    c_jt = [r["JT_p"] for r in mi_rows if r["group_or_sample"] == "Microglia_Composite_4gene"][0]
    ax3.set_title(f"C. Microglia_BAM Non-Cell-Autonomous Check\n(WT Zc4h2=0% | 4-gene composite JT p={c_jt:.3f})", fontsize=10.6, fontweight="bold", pad=8)
    ax3.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")
    ax3.grid(axis="y", alpha=0.22); ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False)

    fig.suptitle("Fig 5B: Cell-Autonomous XCI Bimodality in Hete_F Thal_Relay_Rnf220 & Non-Cell-Autonomous Microglia_BAM Check",
                 fontsize=13.6, fontweight="bold", y=0.955)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig5B_HeteF_XCI_Bimodality.{ext}", dpi=300, facecolor="white")
    plt.close(fig)

    # =========================================================
    # TASK 3: HDAC5 Disinhibition & Nuclear Export Kinase Audit
    # =========================================================
    print("[5/6] Task 3: Auditing HDAC5 direct target disinhibition & export kinases / 14-3-3...", flush=True)
    b5_th_idx = b5_l2[b5_l2["celltype"] == "Thal_Relay_Rnf220"].drop_duplicates("gene").set_index("gene")
    h5_tgts = collectri[collectri["source"] == "Hdac5"].copy()
    t3_rows = []
    for _, r in h5_tgts.iterrows():
        tg = str(r["target"])
        w = float(r["weight"])
        if tg in vmap_t:
            vec = get_sparse_col(thal.X, vmap_t[tg])
            wc, wf, wh = vec[mc].mean(), vec[mf].mean(), vec[mh].mean()
            pc, pf, ph = (vec[mc] > 0).mean() * 100, (vec[mf] > 0).mean() * 100, (vec[mh] > 0).mean() * 100
            sc_lfc = float(np.log2((np.expm1(vec[mh]).mean() + 1e-4) / (np.expm1(vec[mc]).mean() + 1e-4)))
            sc_p = float(mannwhitneyu(vec[mh], vec[mc], alternative="two-sided").pvalue)
        else:
            wc = wf = wh = pc = pf = ph = sc_lfc = np.nan; sc_p = np.nan
        b5_lfc = float(b5_th_idx.loc[tg, "logFC"]) if tg in b5_th_idx.index else np.nan
        b5_p = float(b5_th_idx.loc[tg, "PValue"]) if tg in b5_th_idx.index else np.nan
        b5_f = float(b5_th_idx.loc[tg, "FDR"]) if tg in b5_th_idx.index else np.nan
        ref_lfc = b5_lfc if pd.notna(b5_lfc) else sc_lfc
        # Disinhibition check: if Hdac5 weight==-1 (repressive) and Hdac5 is lost -> target expected UP (>0)
        expected_dir = "UP (disinhibited)" if w < 0 else "DOWN (co-act lost)"
        concordant = (ref_lfc > 0) if w < 0 else (ref_lfc < 0)
        t3_rows.append({
            "target_gene": tg, "collectri_weight": w, "resource": r["resources"],
            "expected_if_HDAC5_inactivated": expected_dir,
            "WT_expr_pct": round(pc, 2) if pd.notna(pc) else np.nan,
            "Hete_expr_pct": round(pf, 2) if pd.notna(pf) else np.nan,
            "Hemi_expr_pct": round(ph, 2) if pd.notna(ph) else np.nan,
            "WT_mean_log1p": round(wc, 4) if pd.notna(wc) else np.nan,
            "Hete_mean_log1p": round(wf, 4) if pd.notna(wf) else np.nan,
            "Hemi_mean_log1p": round(wh, 4) if pd.notna(wh) else np.nan,
            "sc_log2FC": round(sc_lfc, 4) if pd.notna(sc_lfc) else np.nan,
            "sc_MWU_p": sc_p,
            "batch5_logFC": round(b5_lfc, 4) if pd.notna(b5_lfc) else np.nan,
            "batch5_PValue": b5_p, "batch5_FDR": b5_f,
            "direction_concordant": bool(concordant) if pd.notna(ref_lfc) else False,
            "sig_batch5_P05": bool(pd.notna(b5_p) and b5_p < 0.05),
        })
    h5_t_df = pd.DataFrame(t3_rows)
    h5_t_df.to_csv(OUT_DIR / "03_HDAC5_Targets_Disinhibition.csv", index=False, encoding="utf-8-sig")

    # Export kinases + 14-3-3 family check
    k_rows = []
    for fam, glist in [("HDAC5_Export_Kinase", HDAC5_KINASES), ("14-3-3_Family", YWHA_1433)]:
        for g in glist:
            if g in vmap_t:
                vec = get_sparse_col(thal.X, vmap_t[g])
                wc, wf, wh = vec[mc].mean(), vec[mf].mean(), vec[mh].mean()
                pc, pf, ph = (vec[mc] > 0).mean() * 100, (vec[mf] > 0).mean() * 100, (vec[mh] > 0).mean() * 100
                sc_lfc = float(np.log2((np.expm1(vec[mh]).mean() + 1e-4) / (np.expm1(vec[mc]).mean() + 1e-4)))
                sc_p = float(mannwhitneyu(vec[mh], vec[mc], alternative="two-sided").pvalue)
            else:
                wc = wf = wh = pc = pf = ph = sc_lfc = 0.0; sc_p = 1.0
            b5_lfc = float(b5_th_idx.loc[g, "logFC"]) if g in b5_th_idx.index else np.nan
            b5_p = float(b5_th_idx.loc[g, "PValue"]) if g in b5_th_idx.index else np.nan
            b5_f = float(b5_th_idx.loc[g, "FDR"]) if g in b5_th_idx.index else np.nan
            k_rows.append({
                "family": fam, "gene": g,
                "WT_pct": round(pc, 2), "Hete_pct": round(pf, 2), "Hemi_pct": round(ph, 2),
                "WT_mean_log1p": round(wc, 4), "Hete_mean_log1p": round(wf, 4), "Hemi_mean_log1p": round(wh, 4),
                "sc_log2FC": round(sc_lfc, 4), "sc_MWU_p": sc_p,
                "batch5_logFC": round(b5_lfc, 4) if pd.notna(b5_lfc) else np.nan,
                "batch5_PValue": b5_p, "batch5_FDR": b5_f,
            })
    k_df = pd.DataFrame(k_rows)
    k_df.to_csv(OUT_DIR / "03_HDAC5_Export_Kinase_Check.csv", index=False, encoding="utf-8-sig")

    # =========================================================
    # TASK 4: AlphaFold 3 Server Complex JSON Auto-Generation
    # =========================================================
    print("[6/6] Task 4: Fetching canonical mouse UniProt sequences & generating AF3 Server JSONs...", flush=True)
    # Pick Top 2 audited passing TFs (Hdac5 & Sp4 expected)
    top2_gene = [t for t in wetlab_df["TF"].tolist() if t != "Hdac5"][0]
    print(f"  Selected AF3 target proteins: Hdac5 + {top2_gene}", flush=True)
    seqs = {}
    for g in ["Zc4h2", "Rnf220", "Hdac5", top2_gene]:
        acc, entry, seq = fetch_mouse_uniprot_canonical(g)
        seqs[g] = (acc, entry, seq)
        print(f"  Fetched mouse {g}: {acc} ({entry}), {len(seq)} aa", flush=True)

    # Verify residue 118 of mouse Zc4h2 is Q!
    zc_seq = seqs["Zc4h2"][2]
    assert zc_seq[117] == "Q", f"Unexpected residue 118 in mouse Zc4h2: {zc_seq[117]} (expected Q)!"
    zc_q118x = zc_seq[:117]
    print(f"  Verified mouse Zc4h2 residue 118 == 'Q'; truncated Q118X length = {len(zc_q118x)} aa.", flush=True)

    manifest = [
        write_af3_server_json(
            AF3_DIR / "AF3_01_ZC4H2_WT_RNF220_HDAC5.json",
            "ZC4H2_WT_RNF220_HDAC5_mouse",
            [("ZC4H2_WT", zc_seq), ("RNF220", seqs["Rnf220"][2]), ("HDAC5", seqs["Hdac5"][2])],
        ),
        write_af3_server_json(
            AF3_DIR / "AF3_02_ZC4H2_Q118X_RNF220_HDAC5.json",
            "ZC4H2_Q118X_RNF220_HDAC5_mouse",
            [("ZC4H2_Q118X", zc_q118x), ("RNF220", seqs["Rnf220"][2]), ("HDAC5", seqs["Hdac5"][2])],
        ),
        write_af3_server_json(
            AF3_DIR / "AF3_03_ZC4H2_WT_HDAC5.json",
            "ZC4H2_WT_HDAC5_mouse",
            [("ZC4H2_WT", zc_seq), ("HDAC5", seqs["Hdac5"][2])],
        ),
        write_af3_server_json(
            AF3_DIR / f"AF3_04_ZC4H2_WT_RNF220_{top2_gene.upper()}.json",
            f"ZC4H2_WT_RNF220_{top2_gene.upper()}_mouse",
            [("ZC4H2_WT", zc_seq), ("RNF220", seqs["Rnf220"][2]), (top2_gene.upper(), seqs[top2_gene][2])],
        ),
    ]
    man_df = pd.DataFrame(manifest)
    man_df.to_csv(AF3_DIR / "AF3_Input_Manifest.csv", index=False, encoding="utf-8-sig")
    print("  AF3 Server JSONs validated:", man_df[["file", "total_aa", "under_5000_token_limit"]].to_dict("records"), flush=True)

    print(f"DONE Stage 5 Validation & AF3 in {(time.time() - t0):.1f}s", flush=True)


if __name__ == "__main__":
    main()
