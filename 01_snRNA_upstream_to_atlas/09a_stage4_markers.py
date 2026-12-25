"""Stage 4A: Marker discovery & canonical E18.5 mouse brain marker profiling
across all 49 leiden_0.8 clusters."""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc


IN_H5AD = Path(r"D:\ZC4H2_Analysis\downstream\03_integrated_all7.h5ad")
OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results\stage4_annotation")

CANONICAL_MARKERS = [
    # Excitatory / glutamatergic / cortical / diencephalic / midbrain / cerebellar
    "Slc17a7", "Slc17a6", "Neurod6", "Satb2", "Cux2", "Rorb", "Bcl11b", "Fezf2",
    "Tbr1", "Foxp2", "Reln", "Trp73", "Eomes", "Neurog2", "Prox1", "Tcf7l2",
    "Gbx2", "Lhx2", "Lhx9", "Shox2", "Barhl1", "Barhl2", "Atoh1", "Ebf1", "Ebf3",
    "Onecut2", "Phox2b", "Lmx1a", "Lmx1b", "Pitx2", "Otp", "Sim1", "Pou4f1",
    # GABAergic / inhibitory / MSN / MGE / CGE / Purkinje / monoaminergic
    "Gad1", "Gad2", "Slc32a1", "Dlx1", "Dlx2", "Dlx5", "Dlx6", "Sp8", "Sp9",
    "Meis2", "Six3", "Isl1", "Drd1", "Drd2", "Penk", "Foxp1", "Lhx6", "Sst",
    "Npy", "Maf", "Nr2f2", "Lamp5", "Vip", "Pax2", "Tfap2b", "Ptf1a", "Skor2",
    "Calb1", "Th", "Slc6a3", "Tph2", "Chat", "Nkx2-1", "Lhx8",
    # Progenitors / radial glia / cycling / ependymal
    "Pax6", "Sox2", "Hes5", "Fabp7", "Slc1a3", "Vim", "Nes", "Mki67", "Top2a",
    "Foxj1", "Otx2",
    # Astrocytes
    "Aqp4", "Aldh1l1", "Aldoc", "Gja1", "S100b", "Gfap", "Slc1a2", "Fgfr3",
    # Oligodendrocyte lineage
    "Pdgfra", "Cspg4", "Olig1", "Olig2", "Sox10", "Bcas1", "Mbp", "Plp1",
    # Microglia / macrophages / immune
    "P2ry12", "Cx3cr1", "Tmem119", "C1qa", "Csf1r", "Hexb", "Mrc1", "F13a1", "Ptprc",
    # Vascular / VLMC / choroid / erythroid
    "Cldn5", "Flt1", "Pecam1", "Pdgfrb", "Rgs5", "Vtn",
    "Col1a1", "Col1a2", "Dcn", "Lum", "Ptgds", "Slc6a13",
    "Ttr", "Folr1", "Prlr", "Hba-a1", "Hbb-bs",
]

NOISE_PAT = re.compile(r"^(Gm\d|mt-|Rp[sl]\d)|Rik$")


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[1/4] Loading {IN_H5AD}...", flush=True)
    adata = sc.read_h5ad(IN_H5AD)

    cl_order = sorted(adata.obs["leiden_primary"].astype(str).unique(), key=lambda x: int(x))
    adata.obs["leiden_primary"] = pd.Categorical(
        adata.obs["leiden_primary"].astype(str), categories=cl_order, ordered=True
    )
    print(f"  shape={adata.shape}, n_clusters={len(cl_order)}", flush=True)

    print("[2/4] Running Wilcoxon rank_genes_groups (pts=True)...", flush=True)
    sc.tl.rank_genes_groups(
        adata,
        groupby="leiden_primary",
        method="wilcoxon",
        pts=True,
        use_raw=False,
        key_added="rank_genes_leiden08",
    )

    # Export full positive markers table
    print("[3/4] Extracting positive marker table...", flush=True)
    rows = []
    for cl in cl_order:
        df_c = sc.get.rank_genes_groups_df(adata, group=cl, key="rank_genes_leiden08")
        df_c = df_c.rename(columns={
            "names": "gene",
            "scores": "score",
            "logfoldchanges": "avg_log2FC",
            "pvals": "p_val",
            "pvals_adj": "p_val_adj",
            "pct_nz_group": "pct.1",
            "pct_nz_reference": "pct.2",
        })
        df_c["cluster"] = cl
        df_c["pct_diff"] = df_c["pct.1"] - df_c["pct.2"]
        df_pos = df_c[(df_c["p_val_adj"] < 0.05) & (df_c["avg_log2FC"] > 0.25)].copy()
        rows.append(df_pos[["cluster", "gene", "avg_log2FC", "pct.1", "pct.2", "pct_diff", "score", "p_val", "p_val_adj"]])

    all_markers = pd.concat(rows, axis=0, ignore_index=True)
    all_csv = OUT_DIR / "all_markers_leiden08.csv"
    all_markers.to_csv(all_csv, index=False, encoding="utf-8-sig")
    print(f"  Saved {all_csv} ({len(all_markers):,} marker rows)", flush=True)

    # Pre-extract canonical marker matrix (dense n_cells x n_markers) for fast per-cluster stats
    print("[4/4] Building 49-cluster diagnostic & canonical marker summary...", flush=True)
    present_canon = [g for g in CANONICAL_MARKERS if g in adata.var_names]
    missing_canon = [g for g in CANONICAL_MARKERS if g not in adata.var_names]
    print(f"  Canonical markers present: {len(present_canon)}/{len(CANONICAL_MARKERS)} (missing: {missing_canon})", flush=True)
    canon_X = adata[:, present_canon].X
    if hasattr(canon_X, "toarray"):
        canon_X = canon_X.toarray()
    else:
        canon_X = np.asarray(canon_X)

    has_zc4h2 = "Zc4h2" in adata.var_names
    if has_zc4h2:
        zc_expr = adata[:, "Zc4h2"].X
        zc_expr = zc_expr.toarray().ravel() if hasattr(zc_expr, "toarray") else np.asarray(zc_expr).ravel()

    sum_rows = []
    n_tot = adata.n_obs
    for cl in cl_order:
        mk = (adata.obs["leiden_primary"] == cl).to_numpy()
        obs_c = adata.obs.loc[mk]
        n_c = int(mk.sum())

        df_m = all_markers[all_markers["cluster"] == cl]
        top10_score = df_m.sort_values("score", ascending=False)["gene"].head(10).tolist()

        df_named = df_m[(~df_m["gene"].apply(lambda g: bool(NOISE_PAT.search(str(g))))) & (df_m["p_val_adj"] < 0.01) & (df_m["avg_log2FC"] > 0.5)]
        top10_named_score = df_named.assign(rk=df_named["score"] * np.maximum(df_named["pct_diff"], 0.05)).sort_values("rk", ascending=False)["gene"].head(10).tolist()
        top10_spec = df_named.sort_values("pct_diff", ascending=False)["gene"].head(10).tolist()

        sub_c = canon_X[mk, :]
        means = sub_c.mean(axis=0)
        pcts = (sub_c > 0).mean(axis=0) * 100.0
        canon_hits = []
        for gi, gname in enumerate(present_canon):
            if pcts[gi] >= 15.0 or means[gi] >= 0.3:
                canon_hits.append((means[gi], f"{gname}:{means[gi]:.2f}({pcts[gi]:.0f}%)"))
        canon_hits.sort(key=lambda x: x[0], reverse=True)
        canon_str = "; ".join(s for _, s in canon_hits[:25])

        sum_rows.append({
            "cluster": cl,
            "n_cells": n_c,
            "pct_total": round(100.0 * n_c / n_tot, 2),
            "n_Control_M": int((obs_c["group_clean"] == "Control_M").sum()),
            "n_Hemi_M": int((obs_c["group_clean"] == "Hemi_M").sum()),
            "n_Hete_F": int((obs_c["group_clean"] == "Hete_F").sum()),
            "median_umi": int(round(obs_c["total_counts"].median())),
            "median_genes": int(round(obs_c["n_genes_by_counts"].median())),
            "median_mt_pct": round(float(obs_c["pct_counts_mt"].median()), 3),
            "pct_prolif_S_G2M": round(100.0 * obs_c["phase"].isin(["S", "G2M"]).mean(), 1),
            "Zc4h2_pct": round(100.0 * float((zc_expr[mk] > 0).mean()), 1) if has_zc4h2 else 0.0,
            "top10_score_markers": ",".join(top10_score),
            "top10_named_specific": ",".join(top10_named_score),
            "top10_specific_markers": ",".join(top10_spec),
            "canonical_markers": canon_str,
        })

    sum_df = pd.DataFrame(sum_rows)
    sum_csv = OUT_DIR / "04_cluster_marker_summary.csv"
    sum_df.to_csv(sum_csv, index=False, encoding="utf-8-sig")
    print(f"  Saved {sum_csv} ({len(sum_df)} clusters) in {(time.time()-t0):.1f}s", flush=True)


if __name__ == "__main__":
    main()
