"""Stage 5A: Export CellBender-cleaned pseudobulk count matrices (whole-brain, L1, L2),
sample & gene metadata, key X/Y/Zc4h2/iCre/Rnf220 summaries, and cell-level Wilcoxon
same-sex reference DE per Level-1 lineage."""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


IN_H5AD = Path(r"D:\ZC4H2_Analysis\downstream\04_annotated_all7.h5ad")
OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results\stage5_de_enrichment")
PB_DIR = OUT_DIR / "pseudobulk_inputs"

SAMPLE_ORDER = [
    "ZC4H2_WT_1",
    "WT_1",
    "ZC4H2_WT_2",
    "ZC4H2_hemi_2",
    "ZC4H2_hemi_3",
    "ZC4H2_hete_1",
    "ZC4H2_hete_2",
]
MALE_SAMPLES = ["ZC4H2_WT_1", "WT_1", "ZC4H2_WT_2", "ZC4H2_hemi_2", "ZC4H2_hemi_3"]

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

FOCUS_GENES = ["Zc4h2", "Xist", "Tsix", "Eif2s3y", "Uty", "Kdm5d", "iCre", "Rnf220"]
AUTOSOMES = {f"chr{i}" for i in range(1, 20)} | {str(i) for i in range(1, 20)}


def map_control_sub(row: pd.Series) -> str:
    s = str(row["sample_id"])
    if s == "ZC4H2_WT_1":
        return "wt_y"
    if s == "WT_1":
        return "fl_y_WT1"
    if s == "ZC4H2_WT_2":
        return "fl_y_WT2"
    return str(row["group_clean"])


def aggregate_counts(counts_csr: sparse.csr_matrix, group_labels: np.ndarray, col_order: list[str]) -> tuple[np.ndarray, dict[str, int], np.ndarray]:
    """Fast exact pseudobulk sum using sparse indicator matrix multiplication."""
    col_to_idx = {c: i for i, c in enumerate(col_order)}
    valid_mask = np.isin(group_labels, col_order)
    rows = np.flatnonzero(valid_mask)
    cols = np.array([col_to_idx[g] for g in group_labels[valid_mask]], dtype=np.int32)
    data = np.ones(len(rows), dtype=np.float64)
    # Indicator shape: (n_groups, n_cells)
    G = sparse.csr_matrix((data, (cols, rows)), shape=(len(col_order), counts_csr.shape[0]))
    # Summed shape: (n_groups, n_genes) -> transpose to (n_genes, n_groups)
    summed = (G @ counts_csr).toarray()
    summed_int = np.rint(summed).astype(np.int64).T
    n_cells_map = {c: int(np.sum(group_labels == c)) for c in col_order}
    total_umi = summed_int.sum(axis=0)
    return summed_int, n_cells_map, total_umi


def main() -> None:
    t0 = time.time()
    PB_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[1/5] Loading {IN_H5AD}...", flush=True)
    adata = sc.read_h5ad(IN_H5AD)
    assert adata.X is not None and adata.X.shape == adata.shape, "adata.X is missing!"
    assert "counts" in adata.layers, "Missing CellBender 'counts' layer!"
    print(f"  shape={adata.shape}, layers={list(adata.layers.keys())}", flush=True)
    print(f"  var cols={list(adata.var.columns)}", flush=True)

    counts = adata.layers["counts"]
    if not sparse.isspmatrix_csr(counts):
        counts = sparse.csr_matrix(counts)
    else:
        counts = counts.tocsr()

    # Check exactness of rounding CellBender counts
    sample_diff = np.abs(counts.data[:10000] - np.rint(counts.data[:10000])).max()
    print(f"  max |counts - round(counts)| (first 10k nnz) = {sample_diff:.6f}", flush=True)

    genes = adata.var_names.astype(str).tolist()
    obs = adata.obs.copy()
    obs["sample_id_str"] = obs["sample_id"].astype(str)
    obs["L1_str"] = obs["celltype_L1"].astype(str)
    obs["L2_str"] = obs["celltype_L2"].astype(str)

    # Sample-level metadata lookup
    samp_info = obs[["sample_id_str", "group_clean", "genotype", "sex", "cre_status", "lane_batch"]].drop_duplicates()
    samp_info = samp_info.rename(columns={"sample_id_str": "sample_id"}).set_index("sample_id")

    # Step 2: Export gene metadata
    print("[2/5] Exporting gene_metadata.csv...", flush=True)
    gene_ids = adata.var["gene_ids"].astype(str).tolist() if "gene_ids" in adata.var.columns else genes
    chroms = adata.var["chrom"].astype(str).tolist() if "chrom" in adata.var.columns else ["unknown"] * len(genes)
    gene_meta = pd.DataFrame({
        "gene": genes,
        "gene_id": gene_ids,
        "chrom": chroms,
    })
    gene_meta["is_sex_chr"] = gene_meta["chrom"].isin(["chrX", "chrY", "X", "Y"])
    gene_meta["is_autosome"] = gene_meta["chrom"].isin(AUTOSOMES)
    gene_meta["is_mt"] = gene_meta["chrom"].isin(["chrM", "MT"]) | gene_meta["gene"].str.match(r"^mt-")
    gene_meta["is_icre"] = gene_meta["gene"].isin(["iCre"])
    gene_meta["is_ribo"] = gene_meta["gene"].str.match(r"^Rp[sl]\d")
    gene_meta.to_csv(PB_DIR / "gene_metadata.csv", index=False, encoding="utf-8")
    print(
        f"  genes={len(gene_meta):,}, autosome={int(gene_meta['is_autosome'].sum()):,}, "
        f"sex_chr={int(gene_meta['is_sex_chr'].sum()):,}, mt={int(gene_meta['is_mt'].sum()):,}, "
        f"iCre={int(gene_meta['is_icre'].sum())}, ribo={int(gene_meta['is_ribo'].sum()):,}",
        flush=True,
    )

    # Step 3: Aggregate WholeBrain, L1, L2 pseudobulk matrices
    print("[3/5] Aggregating pseudobulk count matrices (wholebrain, L1, L2)...", flush=True)
    meta_rows = []

    # Whole brain (7 columns)
    wb_mat, wb_nc, wb_umi = aggregate_counts(counts, obs["sample_id_str"].to_numpy(), SAMPLE_ORDER)
    wb_df = pd.DataFrame(wb_mat, index=genes, columns=SAMPLE_ORDER)
    wb_df.index.name = "gene"
    wb_df.to_csv(PB_DIR / "pb_counts_wholebrain.csv", encoding="utf-8")
    for idx_c, s in enumerate(SAMPLE_ORDER):
        si = samp_info.loc[s]
        row = {
            "pb_id": s, "level": "WholeBrain", "sample_id": s,
            "group_clean": si["group_clean"], "genotype": si["genotype"],
            "sex": si["sex"], "cre_status": si["cre_status"],
            "lane_batch": si["lane_batch"], "celltype": "WholeBrain",
            "n_cells": wb_nc[s], "total_umi": int(wb_umi[idx_c]),
        }
        row["control_sub"] = map_control_sub(pd.Series(row))
        meta_rows.append(row)
    print(f"  pb_counts_wholebrain.csv: {wb_df.shape}", flush=True)

    # Level-1 (12 * 7 = 84 columns)
    l1_labels = (obs["sample_id_str"] + "__" + obs["L1_str"]).to_numpy()
    l1_cols = [f"{s}__{ct}" for ct in L1_ORDER for s in SAMPLE_ORDER]
    l1_mat, l1_nc, l1_umi = aggregate_counts(counts, l1_labels, l1_cols)
    l1_df = pd.DataFrame(l1_mat, index=genes, columns=l1_cols)
    l1_df.index.name = "gene"
    l1_df.to_csv(PB_DIR / "pb_counts_L1.csv", encoding="utf-8")
    for idx_c, pbid in enumerate(l1_cols):
        s, ct = pbid.split("__", 1)
        si = samp_info.loc[s]
        row = {
            "pb_id": pbid, "level": "L1", "sample_id": s,
            "group_clean": si["group_clean"], "genotype": si["genotype"],
            "sex": si["sex"], "cre_status": si["cre_status"],
            "lane_batch": si["lane_batch"], "celltype": ct,
            "n_cells": l1_nc[pbid], "total_umi": int(l1_umi[idx_c]),
        }
        row["control_sub"] = map_control_sub(pd.Series(row))
        meta_rows.append(row)
    print(f"  pb_counts_L1.csv: {l1_df.shape}", flush=True)

    # Level-2 (min_male >= 45 across all 5 male samples)
    ct_l2 = pd.crosstab(obs["L2_str"], obs["sample_id_str"]).reindex(columns=SAMPLE_ORDER, fill_value=0)
    min_male = ct_l2[MALE_SAMPLES].min(axis=1)
    l2_keep = sorted(min_male[min_male >= 45].index.tolist())
    print(f"  L2 subtypes passing min_male >= 45: {len(l2_keep)} / {len(ct_l2)}", flush=True)
    assert len(l2_keep) == 31, f"Expected 31 L2 subtypes with min_male >= 45, got {len(l2_keep)}"

    l2_labels = (obs["sample_id_str"] + "__" + obs["L2_str"]).to_numpy()
    l2_cols = [f"{s}__{ct}" for ct in l2_keep for s in SAMPLE_ORDER]
    l2_mat, l2_nc, l2_umi = aggregate_counts(counts, l2_labels, l2_cols)
    l2_df = pd.DataFrame(l2_mat, index=genes, columns=l2_cols)
    l2_df.index.name = "gene"
    l2_df.to_csv(PB_DIR / "pb_counts_L2.csv", encoding="utf-8")
    for idx_c, pbid in enumerate(l2_cols):
        s, ct = pbid.split("__", 1)
        si = samp_info.loc[s]
        row = {
            "pb_id": pbid, "level": "L2", "sample_id": s,
            "group_clean": si["group_clean"], "genotype": si["genotype"],
            "sex": si["sex"], "cre_status": si["cre_status"],
            "lane_batch": si["lane_batch"], "celltype": ct,
            "n_cells": l2_nc[pbid], "total_umi": int(l2_umi[idx_c]),
        }
        row["control_sub"] = map_control_sub(pd.Series(row))
        meta_rows.append(row)
    print(f"  pb_counts_L2.csv: {l2_df.shape}", flush=True)

    pb_meta_df = pd.DataFrame(meta_rows)
    pb_meta_df.to_csv(PB_DIR / "pb_sample_meta.csv", index=False, encoding="utf-8")
    print(f"  pb_sample_meta.csv: {pb_meta_df.shape}", flush=True)

    # Step 4: Export Zc4h2 / Xist / Tsix / Y-chr / iCre / Rnf220 summary across samples & L1
    print("[4/5] Exporting 05_zc4h2_xist_icre_by_sample_L1.csv...", flush=True)
    focus_present = [g for g in FOCUS_GENES if g in adata.var_names]
    missing_focus = [g for g in FOCUS_GENES if g not in adata.var_names]
    print(f"  Focus genes present: {focus_present} (missing: {missing_focus})", flush=True)

    X_focus = adata[:, focus_present].X
    X_focus = X_focus.toarray() if sparse.issparse(X_focus) else np.asarray(X_focus)
    C_focus = adata[:, focus_present].layers["counts"]
    C_focus = C_focus.toarray() if sparse.issparse(C_focus) else np.asarray(C_focus)

    l1_umi_map = dict(zip(l1_cols, l1_umi))
    wb_umi_map = dict(zip(SAMPLE_ORDER, wb_umi))

    focus_rows = []
    # WholeBrain rows
    for s in SAMPLE_ORDER:
        mk = (obs["sample_id_str"] == s).to_numpy()
        tot_u = max(int(wb_umi_map[s]), 1)
        si = samp_info.loc[s]
        for gi, g in enumerate(focus_present):
            vals_x = X_focus[mk, gi]
            vals_c = C_focus[mk, gi]
            scnt = float(vals_c.sum())
            focus_rows.append({
                "level": "WholeBrain",
                "celltype": "WholeBrain",
                "sample_id": s,
                "group_clean": si["group_clean"],
                "genotype": si["genotype"],
                "sex": si["sex"],
                "n_cells": int(mk.sum()),
                "gene": g,
                "pct_detected": round(100.0 * float((vals_c > 0).mean()), 3),
                "mean_log1p": round(float(vals_x.mean()), 5),
                "sum_counts": int(round(scnt)),
                "cpm": round(1e6 * scnt / tot_u, 4),
            })
    # L1 rows
    for ct in L1_ORDER:
        for s in SAMPLE_ORDER:
            mk = ((obs["sample_id_str"] == s) & (obs["L1_str"] == ct)).to_numpy()
            pbid = f"{s}__{ct}"
            tot_u = max(int(l1_umi_map[pbid]), 1)
            si = samp_info.loc[s]
            for gi, g in enumerate(focus_present):
                vals_x = X_focus[mk, gi]
                vals_c = C_focus[mk, gi]
                scnt = float(vals_c.sum())
                focus_rows.append({
                    "level": "L1",
                    "celltype": ct,
                    "sample_id": s,
                    "group_clean": si["group_clean"],
                    "genotype": si["genotype"],
                    "sex": si["sex"],
                    "n_cells": int(mk.sum()),
                    "gene": g,
                    "pct_detected": round(100.0 * float((vals_c > 0).mean()), 3),
                    "mean_log1p": round(float(vals_x.mean()), 5),
                    "sum_counts": int(round(scnt)),
                    "cpm": round(1e6 * scnt / tot_u, 4),
                })
    focus_df = pd.DataFrame(focus_rows)
    focus_df.to_csv(OUT_DIR / "05_zc4h2_xist_icre_by_sample_L1.csv", index=False, encoding="utf-8-sig")

    # Step 5: Cell-level Wilcoxon reference DE (Hemi_M vs Control_M, same-sex ONLY)
    print("[5/5] Computing cell-level Wilcoxon reference DE (Hemi_M vs Control_M) per L1...", flush=True)
    wil_rows = []
    for ct in L1_ORDER:
        sub_mk = (obs["L1_str"] == ct) & (obs["group_clean"].isin(["Control_M", "Hemi_M"]))
        sub = adata[sub_mk, :].copy()
        sub.obs["group_clean"] = pd.Categorical(
            sub.obs["group_clean"].astype(str), categories=["Control_M", "Hemi_M"], ordered=False
        )
        sc.tl.rank_genes_groups(
            sub,
            groupby="group_clean",
            groups=["Hemi_M"],
            reference="Control_M",
            method="wilcoxon",
            pts=True,
            use_raw=False,
            key_added="wil_hemi_vs_ctrl",
        )
        df_w = sc.get.rank_genes_groups_df(sub, group="Hemi_M", key="wil_hemi_vs_ctrl")
        df_w = df_w.rename(columns={
            "names": "gene",
            "scores": "score",
            "logfoldchanges": "avg_log2FC",
            "pvals": "p_val",
            "pvals_adj": "p_val_adj",
            "pct_nz_group": "pct.1_Hemi_M",
            "pct_nz_reference": "pct.2_Control_M",
        })
        df_w = df_w[(df_w["p_val_adj"] < 0.05) & (df_w["avg_log2FC"].abs() > 0.25)].copy()
        df_w.insert(0, "celltype", ct)
        df_w["note"] = "cell_level_wilcoxon_reference_only"
        wil_rows.append(df_w)
        print(
            f"  {ct:24s}: n_ctrl={int((sub.obs['group_clean']=='Control_M').sum()):4d}, "
            f"n_hemi={int((sub.obs['group_clean']=='Hemi_M').sum()):4d}, "
            f"wilcoxon_DEGs={len(df_w):4d}",
            flush=True,
        )
    wil_df = pd.concat(wil_rows, axis=0, ignore_index=True)
    wil_csv = OUT_DIR / "05_wilcoxon_reference_L1_hemi_vs_ctrl.csv"
    wil_df.to_csv(wil_csv, index=False, encoding="utf-8-sig")
    print(f"Saved {wil_csv} ({len(wil_df):,} rows)", flush=True)
    print(f"DONE Stage 5A in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
