"""Query CZ CELLxGENE Census (stable) inside Ubuntu 24.04 VM for human fetal
thalamus / diencephalon ZC4H2 & RNF220 co-expression conservation.

Strictly sparse / chunked low-RAM streaming across ONLY 9 target genes.
Writes verbatim results to /mnt/analysis/results_zc4h2_deep/stage9_final_integration/
(or explicit OUT_DIR passed via env/arg).
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

import cellxgene_census
import numpy as np
import pandas as pd
import scipy.sparse as sp

TARGET_GENES = ["ZC4H2", "RNF220", "TCF7L2", "SLC17A6", "GAD1", "SOX5", "SLIT2", "GRIA1", "CAMK2A"]
OUT_DIR = Path(os.environ.get("CENSUS_OUT_DIR", "/home/ubuntu/census_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)


def is_prenatal_stage(stage: str) -> bool:
    s = str(stage).lower()
    if any(bad in s for bad in ["year-old", "month-old", "day-old", "adolescent", "adult", "child", "infant", "newborn", "elderly"]):
        return False
    return bool(re.search(r"trimester|week post-fertilization|gestational|embryonic|carnegie|fetal|prenatal|pcw", s))


def main() -> None:
    t0 = time.time()
    print("[1/5] Opening CZ CELLxGENE Census (stable)...", flush=True)
    with cellxgene_census.open_soma(census_version="stable") as census:
        info = cellxgene_census.get_census_version_description("stable")
        census_ver = info.get("release_build", "stable")
        print(f"  Census version: {census_ver} | release_date={info.get('release_date', 'NA')}", flush=True)

        human = census["census_data"]["homo_sapiens"]

        # 1. Pull dataset metadata for citation traceability
        ds_df = census["census_info"]["datasets"].read().concat().to_pandas()
        ds_map = ds_df.set_index("dataset_id")[["collection_name", "dataset_title", "citation"]].to_dict("index")

        # 2. Fetch target gene var_joinids
        v_tbl = human.ms["RNA"].var.read(
            value_filter=f"feature_name in {TARGET_GENES}",
            column_names=["soma_joinid", "feature_id", "feature_name"],
        ).concat().to_pandas()
        print("  Found target genes in var:\n", v_tbl[["feature_name", "feature_id", "soma_joinid"]].to_string(index=False), flush=True)
        v_ids = v_tbl["soma_joinid"].tolist()
        v_pos = {int(r.soma_joinid): r.feature_name for r in v_tbl.itertuples()}
        # Deduplicate feature_name if any duplicate Ensembl IDs (rare)
        gene_names = sorted(set(v_tbl["feature_name"].tolist()))
        g_idx = {g: i for i, g in enumerate(gene_names)}

        # 3. Discover ALL normal primary brain obs metadata (fast columnar read)
        print("[2/5] Reading primary normal human brain obs metadata...", flush=True)
        obs_tbl = human.obs.read(
            value_filter="tissue_general == 'brain' and is_primary_data == True and disease == 'normal'",
            column_names=["soma_joinid", "dataset_id", "tissue", "cell_type", "development_stage", "assay"],
        ).concat().to_pandas()
        print(f"  Total primary normal brain cells: {len(obs_tbl):,}", flush=True)

        # Keep prenatal / fetal development stages
        stages_uniq = obs_tbl["development_stage"].astype(str).unique()
        kept_stages = sorted([s for s in stages_uniq if is_prenatal_stage(s)])
        print(f"  Kept {len(kept_stages)} prenatal stage labels (sample): {kept_stages[:10]} ... {kept_stages[-5:]}", flush=True)

        fetal = obs_tbl[obs_tbl["development_stage"].astype(str).isin(kept_stages)].copy()
        print(f"  Filtered prenatal normal human brain cells: {len(fetal):,} across {fetal['dataset_id'].nunique()} datasets", flush=True)

        # Inspect tissues matching thalamus / diencephalon
        t_counts = fetal["tissue"].astype(str).value_counts()
        thal_tissues = [t for t in t_counts.index if re.search(r"thalam|diencephal", t, re.I) and "hypothalam" not in t.lower()]
        print(f"  Fetal brain tissues total={len(t_counts)} | Top 12:\n{t_counts.head(12).to_string()}", flush=True)
        print(f"  Identified thalamus/diencephalon tissues (excl. pure hypothalamus): {[(t, int(t_counts[t])) for t in thal_tissues]}", flush=True)
        # Keep thalamus + also separately track all fetal tissues >= 1000 cells
        fetal["is_thal_dienceph"] = fetal["tissue"].astype(str).isin(thal_tissues)
        n_thal = int(fetal["is_thal_dienceph"].sum())
        print(f"  Total prenatal thalamus/diencephalon cells: {n_thal:,}", flush=True)
        if n_thal == 0:
            # Also include hypothalamus if pure thalamus empty (report honestly!)
            hypo_t = [t for t in t_counts.index if re.search(r"thalam|diencephal", t, re.I)]
            print(f"  [Fallback check] Including hypothalamus matches: {[(t, int(t_counts[t])) for t in hypo_t]}", flush=True)
            fetal["is_thal_dienceph"] = fetal["tissue"].astype(str).isin(hypo_t)

        # Subsample giant non-thalamic regions? Better: stream ALL fetal cells in chunks of 200k joinids (only 9 genes -> tiny!)
        obs_ids = np.sort(fetal["soma_joinid"].values.astype(np.int64))
        joinid_to_row = pd.Series(np.arange(len(fetal), dtype=np.int32), index=fetal["soma_joinid"].values)
        # Accumulate dense float32 matrix of shape (n_fetal, 9) — even for 2M cells that's only 72 MB!
        if len(fetal) > 4_000_000:
            print(f"  >4M prenatal cells ({len(fetal):,}); keeping ALL thalamus/dienceph + up to 50k cells/tissue stratified!", flush=True)
            keep_parts = [fetal[fetal["is_thal_dienceph"]]]
            rng = np.random.default_rng(2026)
            for t, gdf in fetal[~fetal["is_thal_dienceph"]].groupby("tissue"):
                keep_parts.append(gdf.sample(min(len(gdf), 50_000), random_state=2026))
            fetal = pd.concat(keep_parts, ignore_index=True)
            obs_ids = np.sort(fetal["soma_joinid"].values.astype(np.int64))

        fetal = fetal.reset_index(drop=True)
        j2r = dict(zip(fetal["soma_joinid"].values.tolist(), range(len(fetal))))
        X_mat = np.zeros((len(fetal), len(gene_names)), dtype=np.float32)

        print(f"[3/5] Streaming raw counts for {len(gene_names)} genes across {len(fetal):,} prenatal cells...", flush=True)
        X_arr = human.ms["RNA"].X["raw"]
        chunk_sz = 100_000
        for start in range(0, len(obs_ids), chunk_sz):
            sub_ids = obs_ids[start:start + chunk_sz].tolist()
            tbl = X_arr.read(coords=(sub_ids, v_ids)).tables().concat().to_pandas()
            if len(tbl):
                r_idx = np.array([j2r[int(d0)] for d0 in tbl["soma_dim_0"].values], dtype=np.int32)
                c_idx = np.array([g_idx[v_pos[int(d1)]] for d1 in tbl["soma_dim_1"].values], dtype=np.int32)
                np.add.at(X_mat, (r_idx, c_idx), tbl["soma_data"].values.astype(np.float32))
            if (start // chunk_sz) % 5 == 0 or start + chunk_sz >= len(obs_ids):
                print(f"    streamed {min(start + chunk_sz, len(obs_ids)):,}/{len(obs_ids):,} cells ({time.time() - t0:.1f}s)", flush=True)

        # Attach expression columns
        for g, ci in g_idx.items():
            fetal[g] = X_mat[:, ci]

        # Also pull a quick global library-size sanity note (raw counts > 0 detection)
        print("[4/5] Computing region-level & thalamus cell-type co-expression tables...", flush=True)
        def summarize_group(df_in: pd.DataFrame, group_col: str, min_n: int, include_extra: bool) -> pd.DataFrame:
            rows = []
            for key, g in df_in.groupby(group_col, observed=True):
                n = len(g)
                if n < min_n:
                    continue
                zc = g["ZC4H2"].values > 0
                rn = g["RNF220"].values > 0
                dp = zc & rn
                zo = zc & (~rn)
                n_zc = int(zc.sum())
                rec = {
                    group_col: str(key),
                    "n_cells": n,
                    "n_datasets": int(g["dataset_id"].nunique()),
                    "ZC4H2_pct": round(float(zc.mean() * 100.0), 2),
                    "RNF220_pct": round(float(rn.mean() * 100.0), 2),
                    "Double_Pos_pct": round(float(dp.mean() * 100.0), 2),
                    "ZC4H2_only_pct": round(float(zo.mean() * 100.0), 2),
                    "RNF220_pct_within_ZC4H2_pos": round(float(dp.sum() / n_zc * 100.0), 2) if n_zc > 0 else np.nan,
                    "ZC4H2_mean_raw": round(float(g["ZC4H2"].mean()), 4),
                    "RNF220_mean_raw": round(float(g["RNF220"].mean()), 4),
                    "TCF7L2_pct": round(float((g["TCF7L2"].values > 0).mean() * 100.0), 2) if "TCF7L2" in g else np.nan,
                    "SLC17A6_pct": round(float((g["SLC17A6"].values > 0).mean() * 100.0), 2) if "SLC17A6" in g else np.nan,
                    "census_version": census_ver,
                }
                if include_extra:
                    for eg in ["GAD1", "SOX5", "SLIT2", "GRIA1", "CAMK2A"]:
                        if eg in g:
                            rec[f"{eg}_pct"] = round(float((g[eg].values > 0).mean() * 100.0), 2)
                rows.append(rec)
            return pd.DataFrame(rows).sort_values("Double_Pos_pct", ascending=False).reset_index(drop=True)

        reg_df = summarize_group(fetal, "tissue", min_n=1000, include_extra=False)
        thal_sub = fetal[fetal["is_thal_dienceph"]].copy()
        thal_df = summarize_group(thal_sub, "cell_type", min_n=100, include_extra=True)

        # Dataset metadata table for citation traceability
        ds_rows = []
        for did, g in thal_sub.groupby("dataset_id", observed=True):
            meta = ds_map.get(str(did), {})
            stages_s = "; ".join(f"{k}({v})" for k, v in g["development_stage"].astype(str).value_counts().head(5).items())
            ds_rows.append({
                "dataset_id": str(did),
                "n_thal_dienceph_cells": len(g),
                "tissues": "; ".join(sorted(g["tissue"].astype(str).unique())),
                "assays": "; ".join(sorted(g["assay"].astype(str).unique())),
                "top_stages": stages_s,
                "collection_name": str(meta.get("collection_name", "")),
                "dataset_title": str(meta.get("dataset_title", "")),
                "citation": str(meta.get("citation", "")),
                "census_version": census_ver,
            })
        ds_out = pd.DataFrame(ds_rows).sort_values("n_thal_dienceph_cells", ascending=False)

        # Save outputs
        reg_df.to_csv(OUT_DIR / "04c_Human_Fetal_Brain_Region_Coexp.csv", index=False)
        thal_df.to_csv(OUT_DIR / "04c_Human_Fetal_Thalamus_Coexp.csv", index=False)
        ds_out.to_csv(OUT_DIR / "04c_Human_Fetal_Thalamus_Datasets_Meta.csv", index=False)

        print(f"[5/5] DONE in {time.time() - t0:.1f}s!")
        print("\n=== TOP 10 REGIONS ===")
        print(reg_df.head(10).to_string(index=False))
        print("\n=== TOP 15 THALAMUS/DIENCEPHALON CELL TYPES ===")
        print(thal_df.head(15).to_string(index=False))
        print("\n=== THALAMUS DATASETS ===")
        print(ds_out[["dataset_id", "n_thal_dienceph_cells", "collection_name", "dataset_title"]].to_string(index=False))


if __name__ == "__main__":
    main()
