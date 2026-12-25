"""Stage 11 Step 2: Background-Controlled GO/KEGG/Reactome ORA, 4-Model Meta-GSEA,
STRING v12.5 PPI Network, CytoHubba 5-Metric Hub Scoring & Louvain Functional Modules.

Output: F:\\ZC4H2项目\\analysis\\results_zc4h2_deep\\stage11_four_model_reproducibility\\
"""

from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path

import gseapy as gp
import networkx as nx
import numpy as np
import pandas as pd
import requests
from scipy.stats import norm

warnings.filterwarnings("ignore")

ROOT = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep")
OUT = ROOT / "stage11_four_model_reproducibility"
CACHE = OUT / "cache_gmt"
CYTO = OUT / "cytoscape"
CACHE.mkdir(parents=True, exist_ok=True)
CYTO.mkdir(parents=True, exist_ok=True)

STRING_BASE = "https://string-db.org/api/json"
CALLER = "zc4h2_stage11"


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    fdr = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return fdr
    pv = p[ok]
    order = np.argsort(pv)
    m = len(pv)
    res = np.empty(m, dtype=float)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, pv[order[i]] * m / (i + 1))
        res[order[i]] = val
        prev = val
    fdr[ok] = res
    return fdr


def load_or_fetch_library(lib_name: str) -> dict[str, list[str]]:
    fp = CACHE / f"{lib_name}.json"
    if fp.exists() and fp.stat().st_size > 1000:
        return json.loads(fp.read_text(encoding="utf-8"))
    print(f"  Fetching Enrichr library: {lib_name} ...", flush=True)
    lib = gp.get_library(name=lib_name, organism="Human")
    fp.write_text(json.dumps(lib), encoding="utf-8")
    return lib


def run_ora(gene_list: list[str], bg_list: list[str], libs: dict[str, dict], set_name: str) -> pd.DataFrame:
    genes = sorted(set(gene_list) & set(bg_list))
    if len(genes) < 5:
        return pd.DataFrame()
    all_res = []
    for lib_name, gdict in libs.items():
        try:
            enr = gp.enrich(
                gene_list=genes,
                gene_sets=gdict,
                background=bg_list,
                outdir=None,
                no_plot=True,
                verbose=False,
            )
            df = enr.results.copy()
            if df is None or len(df) == 0:
                continue
            df.insert(0, "GeneSet_Tier", set_name)
            df.insert(1, "Library", lib_name)
            df["n_query_in_bg"] = len(genes)
            df["n_background"] = len(bg_list)
            # Parse Overlap "k/M" into Count and GeneRatio
            counts = []
            ratios = []
            for ov in df["Overlap"].astype(str):
                if "/" in ov:
                    k, M = ov.split("/", 1)
                    counts.append(int(k))
                    ratios.append(int(k) / max(len(genes), 1))
                else:
                    counts.append(np.nan)
                    ratios.append(np.nan)
            df["Count"] = counts
            df["GeneRatio"] = ratios
            all_res.append(df)
        except Exception as e:
            print(f"    [WARN] ORA {set_name} / {lib_name} failed: {e}", flush=True)
    return pd.concat(all_res, ignore_index=True) if all_res else pd.DataFrame()


def string_post(endpoint: str, payload: dict, retries: int = 3):
    url = f"{STRING_BASE}/{endpoint}"
    last_err = None
    for att in range(retries):
        try:
            r = requests.post(url, data=payload, timeout=90)
            if r.status_code == 200:
                return r.json()
            last_err = f"HTTP {r.status_code}: {r.text[:200]}"
        except Exception as e:
            last_err = repr(e)
        time.sleep(2 + att * 2)
    raise RuntimeError(f"STRING {endpoint} failed: {last_err}")


def compute_mcc(G: nx.Graph) -> dict[str, float]:
    """Exact CytoHubba Maximal Clique Centrality (MCC):
    For each node v, sum (|C| - 1)! over all maximal cliques C containing v (capped at |C|-1 <= 10 for overflow safety).
    Isolated nodes / degree-0 get 0.
    """
    mcc = {n: 0.0 for n in G.nodes()}
    # Cap clique enumeration guard for ultra-dense graphs
    for i, c in enumerate(nx.find_cliques(G)):
        k = len(c) - 1
        if k <= 0:
            continue
        w = float(math.factorial(min(k, 10)))
        for node in c:
            mcc[node] += w
        if i > 200000:
            break
    return mcc


def short_term(t: str, max_len: int = 58) -> str:
    # Strip trailing "(GO:xxxxxxx)" or "R-HSA-xxxx" noise for concise display
    import re
    s = re.sub(r"\s*\(GO:\d+\)\s*$", "", str(t))
    s = re.sub(r"\s+R-HSA-\d+\s*$", "", s)
    return s if len(s) <= max_len else s[: max_len - 1] + "…"


def main() -> None:
    t0 = time.time()
    print("=== Stage 11 Step 2: GO / KEGG / Reactome / Meta-GSEA / STRING v12.5 PPI ===", flush=True)

    master = pd.read_csv(OUT / "01_FourModel_Master_Gene_Matrix.csv").set_index("human_gene")
    tierA = pd.read_csv(OUT / "02a_TierA_Strict_Replicated_Genes.csv").set_index("human_gene")
    tierB = pd.read_csv(OUT / "02b_TierB_Expanded_Conserved_Genes.csv").set_index("human_gene")
    tierC = pd.read_csv(OUT / "02c_TierC_PanBrain_Conserved_Genes.csv").set_index("human_gene")
    bg_thal = pd.read_csv(OUT / "00c_BG_Autosomal_M1_Thal.csv")["gene"].astype(str).tolist()
    bg_wb = pd.read_csv(OUT / "00c_BG_Autosomal_M1_WB.csv")["gene"].astype(str).tolist()

    # 1. Load & cache Enrichr libraries
    print("[1/5] Loading Enrichr human libraries (local cache)...", flush=True)
    lib_names = [
        "GO_Biological_Process_2023",
        "GO_Cellular_Component_2023",
        "GO_Molecular_Function_2023",
        "KEGG_2021_Human",
        "Reactome_2022",
    ]
    libs = {ln: load_or_fetch_library(ln) for ln in lib_names}

    # 2. Background-controlled ORA across all tiers
    print("[2/5] Running custom-background GO / KEGG / Reactome ORA...", flush=True)
    query_defs = [
        ("TierA_All", tierA.index.tolist(), bg_thal),
        ("TierA_Up", tierA[tierA["m1_thal_lfc"] > 0].index.tolist(), bg_thal),
        ("TierA_Down", tierA[tierA["m1_thal_lfc"] < 0].index.tolist(), bg_thal),
        ("TierA_CrossSpecies", tierA[tierA["cross_species_fdr05_wt4"]].index.tolist(), bg_thal),
        ("TierB_Core_ge2", tierB[tierB["is_TierB_Core_ge2_P05"]].index.tolist(), bg_thal),
        ("TierB_All", tierB.index.tolist(), bg_thal),
        ("TierB_Up", tierB[tierB["m1_thal_lfc"] > 0].index.tolist(), bg_thal),
        ("TierB_Down", tierB[tierB["m1_thal_lfc"] < 0].index.tolist(), bg_thal),
        ("TierC_PanBrain_All", tierC.index.tolist(), bg_wb),
        ("TierC_PanBrain_Up", tierC[tierC["m1_wb_lfc"] > 0].index.tolist(), bg_wb),
        ("TierC_PanBrain_Down", tierC[tierC["m1_wb_lfc"] < 0].index.tolist(), bg_wb),
    ]
    ora_parts = []
    for qn, qg, qbg in query_defs:
        print(f"  ORA {qn} (n={len(qg)}, bg={len(qbg)})...", flush=True)
        res = run_ora(qg, qbg, libs, qn)
        if len(res):
            ora_parts.append(res)
    ora_all = pd.concat(ora_parts, ignore_index=True)

    # Split cleanly into GO and KEGG/Reactome CSVs
    go_df = ora_all[ora_all["Library"].str.startswith("GO_")].sort_values(["Adjusted P-value", "P-value"])
    kegg_df = ora_all[ora_all["Library"].isin(["KEGG_2021_Human", "Reactome_2022"])].sort_values(["Adjusted P-value", "P-value"])
    go_df.to_csv(OUT / "03a_GO_BP_CC_MF_Enrichment.csv", index=False)
    kegg_df.to_csv(OUT / "03b_KEGG_Reactome_Enrichment.csv", index=False)
    print(f"  GO sig (FDR<0.05): {(go_df['Adjusted P-value']<0.05).sum()} | KEGG/REAC sig (FDR<0.05): {(kegg_df['Adjusted P-value']<0.05).sum()}", flush=True)

    # Cross-validate TierA_All & TierB_All via STRING v12.5 official enrichment API
    str_enr_parts = []
    for sn, sg in [("TierA_All", tierA.index.tolist()), ("TierB_All", tierB.index.tolist())]:
        try:
            data = string_post("enrichment", {"identifiers": "\r".join(sg), "species": 9606, "caller_identity": CALLER})
            sdf = pd.DataFrame(data)
            if len(sdf):
                sdf.insert(0, "GeneSet_Tier", sn)
                str_enr_parts.append(sdf)
        except Exception as e:
            print(f"  [WARN] STRING enrichment {sn}: {e}", flush=True)
    if str_enr_parts:
        pd.concat(str_enr_parts, ignore_index=True).to_csv(OUT / "03d_STRING_Official_Enrichment_CrossCheck.csv", index=False)

    # 3. Four-Model Pathway-Level Meta-GSEA (KEGG + curated size GO:BP)
    print("[3/5] Running 4-model pathway-level Meta-GSEA (KEGG_2021_Human + GO:BP)...", flush=True)
    auto = master[~master["is_excluded_sex_mt"]].copy()
    model_ranks = {
        "M1_Thal": auto["m1_thal_z"].dropna(),
        "M2_EmbBrain_WT4": auto["m2_wt4_stat"].dropna(),
        "M3_NSC": auto["m3_nsc_stat"].dropna(),
        "M4_SY5Y_MutAll": auto["m4_mut_stat"].dropna(),
    }
    # Filter GO:BP terms to manageable, biologically crisp size (20-250 genes in M1/All universe)
    all_univ_set = set(auto.index)
    kegg_lib = libs["KEGG_2021_Human"]
    gobp_filtered = {
        k: v for k, v in libs["GO_Biological_Process_2023"].items()
        if 20 <= len(set(v) & all_univ_set) <= 250
    }
    print(f"  GSEA sets: KEGG={len(kegg_lib)}, GO:BP(20-250)={len(gobp_filtered)}", flush=True)

    gsea_meta_rows = []
    for lib_tag, gdict in [("KEGG_2021_Human", kegg_lib), ("GO_BP_2023", gobp_filtered)]:
        per_m = {}
        for mname, rnk_s in model_ranks.items():
            # Deterministic tiny jitter for ties to prevent warning bias? No, sort_values descending cleanly.
            rnk = rnk_s.sort_values(ascending=False)
            pre = gp.prerank(
                rnk=rnk,
                gene_sets=gdict,
                min_size=12,
                max_size=400,
                permutation_num=500 if lib_tag == "GO_BP_2023" else 1000,
                seed=42,
                threads=4,
                no_plot=True,
                verbose=False,
            )
            per_m[mname] = pre.res2d.set_index("Term")
            print(f"    {lib_tag} / {mname}: {len(pre.res2d)} terms", flush=True)

        common_terms = sorted(set.intersection(*(set(d.index) for d in per_m.values())))
        for term in common_terms:
            nes_vals = [float(per_m[m].loc[term, "NES"]) for m in model_ranks]
            p_vals = [max(float(per_m[m].loc[term, "NOM p-val"]), 1.0 / (501 if lib_tag == "GO_BP_2023" else 1001)) for m in model_ranks]
            fdr_vals = [float(per_m[m].loc[term, "FDR q-val"]) for m in model_ranks]
            # Signed Z from NOM p and NES sign
            zs = [np.sign(n) * norm.isf(min(max(pv, 1e-6), 0.999999) / 2.0) for n, pv in zip(nes_vals, p_vals)]
            stouffer_z = float(np.sum(zs) / np.sqrt(len(zs)))
            meta_p = float(2.0 * norm.sf(abs(stouffer_z)))
            maj_sign = 1.0 if np.mean(np.sign(nes_vals)) >= 0 else -1.0
            n_same = int(sum(np.sign(n) == maj_sign for n in nes_vals))
            n_p05_same = int(sum((np.sign(n) == maj_sign) and (pv < 0.05) for n, pv in zip(nes_vals, p_vals)))
            n_fdr25_same = int(sum((np.sign(n) == maj_sign) and (fv < 0.25) for n, fv in zip(nes_vals, fdr_vals)))
            # Mouse + Human concordance: M1 & M2 vs M3 & M4
            mouse_mean = float(np.mean(nes_vals[:2]))
            human_mean = float(np.mean(nes_vals[2:]))
            cross_sp_same = (np.sign(mouse_mean) == np.sign(human_mean)) and (n_same >= 3)
            gsea_meta_rows.append({
                "Library": lib_tag,
                "Term": term,
                "NES_M1_Thal": round(nes_vals[0], 3), "FDR_M1_Thal": round(fdr_vals[0], 4),
                "NES_M2_Emb": round(nes_vals[1], 3),  "FDR_M2_Emb": round(fdr_vals[1], 4),
                "NES_M3_NSC": round(nes_vals[2], 3),  "FDR_M3_NSC": round(fdr_vals[2], 4),
                "NES_M4_SY5Y": round(nes_vals[3], 3), "FDR_M4_SY5Y": round(fdr_vals[3], 4),
                "mean_NES": round(float(np.mean(nes_vals)), 3),
                "direction": "Up" if maj_sign > 0 else "Down",
                "n_models_same_dir": n_same,
                "n_models_p05_same": n_p05_same,
                "n_models_fdr25_same": n_fdr25_same,
                "cross_species_concordant": bool(cross_sp_same),
                "Stouffer_Meta_Z": round(stouffer_z, 3),
                "Meta_P": meta_p,
            })

    mg_df = pd.DataFrame(gsea_meta_rows)
    mg_df["Meta_FDR"] = bh_fdr(mg_df["Meta_P"].values)
    # Recompute within-library Meta_FDR as well
    for lt in mg_df["Library"].unique():
        msk = mg_df["Library"] == lt
        mg_df.loc[msk, "Lib_Meta_FDR"] = bh_fdr(mg_df.loc[msk, "Meta_P"].values)
    mg_df = mg_df.sort_values(["n_models_same_dir", "n_models_p05_same", "Lib_Meta_FDR"], ascending=[False, False, True])
    mg_df.to_csv(OUT / "03c_FourModel_Pathway_MetaGSEA.csv", index=False)
    print(f"  Meta-GSEA conserved (>=3 same dir & Lib_Meta_FDR<0.05): {((mg_df['n_models_same_dir']>=3)&(mg_df['Lib_Meta_FDR']<0.05)).sum()}", flush=True)

    # 4. STRING v12.5 PPI Network + 5-Metric CytoHubba Hub Scoring + Louvain Modules
    print("[4/5] Querying STRING v12.5 PPI network & computing CytoHubba hubs + Louvain modules...", flush=True)
    ppi_genes = sorted(
        set(tierA.index.tolist())
        | set(tierB[tierB["is_TierB_Core_ge2_P05"]].index.tolist())
        | set(tierC.index.tolist())
    )
    print(f"  PPI primary query set (TierA U TierB_Core_ge2 U TierC): {len(ppi_genes)} autosomal genes", flush=True)

    # Record official STRING PPI enrichment statistics across subsets and thresholds
    enr_stat_rows = []
    for lbl, glist, sc in [
        ("Primary_TierA_B2_C", ppi_genes, 400),
        ("Primary_TierA_B2_C", ppi_genes, 700),
        ("TierA_Strict_Only", tierA.index.tolist(), 400),
        ("TierA_Strict_Only", tierA.index.tolist(), 700),
        ("TierB_All", tierB.index.tolist(), 400),
    ]:
        try:
            pe = string_post("ppi_enrichment", {"identifiers": "\r".join(glist), "species": 9606, "required_score": sc, "caller_identity": CALLER})
            if isinstance(pe, list) and pe:
                row = pe[0]
                row["subset"] = lbl
                row["score_threshold"] = sc
                row["n_query_genes"] = len(glist)
                enr_stat_rows.append(row)
        except Exception as e:
            print(f"  [WARN] ppi_enrichment {lbl}@{sc}: {e}", flush=True)
    pe_df = pd.DataFrame(enr_stat_rows)
    pe_df.to_csv(OUT / "04d_STRING_PPI_Enrichment_Stats.csv", index=False)
    print(pe_df[["subset", "score_threshold", "number_of_nodes", "number_of_edges", "expected_number_of_edges", "p_value"]].to_string(index=False), flush=True)

    # Pull edges for Primary PPI set (score >= 400)
    raw_edges = string_post("network", {
        "identifiers": "\r".join(ppi_genes),
        "species": 9606,
        "required_score": 400,
        "network_type": "functional",
        "caller_identity": CALLER,
    })
    edf = pd.DataFrame(raw_edges)
    # Deduplicate undirected edges keeping highest combined score
    qset = set(ppi_genes)
    edge_map = {}
    for _, r in edf.iterrows():
        a, b = str(r["preferredName_A"]), str(r["preferredName_B"])
        if a == b or (a not in qset) or (b not in qset):
            continue
        k = (a, b) if a < b else (b, a)
        sc = float(r["score"])
        if k not in edge_map or sc > edge_map[k]["score"]:
            edge_map[k] = {
                "source": k[0], "target": k[1], "score": sc,
                "nscore": float(r.get("nscore", 0)),
                "escore": float(r.get("escore", 0)),
                "dscore": float(r.get("dscore", 0)),
                "tscore": float(r.get("tscore", 0)),
                "ascore": float(r.get("ascore", 0)),
            }
    edges_clean = pd.DataFrame(list(edge_map.values())).sort_values("score", ascending=False)
    edges_clean.to_csv(OUT / "04a_STRING_PPI_Edges.csv", index=False)

    # Build networkx graphs (400 & 700)
    G = nx.Graph()
    for g in ppi_genes:
        G.add_node(g)
    for _, r in edges_clean.iterrows():
        G.add_edge(r["source"], r["target"], score=r["score"], weight=r["score"])

    G700 = nx.Graph()
    for g in ppi_genes:
        G700.add_node(g)
    for _, r in edges_clean[edges_clean["score"] >= 0.7].iterrows():
        G700.add_edge(r["source"], r["target"], score=r["score"])

    # Compute 5 CytoHubba-equivalent metrics
    mcc = compute_mcc(G)
    deg = dict(G.degree())
    deg700 = dict(G700.degree())
    bet = nx.betweenness_centrality(G, weight=None, normalized=True)
    clo = nx.closeness_centrality(G)
    try:
        pr = nx.pagerank(G, weight="score")
    except Exception:
        pr = {n: 0.0 for n in G.nodes()}

    # Louvain community detection on non-isolated subgraph
    G_conn = G.subgraph([n for n, d in deg.items() if d > 0]).copy()
    mod_assign = {n: "Unconnected" for n in G.nodes()}
    mod_enr_rows = []
    mod_labels = {}
    if G_conn.number_of_nodes() >= 5:
        comms = list(nx.community.louvain_communities(G_conn, weight="score", resolution=1.0, seed=42))
        comms = sorted(comms, key=len, reverse=True)
        mid = 0
        for cnodes in comms:
            if len(cnodes) >= 5:
                mid += 1
                mtag = f"Module_{mid}"
                for n in cnodes:
                    mod_assign[n] = mtag
                # Annotate module via GO:BP + KEGG ORA (background = ppi_genes)
                m_ora = run_ora(list(cnodes), bg_thal, {"GO_Biological_Process_2023": libs["GO_Biological_Process_2023"], "KEGG_2021_Human": libs["KEGG_2021_Human"]}, mtag)
                top_lbl = f"{mtag} (n={len(cnodes)})"
                if len(m_ora):
                    m_ora = m_ora.sort_values("P-value")
                    top3 = m_ora.head(5)
                    for _, mr in top3.iterrows():
                        mod_enr_rows.append({
                            "Module_ID": mtag,
                            "n_nodes": len(cnodes),
                            "Library": mr["Library"],
                            "Term": mr["Term"],
                            "Overlap": mr["Overlap"],
                            "P_value": mr["P-value"],
                            "FDR": mr["Adjusted P-value"],
                            "Genes": mr["Genes"],
                        })
                    top_lbl = f"{mtag}: {short_term(top3.iloc[0]['Term'], 34)} (n={len(cnodes)})"
                mod_labels[mtag] = top_lbl
            else:
                for n in cnodes:
                    mod_assign[n] = "Small_Cluster"

    pd.DataFrame(mod_enr_rows).to_csv(OUT / "04c_PPI_Module_Enrichment.csv", index=False)

    # Hub DataFrame
    hub_rows = []
    for g in ppi_genes:
        r_m = master.loc[g] if g in master.index else None
        is_a = g in tierA.index
        is_b2 = (g in tierB.index) and bool(tierB.loc[g, "is_TierB_Core_ge2_P05"])
        is_c = g in tierC.index
        tags = []
        if is_a: tags.append("TierA")
        if is_b2: tags.append("TierB_ge2")
        if is_c: tags.append("TierC_WB")
        direction = "Up" if (r_m is not None and pd.notna(r_m["Meta_Z_4model"]) and r_m["Meta_Z_4model"] >= 0) else "Down"
        hub_rows.append({
            "human_gene": g,
            "mouse_gene": r_m["mouse_gene"] if r_m is not None else g,
            "Replication_Tags": "|".join(tags),
            "Module_ID": mod_assign[g],
            "Module_Label": mod_labels.get(mod_assign[g], mod_assign[g]),
            "Direction": direction,
            "MCC": mcc[g],
            "Degree": deg[g],
            "Degree_700": deg700[g],
            "Betweenness": round(bet[g], 6),
            "Closeness": round(clo[g], 5),
            "PageRank": round(pr[g], 6),
            "Meta_Z_4model": round(float(r_m["Meta_Z_4model"]), 3) if (r_m is not None and pd.notna(r_m["Meta_Z_4model"])) else np.nan,
            "Meta_FDR_4model": float(r_m["Meta_FDR_4model"]) if (r_m is not None and pd.notna(r_m["Meta_FDR_4model"])) else np.nan,
            "n_rep_fdr05_wt4": int(r_m["n_rep_fdr05_wt4"]) if r_m is not None else 0,
            "n_rep_p05_wt4": int(r_m["n_rep_p05_wt4"]) if r_m is not None else 0,
            "cross_species_p05": bool(r_m["cross_species_p05_wt4"] or r_m["wb_cross_species_p05"]) if r_m is not None else False,
            "m1_thal_lfc": round(float(r_m["m1_thal_lfc"]), 3) if (r_m is not None and pd.notna(r_m["m1_thal_lfc"])) else np.nan,
            "m2_wt4_lfc": round(float(r_m["m2_wt4_lfc"]), 3) if (r_m is not None and pd.notna(r_m["m2_wt4_lfc"])) else np.nan,
            "m3_nsc_lfc": round(float(r_m["m3_nsc_lfc"]), 3) if (r_m is not None and pd.notna(r_m["m3_nsc_lfc"])) else np.nan,
            "m4_mut_lfc": round(float(r_m["m4_mut_lfc"]), 3) if (r_m is not None and pd.notna(r_m["m4_mut_lfc"])) else np.nan,
        })
    hub_df = pd.DataFrame(hub_rows)
    # Percentile-rank composite across 5 CytoHubba metrics
    for col in ["MCC", "Degree", "Betweenness", "Closeness", "PageRank"]:
        hub_df[f"{col}_pct"] = hub_df[col].rank(pct=True, method="average")
    hub_df["Hub_Composite_Score"] = hub_df[[f"{c}_pct" for c in ["MCC", "Degree", "Betweenness", "Closeness", "PageRank"]]].mean(axis=1)
    hub_df = hub_df.sort_values(["Hub_Composite_Score", "Degree", "MCC"], ascending=[False, False, False])
    hub_df.to_csv(OUT / "04b_STRING_PPI_Hub_Scores.csv", index=False)

    # Export Cytoscape files (nodes.csv, edges.csv, .graphml)
    hub_df.to_csv(CYTO / "nodes.csv", index=False)
    edges_clean.to_csv(CYTO / "edges.csv", index=False)
    for _, r in hub_df.iterrows():
        n = r["human_gene"]
        G.nodes[n]["module"] = str(r["Module_ID"])
        G.nodes[n]["direction"] = str(r["Direction"])
        G.nodes[n]["tier"] = str(r["Replication_Tags"])
        G.nodes[n]["degree"] = int(r["Degree"])
        G.nodes[n]["mcc"] = float(r["MCC"])
        G.nodes[n]["hub_score"] = float(r["Hub_Composite_Score"])
        G.nodes[n]["meta_z"] = float(r["Meta_Z_4model"]) if pd.notna(r["Meta_Z_4model"]) else 0.0
    nx.write_graphml(G, CYTO / "ZC4H2_PPI_Network.graphml")

    # 5. Master Key Genes Ranking (integrating replication + Meta-FDR + PPI Hub + GO/KEGG membership)
    print("[5/5] Building Master Key Genes & Biological Roles summary tables...", flush=True)
    sig_go_kegg = ora_all[(ora_all["GeneSet_Tier"].isin(["TierA_All", "TierB_All", "TierC_PanBrain_All"])) & (ora_all["Adjusted P-value"] < 0.05)]
    gene_pw_cnt = {}
    gene_pw_list = {}
    for _, r in sig_go_kegg.iterrows():
        tshort = short_term(r["Term"], 35)
        for g in str(r["Genes"]).split(";"):
            gg = g.strip()
            if not gg:
                continue
            gene_pw_cnt[gg] = gene_pw_cnt.get(gg, 0) + 1
            lst = gene_pw_list.setdefault(gg, [])
            if len(lst) < 4 and tshort not in lst:
                lst.append(tshort)

    master_key = hub_df.copy()
    master_key["n_sig_GO_KEGG_terms"] = [gene_pw_cnt.get(g, 0) for g in master_key["human_gene"]]
    master_key["top_GO_KEGG_terms"] = ["; ".join(gene_pw_list.get(g, [])) for g in master_key["human_gene"]]
    # Attach Hete_F correlation if gene appears in Stage 5 02a_HeteF_Dosage_Gradient_Stats
    hete_p = ROOT / "stage5_validation_and_af3/02a_HeteF_Dosage_Gradient_Stats.csv"
    hete_map = {}
    if hete_p.exists():
        hd = pd.read_csv(hete_p)
        for _, r in hd.iterrows():
            m = str(r["metric"]).split("_")[0].upper()
            if m not in hete_map and pd.notna(r.get("spearman_7mouse_VAF_r")):
                hete_map[m] = round(float(r["spearman_7mouse_VAF_r"]), 3)
    master_key["HeteF_VAF_r"] = [hete_map.get(g, np.nan) for g in master_key["human_gene"]]
    master_key["Integrated_Priority_Score"] = (
        0.35 * master_key["Hub_Composite_Score"]
        + 0.25 * (master_key["n_rep_p05_wt4"].clip(0, 3) / 3.0)
        + 0.20 * (master_key["Meta_Z_4model"].abs().fillna(0).clip(0, 10) / 10.0)
        + 0.10 * master_key["cross_species_p05"].astype(float)
        + 0.10 * (master_key["n_sig_GO_KEGG_terms"].clip(0, 10) / 10.0)
    )
    master_key = master_key.sort_values("Integrated_Priority_Score", ascending=False)
    master_key.to_csv(OUT / "05_ZC4H2_Loss_Master_Key_Genes_Rank.csv", index=False)

    # Summarize Biological Roles from enriched Louvain modules + top GO/KEGG/Meta-GSEA
    role_rows = []
    for mid, mlbl in sorted(mod_labels.items()):
        msub = master_key[master_key["Module_ID"] == mid]
        top_hubs = ", ".join(msub.sort_values("Hub_Composite_Score", ascending=False)["human_gene"].head(6).tolist())
        m_enr_sub = [x for x in mod_enr_rows if x["Module_ID"] == mid]
        top_terms = "; ".join(short_term(x["Term"], 42) for x in m_enr_sub[:3])
        role_rows.append({
            "Source": mid,
            "Module_or_Axis": mlbl,
            "n_genes": int(len(msub)),
            "Pct_Up": round(float((msub["Direction"] == "Up").mean() * 100), 1) if len(msub) else np.nan,
            "Top_Hub_Genes": top_hubs,
            "Top_Enriched_GO_KEGG": top_terms,
        })
    pd.DataFrame(role_rows).to_csv(OUT / "05b_Key_Pathways_and_Biological_Roles_Summary.csv", index=False)

    print("\n=== TOP 15 MASTER KEY GENES ===")
    print(master_key[["human_gene", "Replication_Tags", "Module_ID", "Direction", "Degree", "MCC", "n_rep_p05_wt4", "cross_species_p05", "Integrated_Priority_Score"]].head(15).to_string(index=False))
    print(f"\n[Step 2 DONE] Elapsed {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
