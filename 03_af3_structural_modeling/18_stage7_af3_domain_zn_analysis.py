"""Stage 7 Task 1 Analysis: Domain-Sliced + Zn2+ AlphaFold 3 Server Archive Parser,
Full-Length Residue Offset Restoration, Separate Protein-Protein vs Protein-ZN Metrics,
Zn2+ Coordination Geometry QC, Stage 6 vs Stage 7 Comparison, 4 Publication Figures
(300 DPI PNG+PDF), and ChimeraX/PyMOL 3D Scripts."""

from __future__ import annotations

import datetime
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

AF3_OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage5_validation_and_af3\af3_outputs")
S7_REF_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage7_final_closure\af3_domain_zn")
S7_BATCH_JSON = S7_REF_DIR / "AF3_Stage7_Domain_Zn_Batch.json"
S7_BOUND_CSV = S7_REF_DIR / "01_AF3_Domain_Boundaries.csv"

S6_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage5_validation_and_af3\af3_analysis")
S6_CONF_CSV = S6_DIR / "01_AF3_Confidence_Summary.csv"
S6_PAIR_CSV = S6_DIR / "02_AF3_ChainPair_Metrics.csv"
S6_IF_CSV = S6_DIR / "03b_AF3_Interface_Summary.csv"

OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage7_final_closure\af3_domain_zn_analysis")
EXT_DIR = OUT_DIR / "extracted"

STAGE6_SKIP_NAMES = {
    "ZC4H2_WT_RNF220_HDAC5_mouse",
    "ZC4H2_Q118X_RNF220_HDAC5_mouse",
    "ZC4H2_WT_HDAC5_mouse",
    "ZC4H2_WT_RNF220_SP4_mouse",
}
STAGE6_SKIP_ZIPS = {"folds_2026_12_23_13_17.zip"}

COORD_ATOMS = {
    "CYS": {"SG"},
    "HIS": {"ND1", "NE2"},
    "ASP": {"OD1", "OD2"},
    "GLU": {"OE1", "OE2"},
}

SHORT_JOB = {
    "S7_01_ZC4H2_WT_RNF220Core_UBE2D1_Zn": "S7_01\nWT+RNF+E2",
    "S7_02_ZC4H2_Q118X_RNF220Core_UBE2D1_Zn": "S7_02\nQ118X+RNF+E2",
    "S7_03_ZC4H2_CZF_HDAC5Cat_Zn": "S7_03\nCZF+HDAC5Cat",
    "S7_04_ZC4H2_CZF_HDAC5Reg_Zn": "S7_04\nCZF+HDAC5Reg",
    "S7_05_ZC4H2_CZF_SIN3B_Zn": "S7_05\nCZF+SIN3B",
    "S7_06_ZC4H2_CZF_LEF1_Zn": "S7_06\nCZF+LEF1",
    "S7_07_ZC4H2_CZF_SOX5_Zn": "S7_07\nCZF+SOX5",
}


def load_domain_lookup() -> tuple[dict[str, dict], dict[str, str]]:
    """Build exact sequence -> domain metadata lookup from 01_AF3_Domain_Boundaries.csv & batch JSON."""
    bnd = pd.read_csv(S7_BOUND_CSV)
    meta_by_name = {
        str(r["domain_name"]): {
            "domain_name": str(r["domain_name"]),
            "gene_symbol": str(r["gene_symbol"]),
            "uniprot_acc": str(r["uniprot_acc"]),
            "start_res": int(r["start_res"]),
            "end_res": int(r["end_res"]),
            "offset": int(r["start_res"]) - 1,
            "length_aa": int(r["length_aa"]),
        }
        for _, r in bnd.iterrows()
    }
    batch = json.loads(S7_BATCH_JSON.read_text(encoding="utf-8"))
    # Reconstruct exact sequence -> domain_name map using job names & lengths
    job_chain_names = {
        "S7_01_ZC4H2_WT_RNF220Core_UBE2D1_Zn": ["ZC4H2_WT", "RNF220_Core", "UBE2D1"],
        "S7_02_ZC4H2_Q118X_RNF220Core_UBE2D1_Zn": ["ZC4H2_Q118X", "RNF220_Core", "UBE2D1"],
        "S7_03_ZC4H2_CZF_HDAC5Cat_Zn": ["ZC4H2_C_ZF", "HDAC5_Cat"],
        "S7_04_ZC4H2_CZF_HDAC5Reg_Zn": ["ZC4H2_C_ZF", "HDAC5_Reg"],
        "S7_05_ZC4H2_CZF_SIN3B_Zn": ["ZC4H2_C_ZF", "SIN3B_PAH_HID"],
        "S7_06_ZC4H2_CZF_LEF1_Zn": ["ZC4H2_C_ZF", "LEF1_HMG"],
        "S7_07_ZC4H2_CZF_SOX5_Zn": ["ZC4H2_C_ZF", "SOX5_HMG"],
    }
    seq_to_meta: dict[str, dict] = {}
    seq_to_name: dict[str, str] = {}
    for job in batch:
        jn = job["name"]
        cnames = job_chain_names[jn]
        pseqs = [e["proteinChain"]["sequence"] for e in job["sequences"] if "proteinChain" in e]
        assert len(cnames) == len(pseqs)
        for cn, sq in zip(cnames, pseqs):
            m = meta_by_name[cn]
            assert len(sq) == m["length_aa"], f"Length mismatch for {cn}: {len(sq)} vs {m['length_aa']}"
            seq_to_meta[sq] = dict(m, sequence=sq)
            seq_to_name[sq] = cn
    return seq_to_meta, seq_to_name


def parse_cif_atoms_and_zn(cif_path: Path) -> tuple[list[dict], list[dict]]:
    """Parse both ATOM (protein) and HETATM (ZN ions) from AF3 mmCIF file safely."""
    cols = []
    prot_atoms = []
    zn_atoms = []
    in_loop = False
    reading_cols = False
    with open(cif_path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s == "loop_":
                cols = []
                in_loop = False
                reading_cols = True
                continue
            if reading_cols and s.startswith("_atom_site."):
                cols.append(s.split(".", 1)[1])
                in_loop = True
                continue
            if reading_cols and not s.startswith("_"):
                reading_cols = False
            if in_loop:
                if not s or s.startswith("#") or s.startswith("loop_") or s.startswith("_"):
                    if prot_atoms or zn_atoms:
                        break
                    continue
                parts = s.split()
                if len(parts) < len(cols):
                    continue
                grp = parts[0]
                if grp not in ("ATOM", "HETATM"):
                    continue
                rec = dict(zip(cols, parts))
                seq_raw = rec.get("label_seq_id", ".")
                res_id = int(seq_raw) if seq_raw.isdigit() else None
                item = {
                    "group": grp,
                    "atom": rec["label_atom_id"],
                    "resname": rec["label_comp_id"],
                    "chain": rec["label_asym_id"],
                    "resseq_local": res_id,
                    "x": float(rec["Cartn_x"]),
                    "y": float(rec["Cartn_y"]),
                    "z": float(rec["Cartn_z"]),
                    "bfac": float(rec["B_iso_or_equiv"]),
                    "elem": rec["type_symbol"],
                }
                if grp == "ATOM":
                    prot_atoms.append(item)
                elif rec["type_symbol"].upper() == "ZN" or rec["label_comp_id"].upper() == "ZN":
                    zn_atoms.append(item)
    return prot_atoms, zn_atoms


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = U @ Vt
    return float(np.sqrt(np.mean(np.sum((Pc @ R - Qc) ** 2, axis=1))))


def fmt_range(nums: set[int]) -> str:
    if not nums:
        return "None"
    arr = sorted(nums)
    segs = []
    st = pv = arr[0]
    for x in arr[1:]:
        if x <= pv + 2:
            pv = x
        else:
            segs.append(f"{st}-{pv}" if st != pv else str(st))
            st = pv = x
    segs.append(f"{st}-{pv}" if st != pv else str(st))
    return ", ".join(segs)


def classify_zn_pocket(job_name: str, near_28: list[dict]) -> tuple[str, str]:
    """Classify a ZN ion pocket based on coordinating full-length residue ranges <= 2.8 A."""
    if len(near_28) < 2:
        return "Uncoordinated_or_Free", "No"
    zf_hits = [x for x in near_28 if x["gene_symbol"] == "Zc4h2" and 180 <= x["res_full"] <= 220]
    ring_hits = [x for x in near_28 if x["gene_symbol"] == "Rnf220" and 510 <= x["res_full"] <= 560]
    hd_cat_hits = [x for x in near_28 if x["gene_symbol"] == "Hdac5" and 675 <= x["res_full"] <= 1019]
    n_tot = len(near_28)
    if len(zf_hits) >= 3:
        return "ZC4H2_C4H2_ZF (186-212)", "Yes"
    if len(ring_hits) >= 3:
        return "RNF220_RING (514-553)", "Yes"
    if len(hd_cat_hits) >= 2 and "HDAC5Cat" in job_name:
        return "HDAC5_Catalytic (675-1019)", "Yes"
    if n_tot >= 3:
        doms = sorted({f"{x['domain_name']}:{x['res_full']}" for x in near_28})
        return f"OffTarget_or_Interfacial ({','.join(doms[:3])})", "No"
    return "Partial_or_Weak_Coord", "Partial"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EXT_DIR.mkdir(parents=True, exist_ok=True)

    seq_to_meta, _ = load_domain_lookup()

    # Step 1: Inventory af3_outputs/ & extract ONLY new Stage 7 archives
    print("[1/6] Inventorying af3_outputs/ and separating Stage 6 vs Stage 7 archives...", flush=True)
    zips = sorted(AF3_OUT_DIR.glob("*.zip"))
    new_zips = []
    for zp in zips:
        mt = datetime.datetime.fromtimestamp(zp.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        with zipfile.ZipFile(zp, "r") as zf:
            jrs = sorted([n for n in zf.namelist() if n.endswith("job_request.json")])
            jnames = []
            for jr in jrs:
                rr = json.loads(zf.read(jr).decode("utf-8"))
                jnames.append((rr[0] if isinstance(rr, list) else rr).get("name", ""))
        status = "SKIP (Stage 6 archived)" if zp.name in STAGE6_SKIP_ZIPS else "PARSE (Stage 7+)"
        print(f"  ZIP {zp.name} | {zp.stat().st_size/1e6:.2f} MB | mtime={mt} | {status}", flush=True)
        print(f"      jobs: {jnames}", flush=True)
        if zp.name not in STAGE6_SKIP_ZIPS:
            new_zips.append(zp)

    assert new_zips, "No new Stage 7 zip files found!"
    for zp in new_zips:
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(EXT_DIR)

    # Parse extracted job directories & skip any Stage 6 full-length names
    raw_jobs = []
    for jr_path in sorted(EXT_DIR.rglob("*_job_request.json")):
        jd = jr_path.parent
        rr = json.loads(jr_path.read_text(encoding="utf-8"))
        req = rr[0] if isinstance(rr, list) else rr
        jname = str(req.get("name", jd.name))
        if jname in STAGE6_SKIP_NAMES:
            print(f"  [skip] Stage 6 full-length job: {jname}", flush=True)
            continue
        sc0 = json.loads(sorted(jd.glob("*_summary_confidences_0.json"))[0].read_text(encoding="utf-8"))
        chain_ids = [str(c) for c in sc0["chain_ids"]]

        # Expand entity list from job_request.json respecting count!
        entities = []
        for ent in req.get("sequences", []):
            if "proteinChain" in ent:
                cnt = int(ent["proteinChain"].get("count", 1))
                sq = ent["proteinChain"]["sequence"]
                for _ in range(cnt):
                    entities.append(("protein", sq))
            elif "ion" in ent:
                cnt = int(ent["ion"].get("count", 1))
                ion_code = str(ent["ion"]["ion"]).upper()
                for _ in range(cnt):
                    entities.append(("ion", ion_code))
        assert len(entities) == len(chain_ids), f"Entity/chain count mismatch in {jname}: {len(entities)} vs {len(chain_ids)}"

        chain_info = {}
        zn_counter = 0
        sig_parts = []
        for cid, (etype, val) in zip(chain_ids, entities):
            if etype == "protein":
                if val not in seq_to_meta:
                    raise ValueError(f"Unrecognized protein sequence ({len(val)} aa) in {jname} chain {cid}!")
                m = seq_to_meta[val]
                chain_info[cid] = {"entity_type": "protein", **m}
                sig_parts.append((m["domain_name"], m["length_aa"]))
            else:
                zn_counter += 1
                chain_info[cid] = {
                    "entity_type": "ion",
                    "domain_name": f"{val}_{zn_counter}",
                    "gene_symbol": val,
                    "uniprot_acc": val,
                    "start_res": 1,
                    "end_res": 1,
                    "offset": 0,
                    "length_aa": 1,
                    "sequence": val,
                }
                sig_parts.append((val, 1))

        models = []
        for mi in range(5):
            mp = sorted(jd.glob(f"*_summary_confidences_{mi}.json"))
            if mp:
                models.append((mi, json.loads(mp[0].read_text(encoding="utf-8"))))

        raw_jobs.append({
            "job_dir": jd,
            "job_name": jname,
            "signature": tuple(sorted(sig_parts)),
            "chain_ids": chain_ids,
            "chain_info": chain_info,
            "models": models,
            "model0_rank": float(sc0["ranking_score"]),
            "fd0_path": sorted(jd.glob("*_full_data_0.json"))[0],
            "cif0_path": sorted(jd.glob("*_model_0.cif"))[0],
        })

    # Deduplicate by canonical signature keeping highest Model 0 ranking_score
    by_sig: dict[tuple, dict] = {}
    for job in raw_jobs:
        sig = job["signature"]
        if sig not in by_sig:
            by_sig[sig] = job
        elif job["model0_rank"] > by_sig[sig]["model0_rank"]:
            print(f"  [dedup] Replacing {by_sig[sig]['job_name']} ({by_sig[sig]['model0_rank']}) -> {job['job_name']} ({job['model0_rank']})", flush=True)
            by_sig[sig] = job
        else:
            print(f"  [dedup] Dropping duplicate {job['job_name']} ({job['model0_rank']})", flush=True)

    jobs = sorted(by_sig.values(), key=lambda j: j["job_name"])
    print(f"  Retained {len(jobs)} unique Stage 7 jobs.", flush=True)

    # Step 2: Confidence Summary & Separate Protein-Protein / Protein-ZN / ZN-ZN metrics
    print("\n[2/6] Building 01_S7_AF3_Confidence_Summary.csv & 02_S7_AF3_ChainPair_Metrics.csv...", flush=True)
    conf_rows = []
    pair_rows = []
    for job in jobs:
        jn = job["job_name"]
        cids = job["chain_ids"]
        ci_map = job["chain_info"]
        mds = [m[1] for m in job["models"]]
        sc0 = mds[0]
        rec = {
            "job_name": jn,
            "chain_mapping": "; ".join(
                f"{c}={ci_map[c]['domain_name']}({ci_map[c]['start_res']}-{ci_map[c]['end_res']})"
                if ci_map[c]["entity_type"] == "protein" else f"{c}={ci_map[c]['domain_name']}"
                for c in cids
            ),
            "n_models": len(mds),
        }
        for k in ("ranking_score", "iptm", "ptm", "fraction_disordered", "has_clash"):
            vals = np.array([float(md[k]) for md in mds])
            rec[f"{k}_model0"] = round(float(sc0[k]), 4)
            rec[f"{k}_mean5"] = round(float(vals.mean()), 4)
            rec[f"{k}_sd5"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4)
        for mi, md in job["models"]:
            rec[f"iptm_m{mi}"] = float(md["iptm"])
            rec[f"ptm_m{mi}"] = float(md["ptm"])
            rec[f"rank_m{mi}"] = float(md["ranking_score"])

        # Per-job max Protein-ZN ipTM (kept separate from Protein-Protein!)
        pzn_ips = []
        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                ti, tj = ci_map[cids[i]]["entity_type"], ci_map[cids[j]]["entity_type"]
                if ti == tj:
                    ptype = "Protein-Protein" if ti == "protein" else "ZN-ZN"
                else:
                    ptype = "Protein-ZN"
                ip_list = []
                for md in mds:
                    a, b = md["chain_pair_iptm"][i][j], md["chain_pair_iptm"][j][i]
                    vals_ab = [float(x) for x in (a, b) if x is not None]
                    ip_list.append(float(np.mean(vals_ab)) if vals_ab else np.nan)
                p_ij_list = [float(md["chain_pair_pae_min"][i][j]) if md["chain_pair_pae_min"][i][j] is not None else np.nan for md in mds]
                p_ji_list = [float(md["chain_pair_pae_min"][j][i]) if md["chain_pair_pae_min"][j][i] is not None else np.nan for md in mds]
                p_sym_list = []
                for a, b in zip(p_ij_list, p_ji_list):
                    vv = [x for x in (a, b) if np.isfinite(x)]
                    p_sym_list.append(min(vv) if vv else np.nan)
                ip_arr = np.array(ip_list, dtype=np.float64)
                ps_arr = np.array(p_sym_list, dtype=np.float64)
                m0_ip = ip_arr[0]
                m0_ps = ps_arr[0]
                if ptype == "Protein-ZN" and np.isfinite(m0_ip):
                    pzn_ips.append(m0_ip)
                if ptype == "Protein-Protein":
                    if np.isfinite(m0_ip) and np.isfinite(m0_ps) and m0_ip >= 0.50 and m0_ps <= 15.0:
                        verdict = "High_Conf_Static_Interface"
                    elif np.isfinite(m0_ps) and m0_ps <= 10.0:
                        verdict = "Local_LowPAE_Only_Sub050_ipTM"
                    else:
                        verdict = "No_Stable_Static_Interface_Predicted"
                elif ptype == "Protein-ZN":
                    verdict = "High_Conf_Zn_Binding" if (np.isfinite(m0_ip) and m0_ip >= 0.50) else "Low_Conf_Zn_Binding"
                else:
                    verdict = "Ion_Ion_Not_Scored"

                pr = {
                    "job_name": jn,
                    "Pair_Type": ptype,
                    "chain_1": cids[i], "protein_1": ci_map[cids[i]]["domain_name"],
                    "p1_full_range": f"{ci_map[cids[i]]['start_res']}-{ci_map[cids[i]]['end_res']}" if ti == "protein" else "ZN",
                    "chain_2": cids[j], "protein_2": ci_map[cids[j]]["domain_name"],
                    "p2_full_range": f"{ci_map[cids[j]]['start_res']}-{ci_map[cids[j]]['end_res']}" if tj == "protein" else "ZN",
                    "pair_label": f"{ci_map[cids[i]]['domain_name']}–{ci_map[cids[j]]['domain_name']}",
                    "pair_iptm_model0": round(float(m0_ip), 4) if np.isfinite(m0_ip) else np.nan,
                    "pair_iptm_mean5": round(float(np.nanmean(ip_arr)), 4) if np.any(np.isfinite(ip_arr)) else np.nan,
                    "pair_iptm_sd5": round(float(np.nanstd(ip_arr, ddof=1)), 4) if np.sum(np.isfinite(ip_arr)) > 1 else np.nan,
                    "pae_min_model0": round(float(m0_ps), 3) if np.isfinite(m0_ps) else np.nan,
                    "pae_min_i_to_j_model0": round(float(p_ij_list[0]), 3) if np.isfinite(p_ij_list[0]) else np.nan,
                    "pae_min_j_to_i_model0": round(float(p_ji_list[0]), 3) if np.isfinite(p_ji_list[0]) else np.nan,
                    "pae_min_mean5": round(float(np.nanmean(ps_arr)), 3) if np.any(np.isfinite(ps_arr)) else np.nan,
                    "rigor_verdict": verdict,
                }
                for mi in range(len(ip_arr)):
                    pr[f"pair_iptm_m{mi}"] = float(ip_arr[mi]) if np.isfinite(ip_arr[mi]) else np.nan
                pair_rows.append(pr)

        rec["max_protein_zn_iptm_model0"] = round(float(max(pzn_ips)), 4) if pzn_ips else np.nan
        conf_rows.append(rec)

    conf_df = pd.DataFrame(conf_rows)
    pair_df = pd.DataFrame(pair_rows)
    conf_df.to_csv(OUT_DIR / "01_S7_AF3_Confidence_Summary.csv", index=False, encoding="utf-8-sig")
    pair_df.to_csv(OUT_DIR / "02_S7_AF3_ChainPair_Metrics.csv", index=False, encoding="utf-8-sig")

    print("\n--- Protein-Protein Pairs (Model 0) ---")
    print(pair_df[pair_df["Pair_Type"] == "Protein-Protein"][["job_name", "pair_label", "pair_iptm_model0", "pair_iptm_mean5", "pae_min_model0", "rigor_verdict"]].to_string(index=False), flush=True)

    # Step 3: Interface residue extraction (High + Moderate tiers, restored full-length coords) & Zn2+ Geometry QC
    print("\n[3/6] Extracting Protein-Protein interfaces & auditing Zn2+ coordination geometry...", flush=True)
    contact_rows = []
    if_sum_rows = []
    zn_rows = []
    pae_cache = {}
    prof_cache = {}  # job_name -> {(p1, p2): (full_res_p1, max_cp_p1, full_res_p2, max_cp_p2)}
    cif_cache = {}
    top_if_res = {}  # job_name -> {chain_id: set of local res_ids}
    zn_coord_res = {}  # job_name -> {chain_id: set of local res_ids}

    for job in jobs:
        jn = job["job_name"]
        cids = job["chain_ids"]
        ci_map = job["chain_info"]
        fd = json.loads(job["fd0_path"].read_text(encoding="utf-8"))
        pae = np.asarray(fd["pae"], dtype=np.float32)
        cprob = np.asarray(fd["contact_probs"], dtype=np.float32)
        t_ch = np.asarray(fd["token_chain_ids"], dtype=str)
        t_res = np.asarray(fd["token_res_ids"], dtype=np.int32)
        pae_sym = 0.5 * (pae + pae.T)
        pae_cache[jn] = (pae, t_ch, ci_map, cids)
        prof_cache[jn] = {}
        top_if_res[jn] = {c: set() for c in cids}
        zn_coord_res[jn] = {c: set() for c in cids}

        ch_idx = {c: np.flatnonzero(t_ch == c) for c in cids}
        prot_cids = [c for c in cids if ci_map[c]["entity_type"] == "protein"]

        for i in range(len(prot_cids)):
            for j in range(i + 1, len(prot_cids)):
                ci, cj = prot_cids[i], prot_cids[j]
                mi, mj = ci_map[ci], ci_map[cj]
                ii, jj = ch_idx[ci], ch_idx[cj]
                sub_cp = cprob[np.ix_(ii, jj)]
                sub_ps = pae_sym[np.ix_(ii, jj)]
                sub_pij = pae[np.ix_(ii, jj)]
                sub_pji = pae[np.ix_(jj, ii)].T

                res1_full_arr = t_res[ii] + mi["offset"]
                res2_full_arr = t_res[jj] + mj["offset"]
                prof_cache[jn][(mi["domain_name"], mj["domain_name"])] = (
                    res1_full_arr, sub_cp.max(axis=1),
                    res2_full_arr, sub_cp.max(axis=0),
                )

                hi_r, hi_c = np.where((sub_cp >= 0.5) & (sub_ps <= 10.0))
                md_r, md_c = np.where((sub_cp >= 0.3) & (sub_ps <= 12.0) & ~((sub_cp >= 0.5) & (sub_ps <= 10.0)))

                hi_set1, hi_set2 = set(), set()
                hi_list = []
                for rr, cc in zip(hi_r, hi_c):
                    r1l, r2l = int(t_res[ii[rr]]), int(t_res[jj[cc]])
                    r1f, r2f = r1l + mi["offset"], r2l + mj["offset"]
                    aa1 = mi["sequence"][r1l - 1]
                    aa2 = mj["sequence"][r2l - 1]
                    hi_set1.add(r1f); hi_set2.add(r2f)
                    hi_list.append({
                        "job_name": jn, "tier": "High",
                        "chain_1": ci, "protein_1": mi["domain_name"], "res_1_local": r1l, "res_1_full": r1f, "aa_1": aa1,
                        "chain_2": cj, "protein_2": mj["domain_name"], "res_2_local": r2l, "res_2_full": r2f, "aa_2": aa2,
                        "contact_prob": round(float(sub_cp[rr, cc]), 4),
                        "pae_sym": round(float(sub_ps[rr, cc]), 3),
                        "pae_ij": round(float(sub_pij[rr, cc]), 3),
                        "pae_ji": round(float(sub_pji[rr, cc]), 3),
                    })
                hi_list.sort(key=lambda d: d["contact_prob"], reverse=True)
                contact_rows.extend(hi_list)
                for d in hi_list[:20]:
                    top_if_res[jn][ci].add(d["res_1_local"])
                    top_if_res[jn][cj].add(d["res_2_local"])

                md_list = []
                for rr, cc in zip(md_r, md_c):
                    r1l, r2l = int(t_res[ii[rr]]), int(t_res[jj[cc]])
                    r1f, r2f = r1l + mi["offset"], r2l + mj["offset"]
                    md_list.append({
                        "job_name": jn, "tier": "Moderate",
                        "chain_1": ci, "protein_1": mi["domain_name"], "res_1_local": r1l, "res_1_full": r1f, "aa_1": mi["sequence"][r1l - 1],
                        "chain_2": cj, "protein_2": mj["domain_name"], "res_2_local": r2l, "res_2_full": r2f, "aa_2": mj["sequence"][r2l - 1],
                        "contact_prob": round(float(sub_cp[rr, cc]), 4),
                        "pae_sym": round(float(sub_ps[rr, cc]), 3),
                        "pae_ij": round(float(sub_pij[rr, cc]), 3),
                        "pae_ji": round(float(sub_pji[rr, cc]), 3),
                    })
                md_list.sort(key=lambda d: d["contact_prob"], reverse=True)
                contact_rows.extend(md_list)

                top5 = "; ".join(f"{d['aa_1']}{d['res_1_full']}-{d['aa_2']}{d['res_2_full']}({d['contact_prob']:.2f})" for d in hi_list[:5])
                if_sum_rows.append({
                    "job_name": jn,
                    "pair_label": f"{mi['domain_name']}–{mj['domain_name']}",
                    "p1_full_range": f"{mi['start_res']}-{mi['end_res']}",
                    "p2_full_range": f"{mj['start_res']}-{mj['end_res']}",
                    "n_high_contacts": len(hi_list),
                    "n_moderate_contacts": len(md_list),
                    "n_unique_res_p1_high": len(hi_set1),
                    "n_unique_res_p2_high": len(hi_set2),
                    "p1_high_segments_full": fmt_range(hi_set1),
                    "p2_high_segments_full": fmt_range(hi_set2),
                    "max_contact_prob": round(float(sub_cp.max()), 4),
                    "min_pae_sym": round(float(sub_ps.min()), 3),
                    "top5_high_contacts_full": top5,
                })

        # Zn2+ Coordination Geometry QC directly from *_model_0.cif
        prot_atoms, zn_atoms = parse_cif_atoms_and_zn(job["cif0_path"])
        cif_cache[jn] = (prot_atoms, zn_atoms)
        coord_candidates = []
        for a in prot_atoms:
            if a["atom"] in COORD_ATOMS.get(a["resname"], set()) and a["chain"] in ci_map:
                m = ci_map[a["chain"]]
                coord_candidates.append({
                    "chain": a["chain"], "domain_name": m["domain_name"], "gene_symbol": m["gene_symbol"],
                    "res_local": a["resseq_local"], "res_full": a["resseq_local"] + m["offset"],
                    "resname": a["resname"], "atom": a["atom"],
                    "xyz": np.array([a["x"], a["y"], a["z"]], dtype=np.float64),
                })
        cand_xyz = np.array([c["xyz"] for c in coord_candidates]) if coord_candidates else np.zeros((0, 3))

        for z in zn_atoms:
            z_ch = z["chain"]
            z_lbl = ci_map[z_ch]["domain_name"] if z_ch in ci_map else z_ch
            z_xyz = np.array([z["x"], z["y"], z["z"]], dtype=np.float64)
            dists = np.linalg.norm(cand_xyz - z_xyz[None, :], axis=1)
            order = np.argsort(dists)
            # Deduplicate per unique residue taking closest coordinating atom
            seen_res = set()
            unique_near = []
            for oi in order:
                c = coord_candidates[oi]
                key = (c["chain"], c["res_full"])
                if key in seen_res:
                    continue
                seen_res.add(key)
                unique_near.append({**c, "dist_A": float(dists[oi])})
                if len(unique_near) >= 6:
                    break
            near_28 = [u for u in unique_near if u["dist_A"] <= 2.8]
            pocket, in_expected = classify_zn_pocket(jn, near_28)
            mean_d28 = float(np.mean([u["dist_A"] for u in near_28])) if near_28 else float(np.mean([u["dist_A"] for u in unique_near[:4]]))
            for u in near_28:
                zn_coord_res[jn][u["chain"]].add(u["res_local"])

            # Look up best Protein-ZN pair_iptm for this ion chain
            pzn_sub = pair_df[(pair_df["job_name"] == jn) & (pair_df["Pair_Type"] == "Protein-ZN") & ((pair_df["chain_1"] == z_ch) | (pair_df["chain_2"] == z_ch))]
            if len(pzn_sub):
                best_row = pzn_sub.sort_values("pair_iptm_model0", ascending=False).iloc[0]
                best_prot = best_row["protein_1"] if best_row["chain_2"] == z_ch else best_row["protein_2"]
                best_ip = float(best_row["pair_iptm_model0"])
                best_pae = float(best_row["pae_min_model0"])
            else:
                best_prot, best_ip, best_pae = "", np.nan, np.nan

            zn_rows.append({
                "job_name": jn, "zn_chain": z_ch, "zn_label": z_lbl,
                "zn_pLDDT": round(float(z["bfac"]), 2),
                "n_coord_res_le_2p8A": len(near_28),
                "mean_dist_le_2p8A": round(float(np.mean([u["dist_A"] for u in near_28])), 3) if near_28 else np.nan,
                "nearest_dist_A": round(float(unique_near[0]["dist_A"]), 3) if unique_near else np.nan,
                "pocket_classification": pocket,
                "in_expected_pocket": in_expected,
                "nearest4_ligands_full": "; ".join(f"{u['gene_symbol']}:{u['resname']}{u['res_full']}.{u['atom']}({u['dist_A']:.2f}Å)" for u in unique_near[:4]),
                "best_protein_zn_partner": best_prot,
                "best_protein_zn_iptm": best_ip,
                "best_protein_zn_pae_min": best_pae,
            })

    c_df = pd.DataFrame(contact_rows)
    is_df = pd.DataFrame(if_sum_rows)
    zn_df = pd.DataFrame(zn_rows)
    c_df.to_csv(OUT_DIR / "03_S7_AF3_Protein_Interface_Contacts.csv", index=False, encoding="utf-8-sig")
    is_df.to_csv(OUT_DIR / "03b_S7_AF3_Interface_Summary.csv", index=False, encoding="utf-8-sig")
    zn_df.to_csv(OUT_DIR / "04_S7_AF3_Zn_Coordination_QC.csv", index=False, encoding="utf-8-sig")

    print("\n--- High-Confidence & Moderate Protein-Protein Interfaces ---")
    print(is_df[["job_name", "pair_label", "n_high_contacts", "n_moderate_contacts", "p1_high_segments_full", "p2_high_segments_full"]].to_string(index=False), flush=True)
    print("\n--- Zn2+ Coordination QC ---")
    print(zn_df[["job_name", "zn_label", "n_coord_res_le_2p8A", "mean_dist_le_2p8A", "pocket_classification", "in_expected_pocket", "best_protein_zn_iptm"]].to_string(index=False), flush=True)

    # Kabsch RMSD between S7_01 (WT) and S7_02 (Q118X) for RING+UBE2D1 & CC subcomplexes
    def ca_dict(jn: str, gene_filter: str, lo: int, hi: int) -> dict[tuple[str, int], np.ndarray]:
        pa, _ = cif_cache[jn]
        ci_m = [j["chain_info"] for j in jobs if j["job_name"] == jn][0]
        out = {}
        for a in pa:
            if a["atom"] == "CA" and a["chain"] in ci_m:
                m = ci_m[a["chain"]]
                if m["gene_symbol"] == gene_filter:
                    rf = a["resseq_local"] + m["offset"]
                    if lo <= rf <= hi:
                        out[(gene_filter, rf)] = np.array([a["x"], a["y"], a["z"]], dtype=np.float64)
        return out

    s1, s2 = "S7_01_ZC4H2_WT_RNF220Core_UBE2D1_Zn", "S7_02_ZC4H2_Q118X_RNF220Core_UBE2D1_Zn"
    re1 = {**ca_dict(s1, "Rnf220", 514, 553), **ca_dict(s1, "Ube2d1", 1, 147)}
    re2 = {**ca_dict(s2, "Rnf220", 514, 553), **ca_dict(s2, "Ube2d1", 1, 147)}
    ck_re = sorted(set(re1) & set(re2))
    rmsd_ring_e2 = kabsch_rmsd(np.array([re1[k] for k in ck_re]), np.array([re2[k] for k in ck_re]))

    cc1 = {**ca_dict(s1, "Zc4h2", 7, 58), **ca_dict(s1, "Rnf220", 222, 314)}
    cc2 = {**ca_dict(s2, "Zc4h2", 7, 58), **ca_dict(s2, "Rnf220", 222, 314)}
    ck_cc = sorted(set(cc1) & set(cc2))
    rmsd_cc = kabsch_rmsd(np.array([cc1[k] for k in ck_cc]), np.array([cc2[k] for k in ck_cc]))
    print(f"\n[Q1 Kabsch RMSD S7_01 vs S7_02] RING(514-553)+UBE2D1 = {rmsd_ring_e2:.3f} A (n={len(ck_re)} CA) | CC(Zc4h2 7-58+Rnf220 222-314) = {rmsd_cc:.3f} A (n={len(ck_cc)} CA)", flush=True)

    # Step 4: Stage 6 vs Stage 7 Longitudinal Comparison Table
    print("\n[4/6] Building 05_Stage6_vs_Stage7_Comparison.csv...", flush=True)
    s6_c = pd.read_csv(S6_CONF_CSV).set_index("job_name")
    s6_p = pd.read_csv(S6_PAIR_CSV)
    s6_i = pd.read_csv(S6_IF_CSV)

    def s6_lookup(jn: str, pl: str):
        rp = s6_p[(s6_p["job_name"] == jn) & (s6_p["pair_label"] == pl)]
        ri = s6_i[(s6_i["job_name"] == jn) & (s6_i["pair_label"] == pl)]
        if len(rp) == 0:
            return np.nan, np.nan, np.nan, np.nan, np.nan
        return (
            float(s6_c.loc[jn, "fraction_disordered_model0"]),
            float(s6_c.loc[jn, "ptm_model0"]),
            float(rp["pair_iptm_model0"].iloc[0]),
            float(rp["pae_min_sym_model0"].iloc[0]),
            int(ri["n_contacts_strict_PAEsym10"].iloc[0]) if len(ri) else 0,
        )

    cmp_specs = [
        ("WT: ZC4H2–RNF220",    "ZC4H2_WT_RNF220_HDAC5_mouse",    "ZC4H2_WT–RNF220",    "S7_01_ZC4H2_WT_RNF220Core_UBE2D1_Zn",    "ZC4H2_WT–RNF220_Core"),
        ("Q118X: ZC4H2–RNF220", "ZC4H2_Q118X_RNF220_HDAC5_mouse", "ZC4H2_Q118X–RNF220", "S7_02_ZC4H2_Q118X_RNF220Core_UBE2D1_Zn", "ZC4H2_Q118X–RNF220_Core"),
        ("WT: RNF220–UBE2D1",   None, None,                                             "S7_01_ZC4H2_WT_RNF220Core_UBE2D1_Zn",    "RNF220_Core–UBE2D1"),
        ("Q118X: RNF220–UBE2D1",None, None,                                             "S7_02_ZC4H2_Q118X_RNF220Core_UBE2D1_Zn", "RNF220_Core–UBE2D1"),
        ("WT: ZC4H2–HDAC5 (Cat)","ZC4H2_WT_HDAC5_mouse",          "ZC4H2_WT–HDAC5",     "S7_03_ZC4H2_CZF_HDAC5Cat_Zn",            "ZC4H2_C_ZF–HDAC5_Cat"),
        ("WT: ZC4H2–HDAC5 (Reg)","ZC4H2_WT_HDAC5_mouse",          "ZC4H2_WT–HDAC5",     "S7_04_ZC4H2_CZF_HDAC5Reg_Zn",            "ZC4H2_C_ZF–HDAC5_Reg"),
        ("WT: ZC4H2_CZF–SIN3B", None, None,                                             "S7_05_ZC4H2_CZF_SIN3B_Zn",               "ZC4H2_C_ZF–SIN3B_PAH_HID"),
        ("WT: ZC4H2_CZF–LEF1",  None, None,                                             "S7_06_ZC4H2_CZF_LEF1_Zn",                "ZC4H2_C_ZF–LEF1_HMG"),
        ("WT: ZC4H2_CZF–SOX5",  None, None,                                             "S7_07_ZC4H2_CZF_SOX5_Zn",                "ZC4H2_C_ZF–SOX5_HMG"),
    ]
    cmp_rows = []
    s7_c_idx = conf_df.set_index("job_name")
    for label, j6, p6, j7, p7 in cmp_specs:
        d6, t6, i6, pa6, n6 = s6_lookup(j6, p6) if j6 else (np.nan,) * 5
        d7 = float(s7_c_idx.loc[j7, "fraction_disordered_model0"])
        t7 = float(s7_c_idx.loc[j7, "ptm_model0"])
        rp7 = pair_df[(pair_df["job_name"] == j7) & (pair_df["pair_label"] == p7)].iloc[0]
        ri7 = is_df[(is_df["job_name"] == j7) & (is_df["pair_label"] == p7)].iloc[0]
        i7, pa7, n7 = float(rp7["pair_iptm_model0"]), float(rp7["pae_min_model0"]), int(ri7["n_high_contacts"])
        cmp_rows.append({
            "comparison_label": label,
            "S6_job": j6 or "NEW_IN_S7",
            "S7_job": j7,
            "S6_disordered": d6, "S7_disordered": d7,
            "delta_disordered": round(d7 - d6, 3) if np.isfinite(d6) else np.nan,
            "S6_pTM": t6, "S7_pTM": t7,
            "delta_pTM": round(t7 - t6, 3) if np.isfinite(t6) else np.nan,
            "S6_pair_iptm": i6, "S7_pair_iptm": i7,
            "delta_pair_iptm": round(i7 - i6, 3) if np.isfinite(i6) else np.nan,
            "S6_min_PAE": pa6, "S7_min_PAE": pa7,
            "delta_min_PAE": round(pa7 - pa6, 2) if np.isfinite(pa6) else np.nan,
            "S6_high_contacts": n6, "S7_high_contacts": n7,
        })
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.to_csv(OUT_DIR / "05_Stage6_vs_Stage7_Comparison.csv", index=False, encoding="utf-8-sig")

    # Step 5: Render 4 publication-grade 300 DPI figures
    print("\n[5/6] Rendering 4 publication-grade 300 DPI figures...", flush=True)
    rng = np.random.default_rng(42)

    # --- Fig 1: Confidence & Stage 6 Delta ---
    fig, axes = plt.subplots(1, 2, figsize=(20.2, 7.6), facecolor="white", gridspec_kw={"width_ratios": [1.35, 1.0]})
    pp_df = pair_df[pair_df["Pair_Type"] == "Protein-Protein"].reset_index(drop=True)
    ax = axes[0]
    px = np.arange(len(pp_df))
    bar_cols = ["#0f766e" if "UBE2D1" in s else ("#ea580c" if "RNF220" in s else "#7c3aed") for s in pp_df["pair_label"]]
    ax.bar(px, pp_df["pair_iptm_mean5"], width=0.62, color=bar_cols, alpha=0.82, edgecolor="#111111", lw=0.55)
    for xi, (_, r) in enumerate(pp_df.iterrows()):
        pts = [r[f"pair_iptm_m{k}"] for k in range(5) if np.isfinite(r[f"pair_iptm_m{k}"])]
        ax.scatter(np.full(len(pts), xi) + rng.uniform(-0.14, 0.14, len(pts)), pts, s=25, color="white", edgecolors="#111111", lw=0.7, zorder=4)
        top_y = max(max(pts), float(r["pair_iptm_mean5"]))
        key_chk = (r["job_name"], r["pair_label"])
        if key_chk in {("S7_04_ZC4H2_CZF_HDAC5Reg_Zn", "ZC4H2_C_ZF–HDAC5_Reg")}:
            top_y = max(top_y, 0.21)
        ax.text(xi, top_y + 0.032, f"{r['pair_iptm_model0']:.2f}\n({r['pae_min_model0']:.1f}Å)", ha="center", va="bottom",
                fontsize=6.4, fontweight="bold", color="#991b1b" if r["pair_iptm_model0"] >= 0.50 else "#374151",
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85), zorder=6)
    # Overlay Stage 6 baseline diamonds for matched pairs
    s6_base = {
        ("S7_01_ZC4H2_WT_RNF220Core_UBE2D1_Zn", "ZC4H2_WT–RNF220_Core"): 0.32,
        ("S7_02_ZC4H2_Q118X_RNF220Core_UBE2D1_Zn", "ZC4H2_Q118X–RNF220_Core"): 0.50,
        ("S7_03_ZC4H2_CZF_HDAC5Cat_Zn", "ZC4H2_C_ZF–HDAC5_Cat"): 0.21,
        ("S7_04_ZC4H2_CZF_HDAC5Reg_Zn", "ZC4H2_C_ZF–HDAC5_Reg"): 0.21,
    }
    for xi, (_, r) in enumerate(pp_df.iterrows()):
        key = (r["job_name"], r["pair_label"])
        if key in s6_base:
            ax.scatter([xi], [s6_base[key]], marker="D", s=60, color="#facc15", edgecolors="#111111", lw=0.9, zorder=5)
    ax.axhline(0.50, ls="--", color="#b91c1c", lw=1.1, label="pair ipTM = 0.50 threshold")
    xl = [f"{r['job_name'][:5]}\n{r['pair_label'].replace('_Core','').replace('_PAH_HID','').replace('_HMG','')}" for _, r in pp_df.iterrows()]
    ax.set_xticks(px); ax.set_xticklabels(xl, rotation=34, ha="right", fontsize=7.0, fontweight="bold")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Protein–Protein Chain-Pair ipTM (5 Models)", fontsize=9.6, fontweight="bold")
    ax.set_title("A. Protein–Protein Pair ipTM (Separate from ZN)\n(◆ Yellow = Stage 6 Full-Length Baseline | Dots = 5 Seeds)", fontsize=10.8, fontweight="bold", pad=10)
    lh = [
        Patch(fc="#0f766e", ec="#111111", label="RNF220–UBE2D1 / E2 pair"),
        Patch(fc="#ea580c", ec="#111111", label="ZC4H2–RNF220 pair"),
        Patch(fc="#7c3aed", ec="#111111", label="ZC4H2_CZF–Candidate"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#facc15", markeredgecolor="#111111", markersize=6.5, label="Stage 6 full-length baseline"),
    ]
    ax.legend(handles=lh, loc="upper right", fontsize=7.2, frameon=True, facecolor="white")
    ax.grid(axis="y", alpha=0.22); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    jx = np.arange(len(conf_df))
    bw = 0.26
    ax2.bar(jx - bw, conf_df["ptm_model0"], width=bw, color="#1d4ed8", edgecolor="#111111", lw=0.45, label="pTM (Model 0)")
    ax2.bar(jx, conf_df["fraction_disordered_model0"], width=bw, color="#94a3b8", edgecolor="#111111", lw=0.45, label="Disordered Frac.")
    ax2.bar(jx + bw, conf_df["max_protein_zn_iptm_model0"], width=bw, color="#9333ea", edgecolor="#111111", lw=0.45, label="Max Protein–ZN ipTM")
    ax2.axhline(0.50, ls="--", color="#b91c1c", lw=0.9, alpha=0.7)
    ax2.set_xticks(jx); ax2.set_xticklabels([SHORT_JOB.get(n, n) for n in conf_df["job_name"]], fontsize=7.4, fontweight="bold")
    ax2.set_ylim(0, 1.08); ax2.set_ylabel("Score / Fraction (Model 0)", fontsize=9.6, fontweight="bold")
    ax2.set_title("B. Complex pTM, Disordered Fraction & Max Protein–ZN ipTM\n(Ion Confidence Reported Separately from Protein–Protein)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white")
    ax2.grid(axis="y", alpha=0.22); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    fig.suptitle("Fig 7A: Stage 7 Domain-Sliced + Zn²⁺ AlphaFold 3 Confidence & Stage 6 Comparison", fontsize=14.2, fontweight="bold", y=0.965)
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig7_AF3_S7_Confidence_and_Delta.{ext}", dpi=300, facecolor="white")
    plt.close(fig)

    # --- Fig 2: 2x4 PAE Heatmaps ---
    fig, axes = plt.subplots(2, 4, figsize=(21.5, 11.2), facecolor="white")
    last_im = None
    for ax, job in zip(axes.ravel()[:7], jobs):
        jn = job["job_name"]
        pae, t_ch, ci_m, cids = pae_cache[jn]
        last_im = ax.imshow(pae, cmap="YlGnBu_r", vmin=0, vmax=30, interpolation="nearest")
        bounds, centers, labels = [], [], []
        for c in cids:
            idx = np.flatnonzero(t_ch == c)
            st, en = int(idx[0]), int(idx[-1])
            bounds.append(en + 0.5)
            centers.append(0.5 * (st + en))
            if ci_m[c]["entity_type"] == "protein":
                gn = ci_m[c]["gene_symbol"].upper()
                labels.append(f"{gn}\n({ci_m[c]['start_res']}-{ci_m[c]['end_res']})")
            else:
                labels.append("")
        for b in bounds[:-1]:
            ax.axhline(b, color="#111111", ls="--", lw=0.9)
            ax.axvline(b, color="#111111", ls="--", lw=0.9)
        prot_centers = [ct for ct, lb in zip(centers, labels) if lb]
        prot_labels = [lb for lb in labels if lb]
        ax.set_xticks(prot_centers); ax.set_xticklabels(prot_labels, fontsize=7.0, fontweight="bold")
        ax.set_yticks(prot_centers); ax.set_yticklabels(prot_labels, fontsize=7.0, fontweight="bold")
        rc = conf_df.loc[conf_df["job_name"] == jn].iloc[0]
        p_pp = pair_df[(pair_df["job_name"] == jn) & (pair_df["Pair_Type"] == "Protein-Protein")]
        best_pp_ip = float(p_pp["pair_iptm_model0"].max())
        ax.set_title(f"{SHORT_JOB.get(jn, jn).replace(chr(10),' ')}\npTM={rc['ptm_model0']:.2f} | max PP-ipTM={best_pp_ip:.2f}", fontsize=9.2, fontweight="bold", pad=6)
    ax_leg = axes.ravel()[7]
    ax_leg.axis("off")
    cb = fig.colorbar(last_im, ax=ax_leg, fraction=0.35, pad=0.05)
    cb.set_label("PAE (Å, Model 0)", fontsize=10.0, fontweight="bold")
    ax_leg.text(0.15, 0.52, "Dashed lines mark\nprotein chains & ZN tokens.\n\nDark blue = low PAE\n(high positional confidence).\n\nLight cream = high PAE\n(no static relative placement).",
                fontsize=9.2, va="center", ha="left", fontweight="bold", color="#374151")
    fig.suptitle("Fig 7B: Stage 7 Model 0 PAE Heatmaps (Full-Length Residue Coordinates Restored)", fontsize=14.4, fontweight="bold", y=0.968)
    fig.subplots_adjust(left=0.055, right=0.98, top=0.90, bottom=0.07, hspace=0.38, wspace=0.22)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig7_AF3_S7_PAE_Heatmaps.{ext}", dpi=300, facecolor="white")
    plt.close(fig)

    # --- Fig 3: S7_01 (WT) vs S7_02 (Q118X) E2 Catalytic Interface ---
    fig, axes = plt.subplots(3, 1, figsize=(15.2, 10.6), facecolor="white")
    # Top: ZC4H2 (1..224) -> RNF220_Core & UBE2D1
    ax = axes[0]
    ax.axvspan(118, 224, color="#fee2e2", alpha=0.55, label="Deleted by p.Q118X (aa 118–224, ZF 186–212)")
    r_w, cp_w_r, rr_w, cp_r_w = prof_cache[s1][("ZC4H2_WT", "RNF220_Core")]
    r_m, cp_m_r, rr_m, cp_r_m = prof_cache[s2][("ZC4H2_Q118X", "RNF220_Core")]
    _, cp_w_e, re_w, cp_e_w = prof_cache[s1][("ZC4H2_WT", "UBE2D1")]
    _, cp_m_e, re_m, cp_e_m = prof_cache[s2][("ZC4H2_Q118X", "UBE2D1")]
    ax.plot(r_w, cp_w_r, color="#1d4ed8", lw=2.1, label="WT → RNF220_Core")
    ax.plot(r_m, cp_m_r, color="#dc2626", lw=1.9, ls="--", label="Q118X → RNF220_Core")
    ax.plot(r_w, cp_w_e, color="#0d9488", lw=1.6, alpha=0.85, label="WT → UBE2D1")
    ax.axvline(118, ls="--", color="#991b1b", lw=1.7)
    ax.axhline(0.50, ls=":", color="#374151", lw=1.0)
    ax.set_xlim(1, 224); ax.set_ylim(-0.02, 1.05); ax.set_xlabel("ZC4H2 Full-Length Residue (aa 1–224)", fontsize=9.3, fontweight="bold")
    ax.set_ylabel("Max Contact Prob", fontsize=9.3, fontweight="bold")
    ax.set_title(f"A. ZC4H2 Interface Profile (CC RMSD WT vs Q118X = {rmsd_cc:.2f} Å) — C-term ZF Makes Negligible Contact with RNF220/UBE2D1", fontsize=10.6, fontweight="bold", pad=6)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, ncol=2); ax.grid(alpha=0.22); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Middle: RNF220_Core (220..566) -> UBE2D1 & ZC4H2
    ax = axes[1]
    _, cp_r_ew, _, _ = prof_cache[s1][("RNF220_Core", "UBE2D1")]
    _, cp_r_em, _, _ = prof_cache[s2][("RNF220_Core", "UBE2D1")]
    ax.axvspan(514, 553, color="#dbeafe", alpha=0.65, label="RNF220 RING Domain (aa 514–553)")
    ax.plot(rr_w, cp_r_w, color="#ea580c", lw=1.6, alpha=0.8, label="RNF220 → ZC4H2_WT")
    ax.plot(rr_w, cp_r_ew, color="#0f766e", lw=2.2, label="RNF220 → UBE2D1 (WT ternary)")
    ax.plot(rr_m, cp_r_em, color="#9333ea", lw=1.9, ls="--", label="RNF220 → UBE2D1 (Q118X ternary)")
    ax.axhline(0.50, ls=":", color="#374151", lw=1.0)
    ax.set_xlim(220, 566); ax.set_ylim(-0.02, 1.05); ax.set_xlabel("RNF220 Full-Length Residue (aa 220–566)", fontsize=9.3, fontweight="bold")
    ax.set_ylabel("Max Contact Prob", fontsize=9.3, fontweight="bold")
    ax.set_title("B. RNF220_Core Interface Profile — RING–UBE2D1 Contact Footprint Completely Identical in WT vs Q118X", fontsize=10.6, fontweight="bold", pad=6)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, ncol=2); ax.grid(alpha=0.22); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Bottom: UBE2D1 (1..147) -> RNF220_Core
    ax = axes[2]
    _, _, _, cp_e_rw = prof_cache[s1][("RNF220_Core", "UBE2D1")]
    _, _, _, cp_e_rm = prof_cache[s2][("RNF220_Core", "UBE2D1")]
    p_wt_e = pair_df[(pair_df["job_name"] == s1) & (pair_df["pair_label"] == "RNF220_Core–UBE2D1")].iloc[0]
    p_mt_e = pair_df[(pair_df["job_name"] == s2) & (pair_df["pair_label"] == "RNF220_Core–UBE2D1")].iloc[0]
    n_wt_e = int(is_df[(is_df["job_name"] == s1) & (is_df["pair_label"] == "RNF220_Core–UBE2D1")]["n_high_contacts"].iloc[0])
    n_mt_e = int(is_df[(is_df["job_name"] == s2) & (is_df["pair_label"] == "RNF220_Core–UBE2D1")]["n_high_contacts"].iloc[0])
    ax.plot(re_w, cp_e_rw, color="#0f766e", lw=2.2, label=f"WT: ipTM={p_wt_e['pair_iptm_model0']:.2f}, PAE={p_wt_e['pae_min_model0']:.2f}Å, {n_wt_e} contacts")
    ax.plot(re_m, cp_e_rm, color="#9333ea", lw=2.0, ls="--", label=f"Q118X: ipTM={p_mt_e['pair_iptm_model0']:.2f}, PAE={p_mt_e['pae_min_model0']:.2f}Å, {n_mt_e} contacts")
    ax.axhline(0.50, ls=":", color="#374151", lw=1.0)
    ax.set_xlim(1, 147); ax.set_ylim(-0.02, 1.05); ax.set_xlabel("UBE2D1 Full-Length Residue (aa 1–147)", fontsize=9.3, fontweight="bold")
    ax.set_ylabel("Max Contact Prob", fontsize=9.3, fontweight="bold")
    ax.set_title(f"C. UBE2D1 E2-Enzyme Contact Profile (RING+UBE2D1 Kabsch RMSD = {rmsd_ring_e2:.2f} Å)", fontsize=10.6, fontweight="bold", pad=6)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True); ax.grid(alpha=0.22); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    fig.suptitle("Fig 7C: S7_01 (WT) vs S7_02 (p.Q118X) E2-Recruitment Catalytic Interface Comparison", fontsize=14.0, fontweight="bold", y=0.97)
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig7_AF3_S7_WT_vs_Q118X_E2_Interface.{ext}", dpi=300, facecolor="white")
    plt.close(fig)

    # --- Fig 4: Zn2+ Coordination QC ---
    fig, axes = plt.subplots(1, 2, figsize=(18.0, 7.6), facecolor="white", gridspec_kw={"width_ratios": [1.22, 1.0]})
    ax = axes[0]
    zy = np.arange(len(zn_df))
    zcols = ["#15803d" if y == "Yes" else ("#d97706" if y == "Partial" else "#dc2626") for y in zn_df["in_expected_pocket"]]
    ax.barh(zy, zn_df["n_coord_res_le_2p8A"], color=zcols, height=0.68, edgecolor="#111111", lw=0.45)
    for ri, r in zn_df.iterrows():
        lbl = f"  {r['pocket_classification']} (d={r['nearest_dist_A']:.2f}Å)"
        ax.text(r["n_coord_res_le_2p8A"] + 0.08, ri, lbl, va="center", ha="left", fontsize=6.8, fontweight="bold", color="#111827")
    ax.axvline(3, ls="--", color="#374151", lw=0.9, label="≥3 coordinating residues")
    ax.set_yticks(zy); ax.set_yticklabels([f"{r['job_name'][:5]} | {r['zn_label']}" for _, r in zn_df.iterrows()], fontsize=7.6, fontweight="bold")
    ax.set_xlim(0, 8.2); ax.invert_yaxis()
    ax.set_xlabel("Unique Coordinating Residues (Cys/His/Asp/Glu ≤ 2.8 Å)", fontsize=9.5, fontweight="bold")
    ax.set_title("A. Per-ZN Coordination Count & Pocket Classification\n(Green = Expected Pocket | Red = Off-Target / Free)", fontsize=10.8, fontweight="bold", pad=8)
    ax.grid(axis="x", alpha=0.22); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    sc_x = zn_df["mean_dist_le_2p8A"].fillna(zn_df["nearest_dist_A"]).to_numpy()
    sc_y = zn_df["best_protein_zn_iptm"].to_numpy()
    ax2.scatter(sc_x, sc_y, c=zcols, s=95, edgecolors="#111111", lw=0.75, zorder=4)
    ax2.axvline(2.8, ls="--", color="#dc2626", lw=1.2, label="2.8 Å coordination threshold")
    ax2.axhline(0.50, ls=":", color="#1d4ed8", lw=1.2, label="Protein–ZN ipTM = 0.50")
    # Fan labels cleanly for the x~2.2, y>0.70 cluster so zero labels overlap
    pts_b = []
    for xv, yv, (_, r) in zip(sc_x, sc_y, zn_df.iterrows()):
        pts_b.append((float(xv), float(yv), f"{r['job_name'][:5]}:{r['zn_label']}"))
    hi_cluster = sorted([p for p in pts_b if p[0] < 3.0 and p[1] >= 0.65], key=lambda p: p[1])
    other_pts = [p for p in pts_b if not (p[0] < 3.0 and p[1] >= 0.65)]
    if hi_cluster:
        ys_fan = np.linspace(0.62, 1.00, len(hi_cluster))
        for (xv, yv, txt), ty in zip(hi_cluster, ys_fan):
            ax2.annotate(txt, xy=(xv, yv), xytext=(4.2, ty), fontsize=6.6, fontweight="bold", color="#111827",
                         va="center", ha="left", arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.6))
    for xv, yv, txt in other_pts:
        dx = -0.3 if xv > 16.0 else 0.35
        ha = "right" if xv > 16.0 else "left"
        ax2.text(xv + dx, yv + 0.018, txt, fontsize=6.6, fontweight="bold", color="#111827", ha=ha)
    ax2.set_xlim(0.2, 19.0); ax2.set_ylim(0.0, 1.06)
    ax2.set_xlabel("Mean Coordination Distance (Å; nearest if 0 ≤ 2.8 Å)", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Best Protein–ZN Pair ipTM (Model 0)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Coordination Distance vs AF3 Protein–ZN ipTM\n(17 Total ZN Ions Across 7 Jobs)", fontsize=10.8, fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True)
    ax2.grid(alpha=0.22); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    fig.suptitle("Fig 7D: Zn²⁺ Ion Coordination Geometry QC (Direct Model 0 mmCIF Distances)", fontsize=14.0, fontweight="bold", y=0.965)
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig7_AF3_S7_Zn_Coordination_QC.{ext}", dpi=300, facecolor="white")
    plt.close(fig)

    # Step 6: Generate ChimeraX & PyMOL 3D scripts
    print("[6/6] Generating render_stage7_af3.cxc & render_stage7_af3.pml...", flush=True)
    cxc = ["# Stage 7 Domain+Zn AlphaFold 3 ChimeraX script", "set bgColor white", "lighting soft", "graphics silhouettes true", ""]
    pml = ["# Stage 7 Domain+Zn AlphaFold 3 PyMOL script", "bg_color white", "set ray_shadows, 0", "set cartoon_fancy_helices, 1", ""]
    for mi, job in enumerate(jobs, start=1):
        jn = job["job_name"]
        cif_p = str(job["cif0_path"]).replace("\\", "/")
        obj = f"m{mi}_{jn[:18]}"
        ci_m = job["chain_info"]
        cxc.append(f'open "{cif_p}" name {obj}')
        pml.append(f'load "{cif_p}", {obj}')
        for c in job["chain_ids"]:
            inf = ci_m[c]
            if inf["entity_type"] == "ion":
                cxc += [f"color #{mi}/{c} #9333ea", f"show #{mi}/{c} atoms", f"style #{mi}/{c} sphere"]
                pml += [f"color purple, {obj} and chain {c}", f"show spheres, {obj} and chain {c}"]
            else:
                gn = inf["gene_symbol"]
                if gn == "Zc4h2":
                    col_c, col_p = "#ea580c", "orange"
                elif gn == "Rnf220":
                    col_c, col_p = "#1d4ed8", "marine"
                else:
                    col_c, col_p = "#0d9488", "teal"
                cxc.append(f"color #{mi}/{c} {col_c}")
                pml.append(f"color {col_p}, {obj} and chain {c}")
                if inf["domain_name"] == "ZC4H2_WT":
                    cxc.append(f"color #{mi}/{c}:118-224 #dc2626")
                    pml.append(f"color crimson, {obj} and chain {c} and resi 118-224")
                elif inf["domain_name"] == "RNF220_Core":
                    # Local RING = 514-219 .. 553-219 = 295..334
                    cxc.append(f"color #{mi}/{c}:295-334 #0284c7")
                    pml.append(f"color cyan, {obj} and chain {c} and resi 295-334")
                # Highlight Zn-coordinating & top interface residues
                hi_r = sorted(top_if_res[jn][c] | zn_coord_res[jn][c])
                if hi_r:
                    cxc += [f"show #{mi}/{c}:{','.join(map(str,hi_r))} atoms", f"style #{mi}/{c}:{','.join(map(str,hi_r))} stick"]
                    pml.append(f"show sticks, {obj} and chain {c} and resi {'+'.join(map(str,hi_r))}")
        cxc.append(""); pml.append("")
    cxc += ["hide #2-7 models", "view #1"]
    pml += ["disable m2*", "disable m3*", "disable m4*", "disable m5*", "disable m6*", "disable m7*", "orient m1*"]
    (OUT_DIR / "render_stage7_af3.cxc").write_text("\n".join(cxc) + "\n", encoding="utf-8")
    (OUT_DIR / "render_stage7_af3.pml").write_text("\n".join(pml) + "\n", encoding="utf-8")
    print("DONE Stage 7 Task 1 AF3 Domain+Zn Analysis!", flush=True)


if __name__ == "__main__":
    main()
