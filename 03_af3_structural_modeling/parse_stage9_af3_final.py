r"""Stage 9 Final 5-Job AlphaFold 3 Closure Parser (Stage-7-Parity Analysis).

Processes newly downloaded Stage 9 .zip archive(s) in af3_outputs/, strictly skipping
Stage 6 (folds_2026_12_23_13_17.zip) and Stage 7 (folds_2026_12_23_15_34.zip).
Outputs tables, 300 DPI PNG/PDF figures, and ChimeraX/PyMOL rendering scripts to:
  stage9_final_integration/af3_final_closure/analysis/
"""

from __future__ import annotations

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

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})

AF3_OUTPUTS = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage5_validation_and_af3\af3_outputs")
S7_AN_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage7_final_closure\af3_domain_zn_analysis")
S7_EXT_DIR = S7_AN_DIR / "extracted"
S9_AF3_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage9_final_integration\af3_final_closure")
BATCH_JSON = S9_AF3_DIR / "AF3_Stage9_Final_5Jobs_Batch.json"
MANIFEST_CSV = S9_AF3_DIR / "02b_AF3_Stage9_Sequence_Manifest.csv"
OUT_DIR = S9_AF3_DIR / "analysis"

SKIP_ZIPS = {"folds_2026_12_23_13_17.zip", "folds_2026_12_23_15_34.zip"}
COORD_ATOMS = {"CYS": {"SG"}, "HIS": {"ND1", "NE2"}, "ASP": {"OD1", "OD2"}, "GLU": {"OE1", "OE2"}}
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def map_res_to_wt(label: str, full_start: int, local_res: int) -> tuple[int, str]:
    """Map local 1-based residue index to full-length WT-aligned residue number & display tag."""
    if label == "ZC4H2_L117del":
        if local_res <= 116:
            return local_res, f"{local_res}"
        wt_pos = local_res + 1  # L117 deleted: local 117 -> WT 118, local 188 -> WT 189
        return wt_pos, f"{local_res}(WT{wt_pos})"
    if label == "ZC4H2_Q118Kfs68":
        if local_res <= 117:
            return local_res, f"{local_res}"
        return local_res, f"{local_res}(fs)"
    full_pos = local_res + (full_start - 1)
    return full_pos, f"{full_pos}"


def compress_segments(nums: list[int]) -> str:
    if not nums:
        return "None"
    vals = sorted(set(nums))
    segs, start, prev = [], vals[0], vals[0]
    for v in vals[1:]:
        if v == prev + 1:
            prev = v
        else:
            segs.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = v
    segs.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ", ".join(segs)


def parse_cif_atoms(cif_path: Path) -> list[dict]:
    cols, atoms, in_loop, reading = [], [], False, False
    with open(cif_path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s == "loop_":
                cols, in_loop, reading = [], False, True
                continue
            if reading and s.startswith("_atom_site."):
                cols.append(s.split(".", 1)[1])
                in_loop = True
                continue
            if reading and not s.startswith("_"):
                reading = False
            if in_loop:
                if not s or s.startswith("#") or s.startswith("loop_") or s.startswith("_"):
                    if atoms:
                        break
                    continue
                p = s.split()
                if len(p) >= len(cols) and p[0] in ("ATOM", "HETATM"):
                    rec = dict(zip(cols, p))
                    raw_seq = rec.get("label_seq_id", ".")
                    seq_i = int(raw_seq) if raw_seq.isdigit() else 1
                    atoms.append({
                        "rec_type": p[0],
                        "chain": rec["label_asym_id"],
                        "resseq": seq_i,
                        "resname": rec["label_comp_id"],
                        "atom": rec["label_atom_id"],
                        "elem": rec["type_symbol"].upper(),
                        "x": float(rec["Cartn_x"]),
                        "y": float(rec["Cartn_y"]),
                        "z": float(rec["Cartn_z"]),
                        "bfac": float(rec.get("B_iso_or_equiv", "0")),
                    })
    return atoms


def get_ca_dict(cif_path: Path) -> dict[tuple[str, int], np.ndarray]:
    """Return {(chain_id, local_resseq): xyz} for CA atoms."""
    ca = {}
    for a in parse_cif_atoms(cif_path):
        if a["rec_type"] == "ATOM" and a["atom"] == "CA":
            ca[(a["chain"], a["resseq"])] = np.array([a["x"], a["y"], a["z"]], dtype=float)
    return ca


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Compute SVD Kabsch RMSD with proper reflection check."""
    assert P.shape == Q.shape and P.shape[0] >= 3
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d if d != 0 else 1.0])
    R = Vt.T @ D @ U.T
    P_rot = Pc @ R.T
    return float(np.sqrt(np.mean(np.sum((P_rot - Qc) ** 2, axis=1))))


def extract_paired_ca(ca1: dict, spec1: list[tuple[str, int]], ca2: dict, spec2: list[tuple[str, int]]) -> tuple[np.ndarray, np.ndarray]:
    p_list, q_list = [], []
    for k1, k2 in zip(spec1, spec2):
        if k1 in ca1 and k2 in ca2:
            p_list.append(ca1[k1])
            q_list.append(ca2[k2])
    return np.array(p_list), np.array(q_list)


def ordered_unique(seq: list[str]) -> list[str]:
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def classify_zn_pocket(hits_meta: list[dict], job_name: str) -> tuple[str, str]:
    """Classify Zn2+ coordination pocket using WT-aligned residue coordinates."""
    if not hits_meta:
        return "Uncoordinated_or_Free", "No"
    if len(hits_meta) < 3:
        top = hits_meta[0]
        if top["label"] == "ZC4H2_Q118Kfs68" and top["local_pos"] >= 118:
            return f"NeoTail_Artifact ({top['label']}:{top['wt_tag']})", "No"
        return f"UnderCoordinated_{len(hits_meta)}lig ({top['label']}:{top['wt_tag']})", "No"

    # Count ligands in canonical pockets
    ring_n = sum(1 for h in hits_meta if h["label"] == "RNF220_Core" and 514 <= h["wt_pos"] <= 553)
    czf_n = sum(
        1 for h in hits_meta
        if h["label"] in ("ZC4H2_WT", "ZC4H2_C_ZF", "ZC4H2_L117del")
        and 186 <= h["wt_pos"] <= 212
    )
    if ring_n >= 3:
        return "RNF220_RING (514-553)", "Yes"
    if czf_n >= 3:
        return "ZC4H2_C4H2_ZF (WT 186-212)", "Yes"
    neotail_n = sum(1 for h in hits_meta if h["label"] == "ZC4H2_Q118Kfs68" and h["local_pos"] >= 118)
    if neotail_n >= 1:
        tags = ",".join(f"{h['label']}:{h['wt_tag']}" for h in hits_meta[:4])
        return f"OffTarget_NeoTail ({tags})", "No"
    tags = ",".join(f"{h['label']}:{h['wt_tag']}" for h in hits_meta[:4])
    return f"OffTarget_or_Interfacial ({tags})", "No"


def find_s7_cif(job_prefix: str) -> Path | None:
    hits = sorted(S7_EXT_DIR.rglob(f"*{job_prefix}*_model_0.cif"))
    if hits:
        return hits[0]
    for p in sorted(S7_EXT_DIR.rglob("*_model_0.cif")):
        if job_prefix.lower() in str(p).lower():
            return p
    return None


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ext_dir = OUT_DIR / "extracted"
    ext_dir.mkdir(parents=True, exist_ok=True)

    batch = json.loads(BATCH_JSON.read_text(encoding="utf-8"))
    expected_names = {j["name"].lower(): j for j in batch}
    manifest = pd.read_csv(MANIFEST_CSV)
    prot_meta: dict[tuple[str, str], dict] = {}
    for _, r in manifest.iterrows():
        if str(r["entity_type"]) == "proteinChain":
            prot_meta[(str(r["job_name"]).lower(), str(r["chain_id"]))] = {
                "label": str(r["label"]),
                "full_start": int(r["full_start"]),
                "full_end": int(r["full_end"]),
                "length": int(r["length_or_count"]),
            }

    zips = sorted([p for p in AF3_OUTPUTS.glob("*.zip") if p.name not in SKIP_ZIPS])
    if not zips:
        print(f"No new Stage 9 .zip archives found in {AF3_OUTPUTS} (skipped {sorted(SKIP_ZIPS)}).")
        return
    print(f"Processing Stage 9 zip(s): {[z.name for z in zips]} (skipped {sorted(SKIP_ZIPS)})")

    found_jobs: dict[str, tuple[float, Path]] = {}
    for zp in zips:
        with zipfile.ZipFile(zp, "r") as zf:
            members = zf.namelist()
            top_dirs = sorted({m.split("/")[0] for m in members if "/" in m})
            for td in top_dirs:
                if td.lower() not in expected_names:
                    print(f"  [skip unrecognized dir] {zp.name}:{td}")
                    continue
                short_id = td.lower()[:5]  # e.g. s9_01 (keeps Windows paths well under MAX_PATH)
                target = ext_dir / short_id
                target.mkdir(parents=True, exist_ok=True)
                for m in members:
                    if not m.startswith(td + "/") or m.endswith("/"):
                        continue
                    rel = m[len(td) + 1:]
                    dest = target / rel
                    if not dest.exists():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(m) as src, open(dest, "wb") as dst:
                            dst.write(src.read())
                sc_files = sorted(target.rglob("*_summary_confidences_0.json"))
                if not sc_files:
                    continue
                sc0 = json.loads(sc_files[0].read_text(encoding="utf-8"))
                rs = float(sc0.get("ranking_score", -1.0))
                if td.lower() not in found_jobs or rs > found_jobs[td.lower()][0]:
                    found_jobs[td.lower()] = (rs, sc_files[0].parent)
                else:
                    print(f"  [dedup] dropped lower-scoring duplicate for {td}: {rs:.3f}")

    print(f"Matched {len(found_jobs)}/{len(expected_names)} Stage 9 jobs.")

    sum_rows, pair_rows, zn_rows, contact_rows, if_sum_rows = [], [], [], [], []
    pae_panels: list[dict] = []
    s9_cifs: dict[str, Path] = {}
    s9_chains_by_job: dict[str, dict[str, dict]] = {}

    for jkey in [j["name"].lower() for j in batch]:
        if jkey not in found_jobs:
            continue
        _, jdir = found_jobs[jkey]
        jname = expected_names[jkey]["name"]

        sc_jsons = sorted(jdir.glob("*_summary_confidences_*.json"), key=lambda p: int(p.stem.split("_")[-1]))
        scs = [json.loads(p.read_text(encoding="utf-8")) for p in sc_jsons[:5]]
        s0 = scs[0]

        fd0 = json.loads(sorted(jdir.glob("*_full_data_0.json"))[0].read_text(encoding="utf-8"))
        tok_chains = fd0["token_chain_ids"]
        tok_res = fd0["token_res_ids"]
        chain_ids = ordered_unique(tok_chains)
        cp_iptm0 = np.array(s0["chain_pair_iptm"], dtype=float)
        assert cp_iptm0.shape == (len(chain_ids), len(chain_ids)), f"Shape mismatch in {jname}: {cp_iptm0.shape} vs {chain_ids}"

        # Build chain label mapping (protein + ZN_1..N)
        zn_idx = 0
        chain_info: dict[str, dict] = {}
        map_strs = []
        for ci in chain_ids:
            if (jkey, ci) in prot_meta:
                pm = prot_meta[(jkey, ci)]
                chain_info[ci] = {**pm, "is_zn": False}
                map_strs.append(f"{ci}={pm['label']}({pm['full_start']}-{pm['full_end']})")
            else:
                zn_idx += 1
                chain_info[ci] = {"label": f"ZN_{zn_idx}", "full_start": 1, "full_end": 1, "length": 1, "is_zn": True}
                map_strs.append(f"{ci}=ZN_{zn_idx}")
        s9_chains_by_job[jname] = chain_info

        # Compute max Protein-ZN pair ipTM in model 0
        pzn_vals = []
        for i in range(len(chain_ids)):
            for j in range(i + 1, len(chain_ids)):
                ci, cj = chain_ids[i], chain_ids[j]
                if chain_info[ci]["is_zn"] != chain_info[cj]["is_zn"]:
                    pzn_vals.append(float(cp_iptm0[i, j]))

        rs_list = [float(x.get("ranking_score", np.nan)) for x in scs]
        ip_list = [float(x.get("iptm", np.nan)) for x in scs]
        pt_list = [float(x.get("ptm", np.nan)) for x in scs]
        fd_list = [float(x.get("fraction_disordered", np.nan)) for x in scs]
        cl_list = [float(x.get("has_clash", np.nan)) for x in scs]

        s_rec = {
            "job_name": jname,
            "chain_mapping": "; ".join(map_strs),
            "n_models": len(scs),
            "ranking_score_m0": round(rs_list[0], 4),
            "ranking_score_mean5": round(float(np.mean(rs_list)), 4),
            "ranking_score_sd5": round(float(np.std(rs_list, ddof=1)) if len(rs_list) > 1 else 0.0, 4),
            "iptm_m0": round(ip_list[0], 4),
            "iptm_mean5": round(float(np.mean(ip_list)), 4),
            "iptm_sd5": round(float(np.std(ip_list, ddof=1)) if len(ip_list) > 1 else 0.0, 4),
            "ptm_m0": round(pt_list[0], 4),
            "ptm_mean5": round(float(np.mean(pt_list)), 4),
            "ptm_sd5": round(float(np.std(pt_list, ddof=1)) if len(pt_list) > 1 else 0.0, 4),
            "fraction_disordered_m0": round(fd_list[0], 4),
            "fraction_disordered_mean5": round(float(np.mean(fd_list)), 4),
            "fraction_disordered_sd5": round(float(np.std(fd_list, ddof=1)) if len(fd_list) > 1 else 0.0, 4),
            "has_clash_m0": round(cl_list[0], 4),
            "max_protein_zn_iptm_m0": round(max(pzn_vals), 4) if pzn_vals else np.nan,
        }
        for mi in range(len(scs)):
            s_rec[f"iptm_m{mi}"] = round(ip_list[mi], 4)
            s_rec[f"ptm_m{mi}"] = round(pt_list[mi], 4)
            s_rec[f"rank_m{mi}"] = round(rs_list[mi], 4)
        sum_rows.append(s_rec)

        # Chain-pair metrics across all 5 models
        pair_best_pzn: dict[str, tuple[str, float, float]] = {}
        for i in range(len(chain_ids)):
            for j in range(i + 1, len(chain_ids)):
                ci, cj = chain_ids[i], chain_ids[j]
                inf_i, inf_j = chain_info[ci], chain_info[cj]
                is_zi, is_zj = inf_i["is_zn"], inf_j["is_zn"]
                ptype = "ZN-ZN" if (is_zi and is_zj) else ("Protein-ZN" if (is_zi or is_zj) else "Protein-Protein")

                p_ips = [float(sc["chain_pair_iptm"][i][j]) if sc["chain_pair_iptm"][i][j] is not None else np.nan for sc in scs]
                p_paes_ij = [float(sc["chain_pair_pae_min"][i][j]) if sc["chain_pair_pae_min"][i][j] is not None else np.nan for sc in scs]
                p_paes_ji = [float(sc["chain_pair_pae_min"][j][i]) if sc["chain_pair_pae_min"][j][i] is not None else np.nan for sc in scs]
                p_pae_min = [np.nanmin([a, b]) if (np.isfinite(a) or np.isfinite(b)) else np.nan for a, b in zip(p_paes_ij, p_paes_ji)]

                ip0 = p_ips[0]
                pae0 = p_pae_min[0]
                if ptype == "ZN-ZN":
                    verdict = "Ion_Ion_Not_Scored"
                elif ptype == "Protein-ZN":
                    verdict = "High_Conf_Zn_Binding" if (np.isfinite(ip0) and ip0 >= 0.5) else "Low_Conf_Zn_Binding"
                    z_cid = ci if is_zi else cj
                    p_lbl = inf_j["label"] if is_zi else inf_i["label"]
                    if np.isfinite(ip0):
                        if z_cid not in pair_best_pzn or ip0 > pair_best_pzn[z_cid][1]:
                            pair_best_pzn[z_cid] = (p_lbl, ip0, pae0)
                else:
                    if ip0 >= 0.5 and pae0 <= 10.0:
                        verdict = "High_Conf_Static_Interface"
                    elif pae0 <= 10.0:
                        verdict = "Local_LowPAE_Only_Sub050_ipTM"
                    else:
                        verdict = "No_Stable_Static_Interface_Predicted"

                pr = {
                    "job_name": jname,
                    "Pair_Type": ptype,
                    "chain_1": ci,
                    "protein_1": inf_i["label"],
                    "p1_range": "ZN" if is_zi else f"{inf_i['full_start']}-{inf_i['full_end']}",
                    "chain_2": cj,
                    "protein_2": inf_j["label"],
                    "p2_range": "ZN" if is_zj else f"{inf_j['full_start']}-{inf_j['full_end']}",
                    "pair_label": f"{inf_i['label']}–{inf_j['label']}",
                    "pair_iptm_m0": round(ip0, 4) if np.isfinite(ip0) else np.nan,
                    "pair_iptm_mean5": round(float(np.nanmean(p_ips)), 4) if any(np.isfinite(p_ips)) else np.nan,
                    "pair_iptm_sd5": round(float(np.nanstd(p_ips, ddof=1)), 4) if sum(np.isfinite(p_ips)) > 1 else np.nan,
                    "pae_min_m0": round(float(pae0), 4) if np.isfinite(pae0) else np.nan,
                    "pae_min_i_to_j_m0": round(p_paes_ij[0], 4) if np.isfinite(p_paes_ij[0]) else np.nan,
                    "pae_min_j_to_i_m0": round(p_paes_ji[0], 4) if np.isfinite(p_paes_ji[0]) else np.nan,
                    "pae_min_mean5": round(float(np.nanmean(p_pae_min)), 4) if any(np.isfinite(p_pae_min)) else np.nan,
                    "rigor_verdict": verdict,
                }
                for mi in range(len(scs)):
                    pr[f"pair_iptm_m{mi}"] = round(p_ips[mi], 4) if np.isfinite(p_ips[mi]) else np.nan
                pair_rows.append(pr)

        # Parse mmCIF for residue names & Zn2+ coordination QC
        cif0 = sorted(jdir.glob("*_model_0.cif"))[0]
        s9_cifs[jname] = cif0
        atoms = parse_cif_atoms(cif0)
        res_aa1 = {}
        for a in atoms:
            if a["rec_type"] == "ATOM" and a["atom"] == "CA":
                res_aa1[(a["chain"], a["resseq"])] = AA3_TO_1.get(a["resname"], "X")

        zns = [a for a in atoms if a["elem"] == "ZN"]
        prots = [a for a in atoms if a["rec_type"] == "ATOM" and a["atom"] in COORD_ATOMS.get(a["resname"], set())]
        for z in zns:
            zc = np.array([z["x"], z["y"], z["z"]])
            all_dists = []
            for a in prots:
                d = float(np.linalg.norm(np.array([a["x"], a["y"], a["z"]]) - zc))
                ci_meta = chain_info[a["chain"]]
                wt_pos, wt_tag = map_res_to_wt(ci_meta["label"], ci_meta["full_start"], a["resseq"])
                all_dists.append({
                    "dist": d, "label": ci_meta["label"], "chain": a["chain"],
                    "resname": a["resname"], "local_pos": a["resseq"], "wt_pos": wt_pos,
                    "wt_tag": wt_tag, "atom": a["atom"],
                })
            all_dists.sort(key=lambda x: x["dist"])
            hits_28 = [h for h in all_dists if h["dist"] <= 2.8]
            # Count unique coordinating residues within 2.8 A
            seen_res = set()
            unique_hits_28 = []
            for h in hits_28:
                rk = (h["chain"], h["local_pos"])
                if rk not in seen_res:
                    seen_res.add(rk)
                    unique_hits_28.append(h)

            pocket, in_exp = classify_zn_pocket(unique_hits_28, jname)
            zn_lbl = chain_info[z["chain"]]["label"]
            best_p, best_ip, best_pae = pair_best_pzn.get(z["chain"], ("", np.nan, np.nan))
            zn_rows.append({
                "job_name": jname,
                "zn_chain": z["chain"],
                "zn_label": zn_lbl,
                "zn_pLDDT": round(z["bfac"], 2),
                "n_coord_res_le_2p8A": len(unique_hits_28),
                "mean_dist_le_2p8A": round(float(np.mean([h["dist"] for h in unique_hits_28])), 3) if unique_hits_28 else np.nan,
                "nearest_dist_A": round(all_dists[0]["dist"], 3) if all_dists else np.nan,
                "pocket_classification": pocket,
                "in_expected_pocket": in_exp,
                "nearest4_ligands": "; ".join(f"{h['label']}:{h['resname']}{h['wt_tag']}.{h['atom']}({h['dist']:.2f}Å)" for h in all_dists[:4]),
                "best_protein_zn_partner": best_p,
                "best_protein_zn_iptm": round(best_ip, 4) if np.isfinite(best_ip) else np.nan,
                "best_protein_zn_pae_min": round(best_pae, 4) if np.isfinite(best_pae) else np.nan,
            })

        # Cross-chain Protein-Protein contact extraction from full_data_0.json
        pae = np.array(fd0["pae"], dtype=float)
        cprob = np.array(fd0["contact_probs"], dtype=float)
        pae_sym = 0.5 * (pae + pae.T)
        tok_chains_arr = np.array(tok_chains)
        tok_res_arr = np.array(tok_res, dtype=int)

        # Save PAE panel metadata (group adjacent ZN tokens into one clean tick label!)
        boundaries = []
        tick_pos, tick_lbl = [], []
        zn_idxs_all = []
        for ci in chain_ids:
            idxs = np.where(tok_chains_arr == ci)[0]
            inf = chain_info[ci]
            if inf["is_zn"]:
                zn_idxs_all.extend(idxs.tolist())
            else:
                boundaries.append(int(idxs[-1]) + 0.5)
                tick_pos.append(float(np.mean(idxs)))
                tick_lbl.append(f"{inf['label']}\n({inf['full_start']}-{inf['full_end']})")
        if zn_idxs_all:
            n_zn = len(zn_idxs_all)
            tick_pos.append(float(np.mean(zn_idxs_all)))
            tick_lbl.append(f"{n_zn}×ZN" if n_zn > 1 else "ZN")
        pae_panels.append({
            "job_name": jname, "pae": pae, "boundaries": boundaries,
            "tick_pos": tick_pos, "tick_lbl": tick_lbl,
            "iptm0": ip_list[0], "ptm0": pt_list[0],
        })

        prot_cids = [c for c in chain_ids if not chain_info[c]["is_zn"]]
        for i in range(len(prot_cids)):
            for j in range(i + 1, len(prot_cids)):
                c1, c2 = prot_cids[i], prot_cids[j]
                inf1, inf2 = chain_info[c1], chain_info[c2]
                idx1 = np.where(tok_chains_arr == c1)[0]
                idx2 = np.where(tok_chains_arr == c2)[0]
                sub_cp = cprob[np.ix_(idx1, idx2)]
                sub_pae = pae_sym[np.ix_(idx1, idx2)]

                hi_pairs = np.argwhere((sub_cp >= 0.5) & (sub_pae <= 10.0))
                mod_pairs = np.argwhere((sub_cp >= 0.3) & (sub_pae <= 12.0) & ~((sub_cp >= 0.5) & (sub_pae <= 10.0)))

                hi_res1, hi_res2, hi_items = [], [], []
                for r_i, c_j in hi_pairs:
                    t1, t2 = int(idx1[r_i]), int(idx2[c_j])
                    lr1, lr2 = int(tok_res_arr[t1]), int(tok_res_arr[t2])
                    wp1, wt1 = map_res_to_wt(inf1["label"], inf1["full_start"], lr1)
                    wp2, wt2 = map_res_to_wt(inf2["label"], inf2["full_start"], lr2)
                    a1 = res_aa1.get((c1, lr1), "X")
                    a2 = res_aa1.get((c2, lr2), "X")
                    cp_v = float(sub_cp[r_i, c_j])
                    ps_v = float(sub_pae[r_i, c_j])
                    hi_res1.append(wp1)
                    hi_res2.append(wp2)
                    hi_items.append((cp_v, f"{a1}{wt1}-{a2}{wt2}({cp_v:.2f})"))
                    contact_rows.append({
                        "job_name": jname, "pair_label": f"{inf1['label']}–{inf2['label']}",
                        "tier": "High (cp>=0.5, PAEsym<=10)",
                        "chain_1": c1, "protein_1": inf1["label"], "local_res_1": lr1, "wt_aligned_res_1": wp1, "res_tag_1": f"{a1}{wt1}",
                        "chain_2": c2, "protein_2": inf2["label"], "local_res_2": lr2, "wt_aligned_res_2": wp2, "res_tag_2": f"{a2}{wt2}",
                        "contact_prob": round(cp_v, 4), "pae_sym": round(ps_v, 3),
                        "pae_i_to_j": round(float(pae[t1, t2]), 3), "pae_j_to_i": round(float(pae[t2, t1]), 3),
                    })
                for r_i, c_j in mod_pairs:
                    t1, t2 = int(idx1[r_i]), int(idx2[c_j])
                    lr1, lr2 = int(tok_res_arr[t1]), int(tok_res_arr[t2])
                    wp1, wt1 = map_res_to_wt(inf1["label"], inf1["full_start"], lr1)
                    wp2, wt2 = map_res_to_wt(inf2["label"], inf2["full_start"], lr2)
                    a1 = res_aa1.get((c1, lr1), "X")
                    a2 = res_aa1.get((c2, lr2), "X")
                    contact_rows.append({
                        "job_name": jname, "pair_label": f"{inf1['label']}–{inf2['label']}",
                        "tier": "Moderate (cp>=0.3, PAEsym<=12)",
                        "chain_1": c1, "protein_1": inf1["label"], "local_res_1": lr1, "wt_aligned_res_1": wp1, "res_tag_1": f"{a1}{wt1}",
                        "chain_2": c2, "protein_2": inf2["label"], "local_res_2": lr2, "wt_aligned_res_2": wp2, "res_tag_2": f"{a2}{wt2}",
                        "contact_prob": round(float(sub_cp[r_i, c_j]), 4), "pae_sym": round(float(sub_pae[r_i, c_j]), 3),
                        "pae_i_to_j": round(float(pae[t1, t2]), 3), "pae_j_to_i": round(float(pae[t2, t1]), 3),
                    })

                hi_items.sort(key=lambda x: -x[0])
                if_sum_rows.append({
                    "job_name": jname, "pair_label": f"{inf1['label']}–{inf2['label']}",
                    "p1_range": f"{inf1['full_start']}-{inf1['full_end']}",
                    "p2_range": f"{inf2['full_start']}-{inf2['full_end']}",
                    "n_high_contacts": len(hi_pairs),
                    "n_moderate_contacts": len(mod_pairs),
                    "n_unique_res_p1_high": len(set(hi_res1)),
                    "n_unique_res_p2_high": len(set(hi_res2)),
                    "p1_high_segments_wt": compress_segments(hi_res1),
                    "p2_high_segments_wt": compress_segments(hi_res2),
                    "max_contact_prob": round(float(np.max(sub_cp)), 4),
                    "min_pae_sym": round(float(np.min(sub_pae)), 3),
                    "top5_high_contacts": "; ".join(x[1] for x in hi_items[:5]),
                })

    df_sum = pd.DataFrame(sum_rows)
    df_pair = pd.DataFrame(pair_rows)
    df_zn = pd.DataFrame(zn_rows)
    df_contacts = pd.DataFrame(contact_rows)
    df_ifsum = pd.DataFrame(if_sum_rows)

    df_sum.to_csv(OUT_DIR / "01_S9_AF3_Confidence_Summary.csv", index=False)
    df_pair.to_csv(OUT_DIR / "02_S9_AF3_ChainPair_Metrics.csv", index=False)
    df_zn.to_csv(OUT_DIR / "03_S9_AF3_Zn_Coordination_QC.csv", index=False)
    df_contacts.to_csv(OUT_DIR / "04_S9_AF3_Protein_Interface_Contacts.csv", index=False)
    df_ifsum.to_csv(OUT_DIR / "04b_S9_AF3_Interface_Summary.csv", index=False)

    # ── 5. Kabsch Cα RMSDs & Direct Stage 7 Comparison ───────────────────────
    s7_sum = pd.read_csv(S7_AN_DIR / "01_S7_AF3_Confidence_Summary.csv").set_index("job_name")
    s7_pair = pd.read_csv(S7_AN_DIR / "02_S7_AF3_ChainPair_Metrics.csv")
    s7_if = pd.read_csv(S7_AN_DIR / "03b_S7_AF3_Interface_Summary.csv")

    def get_pair_row(df: pd.DataFrame, jn: str, p1_sub: str, p2_sub: str) -> pd.Series | None:
        sub = df[(df["job_name"] == jn) & (df["Pair_Type"] == "Protein-Protein")]
        for _, r in sub.iterrows():
            a, b = str(r["protein_1"]), str(r["protein_2"])
            if (p1_sub in a and p2_sub in b) or (p2_sub in a and p1_sub in b):
                return r
        return None

    def get_if_row(df: pd.DataFrame, jn: str, p1_sub: str, p2_sub: str) -> pd.Series | None:
        sub = df[df["job_name"] == jn]
        for _, r in sub.iterrows():
            pl = str(r["pair_label"])
            if p1_sub in pl and p2_sub in pl:
                return r
        return None

    # Load CAs
    ca_s9 = {k: get_ca_dict(v) for k, v in s9_cifs.items()}
    s7_01_cif = find_s7_cif("s7_01")
    s7_02_cif = find_s7_cif("s7_02")
    s7_03_cif = find_s7_cif("s7_03")
    ca_s7_01 = get_ca_dict(s7_01_cif) if s7_01_cif else {}
    ca_s7_02 = get_ca_dict(s7_02_cif) if s7_02_cif else {}
    ca_s7_03 = get_ca_dict(s7_03_cif) if s7_03_cif else {}

    comp_rows = []
    comparisons = [
        ("S9_03 vs S7_01: WT RNF220–UBE2D1 (3Zn vs 4Zn)", "S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn", "RNF220", "UBE2D1", "S7_01_ZC4H2_WT_RNF220Core_UBE2D1_Zn", "RNF220", "UBE2D1", "RING_UBE2D1"),
        ("S9_03 vs S7_01: WT ZC4H2–RNF220 (3Zn vs 4Zn)", "S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn", "ZC4H2", "RNF220", "S7_01_ZC4H2_WT_RNF220Core_UBE2D1_Zn", "ZC4H2", "RNF220", "CC_S903_vs_S701"),
        ("S9_03 vs S7_02: WT(3Zn) vs Q118X(2Zn) RNF220–UBE2D1", "S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn", "RNF220", "UBE2D1", "S7_02_ZC4H2_Q118X_RNF220Core_UBE2D1_Zn", "RNF220", "UBE2D1", "RING_UBE2D1_S702"),
        ("S9_01 vs S9_03: L117del(Z4) vs WT ZC4H2–RNF220", "S9_01_ZC4H2_L117del_RNF220Core_3Zn", "ZC4H2", "RNF220", "S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn", "ZC4H2", "RNF220", "CC_L117_vs_WT"),
        ("S9_01 vs S9_03: L117del(Z4) C4H2_ZF fold", "S9_01_ZC4H2_L117del_RNF220Core_3Zn", "ZC4H2", "RNF220", "S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn", "ZC4H2", "RNF220", "ZF_L117_vs_S903"),
        ("S9_01 vs S7_03: L117del(Z4) C4H2_ZF vs HDAC5_Cat ref", "S9_01_ZC4H2_L117del_RNF220Core_3Zn", "ZC4H2", "RNF220", "S7_03_ZC4H2_CZF_HDAC5Cat_Zn", "ZC4H2", "HDAC5", "ZF_L117_vs_S703"),
        ("S9_02 vs S9_03: Q118Kfs68(Z5) vs WT ZC4H2–RNF220", "S9_02_ZC4H2_Q118Kfs68_RNF220Core_2Zn", "ZC4H2", "RNF220", "S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn", "ZC4H2", "RNF220", "CC_Z5_vs_WT"),
        ("S9_02 vs S7_02: Q118Kfs68(Z5) vs Q118X ZC4H2–RNF220", "S9_02_ZC4H2_Q118Kfs68_RNF220Core_2Zn", "ZC4H2", "RNF220", "S7_02_ZC4H2_Q118X_RNF220Core_UBE2D1_Zn", "ZC4H2", "RNF220", "CC_Z5_vs_Q118X"),
        ("S9_04 vs S7_05: CZF–SIN3B (1Zn vs 2Zn)", "S9_04_ZC4H2_CZF_SIN3B_1Zn", "ZC4H2", "SIN3B", "S7_05_ZC4H2_CZF_SIN3B_Zn", "ZC4H2", "SIN3B", "NONE"),
        ("S9_05 vs S7_06: CZF–LEF1 (1Zn vs 2Zn)", "S9_05_ZC4H2_CZF_LEF1_1Zn", "ZC4H2", "LEF1", "S7_06_ZC4H2_CZF_LEF1_Zn", "ZC4H2", "LEF1", "NONE"),
    ]

    # Local residue specs: RNF220_Core starts at 220 -> local = wt - 219; RING 514-553 -> local 295-334; CC 222-314 -> local 3-95
    ring_ube_spec = [("B", r) for r in range(514 - 219, 553 - 219 + 1)] + [("C", r) for r in range(1, 148)]
    cc_spec_wt = [("A", r) for r in range(4, 59)] + [("B", r) for r in range(222 - 219, 314 - 219 + 1)]
    zf_s901 = [("A", r) for r in range(185, 212)]   # L117del local 185-211 = WT 186-212
    zf_s903 = [("A", r) for r in range(186, 213)]   # WT full length
    zf_s703 = [("A", r) for r in range(186 - 117, 212 - 117 + 1)]  # ZC4H2_C_ZF starts at 118 -> local 69-95

    def calc_rmsd(tag: str) -> tuple[float, int]:
        if tag == "RING_UBE2D1" and ca_s7_01:
            P, Q = extract_paired_ca(ca_s9["S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn"], ring_ube_spec, ca_s7_01, ring_ube_spec)
            return kabsch_rmsd(P, Q), len(P)
        if tag == "RING_UBE2D1_S702" and ca_s7_02:
            P, Q = extract_paired_ca(ca_s9["S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn"], ring_ube_spec, ca_s7_02, ring_ube_spec)
            return kabsch_rmsd(P, Q), len(P)
        if tag == "CC_S903_vs_S701" and ca_s7_01:
            P, Q = extract_paired_ca(ca_s9["S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn"], cc_spec_wt, ca_s7_01, cc_spec_wt)
            return kabsch_rmsd(P, Q), len(P)
        if tag == "CC_L117_vs_WT":
            P, Q = extract_paired_ca(ca_s9["S9_01_ZC4H2_L117del_RNF220Core_3Zn"], cc_spec_wt, ca_s9["S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn"], cc_spec_wt)
            return kabsch_rmsd(P, Q), len(P)
        if tag == "ZF_L117_vs_S903":
            P, Q = extract_paired_ca(ca_s9["S9_01_ZC4H2_L117del_RNF220Core_3Zn"], zf_s901, ca_s9["S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn"], zf_s903)
            return kabsch_rmsd(P, Q), len(P)
        if tag == "ZF_L117_vs_S703" and ca_s7_03:
            P, Q = extract_paired_ca(ca_s9["S9_01_ZC4H2_L117del_RNF220Core_3Zn"], zf_s901, ca_s7_03, zf_s703)
            return kabsch_rmsd(P, Q), len(P)
        if tag == "CC_Z5_vs_WT":
            P, Q = extract_paired_ca(ca_s9["S9_02_ZC4H2_Q118Kfs68_RNF220Core_2Zn"], cc_spec_wt, ca_s9["S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn"], cc_spec_wt)
            return kabsch_rmsd(P, Q), len(P)
        if tag == "CC_Z5_vs_Q118X" and ca_s7_02:
            P, Q = extract_paired_ca(ca_s9["S9_02_ZC4H2_Q118Kfs68_RNF220Core_2Zn"], cc_spec_wt, ca_s7_02, cc_spec_wt)
            return kabsch_rmsd(P, Q), len(P)
        return np.nan, 0

    df_s9_sum_idx = df_sum.set_index("job_name")
    for lbl, j_new, p1n, p2n, j_ref, p1r, p2r, rtag in comparisons:
        rn = get_pair_row(df_pair, j_new, p1n, p2n)
        in_row = get_if_row(df_ifsum, j_new, p1n, p2n)
        if j_ref.startswith("S9_"):
            rr = get_pair_row(df_pair, j_ref, p1r, p2r)
            ir = get_if_row(df_ifsum, j_ref, p1r, p2r)
            ref_ip = float(rr["pair_iptm_m0"]) if rr is not None else np.nan
            ref_pae = float(rr["pae_min_m0"]) if rr is not None else np.nan
            ref_hc = int(ir["n_high_contacts"]) if ir is not None else np.nan
            ref_ptm = float(df_s9_sum_idx.loc[j_ref, "ptm_m0"])
        else:
            rr = get_pair_row(s7_pair, j_ref, p1r, p2r)
            ir = get_if_row(s7_if, j_ref, p1r, p2r)
            ref_ip = float(rr["pair_iptm_model0"]) if rr is not None else np.nan
            ref_pae = float(rr["pae_min_model0"]) if rr is not None else np.nan
            ref_hc = int(ir["n_high_contacts"]) if ir is not None else np.nan
            ref_ptm = float(s7_sum.loc[j_ref, "ptm_model0"])

        new_ip = float(rn["pair_iptm_m0"]) if rn is not None else np.nan
        new_pae = float(rn["pae_min_m0"]) if rn is not None else np.nan
        new_hc = int(in_row["n_high_contacts"]) if in_row is not None else np.nan
        new_ptm = float(df_s9_sum_idx.loc[j_new, "ptm_m0"])
        rmsd, n_ca = calc_rmsd(rtag)

        comp_rows.append({
            "comparison": lbl,
            "new_job": j_new, "ref_job": j_ref,
            "new_ptm_m0": new_ptm, "ref_ptm_m0": ref_ptm,
            "new_pair_iptm_m0": new_ip, "ref_pair_iptm_m0": ref_ip,
            "delta_pair_iptm": round(new_ip - ref_ip, 4) if np.isfinite(new_ip) and np.isfinite(ref_ip) else np.nan,
            "new_pae_min_m0": new_pae, "ref_pae_min_m0": ref_pae,
            "delta_pae_min": round(new_pae - ref_pae, 4) if np.isfinite(new_pae) and np.isfinite(ref_pae) else np.nan,
            "new_high_contacts": new_hc, "ref_high_contacts": ref_hc,
            "kabsch_ca_rmsd_A": round(rmsd, 3) if np.isfinite(rmsd) else np.nan,
            "n_ca_aligned": n_ca if n_ca > 0 else np.nan,
        })

    # Also compute S9_03 vs S7_03 ZC4H2 C4H2_ZF fold RMSD for completeness
    if ca_s7_03:
        P_zf, Q_zf = extract_paired_ca(ca_s9["S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn"], zf_s903, ca_s7_03, zf_s703)
        rmsd_wt_zf = kabsch_rmsd(P_zf, Q_zf)
        comp_rows.append({
            "comparison": "S9_03 vs S7_03: WT(3Zn) C4H2_ZF vs HDAC5_Cat ref",
            "new_job": "S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn", "ref_job": "S7_03_ZC4H2_CZF_HDAC5Cat_Zn",
            "new_ptm_m0": float(df_s9_sum_idx.loc["S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn", "ptm_m0"]),
            "ref_ptm_m0": float(s7_sum.loc["S7_03_ZC4H2_CZF_HDAC5Cat_Zn", "ptm_model0"]),
            "new_pair_iptm_m0": np.nan, "ref_pair_iptm_m0": np.nan, "delta_pair_iptm": np.nan,
            "new_pae_min_m0": np.nan, "ref_pae_min_m0": np.nan, "delta_pae_min": np.nan,
            "new_high_contacts": np.nan, "ref_high_contacts": np.nan,
            "kabsch_ca_rmsd_A": round(rmsd_wt_zf, 3), "n_ca_aligned": len(P_zf),
        })

    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(OUT_DIR / "05_S9_Kabsch_RMSD_and_S7_Comparison.csv", index=False)

    # ── 6. Publication-Grade Figures (300 DPI PNG + PDF) ─────────────────────
    # Fig A: Closure Summary (Panel A: Protein-Protein pair_iptm + 5-seed strip + S7 baseline; Panel B: Zn QC)
    pp = df_pair[df_pair["Pair_Type"] == "Protein-Protein"].copy().reset_index(drop=True)
    # Attach Stage 7 baseline where direct rerun
    s7_base_map = {
        ("S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn", "ZC4H2_WT–RNF220_Core"): 0.43,
        ("S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn", "ZC4H2_WT–UBE2D1"): 0.10,
        ("S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn", "RNF220_Core–UBE2D1"): 0.82,
        ("S9_04_ZC4H2_CZF_SIN3B_1Zn", "ZC4H2_C_ZF–SIN3B_PAH_HID"): 0.21,
        ("S9_05_ZC4H2_CZF_LEF1_1Zn", "ZC4H2_C_ZF–LEF1_HMG"): 0.44,
    }
    short_job = {
        "S9_01_ZC4H2_L117del_RNF220Core_3Zn": "S9_01\nL117Δ(Z4)",
        "S9_02_ZC4H2_Q118Kfs68_RNF220Core_2Zn": "S9_02\nfs*68(Z5)",
        "S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn": "S9_03\nWT(3Zn)",
        "S9_04_ZC4H2_CZF_SIN3B_1Zn": "S9_04\nSIN3B(1Zn)",
        "S9_05_ZC4H2_CZF_LEF1_1Zn": "S9_05\nLEF1(1Zn)",
    }
    short_pair = lambda r: (
        f"{short_job[r.job_name]}\n"
        + r.pair_label.replace("ZC4H2_L117del", "L117Δ").replace("ZC4H2_Q118Kfs68", "fs*68")
          .replace("ZC4H2_WT", "WT").replace("ZC4H2_C_ZF", "C_ZF")
          .replace("RNF220_Core", "RNF220").replace("SIN3B_PAH_HID", "SIN3B").replace("LEF1_HMG", "LEF1")
    )

    fig = plt.figure(figsize=(15.8, 6.2), facecolor="white")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.25, left=0.06, right=0.97, top=0.83, bottom=0.21)

    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(pp))
    bar_cols = ["#16a34a" if "S9_01" in r.job_name else "#9333ea" if "S9_02" in r.job_name else "#2563eb" if "S9_03" in r.job_name else "#0d9488" for r in pp.itertuples()]
    ax1.bar(x, pp["pair_iptm_m0"], color=bar_cols, edgecolor="#1f2937", lw=0.6, alpha=0.84, width=0.66, zorder=2)
    rng = np.random.default_rng(42)
    for i, r in pp.iterrows():
        seeds = [r[f"pair_iptm_m{m}"] for m in range(5) if f"pair_iptm_m{m}" in pp.columns and pd.notna(r[f"pair_iptm_m{m}"])]
        jitter = rng.uniform(-0.14, 0.14, size=len(seeds))
        ax1.scatter(np.full(len(seeds), i) + jitter, seeds, s=22, fc="white", ec="#111827", lw=0.9, zorder=4)
        bv = s7_base_map.get((r["job_name"], r["pair_label"]))
        y_top = max(max(seeds), r["pair_iptm_m0"], bv if bv is not None else 0.0)
        lbl_y = y_top + 0.034
        # Keep label clear of dashed 0.50 line
        if 0.48 <= lbl_y <= 0.525:
            lbl_y = 0.532
        ax1.text(i, lbl_y, f"{r['pair_iptm_m0']:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.82))
        if bv is not None:
            ax1.scatter([i], [bv], s=62, marker="D", fc="none", ec="#dc2626", lw=1.6, zorder=5)
    ax1.axhline(0.50, color="#dc2626", ls="--", lw=1.1, zorder=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels([short_pair(r) for r in pp.itertuples()], fontsize=7.2, fontweight="bold")
    ax1.set_ylim(0, 1.06)
    ax1.set_ylabel("Protein–Protein Pair ipTM (Model 0 + 5 seeds)")
    ax1.set_title("A. Protein–Protein Pair ipTM vs Stage 7 Baseline", pad=10)
    ax1.grid(axis="y", alpha=0.22)
    ax1.legend(handles=[
        Line2D([0], [0], marker="o", color="none", mfc="white", mec="#111827", markersize=5.5, label="5 AF3 seeds"),
        Line2D([0], [0], marker="D", color="none", mfc="none", mec="#dc2626", mew=1.5, markersize=6.5, label="Stage 7 baseline (excess ZN)"),
        Line2D([0], [0], color="#dc2626", ls="--", lw=1.1, label="ipTM = 0.50 threshold"),
    ], loc="upper right", fontsize=7.2, frameon=True, facecolor="#f9fafb")

    ax2 = fig.add_subplot(gs[0, 1])
    zn_labels = [f"{r.job_name.split('_')[1]}\n{r.zn_label}" for r in df_zn.itertuples()]
    xz = np.arange(len(df_zn))
    z_cols = ["#16a34a" if r.in_expected_pocket == "Yes" else "#dc2626" for r in df_zn.itertuples()]
    dists = df_zn["mean_dist_le_2p8A"].fillna(df_zn["nearest_dist_A"].clip(upper=5.5))
    ax2.bar(xz, dists, color=z_cols, edgecolor="#1f2937", lw=0.6, alpha=0.86, width=0.62, zorder=2)
    ax2.axhline(2.8, color="#dc2626", ls="--", lw=1.1, zorder=3)
    for i, r in df_zn.iterrows():
        y_txt = float(dists.iloc[i]) + 0.14
        tag = f"{int(r['n_coord_res_le_2p8A'])} lig\n{r['zn_pLDDT']:.0f}"
        ax2.text(i, y_txt, tag, ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#111827")
    ax2.set_xticks(xz)
    ax2.set_xticklabels(zn_labels, fontsize=7.0, fontweight="bold")
    ax2.set_ylim(0, max(3.9, float(dists.max()) + 0.9))
    ax2.set_ylabel("Mean Coord. Dist ≤ 2.8 Å (nearest capped 5.5 Å)")
    ax2.set_title("B. Zn²⁺ Coordination QC (label: #ligands, Zn pLDDT)", pad=10)
    ax2.grid(axis="y", alpha=0.22)
    ax2.legend(handles=[
        Patch(fc="#16a34a", ec="#1f2937", label="Expected pocket (≥3 lig, ≤2.8 Å)"),
        Patch(fc="#dc2626", ec="#1f2937", label="Off-target / Free"),
        Line2D([0], [0], color="#dc2626", ls="--", lw=1.1, label="2.8 Å cutoff"),
    ], loc="upper right", fontsize=7.1, frameon=True, facecolor="#f9fafb")

    fig.suptitle("Stage 9 Final AlphaFold 3 Closure: Allelic Controls (Z4/Z5) & Exact-Stoichiometry Zn²⁺ Verification", fontsize=12.8, fontweight="bold", y=0.955)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig_S9_AF3_Closure_Summary.{ext}", dpi=300, facecolor="white")
    plt.close(fig)

    # Fig B: 5-Panel PAE Heatmaps
    fig = plt.figure(figsize=(19.8, 4.9), facecolor="white")
    gs_p = gridspec.GridSpec(1, len(pae_panels), wspace=0.40, left=0.068, right=0.935, top=0.79, bottom=0.21)
    im_ref = None
    for idx_p, ppd in enumerate(pae_panels):
        ax = fig.add_subplot(gs_p[0, idx_p])
        im_ref = ax.imshow(ppd["pae"], vmin=0, vmax=30, cmap="Greens_r", origin="upper", aspect="equal")
        for b in ppd["boundaries"]:
            ax.axhline(b, color="#111827", ls="--", lw=0.9, alpha=0.85)
            ax.axvline(b, color="#111827", ls="--", lw=0.9, alpha=0.85)
        ax.set_xticks(ppd["tick_pos"])
        ax.set_xticklabels(ppd["tick_lbl"], fontsize=6.0, rotation=32, ha="right")
        ax.set_yticks(ppd["tick_pos"])
        ax.set_yticklabels(ppd["tick_lbl"], fontsize=6.0)
        sn = short_job[ppd["job_name"]].replace("\n", " ")
        ax.set_title(f"{sn}\nipTM={ppd['iptm0']:.2f}, pTM={ppd['ptm0']:.2f}", fontsize=8.8, pad=6)
    cax = fig.add_axes([0.948, 0.22, 0.012, 0.54])
    cb = fig.colorbar(im_ref, cax=cax)
    cb.set_label("Expected Position Error (Å)", fontsize=8.2)
    fig.suptitle("Stage 9 Final AF3 Model 0 PAE Heatmaps (0–30 Å; dark green = high positional confidence)", fontsize=12.8, fontweight="bold", y=0.955)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig_S9_AF3_PAE_Heatmaps.{ext}", dpi=300, facecolor="white")
    plt.close(fig)

    # ── 7. ChimeraX & PyMOL Scripts ──────────────────────────────────────────
    cxc = [
        "# Stage 9 AF3 Final Closure ChimeraX Script",
        "set bgColor white",
    ]
    pml = [
        "# Stage 9 AF3 Final Closure PyMOL Script",
        "bg_color white",
    ]
    for jname, cif0 in s9_cifs.items():
        cxc.append(f'open "{cif0}"')
        pml.append(f'load "{cif0}", {jname}')
    cxc += [
        "color /A #ea580c",
        "color /B #1d4ed8",
        "color /C #0d9488",
        "color :ZN #9333ea",
        "style :ZN sphere",
        "size :ZN atomRadius 1.0",
        "show :CYS,HIS & :ZN@<3.0 atoms",
    ]
    pml += [
        "color orange, chain A",
        "color blue, chain B",
        "color teal, chain C",
        "show spheres, resn ZN",
        "set sphere_scale, 0.65, resn ZN",
        "color purple, resn ZN",
        "show sticks, (resn CYS+HIS) within 3.0 of resn ZN",
    ]
    (OUT_DIR / "render_stage9_af3.cxc").write_text("\n".join(cxc) + "\n", encoding="utf-8")
    (OUT_DIR / "render_stage9_af3.pml").write_text("\n".join(pml) + "\n", encoding="utf-8")

    print(f"DONE! Stage 9 AF3 full analysis written to {OUT_DIR}")


if __name__ == "__main__":
    main()
