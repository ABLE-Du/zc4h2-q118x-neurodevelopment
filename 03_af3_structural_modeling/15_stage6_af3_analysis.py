"""Stage 6: Batch AlphaFold 3 Server Archive Parser, Chain-ID Mapping,
Interface Residue Analysis, 300 DPI Figures (Fig6A/B/C), and ChimeraX/PyMOL Scripts."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

AF3_IN_JSON = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage5_validation_and_af3\af3_inputs\AF3_all_4_jobs.json")
AF3_OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage5_validation_and_af3\af3_outputs")
OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage5_validation_and_af3\af3_analysis")
EXT_DIR = OUT_DIR / "extracted"

CHAIN_COLORS_HEX = {
    "ZC4H2_WT": "#ea580c",
    "ZC4H2_Q118X": "#f97316",
    "RNF220": "#1d4ed8",
    "HDAC5": "#0d9488",
    "SP4": "#7c3aed",
}
CHAIN_COLORS_PYMOL = {
    "ZC4H2_WT": "orange",
    "ZC4H2_Q118X": "brightorange",
    "RNF220": "marine",
    "HDAC5": "teal",
    "SP4": "purpleblue",
}


def load_known_sequences() -> dict[str, str]:
    """Build exact sequence -> canonical protein name lookup from AF3_all_4_jobs.json."""
    data = json.loads(AF3_IN_JSON.read_text(encoding="utf-8"))
    seq_to_name: dict[str, str] = {}
    for job in data:
        jname = job["name"]
        seqs = [s["proteinChain"]["sequence"] for s in job["sequences"]]
        if "Q118X" in jname:
            names = ["ZC4H2_Q118X", "RNF220", "HDAC5"]
        elif "SP4" in jname:
            names = ["ZC4H2_WT", "RNF220", "SP4"]
        elif len(seqs) == 2:
            names = ["ZC4H2_WT", "HDAC5"]
        else:
            names = ["ZC4H2_WT", "RNF220", "HDAC5"]
        for nm, sq in zip(names, seqs):
            seq_to_name[sq] = nm
    print(f"Loaded {len(seq_to_name)} exact canonical sequences for chain mapping:", {v: len(k) for k, v in seq_to_name.items()}, flush=True)
    return seq_to_name


def parse_job_dir(job_dir: Path, seq_to_name: dict[str, str]) -> dict | None:
    jr_files = sorted(job_dir.glob("*_job_request.json"))
    sc_files = sorted(job_dir.glob("*_summary_confidences_*.json"))
    fd0_files = sorted(job_dir.glob("*_full_data_0.json"))
    cif0_files = sorted(job_dir.glob("*_model_0.cif"))
    if not jr_files or not sc_files:
        return None
    req_raw = json.loads(jr_files[0].read_text(encoding="utf-8"))
    req = req_raw[0] if isinstance(req_raw, list) else req_raw
    job_name = str(req.get("name", job_dir.name))
    seqs = [s["proteinChain"]["sequence"] for s in req.get("sequences", []) if "proteinChain" in s]

    sc0 = json.loads(sorted(job_dir.glob("*_summary_confidences_0.json"))[0].read_text(encoding="utf-8"))
    chain_ids = [str(c) for c in sc0["chain_ids"]]
    assert len(chain_ids) == len(seqs), f"Chain count mismatch in {job_dir}: {len(chain_ids)} vs {len(seqs)}"

    chain_map = {}
    chain_lens = {}
    for cid, sq in zip(chain_ids, seqs):
        if sq not in seq_to_name:
            raise ValueError(f"Unrecognized sequence ({len(sq)} aa) in {job_dir} chain {cid}!")
        chain_map[cid] = seq_to_name[sq]
        chain_lens[cid] = len(sq)

    models = []
    for mi in range(5):
        mp = list(job_dir.glob(f"*_summary_confidences_{mi}.json"))
        if mp:
            models.append((mi, json.loads(mp[0].read_text(encoding="utf-8"))))

    sig = tuple(sorted((chain_map[c], chain_lens[c]) for c in chain_ids))
    return {
        "job_dir": job_dir,
        "job_name": job_name,
        "signature": sig,
        "chain_ids": chain_ids,
        "chain_map": chain_map,
        "chain_lens": chain_lens,
        "seqs": dict(zip(chain_ids, seqs)),
        "models": models,
        "model0_rank": float(sc0["ranking_score"]),
        "fd0_path": fd0_files[0] if fd0_files else None,
        "cif0_path": cif0_files[0] if cif0_files else None,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EXT_DIR.mkdir(parents=True, exist_ok=True)

    seq_to_name = load_known_sequences()

    # Step 1: Unzip all archives (read-only on af3_outputs/)
    zips = sorted(AF3_OUT_DIR.glob("*.zip"))
    assert len(zips) > 0, f"No zip files found in {AF3_OUT_DIR}"
    for zp in zips:
        print(f"[1/5] Extracting {zp.name} -> {EXT_DIR}", flush=True)
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(EXT_DIR)

    # Locate all job directories
    candidate_dirs = sorted({p.parent for p in EXT_DIR.rglob("*_job_request.json")})
    raw_jobs = []
    for jd in candidate_dirs:
        info = parse_job_dir(jd, seq_to_name)
        if info:
            raw_jobs.append(info)
    print(f"  Found {len(raw_jobs)} job directories across extracted archives.", flush=True)

    # Deduplicate by canonical signature, keeping highest Model 0 ranking_score
    by_sig: dict[tuple, dict] = {}
    for job in raw_jobs:
        sig = job["signature"]
        if sig not in by_sig:
            by_sig[sig] = job
        else:
            prev = by_sig[sig]
            if job["model0_rank"] > prev["model0_rank"]:
                print(f"  [dedup] Replacing {prev['job_name']} (rank={prev['model0_rank']}) with {job['job_name']} (rank={job['model0_rank']})", flush=True)
                by_sig[sig] = job
            else:
                print(f"  [dedup] Dropping duplicate {job['job_name']} (rank={job['model0_rank']}) in favor of {prev['job_name']} (rank={prev['model0_rank']})", flush=True)

    # Order jobs consistently
    desired_order = [
        "ZC4H2_WT_RNF220_HDAC5_mouse",
        "ZC4H2_Q118X_RNF220_HDAC5_mouse",
        "ZC4H2_WT_HDAC5_mouse",
        "ZC4H2_WT_RNF220_SP4_mouse",
    ]
    jobs = sorted(by_sig.values(), key=lambda j: desired_order.index(j["job_name"]) if j["job_name"] in desired_order else 99)
    print(f"  Retained {len(jobs)} unique jobs: {[j['job_name'] for j in jobs]}", flush=True)

    # Step 2: Confidence Summary & Chain-Pair Metrics across all 5 seed models
    print("[2/5] Summarizing 5-model confidence metrics & chain-pair matrices...", flush=True)
    conf_rows = []
    pair_rows = []
    for job in jobs:
        jname = job["job_name"]
        cmap = job["chain_map"]
        cids = job["chain_ids"]
        m_dicts = [m[1] for m in job["models"]]
        sc0 = m_dicts[0]
        rec = {
            "job_name": jname,
            "chain_mapping": "; ".join(f"{c}={cmap[c]}({job['chain_lens'][c]}aa)" for c in cids),
            "n_models": len(m_dicts),
        }
        for k in ("ranking_score", "iptm", "ptm", "fraction_disordered", "has_clash"):
            vals = np.array([float(md[k]) for md in m_dicts], dtype=np.float64)
            rec[f"{k}_model0"] = round(float(sc0[k]), 4)
            rec[f"{k}_mean5"] = round(float(vals.mean()), 4)
            rec[f"{k}_sd5"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4)
        # Store per-model raw values for Fig6A
        for mi, md in job["models"]:
            rec[f"iptm_m{mi}"] = float(md["iptm"])
            rec[f"ptm_m{mi}"] = float(md["ptm"])
            rec[f"rank_m{mi}"] = float(md["ranking_score"])
        conf_rows.append(rec)

        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                ci, cj = cids[i], cids[j]
                pi, pj = cmap[ci], cmap[cj]
                pair_lbl = f"{pi}–{pj}"
                ip_vals = np.array([0.5 * (float(md["chain_pair_iptm"][i][j]) + float(md["chain_pair_iptm"][j][i])) for md in m_dicts])
                pmin_ij = np.array([float(md["chain_pair_pae_min"][i][j]) for md in m_dicts])
                pmin_ji = np.array([float(md["chain_pair_pae_min"][j][i]) for md in m_dicts])
                pmin_sym = np.minimum(pmin_ij, pmin_ji)
                m0_ip = float(ip_vals[0])
                m0_pmin = float(pmin_sym[0])
                flag = "High_Conf_Static_Interface" if (m0_ip >= 0.50 and m0_pmin <= 15.0) else "No_Stable_Static_Interface_Predicted"
                prec = {
                    "job_name": jname,
                    "chain_1": ci, "protein_1": pi,
                    "chain_2": cj, "protein_2": pj,
                    "pair_label": pair_lbl,
                    "pair_iptm_model0": round(m0_ip, 4),
                    "pair_iptm_mean5": round(float(ip_vals.mean()), 4),
                    "pair_iptm_sd5": round(float(ip_vals.std(ddof=1)) if len(ip_vals) > 1 else 0.0, 4),
                    "pae_min_sym_model0": round(m0_pmin, 3),
                    "pae_min_i_to_j_model0": round(float(pmin_ij[0]), 3),
                    "pae_min_j_to_i_model0": round(float(pmin_ji[0]), 3),
                    "pae_min_sym_mean5": round(float(pmin_sym.mean()), 3),
                    "pae_min_sym_sd5": round(float(pmin_sym.std(ddof=1)) if len(pmin_sym) > 1 else 0.0, 3),
                    "rigor_verdict": flag,
                }
                for mi in range(len(ip_vals)):
                    prec[f"pair_iptm_m{mi}"] = float(ip_vals[mi])
                pair_rows.append(prec)

    conf_df = pd.DataFrame(conf_rows)
    pair_df = pd.DataFrame(pair_rows)
    conf_df.to_csv(OUT_DIR / "01_AF3_Confidence_Summary.csv", index=False, encoding="utf-8-sig")
    pair_df.to_csv(OUT_DIR / "02_AF3_ChainPair_Metrics.csv", index=False, encoding="utf-8-sig")
    print(conf_df[["job_name", "ranking_score_model0", "iptm_model0", "ptm_model0", "fraction_disordered_model0", "has_clash_model0"]].to_string(index=False), flush=True)
    print("\nChain-pair metrics (Model 0):")
    print(pair_df[["job_name", "pair_label", "pair_iptm_model0", "pair_iptm_mean5", "pae_min_sym_model0", "rigor_verdict"]].to_string(index=False), flush=True)

    # Step 3: Interface residue extraction from Model 0 full_data_0.json
    print("\n[3/5] Extracting high-confidence cross-chain contacts (contact_prob>=0.5 & PAE<=10 A)...", flush=True)
    contact_rows = []
    if_sum_rows = []
    pae_cache = {}
    zc_profile = {}  # job_name -> {partner_protein: (res_ids, max_contact_prob)}
    top_res_for_3d = {}  # job_name -> {chain_id: sorted list of top res_ids}

    for job in jobs:
        jname = job["job_name"]
        cmap = job["chain_map"]
        cids = job["chain_ids"]
        fd = json.loads(job["fd0_path"].read_text(encoding="utf-8"))
        pae = np.asarray(fd["pae"], dtype=np.float32)
        cprob = np.asarray(fd["contact_probs"], dtype=np.float32)
        t_ch = np.asarray(fd["token_chain_ids"], dtype=str)
        t_res = np.asarray(fd["token_res_ids"], dtype=np.int32)
        pae_sym = 0.5 * (pae + pae.T)
        pae_cache[jname] = (pae, t_ch, cmap, cids)
        zc_profile[jname] = {}
        top_res_for_3d[jname] = {c: set() for c in cids}

        ch_idx = {c: np.flatnonzero(t_ch == c) for c in cids}
        # Map chain sequences for AA letters
        seqs = job["seqs"]

        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                ci, cj = cids[i], cids[j]
                pi, pj = cmap[ci], cmap[cj]
                ii, jj = ch_idx[ci], ch_idx[cj]
                sub_cp = cprob[np.ix_(ii, jj)]
                sub_ps = pae_sym[np.ix_(ii, jj)]
                sub_pij = pae[np.ix_(ii, jj)]
                sub_pji = pae[np.ix_(jj, ii)].T
                sub_pmin = np.minimum(sub_pij, sub_pji)

                # Track per-residue max contact_prob for ZC4H2 profiles
                if pi.startswith("ZC4H2"):
                    zc_profile[jname][pj] = (t_res[ii], sub_cp.max(axis=1))
                elif pj.startswith("ZC4H2"):
                    zc_profile[jname][pi] = (t_res[jj], sub_cp.max(axis=0))

                # High-confidence contact mask: contact_prob >= 0.5 AND symmetric PAE <= 10.0 A
                hit_r, hit_c = np.where((sub_cp >= 0.5) & (sub_ps <= 10.0))
                # Also record relaxed min-PAE<=10 count for transparency
                n_relaxed = int(np.sum((sub_cp >= 0.5) & (sub_pmin <= 10.0)))

                u1, u2 = set(), set()
                zc_n, zc_c = set(), set()
                pair_tmp = []
                for rr, cc in zip(hit_r, hit_c):
                    r1 = int(t_res[ii[rr]])
                    r2 = int(t_res[jj[cc]])
                    aa1 = seqs[ci][r1 - 1] if 1 <= r1 <= len(seqs[ci]) else "?"
                    aa2 = seqs[cj][r2 - 1] if 1 <= r2 <= len(seqs[cj]) else "?"
                    u1.add(r1); u2.add(r2)
                    if pi.startswith("ZC4H2"):
                        (zc_n if r1 <= 117 else zc_c).add(r1)
                    pair_tmp.append({
                        "job_name": jname,
                        "chain_1": ci, "protein_1": pi, "res_1": r1, "aa_1": aa1,
                        "chain_2": cj, "protein_2": pj, "res_2": r2, "aa_2": aa2,
                        "contact_prob": round(float(sub_cp[rr, cc]), 4),
                        "pae_sym": round(float(sub_ps[rr, cc]), 3),
                        "pae_ij": round(float(sub_pij[rr, cc]), 3),
                        "pae_ji": round(float(sub_pji[rr, cc]), 3),
                        "zc4h2_segment": ("N_term_1_117" if r1 <= 117 else "C_term_118_224") if pi.startswith("ZC4H2") else "",
                    })
                pair_tmp.sort(key=lambda d: d["contact_prob"], reverse=True)
                contact_rows.extend(pair_tmp)
                for d in pair_tmp[:25]:
                    top_res_for_3d[jname][ci].add(d["res_1"])
                    top_res_for_3d[jname][cj].add(d["res_2"])

                def fmt_range(s: set[int]) -> str:
                    if not s:
                        return "None"
                    arr = sorted(s)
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

                hotspots = "; ".join(f"{d['aa_1']}{d['res_1']}-{d['aa_2']}{d['res_2']}({d['contact_prob']:.2f})" for d in pair_tmp[:5])
                if_sum_rows.append({
                    "job_name": jname,
                    "pair_label": f"{pi}–{pj}",
                    "n_contacts_strict_PAEsym10": len(pair_tmp),
                    "n_contacts_minPAE10": n_relaxed,
                    "n_unique_res_p1": len(u1),
                    "n_unique_res_p2": len(u2),
                    "p1_contact_segments": fmt_range(u1),
                    "p2_contact_segments": fmt_range(u2),
                    "ZC4H2_Nterm_1_117_res_n": len(zc_n) if pi.startswith("ZC4H2") else np.nan,
                    "ZC4H2_Cterm_118_224_res_n": len(zc_c) if pi.startswith("ZC4H2") else np.nan,
                    "max_contact_prob_anywhere": round(float(sub_cp.max()), 4),
                    "min_pae_sym_anywhere": round(float(sub_ps.min()), 3),
                    "top5_contacts": hotspots,
                })

    c_df = pd.DataFrame(contact_rows)
    is_df = pd.DataFrame(if_sum_rows)
    c_df.to_csv(OUT_DIR / "03_AF3_Interface_Contacts.csv", index=False, encoding="utf-8-sig")
    is_df.to_csv(OUT_DIR / "03b_AF3_Interface_Summary.csv", index=False, encoding="utf-8-sig")
    print(is_df[["job_name", "pair_label", "n_contacts_strict_PAEsym10", "ZC4H2_Nterm_1_117_res_n", "ZC4H2_Cterm_118_224_res_n", "p1_contact_segments", "p2_contact_segments"]].to_string(index=False), flush=True)

    # Step 4: Render Fig6A, Fig6B, Fig6C (300 DPI PNG + PDF)
    print("\n[4/5] Rendering Fig6A, Fig6B, Fig6C...", flush=True)
    short_names = {
        "ZC4H2_WT_RNF220_HDAC5_mouse": "WT+RNF220\n+HDAC5",
        "ZC4H2_Q118X_RNF220_HDAC5_mouse": "Q118X+RNF220\n+HDAC5",
        "ZC4H2_WT_HDAC5_mouse": "WT+HDAC5\n(Binary)",
        "ZC4H2_WT_RNF220_SP4_mouse": "WT+RNF220\n+SP4",
    }

    # --- Fig6A ---
    fig, axes = plt.subplots(1, 2, figsize=(18.6, 7.2), facecolor="white")
    rng = np.random.default_rng(42)

    # Panel A: Complex-level ranking_score, ipTM, pTM
    ax = axes[0]
    x = np.arange(len(conf_df))
    bw = 0.26
    metrics = [("ranking_score", "Ranking Score", "#1e3a8a"), ("iptm", "ipTM", "#dc2626"), ("ptm", "pTM", "#0d9488")]
    for mi, (mk, mlbl, mcol) in enumerate(metrics):
        xpos = x + (mi - 1) * bw
        means = conf_df[f"{mk}_mean5"].to_numpy()
        ax.bar(xpos, means, width=bw, color=mcol, alpha=0.80, edgecolor="#111111", lw=0.55, label=mlbl)
        for xi, (_, row) in enumerate(conf_df.iterrows()):
            key_pre = "rank" if mk == "ranking_score" else mk
            pts = [row[f"{key_pre}_m{k}"] for k in range(5)]
            jit = rng.uniform(-0.06, 0.06, size=len(pts))
            ax.scatter(np.full(len(pts), xpos[xi]) + jit, pts, s=26, color="white", edgecolors="#111111", lw=0.75, zorder=4)
            ax.text(xpos[xi], max(pts) + 0.025, f"{row[f'{mk}_model0']:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=mcol)
    ax.axhline(0.50, ls="--", color="#b91c1c", lw=1.0, alpha=0.7, label="Confidence threshold (0.50)")
    ax.set_xticks(x); ax.set_xticklabels([short_names.get(n, n) for n in conf_df["job_name"]], fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 0.92); ax.set_ylabel("AlphaFold 3 Confidence Score (5 models)", fontsize=9.6, fontweight="bold")
    ax.set_title("A. Complex-Level Confidence (Bars=Mean, Dots=5 Seeds, Labels=Model 0)", fontsize=10.8, fontweight="bold", pad=10)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")
    ax.grid(axis="y", alpha=0.22); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel B: Chain-pair ipTM + min PAE annotations
    ax2 = axes[1]
    px = np.arange(len(pair_df))
    pcols = ["#ea580c" if ("ZC4H2" in s and "RNF220" in s) else ("#0d9488" if "HDAC5" in s else "#7c3aed") for s in pair_df["pair_label"]]
    ax2.bar(px, pair_df["pair_iptm_mean5"], width=0.62, color=pcols, alpha=0.80, edgecolor="#111111", lw=0.55)
    for xi, (_, row) in enumerate(pair_df.iterrows()):
        pts = [row[f"pair_iptm_m{k}"] for k in range(5)]
        jit = rng.uniform(-0.14, 0.14, size=len(pts))
        ax2.scatter(np.full(len(pts), xi) + jit, pts, s=26, color="white", edgecolors="#111111", lw=0.75, zorder=4)
        ax2.text(xi, max(pts) + 0.025, f"{row['pair_iptm_model0']:.2f}\n(PAE {row['pae_min_sym_model0']:.1f}Å)",
                 ha="center", va="bottom", fontsize=6.2, fontweight="bold",
                 color="#991b1b" if row["rigor_verdict"] == "High_Conf_Static_Interface" else "#374151")
    ax2.axhline(0.50, ls="--", color="#b91c1c", lw=1.1, label="pair ipTM = 0.50 threshold")
    xlbls = [f"{short_names.get(r['job_name'],'').splitlines()[0]}\n{r['pair_label']}" for _, r in pair_df.iterrows()]
    ax2.set_xticks(px); ax2.set_xticklabels(xlbls, fontsize=6.9, fontweight="bold", rotation=32, ha="right")
    ax2.set_ylim(0, 0.92); ax2.set_ylabel("Chain-Pair ipTM (5 models)", fontsize=9.6, fontweight="bold")
    ax2.set_title("B. Chain-Pair ipTM & Model 0 Min PAE\n(Orange=ZC4H2–RNF220 | Teal=HDAC5 pair | Purple=SP4 pair)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")
    ax2.grid(axis="y", alpha=0.22); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    fig.suptitle("Fig 6A: AlphaFold 3 Complex & Chain-Pair Confidence Comparison (WT vs p.Q118X, Binary & SP4)",
                 fontsize=13.8, fontweight="bold", y=0.965)
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig6A_AF3_Confidence_Comparison.{ext}", dpi=300, facecolor="white")
    plt.close(fig)

    # --- Fig6B: 2x2 PAE Heatmaps ---
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 13.4), facecolor="white")
    for ax, job in zip(axes.ravel(), jobs):
        jname = job["job_name"]
        pae, t_ch, cmap, cids = pae_cache[jname]
        im = ax.imshow(pae, cmap="YlGnBu_r", vmin=0, vmax=30, interpolation="nearest")
        # Draw chain boundaries & labels
        bounds = []
        centers = []
        labels = []
        for c in cids:
            idx = np.flatnonzero(t_ch == c)
            st, en = int(idx[0]), int(idx[-1])
            bounds.append(en + 0.5)
            centers.append(0.5 * (st + en))
            labels.append(f"{cmap[c]}\n({en-st+1}aa)")
        for b in bounds[:-1]:
            ax.axhline(b, color="#111111", ls="--", lw=1.3)
            ax.axvline(b, color="#111111", ls="--", lw=1.3)
        ax.set_xticks(centers); ax.set_xticklabels(labels, fontsize=8.4, fontweight="bold")
        ax.set_yticks(centers); ax.set_yticklabels(labels, fontsize=8.4, fontweight="bold")
        row_c = conf_df.loc[conf_df["job_name"] == jname].iloc[0]
        p_sub = pair_df.loc[pair_df["job_name"] == jname]
        min_x = float(p_sub["pae_min_sym_model0"].min())
        ax.set_title(f"{short_names.get(jname, jname).replace(chr(10), ' ')}\n"
                     f"rank={row_c['ranking_score_model0']:.2f} | ipTM={row_c['iptm_model0']:.2f} | pTM={row_c['ptm_model0']:.2f} | min cross-PAE={min_x:.1f}Å",
                     fontsize=10.2, fontweight="bold", pad=8)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.025)
    cbar.set_label("Predicted Aligned Error — PAE (Å, Model 0)", fontsize=10.0, fontweight="bold")
    fig.suptitle("Fig 6B: AlphaFold 3 Model 0 PAE Heatmaps (Dark Blue = Low PAE / High Confidence)",
                 fontsize=13.8, fontweight="bold", y=0.97)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig6B_AF3_PAE_Heatmaps.{ext}", dpi=300, facecolor="white")
    plt.close(fig)

    # --- Fig6C: ZC4H2 Sequence Interface Loss Profile (1..224 aa) ---
    fig, axes = plt.subplots(2, 1, figsize=(15.0, 9.2), sharex=True, facecolor="white")
    # Top panel: ZC4H2 -> RNF220 contact_prob across WT+HDAC5, Q118X+HDAC5, WT+SP4
    ax = axes[0]
    ax.axvspan(118, 224, color="#fee2e2", alpha=0.55, label="Deleted by p.Q118X (aa 118–224, incl. ZnF)")
    for jname, partner, col, lbl, lw in [
        ("ZC4H2_WT_RNF220_HDAC5_mouse", "RNF220", "#1d4ed8", "WT+RNF220+HDAC5 → RNF220", 2.2),
        ("ZC4H2_Q118X_RNF220_HDAC5_mouse", "RNF220", "#dc2626", "Q118X+RNF220+HDAC5 → RNF220", 2.0),
        ("ZC4H2_WT_RNF220_SP4_mouse", "RNF220", "#7c3aed", "WT+RNF220+SP4 → RNF220", 1.7),
    ]:
        if jname in zc_profile and partner in zc_profile[jname]:
            rs, cp = zc_profile[jname][partner]
            ax.plot(rs, cp, color=col, lw=lw, label=lbl, alpha=0.9)
    ax.axvline(118, ls="--", color="#b91c1c", lw=1.8, label="p.Q118X truncation site (aa 118)")
    ax.axhline(0.50, ls=":", color="#374151", lw=1.1, label="contact_prob = 0.50")
    ax.set_ylabel("Max Contact Prob to RNF220", fontsize=9.8, fontweight="bold")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("A. Per-Residue ZC4H2–RNF220 Contact Probability (N-term aa 1–117 vs C-term aa 118–224)", fontsize=11.0, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", ncol=2)
    ax.grid(alpha=0.22); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Bottom panel: ZC4H2 -> HDAC5 / SP4 contact_prob
    ax2 = axes[1]
    ax2.axvspan(118, 224, color="#fee2e2", alpha=0.55, label="Deleted by p.Q118X (aa 118–224)")
    for jname, partner, col, lbl, lw in [
        ("ZC4H2_WT_RNF220_HDAC5_mouse", "HDAC5", "#0d9488", "WT+RNF220+HDAC5 → HDAC5", 2.2),
        ("ZC4H2_Q118X_RNF220_HDAC5_mouse", "HDAC5", "#f97316", "Q118X+RNF220+HDAC5 → HDAC5", 1.9),
        ("ZC4H2_WT_HDAC5_mouse", "HDAC5", "#111827", "Binary WT+HDAC5 → HDAC5", 1.8),
        ("ZC4H2_WT_RNF220_SP4_mouse", "SP4", "#7c3aed", "WT+RNF220+SP4 → SP4", 1.8),
    ]:
        if jname in zc_profile and partner in zc_profile[jname]:
            rs, cp = zc_profile[jname][partner]
            ax2.plot(rs, cp, color=col, lw=lw, label=lbl, alpha=0.9)
    ax2.axvline(118, ls="--", color="#b91c1c", lw=1.8)
    ax2.axhline(0.50, ls=":", color="#374151", lw=1.1)
    ax2.set_xlim(1, 224); ax2.set_ylim(-0.02, 1.05)
    ax2.set_xlabel("Mouse ZC4H2 Residue Position (aa 1–224; Q68FG0)", fontsize=10.2, fontweight="bold")
    ax2.set_ylabel("Max Contact Prob to Target", fontsize=9.8, fontweight="bold")
    ax2.set_title("B. Per-Residue ZC4H2–HDAC5 / SP4 Contact Probability (Ternary vs Binary vs Q118X)", fontsize=11.0, fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", ncol=2)
    ax2.grid(alpha=0.22); ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)

    fig.suptitle("Fig 6C: ZC4H2 Interface Contact Profile Along Sequence & p.Q118X Truncation Impact (Model 0)",
                 fontsize=13.8, fontweight="bold", y=0.965)
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig6C_ZC4H2_Interface_Loss.{ext}", dpi=300, facecolor="white")
    plt.close(fig)

    # Step 5: Generate one-click ChimeraX (.cxc) & PyMOL (.pml) 3D scripts
    print("[5/5] Generating render_af3_models.cxc (ChimeraX) & render_af3_models.pml (PyMOL)...", flush=True)
    cxc_lines = [
        "# Auto-generated UCSF ChimeraX script for AlphaFold 3 ZC4H2 complexes",
        "# Open directly via: chimerax render_af3_models.cxc",
        "set bgColor white",
        "lighting soft",
        "graphics silhouettes true",
        "",
    ]
    pml_lines = [
        "# Auto-generated PyMOL script for AlphaFold 3 ZC4H2 complexes",
        "# Open directly via: pymol render_af3_models.pml",
        "bg_color white",
        "set ray_shadows, 0",
        "set cartoon_fancy_helices, 1",
        "",
    ]
    for mi, job in enumerate(jobs, start=1):
        jname = job["job_name"]
        cif_p = str(job["cif0_path"]).replace("\\", "/")
        cmap = job["chain_map"]
        cids = job["chain_ids"]
        obj = f"m{mi}_{jname.replace('_mouse','')}"
        cxc_lines.append(f"# --- Model #{mi}: {jname} ---")
        cxc_lines.append(f'open "{cif_p}" name {obj}')
        pml_lines.append(f"# --- Model #{mi}: {jname} ---")
        pml_lines.append(f'load "{cif_p}", {obj}')
        for c in cids:
            pnm = cmap[c]
            col_h = CHAIN_COLORS_HEX.get(pnm, "#6b7280")
            col_p = CHAIN_COLORS_PYMOL.get(pnm, "gray")
            cxc_lines.append(f"color #{mi}/{c} {col_h}")
            pml_lines.append(f"color {col_p}, {obj} and chain {c}")
            if pnm == "ZC4H2_WT":
                cxc_lines.append(f"color #{mi}/{c}:118-224 #dc2626")
                cxc_lines.append(f"show #{mi}/{c}:118 atoms")
                cxc_lines.append(f"style #{mi}/{c}:118 sphere")
                pml_lines.append(f"color crimson, {obj} and chain {c} and resi 118-224")
                pml_lines.append(f"show spheres, {obj} and chain {c} and resi 118")
            elif pnm == "ZC4H2_Q118X":
                cxc_lines.append(f"show #{mi}/{c}:117 atoms")
                cxc_lines.append(f"style #{mi}/{c}:117 sphere")
                pml_lines.append(f"show spheres, {obj} and chain {c} and resi 117")
            # Highlight top high-confidence interface residues as sticks
            res_list = sorted(top_res_for_3d[jname].get(c, set()))
            if res_list:
                r_cxc = ",".join(str(r) for r in res_list)
                r_pml = "+".join(str(r) for r in res_list)
                cxc_lines.append(f"show #{mi}/{c}:{r_cxc} atoms")
                cxc_lines.append(f"style #{mi}/{c}:{r_cxc} stick")
                pml_lines.append(f"show sticks, {obj} and chain {c} and resi {r_pml}")
        cxc_lines.append("")
        pml_lines.append("")
    cxc_lines += [
        "# Hide models 2-4 initially so WT+RNF220+HDAC5 is front and center",
        "hide #2-4 models",
        "view #1",
    ]
    pml_lines += [
        "disable m2*",
        "disable m3*",
        "disable m4*",
        "orient m1*",
        "zoom m1*, 4",
    ]
    (OUT_DIR / "render_af3_models.cxc").write_text("\n".join(cxc_lines) + "\n", encoding="utf-8")
    (OUT_DIR / "render_af3_models.pml").write_text("\n".join(pml_lines) + "\n", encoding="utf-8")
    print("DONE Stage 6 AF3 Analysis!", flush=True)


if __name__ == "__main__":
    main()
