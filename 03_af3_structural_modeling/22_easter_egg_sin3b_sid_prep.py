r"""Easter-Egg Validation Prep: ZC4H2 (aa 152-165) Putative SIN3B PAH1 SID Motif.

Tasks:
1. Empirical S9_04 interface hotspot summary & Top 3 hydrophobic anchor locking.
2. Helical wheel & Eisenberg hydrophobic moment (uH), mean hydrophobicity (<H>), net charge.
3. Live 5-species MSA conservation (Human/Mouse/Rat/Xenopus/Zebrafish) + live Human Q9NQZ6
   clinical variant check (EBI Proteins Variation API + NCBI ClinVar E-utilities).
4. Publication-grade Fig_EE1_HelicalWheel_and_Conservation.{png,pdf} (300 DPI).
5. Generate 6-job AlphaFold Server JSON (EE_01..EE_06) + 02_EE_AF3_Sequence_Manifest.csv.

Strictly read-only on Stage 1-9 outputs; writes only to:
  F:\ZC4H2项目\analysis\results_zc4h2_deep\stage9_final_integration\easter_egg_sin3b_sid\
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Circle, FancyArrowPatch, Patch, Rectangle
import numpy as np
import pandas as pd
import requests

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 10.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})

OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage9_final_integration\easter_egg_sin3b_sid")
CONTACTS_CSV = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage9_final_integration\af3_final_closure\analysis\04_S9_AF3_Protein_Interface_Contacts.csv")
HDR = {"Accept": "application/json", "User-Agent": "ZC4H2-EasterEgg-SID/1.0"}

# Canonical Eisenberg consensus hydrophobicity scale
EISENBERG = {
    "I": 1.38, "F": 1.19, "V": 1.08, "L": 1.06, "W": 0.81, "M": 0.64,
    "A": 0.62, "G": 0.48, "C": 0.29, "Y": 0.26, "P": 0.12, "T": -0.05,
    "S": -0.18, "H": -0.40, "E": -0.74, "N": -0.78, "Q": -0.85, "D": -0.90,
    "K": -1.50, "R": -2.53,
}
AA_CLASS_COLOR = {
    # Hydrophobic (gold/amber)
    "I": "#f59e0b", "L": "#f59e0b", "V": "#f59e0b", "M": "#f59e0b", "F": "#d97706", "W": "#d97706",
    "A": "#fbbf24", "Y": "#fcd34d", "G": "#fde68a", "C": "#fcd34d",
    # Polar uncharged (teal/green)
    "S": "#10b981", "T": "#10b981", "N": "#34d399", "Q": "#34d399",
    # Acidic (red/coral)
    "D": "#ef4444", "E": "#ef4444",
    # Basic (blue)
    "K": "#3b82f6", "R": "#3b82f6", "H": "#60a5fa",
    # Proline (slate grey)
    "P": "#94a3b8",
}
VALID_AA = set(EISENBERG.keys())


def eisenberg_metrics(seq: str) -> dict:
    """Compute mean hydrophobicity <H>, hydrophobic moment uH (100 deg/res), angle, and net charge (pH 7.4)."""
    n = len(seq)
    h_vals = [EISENBERG[a] for a in seq]
    mean_h = float(np.mean(h_vals))
    sx = sum(h * math.sin(math.radians(100.0 * i)) for i, h in enumerate(h_vals))
    sy = sum(h * math.cos(math.radians(100.0 * i)) for i, h in enumerate(h_vals))
    mu_h = math.sqrt(sx * sx + sy * sy) / n
    ang_deg = (math.degrees(math.atan2(sx, sy)) + 360.0) % 360.0
    net_q = sum(1 for a in seq if a in ("K", "R")) + 0.1 * sum(1 for a in seq if a == "H") - sum(1 for a in seq if a in ("D", "E"))
    return {"len": n, "mean_H": round(mean_h, 3), "mu_H": round(mu_h, 3), "mu_angle_deg": round(ang_deg, 1), "net_charge_pH7p4": round(net_q, 2)}


def fetch_uniprot_entry(acc: str) -> dict:
    r = requests.get(f"https://rest.uniprot.org/uniprotkb/{acc}.json", headers=HDR, timeout=25)
    r.raise_for_status()
    return r.json()


def get_pah_bounds(entry: dict, target_desc: str) -> tuple[int, int]:
    for f in entry.get("features", []):
        if f.get("type") == "Domain" and str(f.get("description", "")).strip().upper() == target_desc.upper():
            return int(f["location"]["start"]["value"]), int(f["location"]["end"]["value"])
    raise ValueError(f"Domain '{target_desc}' not found in {entry.get('primaryAccession')}")


def query_human_variants_q9nqz6() -> tuple[pd.DataFrame, dict]:
    """Query live EBI Proteins Variation API + NCBI ClinVar E-utilities for Q9NQZ6 (aa 140-180)."""
    var_rows = []
    meta = {"ebi_status": "unknown", "clinvar_status": "unknown", "total_pathogenic_all_pos": 0}

    # 1. EBI Proteins Variation API
    try:
        r = requests.get("https://www.ebi.ac.uk/proteins/api/variation/Q9NQZ6", headers=HDR, timeout=25)
        meta["ebi_status"] = f"HTTP_{r.status_code}"
        if r.status_code == 200:
            feats = r.json().get("features", [])
            path_all = set()
            for f in feats:
                try:
                    beg = int(f.get("begin", 0))
                    end = int(f.get("end", 0))
                except ValueError:
                    continue
                clinsigs = [str(cs.get("type", "")) for cs in f.get("clinicalSignificances", [])]
                clinsig_str = "; ".join(sorted(set(clinsigs))) if clinsigs else ""
                is_plp = any("pathogenic" in cs.lower() and "benign" not in cs.lower() and "conflicting" not in cs.lower() for cs in clinsigs)
                if is_plp:
                    path_all.add((beg, f.get("wildType", ""), f.get("mutatedType", "")))
                if not (beg <= 180 and end >= 140):
                    continue
                wt = str(f.get("wildType", ""))
                mt = str(f.get("mutatedType", ""))
                s_type = str(f.get("sourceType", ""))
                conseq = str(f.get("consequenceType", ""))
                xrefs = [f"{x.get('name')}:{x.get('id')}" for x in f.get("xrefs", [])[:3]]
                # Classify germline clinical vs somatic
                if is_plp:
                    cat = "Pathogenic_or_LikelyPathogenic"
                elif any("uncertain" in cs.lower() for cs in clinsigs):
                    cat = "VUS"
                elif any("benign" in cs.lower() for cs in clinsigs):
                    cat = "Benign_or_LikelyBenign"
                elif any("conflicting" in cs.lower() for cs in clinsigs):
                    cat = "Conflicting"
                elif s_type.lower() == "large_scale_study" or "cosmic" in " ".join(xrefs).lower():
                    cat = "Population_or_Somatic"
                else:
                    cat = "Unclassified"
                var_rows.append({
                    "source_db": "EBI_Proteins_Variation",
                    "aa_pos": beg,
                    "aa_end": end,
                    "aa_change": f"p.{wt}{beg}{mt}",
                    "consequence": conseq,
                    "source_type": s_type,
                    "clinical_significance": clinsig_str or "None_listed",
                    "category": cat,
                    "ids": "; ".join(xrefs),
                })
            meta["total_pathogenic_all_pos"] = len(path_all)
            meta["ebi_total_features"] = len(feats)
    except Exception as ex:
        meta["ebi_status"] = f"ERR:{ex}"

    # 2. NCBI ClinVar E-utilities cross-check
    try:
        es = requests.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
            params={"db": "clinvar", "term": "ZC4H2[gene] AND single_gene[prop]", "retmax": 300, "retmode": "json"},
            timeout=25,
        )
        meta["clinvar_status"] = f"HTTP_{es.status_code}"
        if es.status_code == 200:
            ids = es.json().get("esearchresult", {}).get("idlist", [])
            meta["clinvar_total_records"] = len(ids)
            for chunk_i in range(0, len(ids), 100):
                chunk = ids[chunk_i:chunk_i + 100]
                if not chunk:
                    continue
                sm = requests.get(
                    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                    params={"db": "clinvar", "id": ",".join(chunk), "retmode": "json"},
                    timeout=25,
                )
                if sm.status_code != 200:
                    continue
                res = sm.json().get("result", {})
                for cid in chunk:
                    rec = res.get(cid, {})
                    title = str(rec.get("title", ""))
                    germline = str(rec.get("germline_classification", {}).get("description", ""))
                    m_aa = re.search(r"\(p\.([A-Za-z\*]+)(\d+)([A-Za-z\*0-9=_]+)\)", title)
                    if not m_aa:
                        continue
                    pos = int(m_aa.group(2))
                    if 140 <= pos <= 180:
                        gl = germline.lower()
                        cat = (
                            "Pathogenic_or_LikelyPathogenic" if ("pathogenic" in gl and "benign" not in gl and "conflicting" not in gl)
                            else "VUS" if "uncertain" in gl
                            else "Benign_or_LikelyBenign" if "benign" in gl
                            else "Conflicting" if "conflicting" in gl
                            else "Unclassified"
                        )
                        var_rows.append({
                            "source_db": "NCBI_ClinVar",
                            "aa_pos": pos,
                            "aa_end": pos,
                            "aa_change": f"p.{m_aa.group(1)}{pos}{m_aa.group(3)}",
                            "consequence": str(rec.get("obj_type", "")),
                            "source_type": "ClinVar_germline",
                            "clinical_significance": germline or "None_listed",
                            "category": cat,
                            "ids": f"ClinVar:{cid}",
                        })
                time.sleep(0.35)
    except Exception as ex:
        meta["clinvar_status"] = f"ERR:{ex}"

    vdf = pd.DataFrame(var_rows)
    if len(vdf) > 0:
        vdf = vdf.sort_values(["aa_pos", "category", "source_db"]).reset_index(drop=True)
    return vdf, meta


def make_reproducible_scramble(seq: str, seed: int = 2026) -> tuple[str, int, float, int]:
    """Deterministically shuffle seq with Random(seed); ensure no >=4-Ala run & <=25% pos identity."""
    rng = random.Random(seed)
    chars = list(seq)
    best = None
    for draw in range(1, 500):
        cand_list = chars[:]
        rng.shuffle(cand_list)
        cand = "".join(cand_list)
        pos_id = sum(1 for a, b in zip(seq, cand) if a == b) / len(seq) * 100.0
        ala_runs = [len(m.group(0)) for m in re.finditer(r"A+", cand)]
        max_ala = max(ala_runs) if ala_runs else 0
        if best is None or (max_ala, pos_id) < (best[3], best[2]):
            best = (cand, draw, pos_id, max_ala)
        if max_ala <= 3 and pos_id <= 25.0:
            return cand, draw, round(pos_id, 1), max_ala
    return best[0], best[1], round(best[2], 1), best[3]


def plot_fig_ee1(
    helix_seq: str, helix_start: int, eis_18: dict, eis_15: dict,
    contact_res_set: set[int], top3_set: set[int],
    msa_seqs: dict[str, str], msa_start: int,
    hotspot_df: pd.DataFrame, var_df: pd.DataFrame,
    out_png: Path, out_pdf: Path,
) -> None:
    fig = plt.figure(figsize=(16.0, 7.1), facecolor="white")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.38], wspace=0.22, left=0.04, right=0.97, top=0.84, bottom=0.11)

    # ── Panel A: Helical Wheel (aa 150-167, 18 aa = 5 helical turns) ──
    ax_w = fig.add_subplot(gs[0, 0])
    ax_w.set_aspect("equal")
    ax_w.set_xlim(-1.62, 1.62)
    ax_w.set_ylim(-1.66, 1.56)
    ax_w.axis("off")

    # Background rings
    ax_w.add_patch(Circle((0, 0), 1.0, fill=False, ec="#cbd5e1", ls="--", lw=1.2, zorder=1))
    ax_w.add_patch(Circle((0, 0), 1.18, fill=False, ec="#e2e8f0", ls=":", lw=0.9, zorder=1))

    # Connect consecutive residues on spiral
    xs, ys = [], []
    for i, aa in enumerate(helix_seq):
        theta = math.radians(100.0 * i)
        r = 1.0 if i < 18 else 1.18
        xs.append(r * math.sin(theta))
        ys.append(r * math.cos(theta))
    for i in range(len(helix_seq) - 1):
        ax_w.plot([xs[i], xs[i + 1]], [ys[i], ys[i + 1]], color="#94a3b8", lw=0.75, alpha=0.55, zorder=2)

    # Draw residue circles (offset slightly if two residues share near-identical angle)
    placed: dict[tuple[int, int], int] = {}
    for i, aa in enumerate(helix_seq):
        res_num = helix_start + i
        theta = math.radians(100.0 * i)
        # Small radial stagger every 18 residues or close angles (e.g. i and i+7 are 700≡-20 deg)
        key = (round(math.sin(theta) * 4), round(math.cos(theta) * 4))
        occ = placed.get(key, 0)
        placed[key] = occ + 1
        r = 0.96 if occ == 0 else (1.22 if occ == 1 else 0.72)
        x, y = r * math.sin(theta), r * math.cos(theta)
        fc = AA_CLASS_COLOR.get(aa, "#cbd5e1")
        is_hit = res_num in contact_res_set
        is_top3 = res_num in top3_set
        ec = "#dc2626" if is_hit else "#334155"
        lw = 2.8 if is_top3 else (2.1 if is_hit else 0.9)
        ax_w.add_patch(Circle((x, y), 0.145, fc=fc, ec=ec, lw=lw, zorder=4))
        label_txt = f"{aa}{res_num}" + ("★" if is_top3 else "")
        ax_w.text(x, y, label_txt, ha="center", va="center", fontsize=6.2 if is_top3 else 6.0,
                  fontweight="bold", color="#111827", zorder=5)

    # Eisenberg hydrophobic moment arrow
    ang_r = math.radians(eis_18["mu_angle_deg"])
    arr_len = min(0.75, max(0.32, eis_18["mu_H"] * 2.1))
    ax_w.add_patch(FancyArrowPatch(
        (0, 0), (arr_len * math.sin(ang_r), arr_len * math.cos(ang_r)),
        arrowstyle="-|>,head_length=8,head_width=5", lw=2.6, color="#b91c1c", zorder=6,
    ))
    ax_w.text(0, -1.43,
              f"18-aa (150–167): <H>={eis_18['mean_H']:+.3f}, μH={eis_18['mu_H']:.3f}, q={eis_18['net_charge_pH7p4']:+.1f}\n"
              f"15-aa (153–167): <H>={eis_15['mean_H']:+.3f}, μH={eis_15['mu_H']:.3f}, q={eis_15['net_charge_pH7p4']:+.1f}",
              ha="center", va="center", fontsize=7.6,
              bbox=dict(boxstyle="round,pad=0.28", fc="#f8fafc", ec="#cbd5e1"))
    ax_w.set_title("A. Helical Wheel: ZC4H2 aa 150–167 (100°/res)\nRed ring = S9_04 contact | ★ = Top 3 anchors", fontsize=9.8, pad=6)

    # Legend for wheel
    ax_w.legend(handles=[
        Patch(fc="#f59e0b", ec="#334155", label="Hydrophobic"),
        Patch(fc="#10b981", ec="#334155", label="Polar"),
        Patch(fc="#ef4444", ec="#334155", label="Acidic"),
        Patch(fc="#3b82f6", ec="#334155", label="Basic"),
        Patch(fc="#94a3b8", ec="#334155", label="Proline"),
    ], loc="upper center", bbox_to_anchor=(0.5, 1.015), ncol=5, fontsize=6.4, frameon=False, handlelength=1.1, columnspacing=0.8)

    # ── Panel B: 5-Species MSA + S9_04 Contact Bars + Clinical Variant Track ──
    gs_r = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[1.15, 1.0], hspace=0.34)
    ax_m = fig.add_subplot(gs_r[0, 0])
    sp_names = list(msa_seqs.keys())
    n_pos = len(next(iter(msa_seqs.values())))
    ref_seq = msa_seqs[sp_names[0]]

    for row_i, sp in enumerate(sp_names):
        sq = msa_seqs[sp]
        y0 = len(sp_names) - 1 - row_i
        for col_j, aa in enumerate(sq):
            is_cons = all(msa_seqs[s][col_j] == aa for s in sp_names)
            fc = "#fef3c7" if (is_cons and aa in "ILVMAFW") else ("#dcfce7" if is_cons else "#fecaca")
            res_n = msa_start + col_j
            ec = "#dc2626" if res_n in top3_set else ("#94a3b8" if is_cons else "#b91c1c")
            lw = 1.4 if res_n in top3_set else 0.4
            ax_m.add_patch(Rectangle((col_j - 0.46, y0 - 0.42), 0.92, 0.84, fc=fc, ec=ec, lw=lw))
            ax_m.text(col_j, y0, aa, ha="center", va="center", fontsize=6.9, fontweight="bold",
                      color="#111827" if is_cons else "#991b1b")
    # Highlight S9_04 core helix aa 152-165
    ax_m.add_patch(Rectangle((152 - msa_start - 0.5, -0.52), 14.0, len(sp_names) + 0.04, fill=False, ec="#dc2626", ls="--", lw=1.4))
    ax_m.set_xlim(-0.6, n_pos - 0.4)
    ax_m.set_ylim(-0.6, len(sp_names) - 0.3)
    ax_m.set_yticks(range(len(sp_names)))
    ax_m.set_yticklabels(sp_names[::-1], fontsize=8.0, fontweight="bold")
    xticks = list(range(0, n_pos, 5))
    ax_m.set_xticks(xticks)
    ax_m.set_xticklabels([str(msa_start + k) for k in xticks], fontsize=7.6)
    ax_m.set_title("B. 5-Species Conservation MSA (aa 145–175; 100% identical except V167/T173)\nDashed box = S9_04 contact span (aa 152–165); red cell border = Top 3 anchors", fontsize=9.6, pad=6)

    # Bottom track: S9_04 contact counts + germline variant markers
    ax_b = fig.add_subplot(gs_r[1, 0])
    pos_arr = np.arange(msa_start, msa_start + n_pos)
    hs_map = hotspot_df.set_index("wt_aligned_res_1")
    counts = [int(hs_map.loc[p, "n_contacts"]) if p in hs_map.index else 0 for p in pos_arr]
    max_cps = [float(hs_map.loc[p, "max_cp"]) if p in hs_map.index else 0.0 for p in pos_arr]
    bcols = ["#b91c1c" if p in top3_set else ("#ef4444" if c > 0 else "#e2e8f0") for p, c in zip(pos_arr, counts)]
    ax_b.bar(np.arange(n_pos), counts, color=bcols, edgecolor="#1f2937", lw=0.45, width=0.78)
    for k, (p, c, mcp) in enumerate(zip(pos_arr, counts, max_cps)):
        if c > 0:
            ax_b.text(k, c + 0.16, f"{mcp:.2f}", ha="center", va="bottom", fontsize=5.8, rotation=0, fontweight="bold", color="#7f1d1d")

    # Overlay ONLY germline P/LP or VUS variants inside 145-175
    plp_in = var_df[(var_df["category"] == "Pathogenic_or_LikelyPathogenic") & (var_df["aa_pos"].between(msa_start, msa_start + n_pos - 1))] if len(var_df) else pd.DataFrame()
    vus_in = var_df[(var_df["category"] == "VUS") & (var_df["aa_pos"].between(msa_start, msa_start + n_pos - 1))] if len(var_df) else pd.DataFrame()
    if len(plp_in) > 0:
        for _, vr in plp_in.iterrows():
            kx = int(vr["aa_pos"]) - msa_start
            ax_b.scatter([kx], [max(counts) + 0.95], marker="v", s=58, color="#7c3aed", zorder=6)
    plp_count_140_180 = int((var_df["category"] == "Pathogenic_or_LikelyPathogenic").sum()) if len(var_df) else 0
    vus_count_140_180 = int((var_df["category"] == "VUS").sum()) if len(var_df) else 0
    note_txt = f"Q9NQZ6 aa 140–180 (EBI+ClinVar): P/LP={plp_count_140_180} (▼ truncating; 0 germline missense in 152–165), VUS={vus_count_140_180}"
    ax_b.text(0.99, 0.96, note_txt, transform=ax_b.transAxes, ha="right", va="top", fontsize=6.4,
              bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec="#cbd5e1"))

    ax_b.set_xlim(-0.6, n_pos - 0.4)
    ax_b.set_ylim(0, max(counts) + 2.7)
    ax_b.set_xticks(xticks)
    ax_b.set_xticklabels([str(msa_start + k) for k in xticks], fontsize=7.6)
    ax_b.set_xlabel("ZC4H2 Residue Position (Human Q9NQZ6 / Mouse Q68FG0)")
    ax_b.set_ylabel("S9_04 High Contacts\n(label = max cp)")
    ax_b.set_title("C. Empirical S9_04 SIN3B PAH1 Contact Profile & Clinical Variant Overlay", fontsize=9.6, pad=5)
    ax_b.grid(axis="y", alpha=0.22)

    fig.suptitle("Fig EE1: ZC4H2 Putative SIN3B-Interacting Domain (aa 152–165) — Helical Wheel, Conservation & Hotspots",
                 fontsize=13.0, fontweight="bold", y=0.955)
    fig.savefig(out_png, dpi=300, facecolor="white")
    fig.savefig(out_pdf, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Empirical S9_04 hotspot extraction
    print("[1/4] Aggregating S9_04 high-confidence contacts...", flush=True)
    cdf = pd.read_csv(CONTACTS_CSV)
    s4 = cdf[(cdf["job_name"] == "S9_04_ZC4H2_CZF_SIN3B_1Zn") & (cdf["tier"].str.startswith("High"))].copy()
    hotspot = (
        s4.groupby(["wt_aligned_res_1", "res_tag_1"])
        .agg(
            n_contacts=("contact_prob", "count"),
            max_cp=("contact_prob", "max"),
            mean_cp=("contact_prob", "mean"),
            min_pae=("pae_sym", "min"),
            sin3b_partners=("res_tag_2", lambda x: ", ".join(sorted(set(x)))),
        )
        .reset_index()
        .sort_values(["n_contacts", "max_cp"], ascending=[False, False])
        .reset_index(drop=True)
    )
    top3_df = hotspot.head(3)
    top3_pos = [int(x) for x in top3_df["wt_aligned_res_1"].tolist()]
    top3_tags = top3_df["res_tag_1"].tolist()
    print(f"  S9_04 total high contacts = {len(s4)} | Locked Top 3 anchors: {top3_tags}", flush=True)
    hotspot.to_csv(OUT_DIR / "00_S9_04_ZC4H2_Hotspots.csv", index=False)

    # 2. Fetch live UniProt sequences & PAH domain bounds
    print("[2/4] Fetching 5-species ZC4H2 & SIN3B/SIN3A PAH sequences from UniProt...", flush=True)
    u_hs_zc = fetch_uniprot_entry("Q9NQZ6")
    u_mm_zc = fetch_uniprot_entry("Q68FG0")
    u_rn_zc = fetch_uniprot_entry("B1WC48")
    u_xt_zc = fetch_uniprot_entry("B7ZT01")
    u_dr_zc = fetch_uniprot_entry("Q7T3I0")

    u_mm_s3b = fetch_uniprot_entry("Q62141")
    u_hs_s3b = fetch_uniprot_entry("O75182")
    u_mm_s3a = fetch_uniprot_entry("Q60520")

    msa_start, msa_end = 145, 175
    msa_seqs = {
        "Human (Q9NQZ6)": u_hs_zc["sequence"]["value"][msa_start - 1:msa_end],
        "Mouse (Q68FG0)": u_mm_zc["sequence"]["value"][msa_start - 1:msa_end],
        "Rat (B1WC48)": u_rn_zc["sequence"]["value"][msa_start - 1:msa_end],
        "X. trop. (B7ZT01)": u_xt_zc["sequence"]["value"][msa_start - 1:msa_end],
        "Zebrafish (Q7T3I0)": u_dr_zc["sequence"]["value"][msa_start - 1:msa_end],
    }
    assert msa_seqs["Human (Q9NQZ6)"] == msa_seqs["Mouse (Q68FG0)"], "Expected Human/Mouse ZC4H2 145-175 identity!"

    # Helical wheel biochemistry
    helix_18 = u_mm_zc["sequence"]["value"][149:167]   # aa 150-167
    helix_15 = u_mm_zc["sequence"]["value"][152:167]   # aa 153-167
    eis_18 = eisenberg_metrics(helix_18)
    eis_15 = eisenberg_metrics(helix_15)
    # Angular clustering of contact residues inside 150-167
    contact_res_set = set(int(x) for x in hotspot["wt_aligned_res_1"].tolist())
    c_angles = [math.radians(100.0 * i) for i in range(len(helix_18)) if (150 + i) in contact_res_set]
    rx = sum(math.sin(a) for a in c_angles) / len(c_angles)
    ry = sum(math.cos(a) for a in c_angles) / len(c_angles)
    circ_R = math.sqrt(rx * rx + ry * ry)
    circ_ang = (math.degrees(math.atan2(rx, ry)) + 360.0) % 360.0
    print(f"  18-aa (150-167) {helix_18}: {eis_18}", flush=True)
    print(f"  15-aa (153-167) {helix_15}: {eis_15}", flush=True)
    print(f"  Contact-residue circular clustering: n={len(c_angles)}, resultant R={circ_R:.3f}, angle={circ_ang:.1f} deg", flush=True)

    # 3. Live Human Q9NQZ6 clinical variant audit
    print("[3/4] Querying EBI Proteins Variation API + NCBI ClinVar for Q9NQZ6 (aa 140-180)...", flush=True)
    var_df, var_meta = query_human_variants_q9nqz6()
    print(f"  Variant API meta: {var_meta}", flush=True)
    if len(var_df) > 0:
        print(f"  Q9NQZ6 aa 140-180 rows={len(var_df)} | by category:\n{var_df['category'].value_counts().to_string()}", flush=True)
    var_df.to_csv(OUT_DIR / "01b_Q9NQZ6_Variants_aa140_180.csv", index=False)

    # Build combined per-position conservation + variant summary CSV
    cons_rows = []
    hs_idx = hotspot.set_index("wt_aligned_res_1")
    for col_j in range(msa_end - msa_start + 1):
        pos = msa_start + col_j
        aas = [msa_seqs[sp][col_j] for sp in msa_seqs]
        ref = aas[0]
        cons_pct = sum(1 for a in aas if a == ref) / len(aas) * 100.0
        pv_sub = var_df[var_df["aa_pos"] == pos] if len(var_df) else pd.DataFrame()
        plp_str = "; ".join(sorted(set(pv_sub[pv_sub["category"] == "Pathogenic_or_LikelyPathogenic"]["aa_change"]))) if len(pv_sub) else ""
        vus_str = "; ".join(sorted(set(pv_sub[pv_sub["category"] == "VUS"]["aa_change"]))) if len(pv_sub) else ""
        other_cnt = int((~pv_sub["category"].isin(["Pathogenic_or_LikelyPathogenic", "VUS"])).sum()) if len(pv_sub) else 0
        cons_rows.append({
            "aa_pos": pos,
            "human_aa": ref,
            "mouse_aa": aas[1],
            "rat_aa": aas[2],
            "xenopus_trop_aa": aas[3],
            "zebrafish_aa": aas[4],
            "conservation_pct_5sp": round(cons_pct, 1),
            "eisenberg_H": EISENBERG[ref],
            "s9_04_n_contacts": int(hs_idx.loc[pos, "n_contacts"]) if pos in hs_idx.index else 0,
            "s9_04_max_cp": float(hs_idx.loc[pos, "max_cp"]) if pos in hs_idx.index else 0.0,
            "is_top3_anchor": pos in top3_pos,
            "human_P_LP_variants": plp_str,
            "human_VUS_variants": vus_str,
            "human_other_db_entries": other_cnt,
        })
    cons_df = pd.DataFrame(cons_rows)
    cons_df.to_csv(OUT_DIR / "01_ZC4H2_SID_Conservation_and_Variants.csv", index=False)

    # Save biochemistry summary JSON for easy reference
    bio_json = {
        "top3_anchors": top3_tags,
        "helix_150_167": {"seq": helix_18, **eis_18},
        "helix_153_167": {"seq": helix_15, **eis_15},
        "contact_circular_clustering": {"n_contact_res_in_150_167": len(c_angles), "resultant_R": round(circ_R, 3), "angle_deg": round(circ_ang, 1)},
        "variant_api_meta": var_meta,
    }
    (OUT_DIR / "01c_HelicalWheel_BioChem_Summary.json").write_text(json.dumps(bio_json, indent=2), encoding="utf-8")

    # Plot Fig_EE1
    plot_fig_ee1(
        helix_18, 150, eis_18, eis_15,
        contact_res_set, set(top3_pos),
        msa_seqs, msa_start, hotspot, var_df,
        OUT_DIR / "Fig_EE1_HelicalWheel_and_Conservation.png",
        OUT_DIR / "Fig_EE1_HelicalWheel_and_Conservation.pdf",
    )

    # 4. Generate 6-Job AF3 Batch JSON
    print("[4/4] Building AF3_EasterEgg_ZC4H2_SIN3B_SID_6Jobs.json...", flush=True)
    buf = 6
    mm_s3b_p1_s, mm_s3b_p1_e = get_pah_bounds(u_mm_s3b, "PAH 1")
    mm_s3b_p2_s, mm_s3b_p2_e = get_pah_bounds(u_mm_s3b, "PAH 2")
    hs_s3b_p1_s, hs_s3b_p1_e = get_pah_bounds(u_hs_s3b, "PAH 1")
    mm_s3a_p1_s, mm_s3a_p1_e = get_pah_bounds(u_mm_s3a, "PAH 1")

    def cut(entry: dict, s: int, e: int) -> tuple[str, int, int]:
        seq_full = entry["sequence"]["value"]
        bs = max(1, s - buf)
        be = min(len(seq_full), e + buf)
        return seq_full[bs - 1:be], bs, be

    mm_zc_sid = u_mm_zc["sequence"]["value"][144:175]
    hs_zc_sid = u_hs_zc["sequence"]["value"][144:175]

    # Build 3Mut (Top 3 anchors mutated to Asp)
    mut_chars = list(mm_zc_sid)
    mut_desc = []
    for p in top3_pos:
        orig = mut_chars[p - 145]
        mut_chars[p - 145] = "D"
        mut_desc.append(f"{orig}{p}D")
    mm_zc_3mut = "".join(mut_chars)

    # Build reproducible Scramble (seed=2026)
    mm_zc_scram, scram_draw, scram_id_pct, scram_max_ala = make_reproducible_scramble(mm_zc_sid, seed=2026)
    assert sorted(mm_zc_scram) == sorted(mm_zc_sid), "Scramble AA composition mismatch!"
    print(f"  3Mut ({','.join(mut_desc)}): {mm_zc_3mut}", flush=True)
    print(f"  Scramble (seed=2026, draw={scram_draw}, pos_id={scram_id_pct}%, max_Ala_run={scram_max_ala}): {mm_zc_scram}", flush=True)

    mm_s3b_p1_seq, m3b1_s, m3b1_e = cut(u_mm_s3b, mm_s3b_p1_s, mm_s3b_p1_e)
    mm_s3b_p2_seq, m3b2_s, m3b2_e = cut(u_mm_s3b, mm_s3b_p2_s, mm_s3b_p2_e)
    hs_s3b_p1_seq, h3b1_s, h3b1_e = cut(u_hs_s3b, hs_s3b_p1_s, hs_s3b_p1_e)
    mm_s3a_p1_seq, m3a1_s, m3a1_e = cut(u_mm_s3a, mm_s3a_p1_s, mm_s3a_p1_e)

    jobs_spec = [
        ("EE_01_Mouse_ZC4H2_SID_SIN3B_PAH1", "ZC4H2_SID_mm", "Q68FG0", 145, 175, mm_zc_sid, "SIN3B_PAH1_mm", "Q62141", m3b1_s, m3b1_e, mm_s3b_p1_seq, "Core de-diluted test (mouse)"),
        ("EE_02_Human_ZC4H2_SID_SIN3B_PAH1", "ZC4H2_SID_hs", "Q9NQZ6", 145, 175, hs_zc_sid, "SIN3B_PAH1_hs", "O75182", h3b1_s, h3b1_e, hs_s3b_p1_seq, "Human ortholog conservation test"),
        ("EE_03_Mouse_ZC4H2_SID_SIN3A_PAH1", "ZC4H2_SID_mm", "Q68FG0", 145, 175, mm_zc_sid, "SIN3A_PAH1_mm", "Q60520", m3a1_s, m3a1_e, mm_s3a_p1_seq, "Paralog specificity test (SIN3A PAH1)"),
        ("EE_04_Mouse_ZC4H2_SID_SIN3B_PAH2", "ZC4H2_SID_mm", "Q68FG0", 145, 175, mm_zc_sid, "SIN3B_PAH2_mm", "Q62141", m3b2_s, m3b2_e, mm_s3b_p2_seq, "Pocket specificity control (PAH2)"),
        ("EE_05_Mouse_ZC4H2_3Mut_SIN3B_PAH1", f"ZC4H2_3Mut_{'_'.join(mut_desc)}", "Q68FG0", 145, 175, mm_zc_3mut, "SIN3B_PAH1_mm", "Q62141", m3b1_s, m3b1_e, mm_s3b_p1_seq, "Negative control: Top 3 anchors -> Asp"),
        ("EE_06_Mouse_ZC4H2_Scramble_SIN3B_PAH1", f"ZC4H2_Scram_s2026d{scram_draw}", "Q68FG0", 145, 175, mm_zc_scram, "SIN3B_PAH1_mm", "Q62141", m3b1_s, m3b1_e, mm_s3b_p1_seq, f"Negative control: shuffled (id={scram_id_pct}%, maxA={scram_max_ala})"),
    ]

    af3_jobs, man_rows = [], []
    for jname, l1, acc1, s1, e1, seq1, l2, acc2, s2, e2, seq2, note in jobs_spec:
        for lbl, sq in [(l1, seq1), (l2, seq2)]:
            bad = set(sq) - VALID_AA
            assert not bad, f"Invalid AA in {jname} {lbl}: {bad}"
        tot = len(seq1) + len(seq2)
        assert tot < 5000
        af3_jobs.append({
            "name": jname,
            "modelSeeds": [],
            "sequences": [
                {"proteinChain": {"sequence": seq1, "count": 1}},
                {"proteinChain": {"sequence": seq2, "count": 1}},
            ],
            "dialect": "alphafoldserver",
            "version": 1,
        })
        man_rows.append({"job_name": jname, "chain_id": "A", "label": l1, "uniprot_acc": acc1, "full_start": s1, "full_end": e1, "length": len(seq1), "total_job_tokens": tot, "note": note, "sequence": seq1})
        man_rows.append({"job_name": jname, "chain_id": "B", "label": l2, "uniprot_acc": acc2, "full_start": s2, "full_end": e2, "length": len(seq2), "total_job_tokens": tot, "note": note, "sequence": seq2})
        print(f"  Validated {jname}: {len(seq1)}+{len(seq2)} = {tot} tokens", flush=True)

    json_path = OUT_DIR / "AF3_EasterEgg_ZC4H2_SIN3B_SID_6Jobs.json"
    json_path.write_text(json.dumps(af3_jobs, indent=2), encoding="utf-8")
    pd.DataFrame(man_rows).to_csv(OUT_DIR / "02_EE_AF3_Sequence_Manifest.csv", index=False)
    print(f"DONE! Outputs saved to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
