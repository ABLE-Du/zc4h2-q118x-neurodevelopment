r"""Pre-built One-Click Parser & Go/No-Go Adjudicator for Easter-Egg SIN3B SID 6-Job AF3 Batch.

Usage (after downloading the new EE_01..EE_06 .zip archive into af3_outputs/):
  & "D:\ZC4H2_Analysis\venv_sc\Scripts\python.exe" "F:\ZC4H2项目\analysis\results_zc4h2_deep\stage9_final_integration\easter_egg_sin3b_sid\parse_easter_egg_af3.py"

Automatically skips Stage 6/7/9 archives, matches EE_01..EE_06 against
AF3_EasterEgg_ZC4H2_SIN3B_SID_6Jobs.json, extracts to short Windows paths,
computes 5-seed pair_iptm, min PAE, high-confidence contacts, Kabsch CA RMSD
vs S9_04 reference, and applies the strict Go/No-Go SID verdict rule.
"""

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

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})

AF3_OUTPUTS = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage5_validation_and_af3\af3_outputs")
EE_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage9_final_integration\easter_egg_sin3b_sid")
BATCH_JSON = EE_DIR / "AF3_EasterEgg_ZC4H2_SIN3B_SID_6Jobs.json"
MANIFEST_CSV = EE_DIR / "02_EE_AF3_Sequence_Manifest.csv"
S9_04_EXT = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage9_final_integration\af3_final_closure\analysis\extracted\s9_04")
OUT_DIR = EE_DIR / "analysis"

SKIP_ZIPS = {
    "folds_2026_12_23_13_17.zip",
    "folds_2026_12_23_15_34.zip",
    "folds_2026_12_24_00_15.zip",
}


def get_ca_dict(cif_path: Path) -> dict[tuple[str, int], np.ndarray]:
    cols, ca, in_loop, reading = [], {}, False, False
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
                    if ca:
                        break
                    continue
                p = s.split()
                if len(p) >= len(cols) and p[0] == "ATOM":
                    rec = dict(zip(cols, p))
                    if rec.get("label_atom_id") == "CA" and rec.get("label_seq_id", ".").isdigit():
                        ca[(rec["label_asym_id"], int(rec["label_seq_id"]))] = np.array(
                            [float(rec["Cartn_x"]), float(rec["Cartn_y"]), float(rec["Cartn_z"])], dtype=float
                        )
    return ca


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    Pc, Qc = P - P.mean(axis=0), Q - Q.mean(axis=0)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d if d != 0 else 1.0]) @ U.T
    return float(np.sqrt(np.mean(np.sum((Pc @ R.T - Qc) ** 2, axis=1))))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ext_dir = OUT_DIR / "extracted"
    ext_dir.mkdir(parents=True, exist_ok=True)

    batch = json.loads(BATCH_JSON.read_text(encoding="utf-8"))
    expected = {j["name"].lower(): j for j in batch}
    man = pd.read_csv(MANIFEST_CSV)
    cmeta = {}
    for _, r in man.iterrows():
        cmeta[(str(r["job_name"]).lower(), str(r["chain_id"]))] = (str(r["label"]), int(r["full_start"]), int(r["full_end"]))

    zips = sorted([p for p in AF3_OUTPUTS.glob("*.zip") if p.name not in SKIP_ZIPS])
    if not zips:
        print(f"No new Easter-Egg AF3 .zip found in {AF3_OUTPUTS} (skipped {sorted(SKIP_ZIPS)}).")
        return

    found: dict[str, tuple[float, Path]] = {}
    for zp in zips:
        with zipfile.ZipFile(zp, "r") as zf:
            members = zf.namelist()
            tops = sorted({m.split("/")[0] for m in members if "/" in m})
            for td in tops:
                if td.lower() not in expected:
                    continue
                target = ext_dir / td.lower()[:5]
                target.mkdir(parents=True, exist_ok=True)
                for m in members:
                    if not m.startswith(td + "/") or m.endswith("/"):
                        continue
                    dest = target / m[len(td) + 1:]
                    if not dest.exists():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(m) as src, open(dest, "wb") as dst:
                            dst.write(src.read())
                sc0_files = sorted(target.rglob("*_summary_confidences_0.json"))
                if not sc0_files:
                    continue
                rs = float(json.loads(sc0_files[0].read_text(encoding="utf-8")).get("ranking_score", -1.0))
                if td.lower() not in found or rs > found[td.lower()][0]:
                    found[td.lower()] = (rs, sc0_files[0].parent)

    print(f"Matched {len(found)}/{len(expected)} Easter-Egg AF3 jobs.")
    # Load S9_04 reference CAs (ZC4H2_C_ZF starts 118; SIN3B_PAH_HID starts 30)
    s9_04_cifs = sorted(S9_04_EXT.rglob("*_model_0.cif"))
    ca_ref = get_ca_dict(s9_04_cifs[0]) if s9_04_cifs else {}

    rows, pae_list, cifs = [], [], {}
    for jkey in [j["name"].lower() for j in batch]:
        if jkey not in found:
            continue
        _, jdir = found[jkey]
        jname = expected[jkey]["name"]
        scs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(jdir.glob("*_summary_confidences_*.json"), key=lambda p: int(p.stem.split("_")[-1]))[:5]]
        fd0 = json.loads(sorted(jdir.glob("*_full_data_0.json"))[0].read_text(encoding="utf-8"))

        p_ips = [float(s["chain_pair_iptm"][0][1]) for s in scs]
        p_paes = [min(float(s["chain_pair_pae_min"][0][1]), float(s["chain_pair_pae_min"][1][0])) for s in scs]
        pae = np.array(fd0["pae"], dtype=float)
        pae_sym = 0.5 * (pae + pae.T)
        cp = np.array(fd0["contact_probs"], dtype=float)
        tc = np.array(fd0["token_chain_ids"])
        ia = np.where(tc == "A")[0]
        ib = np.where(tc == "B")[0]
        sub_cp = cp[np.ix_(ia, ib)]
        sub_pae = pae_sym[np.ix_(ia, ib)]
        n_hi = int(np.sum((sub_cp >= 0.5) & (sub_pae <= 10.0)))

        cif0 = sorted(jdir.glob("*_model_0.cif"))[0]
        cifs[jname] = cif0
        rmsd_ref, n_ca = np.nan, 0
        if ca_ref and "SIN3B_PAH1" in jname and ("EE_01" in jname or "EE_02" in jname):
            ca_q = get_ca_dict(cif0)
            _, sA, _ = cmeta[(jkey, "A")]
            _, sB, _ = cmeta[(jkey, "B")]
            P, Q = [], []
            for wt_a in range(152, 166):
                k_ref = ("A", wt_a - 117)
                k_q = ("A", wt_a - (sA - 1))
                if k_ref in ca_ref and k_q in ca_q:
                    P.append(ca_q[k_q]); Q.append(ca_ref[k_ref])
            # SIN3B mouse PAH1 offset vs human PAH1 (+7 aa)
            shift_b = 7 if "EE_02" in jname else 0
            for wt_b in range(37, 99):
                k_ref = ("B", wt_b - 29)
                k_q = ("B", (wt_b + shift_b) - (sB - 1))
                if k_ref in ca_ref and k_q in ca_q:
                    P.append(ca_q[k_q]); Q.append(ca_ref[k_ref])
            if len(P) >= 30:
                rmsd_ref = round(kabsch_rmsd(np.array(P), np.array(Q)), 3)
                n_ca = len(P)

        rec = {
            "job_name": jname,
            "pair_iptm_m0": round(p_ips[0], 4),
            "pair_iptm_mean5": round(float(np.mean(p_ips)), 4),
            "pair_iptm_sd5": round(float(np.std(p_ips, ddof=1)), 4) if len(p_ips) > 1 else 0.0,
            "pae_min_m0": round(p_paes[0], 4),
            "pae_min_mean5": round(float(np.mean(p_paes)), 4),
            "n_high_contacts": n_hi,
            "max_contact_prob": round(float(np.max(sub_cp)), 4),
            "rmsd_vs_S9_04_A": rmsd_ref,
            "n_ca_aligned": n_ca,
        }
        for mi, v in enumerate(p_ips):
            rec[f"iptm_m{mi}"] = round(v, 4)
        rows.append(rec)
        pae_list.append((jname, pae, len(ia), p_ips[0], p_paes[0]))

    df = pd.DataFrame(rows)
    ip_map = {r["job_name"]: r["pair_iptm_m0"] for _, r in df.iterrows()}
    e1 = ip_map.get("EE_01_Mouse_ZC4H2_SID_SIN3B_PAH1", 0.0)
    e2 = ip_map.get("EE_02_Human_ZC4H2_SID_SIN3B_PAH1", 0.0)
    e5 = ip_map.get("EE_05_Mouse_ZC4H2_3Mut_SIN3B_PAH1", 1.0)
    e6 = ip_map.get("EE_06_Mouse_ZC4H2_Scramble_SIN3B_PAH1", 1.0)
    verdict = "PASS_HighConf_SID_Candidate" if (e1 >= 0.65 and e2 >= 0.65 and e5 < 0.35 and e6 < 0.35) else "FAIL_or_Inconclusive"
    df["global_go_nogo_verdict"] = verdict
    df.to_csv(OUT_DIR / "03_EE_AF3_Metrics_and_Verdict.csv", index=False)

    # Plot Fig_EE2: Left = 6-job pair_iptm bar+strip; Right = 2x3 PAE heatmaps + colorbar
    short_xlbl = {
        "EE_01_Mouse_ZC4H2_SID_SIN3B_PAH1": "EE_01\nMouse\nSIN3B PAH1",
        "EE_02_Human_ZC4H2_SID_SIN3B_PAH1": "EE_02\nHuman\nSIN3B PAH1",
        "EE_03_Mouse_ZC4H2_SID_SIN3A_PAH1": "EE_03\nMouse\nSIN3A PAH1",
        "EE_04_Mouse_ZC4H2_SID_SIN3B_PAH2": "EE_04\nMouse\nSIN3B PAH2",
        "EE_05_Mouse_ZC4H2_3Mut_SIN3B_PAH1": "EE_05\n3Mut (D×3)\nNeg Ctrl",
        "EE_06_Mouse_ZC4H2_Scramble_SIN3B_PAH1": "EE_06\nScramble\nNeg Ctrl",
    }
    fig = plt.figure(figsize=(17.0, 6.5), facecolor="white")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.32], wspace=0.20, left=0.055, right=0.925, top=0.83, bottom=0.17)
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(df))
    cols = ["#16a34a" if ("EE_01" in n or "EE_02" in n) else "#2563eb" if ("EE_03" in n or "EE_04" in n) else "#dc2626" for n in df["job_name"]]
    ax1.bar(x, df["pair_iptm_m0"], color=cols, edgecolor="#1f2937", lw=0.6, alpha=0.85, width=0.64)
    rng = np.random.default_rng(2026)
    for i, r in df.iterrows():
        seeds = [r[f"iptm_m{m}"] for m in range(5) if f"iptm_m{m}" in df.columns]
        ax1.scatter(np.full(len(seeds), i) + rng.uniform(-0.14, 0.14, len(seeds)), seeds, s=22, fc="white", ec="#111827", zorder=4)
        ax1.text(i, max(max(seeds), r["pair_iptm_m0"]) + 0.028, f"{r['pair_iptm_m0']:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.axhline(0.65, color="#15803d", ls="--", lw=1.2, label="PASS cutoff (ipTM ≥ 0.65 for EE_01/02)")
    ax1.axhline(0.35, color="#b91c1c", ls="--", lw=1.2, label="Neg-ctrl ceiling (ipTM < 0.35 for EE_05/06)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([short_xlbl.get(n, n[:10]) for n in df["job_name"]], fontsize=7.2, fontweight="bold")
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Protein–Protein Pair ipTM (M0 + 5 seeds)")
    ax1.set_title(f"A. SID Validation Pair ipTM — Verdict: {verdict}", pad=8)
    ax1.grid(axis="y", alpha=0.22)
    ax1.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="#f8fafc")

    gs_p = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs[0, 1], wspace=0.18, hspace=0.32)
    im_ref = None
    for idx_p, (jn, pmat, split_a, ip0, pm0) in enumerate(pae_list[:6]):
        ax = fig.add_subplot(gs_p[idx_p // 3, idx_p % 3])
        im_ref = ax.imshow(pmat, vmin=0, vmax=30, cmap="Greens_r", origin="upper", aspect="equal")
        ax.axhline(split_a - 0.5, color="#111827", ls="--", lw=0.8)
        ax.axvline(split_a - 0.5, color="#111827", ls="--", lw=0.8)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{jn[:5]} (ipTM={ip0:.2f}, PAE={pm0:.1f}Å)", fontsize=8.0, pad=3)
    if im_ref is not None:
        cax = fig.add_axes([0.938, 0.21, 0.012, 0.58])
        cb = fig.colorbar(im_ref, cax=cax)
        cb.set_label("Expected Position Error (Å)", fontsize=8.2)

    fig.suptitle("Fig EE2: Easter-Egg AF3 Validation — ZC4H2 (145–175) Putative SIN3B PAH1 SID Motif", fontsize=12.6, fontweight="bold", y=0.955)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig_EE2_AF3_SID_Validation.{ext}", dpi=300, facecolor="white")
    plt.close(fig)

    # 3D render scripts
    cxc = ["# Easter-Egg SID ChimeraX Script", "set bgColor white"]
    pml = ["# Easter-Egg SID PyMOL Script", "bg_color white"]
    for jn, cif0 in cifs.items():
        cxc.append(f'open "{cif0}"')
        pml.append(f'load "{cif0}", {jn}')
    cxc += ["color /A #ea580c", "color /B #0d9488"]
    pml += ["color orange, chain A", "color teal, chain B"]
    (OUT_DIR / "render_easter_egg_sid.cxc").write_text("\n".join(cxc) + "\n", encoding="utf-8")
    (OUT_DIR / "render_easter_egg_sid.pml").write_text("\n".join(pml) + "\n", encoding="utf-8")

    # Summary report (no tabulate dependency)
    cols_md = ["job_name", "pair_iptm_m0", "pair_iptm_mean5", "pair_iptm_sd5", "pae_min_m0", "n_high_contacts", "rmsd_vs_S9_04_A"]
    tbl_lines = ["| " + " | ".join(cols_md) + " |", "| " + " | ".join(["---"] * len(cols_md)) + " |"]
    for _, r in df[cols_md].iterrows():
        tbl_lines.append("| " + " | ".join(str(r[c]) for c in cols_md) + " |")
    rep = [
        "# Easter-Egg SIN3B SID AF3 Validation Report",
        f"\n**Global Go/No-Go Verdict**: **`{verdict}`**\n",
        "\n".join(tbl_lines),
        "\nCriteria for `PASS_HighConf_SID_Candidate`: `EE_01 >= 0.65`, `EE_02 >= 0.65`, `EE_05 (3Mut) < 0.35`, `EE_06 (Scramble) < 0.35`.",
    ]
    (OUT_DIR / "EasterEgg_SIN3B_SID_Report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print(f"DONE! Verdict={verdict} | Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
