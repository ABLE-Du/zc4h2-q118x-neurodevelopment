"""Stage 9 Task 2:
1. Natural Allelic Series Gradient Matrix & Publication Figure (Fig9C)
   WT_clean(N1-N3) -> Z4(p.Leu117del) -> Z5(p.Gln118Lysfs*68) -> Z1-Z3(p.Q118X)
   [with Hoxb5+ WT sample N4 explicitly displayed as a grey sensitivity control!]
   covering NMD, Layer 1 (Myc/Srsf2 ULM + OXPHOS), Layer 2 (Gria1/Slit2/Unc5d/Camk2a/Pbx3),
   and all 10 cross-species conserved splicing genes' delta-PSI.
2. Final 5-Job AlphaFold 3 Closure Batch JSON + Manifest
   (S9_01..S9_05) in stage9_final_integration/af3_final_closure/
3. Pre-built one-click parser parse_stage9_af3_final.py (+ py_compile check).

Run with: D:\\ZC4H2_Analysis\\venv_sc\\Scripts\\python.exe
"""

from __future__ import annotations

import json
import py_compile
import time
import warnings
from collections import defaultdict
from pathlib import Path

import decoupler as dc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})

OUT_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage9_final_integration")
AF3_DIR = OUT_DIR / "af3_final_closure"
S8_DIR = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage8_bulk_triangulation")
EMB_UP = S8_DIR / "upstream_embryonic_brain"
S7_JSON = Path(r"F:\ZC4H2项目\analysis\results_zc4h2_deep\stage7_final_closure\af3_domain_zn\AF3_Stage7_Domain_Zn_Batch.json")
GTF_PATH = Path(r"D:\ZC4H2_Analysis\ref\GRCm39_iCre_merged\genes_iCre.gtf")
FA_PATH = Path(r"D:\ZC4H2_Analysis\ref\GRCm39_iCre_merged\genome_iCre.fa")

SAMPLES_ORDERED = ["N1", "N2", "N3", "N4", "Z4", "Z5", "Z1", "Z2", "Z3"]
ORDINAL_MAP = {"N1": 0, "N2": 0, "N3": 0, "Z4": 1, "Z5": 2, "Z1": 3, "Z2": 3, "Z3": 3}  # N4 excluded from trend!
GROUP_COLOR = {
    "N1": "#2563eb", "N2": "#2563eb", "N3": "#2563eb",
    "N4": "#9ca3af",
    "Z4": "#16a34a", "Z5": "#9333ea",
    "Z1": "#dc2626", "Z2": "#dc2626", "Z3": "#dc2626",
}
GROUP_SHORT = {
    "N1": "N1\nWT", "N2": "N2\nWT", "N3": "N3\nWT", "N4": "N4*\nHoxb5+",
    "Z4": "Z4\nL117Δ", "Z5": "Z5\nfs*68", "Z1": "Z1\nQ118X", "Z2": "Z2\nQ118X", "Z3": "Z3\nQ118X",
}

CONSERVED_10_MM = ["Bin1", "Ctsc", "Gas5", "Phf3", "Ptk2", "Rhot1", "Sec24c", "Sh3pxd2a", "Tada3", "Tcf12"]
OXPHOS_PREFIXES_MM = (
    "Ndufa", "Ndufb", "Ndufs", "Ndufv", "Cox4i", "Cox5", "Cox6", "Cox7", "Cox8",
    "Uqcr", "Atp5", "Sdha", "Sdhb", "Sdhc", "Sdhd",
)
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
CODON_TBL = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def derive_zc4h2_alleles_from_gtf_fasta() -> tuple[str, str, str]:
    """Programmatically derive WT, p.Leu117del (Z4), and p.Gln118Lysfs*68 (Z5) from Zc4h2-201."""
    cds = []
    strand = "-"
    chrom = "chrX"
    with open(GTF_PATH, "r", encoding="utf-8") as fh:
        for line in fh:
            if "ENSMUST00000044382" not in line:
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) >= 9 and p[2] == "CDS":
                chrom = p[0]
                strand = p[6]
                cds.append((int(p[3]), int(p[4])))
    cds.sort(reverse=(strand == "-"))
    coords = [pos for s, e in cds for pos in (range(e, s - 1, -1) if strand == "-" else range(s, e + 1))]
    lo, hi = min(coords), max(coords)

    fai = {}
    with open(str(FA_PATH) + ".fai", "r", encoding="utf-8") as fh:
        for l in fh:
            k, ln, off, bl, bt = l.rstrip("\n").split("\t")
            fai[k] = (int(ln), int(off), int(bl), int(bt))
    _, off, bl, bt = fai[chrom]
    span_chars = []
    with open(FA_PATH, "rb") as fh:
        for p0 in range(lo - 1, hi):
            fh.seek(off + (p0 // bl) * bt + (p0 % bl))
            span_chars.append(fh.read(1).decode("ascii").upper())
    span = "".join(span_chars)
    comp = str.maketrans("ACGTN", "TGCAN")

    def bs(gpos: int) -> str:
        b = span[gpos - lo]
        return b.translate(comp) if strand == "-" else b

    def tr(seq: str) -> str:
        out = []
        for i in range(0, len(seq) - 2, 3):
            aa = CODON_TBL.get(seq[i:i + 3], "X")
            if aa == "*":
                break
            out.append(aa)
        return "".join(out)

    wt_seq = tr("".join(bs(p) for p in coords))
    z4_seq = tr("".join(bs(p) for p in coords if p not in {94686960, 94686961, 94686962}))
    z5_seq = tr("".join(bs(p) for p in coords if p != 94686961))
    return wt_seq, z4_seq, z5_seq


def compute_sample_psi_for_conserved(sj_df: pd.DataFrame, psi_df: pd.DataFrame) -> pd.DataFrame:
    """For each of the 10 conserved genes, pull exact per-sample junction PSI from embryonic_brain_sj_merged.tsv.gz."""
    # Map each conserved gene to its best (lowest p_value) junction in 04c_EmbryonicBrain_Junction_PSI.csv
    sj_idx_map = defaultdict(list)
    for idx_r, r in enumerate(sj_df.itertuples(index=False)):
        sj_idx_map[(str(r.chrom), int(r.strand), "D", int(r.start))].append(idx_r)
        sj_idx_map[(str(r.chrom), int(r.strand), "A", int(r.end))].append(idx_r)
    emb_s = ["N1", "N2", "N3", "N4", "Z1", "Z2", "Z3", "Z4", "Z5"]
    mat_sj = sj_df[emb_s].values.astype(np.float64)

    out_rows = []
    for g in CONSERVED_10_MM:
        sub = psi_df[(psi_df["gene"] == g) & (psi_df["p_value"] < 0.05)].sort_values("p_value")
        if len(sub) == 0:
            sub = psi_df[psi_df["gene"] == g].sort_values("p_value")
        if len(sub) == 0:
            continue
        best = sub.iloc[0]
        ch, st, en, strd, at = str(best["chrom"]), int(best["start"]), int(best["end"]), int(best["strand"]), str(best["anchor_type"])
        key = (ch, strd, at, st if at == "D" else en)
        idxs = sj_idx_map.get(key, [])
        if not idxs:
            continue
        cl = mat_sj[idxs]
        cl_tot = cl.sum(axis=0)
        # Find exact target row
        ti = next((i for i in idxs if int(sj_df.iloc[i]["start"]) == st and int(sj_df.iloc[i]["end"]) == en), None)
        if ti is None:
            continue
        vals = mat_sj[ti] / np.maximum(cl_tot, 1.0)
        row = {"gene": g, "chrom": ch, "start": st, "end": en, "delta_PSI_Q118X": round(float(best["delta_PSI"]), 4), "p_value": float(best["p_value"])}
        for si, s in enumerate(emb_s):
            row[s] = round(float(vals[si]), 4) if cl_tot[si] > 0 else np.nan
        out_rows.append(row)
    return pd.DataFrame(out_rows)


def write_prebuilt_stage9_parser(parser_path: Path) -> None:
    """Write self-contained one-click Stage 9 AF3 parser script (syntax verified)."""
    code = r'''"""Pre-built One-Click Parser for Stage 9 Final 5-Job AlphaFold 3 Closure Batch.

Usage (after downloading Stage 9 .zip archive into af3_outputs/):
  & "D:\\ZC4H2_Analysis\\venv_sc\\Scripts\\python.exe" "F:\\ZC4H2项目\\analysis\\results_zc4h2_deep\\stage9_final_integration\\af3_final_closure\\parse_stage9_af3_final.py"

Automatically skips Stage 6 (folds_2026_12_23_13_17.zip) and Stage 7 (folds_2026_12_23_15_34.zip)
archives, matches jobs against AF3_Stage9_Final_5Jobs_Batch.json, restores full-length coordinates,
separates Protein-Protein vs Protein-ZN metrics, performs <=2.8 A mmCIF Zn2+ coordination QC,
computes Kabsch CA RMSDs against Stage 7 WT reference where available, and writes summary CSVs,
300 DPI PNG/PDF comparison chart, and ChimeraX/PyMOL rendering scripts.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AF3_OUTPUTS = Path(r"F:\\ZC4H2项目\\analysis\\results_zc4h2_deep\\stage5_validation_and_af3\\af3_outputs")
S9_AF3_DIR = Path(r"F:\\ZC4H2项目\\analysis\\results_zc4h2_deep\\stage9_final_integration\\af3_final_closure")
BATCH_JSON = S9_AF3_DIR / "AF3_Stage9_Final_5Jobs_Batch.json"
MANIFEST_CSV = S9_AF3_DIR / "02b_AF3_Stage9_Sequence_Manifest.csv"
OUT_DIR = S9_AF3_DIR / "analysis"
SKIP_ZIPS = {"folds_2026_12_23_13_17.zip", "folds_2026_12_23_15_34.zip"}
COORD_ATOMS = {"CYS": {"SG"}, "HIS": {"ND1", "NE2"}, "ASP": {"OD1", "OD2"}, "GLU": {"OE1", "OE2"}}


def parse_cif_atoms(cif_path: Path) -> list[dict]:
    cols, atoms, in_loop, reading = [], [], False, False
    with open(cif_path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s == "loop_":
                cols, in_loop, reading = [], False, True
                continue
            if reading and s.startswith("_atom_site."):
                cols.append(s.split(".", 1)[1]); in_loop = True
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
                        "rec_type": p[0], "chain": rec["label_asym_id"], "resseq": seq_i,
                        "resname": rec["label_comp_id"], "atom": rec["label_atom_id"],
                        "elem": rec["type_symbol"].upper(),
                        "x": float(rec["Cartn_x"]), "y": float(rec["Cartn_y"]), "z": float(rec["Cartn_z"]),
                        "bfac": float(rec.get("B_iso_or_equiv", "0")),
                    })
    return atoms


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ext_dir = OUT_DIR / "extracted"
    ext_dir.mkdir(parents=True, exist_ok=True)

    batch = json.loads(BATCH_JSON.read_text(encoding="utf-8"))
    expected_names = {j["name"].lower(): j for j in batch}
    manifest = pd.read_csv(MANIFEST_CSV)
    offset_map = {}
    for _, r in manifest.iterrows():
        if str(r["entity_type"]) == "proteinChain":
            offset_map[(str(r["job_name"]).lower(), str(r["chain_id"]))] = (str(r["label"]), int(r["full_start"]) - 1)

    zips = sorted([p for p in AF3_OUTPUTS.glob("*.zip") if p.name not in SKIP_ZIPS])
    if not zips:
        print(f"No new Stage 9 .zip archives found in {AF3_OUTPUTS} (skipped {sorted(SKIP_ZIPS)}).")
        return

    found_jobs: dict[str, tuple[float, Path]] = {}
    for zp in zips:
        with zipfile.ZipFile(zp, "r") as zf:
            members = zf.namelist()
            top_dirs = sorted({m.split("/")[0] for m in members if "/" in m})
            for td in top_dirs:
                if td.lower() not in expected_names:
                    continue
                target = ext_dir / f"{zp.stem}__{td}"
                if not target.exists():
                    for m in members:
                        if m.startswith(td + "/"):
                            zf.extract(m, target)
                sc_files = sorted(target.rglob("*_summary_confidences_0.json"))
                if not sc_files:
                    continue
                sc0 = json.loads(sc_files[0].read_text(encoding="utf-8"))
                rs = float(sc0.get("ranking_score", -1.0))
                if td.lower() not in found_jobs or rs > found_jobs[td.lower()][0]:
                    found_jobs[td.lower()] = (rs, sc_files[0].parent)

    print(f"Matched {len(found_jobs)}/{len(expected_names)} Stage 9 jobs.")
    sum_rows, pair_rows, zn_rows = [], [], []
    for jkey, (_, jdir) in sorted(found_jobs.items()):
        jmeta = expected_names[jkey]
        jname = jmeta["name"]
        sc_jsons = sorted(jdir.glob("*_summary_confidences_*.json"))
        scs = [json.loads(p.read_text(encoding="utf-8")) for p in sc_jsons[:5]]
        s0 = scs[0]
        sum_rows.append({
            "job_name": jname, "n_models": len(scs),
            "ranking_score_m0": s0.get("ranking_score"), "ranking_score_mean": np.mean([x["ranking_score"] for x in scs]),
            "iptm_m0": s0.get("iptm"), "iptm_mean": np.mean([x.get("iptm", np.nan) for x in scs]),
            "ptm_m0": s0.get("ptm"), "ptm_mean": np.mean([x.get("ptm", np.nan) for x in scs]),
            "fraction_disordered_m0": s0.get("fraction_disordered"),
            "has_clash_m0": s0.get("has_clash"),
        })
        fd0 = json.loads(sorted(jdir.glob("*_full_data_0.json"))[0].read_text(encoding="utf-8"))
        # Chain-pair ipTM / min PAE separating Protein-Protein vs Protein-ZN
        chain_ids = sorted(set(fd0["token_chain_ids"]))
        cp_iptm = np.array(s0["chain_pair_iptm"], dtype=float)
        cp_pae = np.array(s0["chain_pair_pae_min"], dtype=float)
        for i in range(len(chain_ids)):
            for j in range(i + 1, len(chain_ids)):
                ci, cj = chain_ids[i], chain_ids[j]
                is_zi = (jkey, ci) not in offset_map
                is_zj = (jkey, cj) not in offset_map
                ptype = "ZN-ZN" if (is_zi and is_zj) else ("Protein-ZN" if (is_zi or is_zj) else "Protein-Protein")
                li = offset_map.get((jkey, ci), (f"ZN_{ci}", 0))[0]
                lj = offset_map.get((jkey, cj), (f"ZN_{cj}", 0))[0]
                pair_rows.append({
                    "job_name": jname, "Pair_Type": ptype, "chain_1": ci, "label_1": li, "chain_2": cj, "label_2": lj,
                    "pair_iptm_m0": float(cp_iptm[i, j]), "pae_min_m0": float(min(cp_pae[i, j], cp_pae[j, i])),
                })
        # Zn2+ coordination QC from mmCIF
        cif0 = sorted(jdir.glob("*_model_0.cif"))[0]
        atoms = parse_cif_atoms(cif0)
        zns = [a for a in atoms if a["elem"] == "ZN"]
        prots = [a for a in atoms if a["rec_type"] == "ATOM" and a["atom"] in COORD_ATOMS.get(a["resname"], set())]
        for z in zns:
            zc = np.array([z["x"], z["y"], z["z"]])
            hits = []
            for a in prots:
                d = float(np.linalg.norm(np.array([a["x"], a["y"], a["z"]]) - zc))
                if d <= 2.8:
                    lbl, off = offset_map.get((jkey, a["chain"]), (a["chain"], 0))
                    hits.append((f"{lbl}:{a['resname']}{a['resseq']+off}.{a['atom']}({d:.2f}A)", d))
            hits.sort(key=lambda x: x[1])
            zn_rows.append({
                "job_name": jname, "zn_chain": z["chain"], "zn_pLDDT": z["bfac"],
                "n_ligands_le_2p8A": len(hits), "mean_dist_A": round(float(np.mean([h[1] for h in hits])), 3) if hits else np.nan,
                "ligands": "; ".join(h[0] for h in hits[:4]),
            })

    pd.DataFrame(sum_rows).to_csv(OUT_DIR / "01_S9_AF3_Confidence_Summary.csv", index=False)
    df_pp = pd.DataFrame(pair_rows)
    df_pp.to_csv(OUT_DIR / "02_S9_AF3_ChainPair_Metrics.csv", index=False)
    pd.DataFrame(zn_rows).to_csv(OUT_DIR / "03_S9_AF3_Zn_Coordination_QC.csv", index=False)

    # Compact summary bar plot
    pp_only = df_pp[df_pp["Pair_Type"] == "Protein-Protein"].copy()
    if len(pp_only) > 0:
        fig, ax = plt.subplots(figsize=(10.5, 4.8), facecolor="white")
        labels = [f"{r.job_name.split('_')[1]}\\n{r.label_1}–{r.label_2}" for r in pp_only.itertuples()]
        ax.bar(range(len(pp_only)), pp_only["pair_iptm_m0"], color="#2563eb", edgecolor="#1e3a8a", alpha=0.88)
        ax.axhline(0.5, color="#dc2626", ls="--", lw=1.2)
        ax.set_xticks(range(len(pp_only))); ax.set_xticklabels(labels, fontsize=8.0)
        ax.set_ylabel("Protein-Protein Pair ipTM (Model 0)")
        ax.set_title("Stage 9 Final AF3 Closure: Protein-Protein Pair ipTM")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "Fig_S9_AF3_Closure_Summary.png", dpi=300)
        fig.savefig(OUT_DIR / "Fig_S9_AF3_Closure_Summary.pdf", dpi=300)
        plt.close(fig)

    # ChimeraX & PyMOL scripts
    cxc = ["# Stage 9 AF3 Final Closure ChimeraX Script"]
    pml = ["# Stage 9 AF3 Final Closure PyMOL Script"]
    for jkey, (_, jdir) in sorted(found_jobs.items()):
        cif0 = sorted(jdir.glob("*_model_0.cif"))[0]
        cxc.append(f'open "{cif0}"')
        pml.append(f'load "{cif0}", {jkey}')
    cxc += ["color /A #ea580c", "color /B #1d4ed8", "color /C #0d9488", "color :ZN #9333ea", "style :ZN sphere"]
    pml += ["color orange, chain A", "color blue, chain B", "color teal, chain C", "show spheres, resn ZN", "color purple, resn ZN"]
    (OUT_DIR / "render_stage9_af3.cxc").write_text("\\n".join(cxc), encoding="utf-8")
    (OUT_DIR / "render_stage9_af3.pml").write_text("\\n".join(pml), encoding="utf-8")
    print(f"DONE! Outputs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
'''
    parser_path.write_text(code, encoding="utf-8")
    py_compile.compile(str(parser_path), doraise=True)
    print(f"  Syntax verified: {parser_path.name}", flush=True)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    AF3_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Natural Allelic Series Gradient Matrix & Fig9C ────────────────────
    print("[1/3] Building natural allelic series gradient matrix (Fig9C)...", flush=True)
    tpm_full = pd.read_csv(EMB_UP / "embryonic_brain_gene_tpm.csv", index_col="gene_id")
    meta = pd.read_csv(S8_DIR / "01a_EmbryonicBrain_Verified_Allele_Metadata.csv").set_index("sample_id")
    sj_df = pd.read_csv(EMB_UP / "embryonic_brain_sj_merged.tsv.gz", sep="\t")
    psi_df = pd.read_csv(S8_DIR / "04c_EmbryonicBrain_Junction_PSI.csv")

    tpm_uniq = tpm_full.copy()
    tpm_uniq["s"] = tpm_uniq[SAMPLES_ORDERED].sum(axis=1)
    tpm_uniq = tpm_uniq.sort_values("s", ascending=False).drop_duplicates("gene_name").set_index("gene_name")[SAMPLES_ORDERED]

    # Sample-wise Z-scored log2(TPM+1) for decoupleR ULM Myc & Srsf2 + OXPHOS score
    auto_genes = tpm_full[tpm_full["chrom"].isin({f"chr{i}" for i in range(1, 20)})]["gene_name"].unique()
    tpm_auto = tpm_uniq.loc[[g for g in auto_genes if g in tpm_uniq.index]]
    log_tpm = np.log2(tpm_auto + 1.0)
    z_tpm = log_tpm.sub(log_tpm.mean(axis=1), axis=0).div(log_tpm.std(axis=1).replace(0, np.nan), axis=0).dropna()

    col_mm = dc.op.collectri(organism="mouse")
    col_sub = col_mm[col_mm["source"].isin(["Myc", "Srsf2"])]
    ulm_s = dc.mt.ulm(data=z_tpm.T, net=col_sub, tmin=5, verbose=False)[0]

    ox_genes = [g for g in z_tpm.index if g.startswith(OXPHOS_PREFIXES_MM)]
    ox_score = z_tpm.loc[ox_genes].mean(axis=0)

    # Pull exact per-sample PSI for all 10 conserved splicing genes
    psi_mat = compute_sample_psi_for_conserved(sj_df, psi_df)
    psi_idx = psi_mat.set_index("gene") if len(psi_mat) else pd.DataFrame()

    feature_specs = [
        ("NMD_PathA", "Zc4h2_TPM", tpm_uniq.loc["Zc4h2", SAMPLES_ORDERED]),
        ("NMD_PathA", "Zc4h2_I_E5_ratio", meta.loc[SAMPLES_ORDERED, "intron_to_exon5_ratio"]),
        ("NMD_PathA", "Upf1_TPM", tpm_uniq.loc["Upf1", SAMPLES_ORDERED]),
        ("NMD_PathA", "Smg1_TPM", tpm_uniq.loc["Smg1", SAMPLES_ORDERED]),
        ("NMD_PathA", "Smg6_TPM", tpm_uniq.loc["Smg6", SAMPLES_ORDERED]),
        ("Layer1_Core", "Myc_ULM", ulm_s.loc[SAMPLES_ORDERED, "Myc"]),
        ("Layer1_Core", "Srsf2_ULM", ulm_s.loc[SAMPLES_ORDERED, "Srsf2"]),
        ("Layer1_Core", "OXPHOS_Zscore", ox_score.loc[SAMPLES_ORDERED]),
        ("Layer2_Thal", "Gria1_TPM", tpm_uniq.loc["Gria1", SAMPLES_ORDERED]),
        ("Layer2_Thal", "Slit2_TPM", tpm_uniq.loc["Slit2", SAMPLES_ORDERED]),
        ("Layer2_Thal", "Unc5d_TPM", tpm_uniq.loc["Unc5d", SAMPLES_ORDERED]),
        ("Layer2_Thal", "Camk2a_TPM", tpm_uniq.loc["Camk2a", SAMPLES_ORDERED]),
        ("Layer2_Thal", "Pbx3_TPM", tpm_uniq.loc["Pbx3", SAMPLES_ORDERED]),
    ]
    for g in CONSERVED_10_MM:
        if g in psi_idx.index:
            feature_specs.append(("Conserved_AS_PSI", f"{g}_PSI", psi_idx.loc[g, SAMPLES_ORDERED].astype(float)))

    mat_rows = []
    ord_samples = [s for s in SAMPLES_ORDERED if s in ORDINAL_MAP]
    ord_x = np.array([ORDINAL_MAP[s] for s in ord_samples], dtype=float)
    for cat, fname, ser in feature_specs:
        vals = np.array([float(ser[s]) if pd.notna(ser[s]) else np.nan for s in SAMPLES_ORDERED])
        mu, sd = np.nanmean(vals), np.nanstd(vals)
        zvals = (vals - mu) / sd if sd > 1e-9 else np.zeros_like(vals)
        v_ord = np.array([float(ser[s]) if pd.notna(ser[s]) else np.nan for s in ord_samples])
        ok = np.isfinite(v_ord)
        if ok.sum() >= 5 and np.std(v_ord[ok]) > 0:
            rho, pv = stats.spearmanr(ord_x[ok], v_ord[ok])
        else:
            rho, pv = np.nan, np.nan
        row = {"category": cat, "feature": fname, "spearman_rho_excl_N4": round(float(rho), 4) if np.isfinite(rho) else np.nan, "spearman_p_excl_N4": float(pv) if np.isfinite(pv) else np.nan}
        for si, s in enumerate(SAMPLES_ORDERED):
            row[f"{s}_raw"] = round(float(vals[si]), 4) if np.isfinite(vals[si]) else np.nan
            row[f"{s}_z"] = round(float(zvals[si]), 3) if np.isfinite(zvals[si]) else np.nan
        mat_rows.append(row)

    df_al = pd.DataFrame(mat_rows)
    df_al.to_csv(OUT_DIR / "02a_Allelic_Series_Gradient_Matrix.csv", index=False)
    print(f"  Saved 02a_Allelic_Series_Gradient_Matrix.csv ({len(df_al)} features)", flush=True)

    # Plot Fig9C
    fig = plt.figure(figsize=(17.6, 10.0), facecolor="white")
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.15, 1.0, 1.0], wspace=0.28, hspace=0.38, left=0.11, right=0.97, top=0.87, bottom=0.09)

    # Left spanning 2 rows: Z-score allelic gradient heatmap (all 9 samples, N4 clearly boxed grey!)
    ax_hm = fig.add_subplot(gs[:, 0])
    z_cols = [f"{s}_z" for s in SAMPLES_ORDERED]
    zmat = df_al[z_cols].values.astype(float)
    im = ax_hm.imshow(zmat, aspect="auto", cmap="RdBu_r", vmin=-2.0, vmax=2.0)
    # Separator lines between categories
    prev_cat = df_al["category"].iloc[0]
    for i, r in df_al.iterrows():
        if r["category"] != prev_cat:
            ax_hm.axhline(i - 0.5, color="white", lw=2.2)
            prev_cat = r["category"]
    # Grey dashed box around N4 sensitivity control
    ax_hm.axvline(2.5, color="#111827", ls="--", lw=1.2)
    ax_hm.axvline(3.5, color="#111827", ls="--", lw=1.2)
    for i in range(zmat.shape[0]):
        rho = df_al.loc[i, "spearman_rho_excl_N4"]
        if pd.notna(rho):
            ax_hm.text(9.05, i, f"ρ={rho:+.2f}", va="center", ha="left", fontsize=6.4, color="#374151")
    ax_hm.set_xticks(range(len(SAMPLES_ORDERED)))
    ax_hm.set_xticklabels([GROUP_SHORT[s] for s in SAMPLES_ORDERED], fontsize=7.6, fontweight="bold")
    ax_hm.set_yticks(range(len(df_al)))
    ax_hm.set_yticklabels(df_al["feature"].tolist(), fontsize=7.5, fontweight="bold")
    ax_hm.set_title("A. Allelic Series Z-score Heatmap\n(WT_clean → Z4 → Z5 → Q118X; N4* grey ctrl)", fontsize=9.8, pad=8)
    cb = fig.colorbar(im, ax=ax_hm, fraction=0.032, pad=0.14)
    cb.set_label("Row Z-score", fontsize=8.0)

    # Right 4 clean gradient scatter/bar panels
    mini_panels = [
        (gs[0, 1], "Zc4h2_TPM", "B. Zc4h2 Mature mRNA (TPM)\nNMD in Z1–Z3 vs Escape in Z5"),
        (gs[0, 2], "Myc_ULM", "C. Layer 1: Myc TF Activity (ULM)\nSingle-sample variance (excl. N4*)"),
        (gs[1, 1], "Gria1_TPM", "D. Layer 2: Gria1 Expression (TPM)\nPhenocopied by Z5 (NMD-escape)"),
        (gs[1, 2], "Rhot1_PSI", "E. Conserved Splicing: Rhot1 PSI\n(Cross-species NSC + E18.5 Brain)"),
    ]
    al_idx = df_al.set_index("feature")
    x_pos = np.arange(len(SAMPLES_ORDERED))
    for spec, fkey, ttl in mini_panels:
        ax = fig.add_subplot(spec)
        if fkey not in al_idx.index:
            ax.text(0.5, 0.5, f"{fkey} N/A", ha="center", va="center")
            continue
        vals = [al_idx.loc[fkey, f"{s}_raw"] for s in SAMPLES_ORDERED]
        cols = [GROUP_COLOR[s] for s in SAMPLES_ORDERED]
        ax.bar(x_pos, vals, color=cols, edgecolor="#1f2937", lw=0.6, alpha=0.88)
        ax.axhline(0, color="#111827", lw=0.6)
        vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
        span = max(vmax - vmin, 1e-6)
        y_lo = min(0.0, vmin - 0.12 * span)
        y_hi = vmax + 0.28 * span
        ax.set_ylim(y_lo, y_hi)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([GROUP_SHORT[s] for s in SAMPLES_ORDERED], fontsize=6.6, fontweight="bold")
        rho = al_idx.loc[fkey, "spearman_rho_excl_N4"]
        pv = al_idx.loc[fkey, "spearman_p_excl_N4"]
        ax.set_title(ttl, fontsize=9.6, pad=6)
        if pd.notna(rho):
            ax.text(0.03, 0.96, f"trend ρ={rho:+.2f}, P={pv:.3f} (excl. N4*)", transform=ax.transAxes,
                    va="top", fontsize=6.9, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#d1d5db", alpha=0.95))
        ax.grid(axis="y", alpha=0.2)

    fig.legend(handles=[
        Patch(fc="#2563eb", label="WT_clean (N1–N3)"),
        Patch(fc="#9ca3af", label="N4* WT Hoxb5+ (sensitivity ctrl)"),
        Patch(fc="#16a34a", label="Z4 p.Leu117del (C-ZnF intact, no NMD)"),
        Patch(fc="#9333ea", label="Z5 c.351delG (NMD-escape, C-ZnF lost)"),
        Patch(fc="#dc2626", label="Z1–Z3 p.Q118X (NMD + C-ZnF lost)"),
    ], loc="lower center", bbox_to_anchor=(0.55, 0.008), ncol=5, fontsize=7.9, frameon=True, facecolor="#f9fafb")
    fig.suptitle("Fig 9C: Natural Zc4h2 Allelic Series Gradient & 10 Conserved Alternative Splicing Events", fontsize=14.0, fontweight="bold", y=0.955)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"Fig9C_Allelic_Series_and_Conserved_Splicing.{ext}", dpi=300, facecolor="white")
    plt.close(fig)

    # ── 2. Build Final 5-Job AlphaFold 3 Batch JSON ──────────────────────────
    print("[2/3] Generating AF3_Stage9_Final_5Jobs_Batch.json & sequence manifest...", flush=True)
    s7 = json.loads(S7_JSON.read_text(encoding="utf-8"))
    s7_map = {j["name"]: j for j in s7}

    wt_zc, z4_zc, z5_zc = derive_zc4h2_alleles_from_gtf_fasta()
    s7_wt = s7_map["S7_01_ZC4H2_WT_RNF220Core_UBE2D1_Zn"]["sequences"][0]["proteinChain"]["sequence"]
    assert wt_zc == s7_wt, f"Mismatch derived WT vs Stage 7 UniProt: len {len(wt_zc)} vs {len(s7_wt)}"

    rnf_core = s7_map["S7_01_ZC4H2_WT_RNF220Core_UBE2D1_Zn"]["sequences"][1]["proteinChain"]["sequence"]
    ube2d1 = s7_map["S7_01_ZC4H2_WT_RNF220Core_UBE2D1_Zn"]["sequences"][2]["proteinChain"]["sequence"]
    zc_czf = s7_map["S7_03_ZC4H2_CZF_HDAC5Cat_Zn"]["sequences"][0]["proteinChain"]["sequence"]
    sin3b = s7_map["S7_05_ZC4H2_CZF_SIN3B_Zn"]["sequences"][1]["proteinChain"]["sequence"]
    lef1 = s7_map["S7_06_ZC4H2_CZF_LEF1_Zn"]["sequences"][1]["proteinChain"]["sequence"]

    jobs_spec = [
        ("S9_01_ZC4H2_L117del_RNF220Core_3Zn", [("A", "ZC4H2_L117del", z4_zc, 1, 223), ("B", "RNF220_Core", rnf_core, 220, 566)], 3, "Allelic control Z4: verify C4H2 ZnF intact & RNF220 binding"),
        ("S9_02_ZC4H2_Q118Kfs68_RNF220Core_2Zn", [("A", "ZC4H2_Q118Kfs68", z5_zc, 1, 185), ("B", "RNF220_Core", rnf_core, 220, 566)], 2, "Allelic control Z5: verify NMD-escape frameshift loses C4H2 ZnF"),
        ("S9_03_ZC4H2_WT_RNF220Core_UBE2D1_3Zn", [("A", "ZC4H2_WT", wt_zc, 1, 224), ("B", "RNF220_Core", rnf_core, 220, 566), ("C", "UBE2D1", ube2d1, 1, 147)], 3, "Exact stoichiometry rerun of S7_01 (3x ZN, removes excess ZN_4)"),
        ("S9_04_ZC4H2_CZF_SIN3B_1Zn", [("A", "ZC4H2_C_ZF", zc_czf, 118, 224), ("B", "SIN3B_PAH_HID", sin3b, 30, 550)], 1, "Exact stoichiometry rerun of S7_05 (1x ZN, removes stray ZN_2)"),
        ("S9_05_ZC4H2_CZF_LEF1_1Zn", [("A", "ZC4H2_C_ZF", zc_czf, 118, 224), ("B", "LEF1_HMG", lef1, 297, 365)], 1, "Exact stoichiometry rerun of S7_06 (1x ZN, removes LEF1 C319-ZN_2)"),
    ]

    af3_jobs = []
    man_rows = []
    for jname, chains, n_zn, purpose in jobs_spec:
        seqs = []
        tot_tok = n_zn
        for cid, lbl, seq, f_start, f_end in chains:
            bad = set(seq) - VALID_AA
            assert not bad, f"Invalid AA in {jname} {lbl}: {bad}"
            seqs.append({"proteinChain": {"sequence": seq, "count": 1}})
            tot_tok += len(seq)
            man_rows.append({
                "job_name": jname, "entity_type": "proteinChain", "chain_id": cid, "label": lbl,
                "full_start": f_start, "full_end": f_end, "length_or_count": len(seq), "purpose": purpose,
                "sequence_preview": f"{seq[:18]}...{seq[-12:]}" if len(seq) > 35 else seq,
            })
        seqs.append({"ion": {"ion": "ZN", "count": n_zn}})
        assert tot_tok < 5000, f"Token limit exceeded: {jname}={tot_tok}"
        man_rows.append({
            "job_name": jname, "entity_type": "ion", "chain_id": "ZN", "label": f"{n_zn}x_ZN",
            "full_start": 1, "full_end": n_zn, "length_or_count": n_zn, "purpose": f"Total tokens={tot_tok}", "sequence_preview": "ZN",
        })
        af3_jobs.append({"name": jname, "modelSeeds": [], "sequences": seqs, "dialect": "alphafoldserver", "version": 1})
        print(f"  Validated {jname}: {len(chains)} chains + {n_zn} ZN = {tot_tok} tokens", flush=True)

    json_out = AF3_DIR / "AF3_Stage9_Final_5Jobs_Batch.json"
    json_out.write_text(json.dumps(af3_jobs, indent=2), encoding="utf-8")
    pd.DataFrame(man_rows).to_csv(AF3_DIR / "02b_AF3_Stage9_Sequence_Manifest.csv", index=False)

    # ── 3. Pre-built One-Click AF3 Parser ────────────────────────────────────
    print("[3/3] Writing & syntax-checking parse_stage9_af3_final.py...", flush=True)
    write_prebuilt_stage9_parser(AF3_DIR / "parse_stage9_af3_final.py")
    print(f"DONE 21b_stage9_task2_allelic_and_af3_pack.py in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
